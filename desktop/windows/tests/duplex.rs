// Local HTTP fixture for the duplex protocol. No desktop input is executed.
use anyhow::Result;
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use skydive_neo::{action::Action, media::Frame, protocol::Backend};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    thread,
    time::Duration,
};

#[derive(Clone, Copy, PartialEq)]
enum Case {
    Oss,
    Full,
    Short,
    BadAck,
    OutOfOrder,
    Switched,
    Multi,
    Contract,
    Stale,
    MissingFrame,
    FailedRollback,
}

fn serve(case: Case) -> (Backend, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = Backend::configured(skydive_neo::config::Config {
        server_url: format!("http://{}", listener.local_addr().unwrap()),
        // The action feedback case exercises the Drive-only branch.
        execution_mode: "Drive".into(),
        thinking_effort: if case == Case::Oss { "high" } else { "medium" }.into(),
        ..Default::default()
    })
    .unwrap();
    let handle = thread::spawn(move || {
        let mut sid = Value::Null;
        let mut audio = Vec::new();
        let mut base = 0;
        let mut steps = vec!["health", "reset", "pre_encode_screen"];
        if !matches!(
            case,
            Case::Short | Case::Contract | Case::Stale | Case::MissingFrame | Case::FailedRollback
        ) {
            steps.extend(["pre_stream_audio", "pre_stream_audio"]);
        }
        steps.extend(["step_live", "step_live_bin"]);
        if matches!(case, Case::Contract | Case::FailedRollback) {
            steps.extend([
                "step_live_bin",
                "config",
                "step_live",
                "step_live_bin",
                "step_live_bin",
            ]);
        }
        if case == Case::Multi {
            for _ in 0..2 {
                steps.extend([
                    "pre_encode_screen",
                    "pre_stream_audio",
                    "pre_stream_audio",
                    "step_live",
                    "step_live_bin",
                ]);
            }
        }
        for (i, route) in steps.into_iter().enumerate() {
            let (mut conn, _) = listener.accept().unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader = BufReader::new(&conn);
            let mut header = String::new();
            while !header.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut header).unwrap(), 0);
            }
            let field = |name: &str| {
                header
                    .lines()
                    .filter_map(|l| l.split_once(": "))
                    .find(|(k, _)| k.eq_ignore_ascii_case(name))
                    .map(|(_, v)| v)
                    .unwrap_or_default()
            };
            let mut bytes = vec![0; field("content-length").parse().unwrap_or(0)];
            reader.read_exact(&mut bytes).unwrap();
            let v: Value = serde_json::from_slice(&bytes).unwrap_or_default();
            if route == "health" {
                assert!(header.starts_with("GET /health "));
            } else {
                assert!(header.starts_with(&format!("POST /v1/duplex/{route} ")));
            }
            if !matches!(route, "reset" | "health" | "step_live_bin") {
                assert_eq!(v["session_id"], sid);
            }
            if case == Case::Oss {
                if route == "reset" || route == "step_live" {
                    assert_eq!(v["thinking_effort"], "high");
                }
                if route == "step_live_bin" {
                    assert_eq!(field("x-thinking-effort"), "high");
                }
            }
            let response = match route {
                "health" if case == Case::Oss => {
                    json!({"status":"ok","ready":true,"model":"test","architecture":"Skydive-Neo-OSS","protocol":"v3","is_qwen4":true})
                }
                "health"
                    if !matches!(
                        case,
                        Case::Contract | Case::FailedRollback | Case::Stale | Case::MissingFrame
                    ) =>
                {
                    json!({"status":"ok","ready":true,"model":"test"})
                }
                "health" => json!({"status":"ok","ready":true,"model":"test","duplex_contract":2}),
                "config" => {
                    assert_eq!(v["thinking_effort"], "high");
                    assert_eq!(v["thinking_budget"], 320);
                    json!({"session_id":sid,"status":"updated"})
                }
                "step_live" if case == Case::Stale => {
                    json!({"session_id":sid,"step":1,"observed_frame_id":"old","parsed":{"has_tool_call":false}})
                }
                "step_live" if case == Case::MissingFrame => {
                    json!({"session_id":sid,"step":1,"parsed":{"has_tool_call":false}})
                }
                "step_live" if case == Case::FailedRollback && i == 7 => {
                    assert_eq!(v["rollback_unexecuted_step"], 3);
                    json!({"session_id":sid,"step":4,"observed_frame_id":v["frame_id"],
                        "rolled_back_unexecuted_step":false,"parsed":{"has_tool_call":false}})
                }
                "step_live" | "step_live_bin"
                    if matches!(case, Case::Contract | Case::FailedRollback) =>
                {
                    let action = json!({"has_tool_call":true,"tool_name":"computer_use","action_type":"left_click",
                        "arguments":{"action":"left_click","coordinate":[42,88]}});
                    let (n, fid, parsed) = match i {
                        3 => {
                            assert_eq!(v["frame_id"], "f0-end-1");
                            assert_eq!(
                                B64.decode(v["screenshot"].as_str().unwrap()).unwrap(),
                                changed_frame().jpeg
                            );
                            (1, "f0-end-1", action)
                        }
                        4 | 5 => {
                            assert_eq!(field("x-reuse-last-screen"), "");
                            assert_eq!(bytes, changed_frame().jpeg);
                            assert_eq!(field("x-frame-id"), format!("f{}", i - 3));
                            if i == 4 {
                                (2, "f1", action)
                            } else {
                                (3, "f2", action)
                            }
                        }
                        7 => {
                            assert_eq!(v["rollback_unexecuted_step"], 3);
                            assert_eq!(v["thinking_effort"], "high");
                            assert!(v["screenshot"].is_string());
                            (
                                3,
                                "f3-end-1",
                                json!({"has_tool_call":true,"tool_name":"computer_use",
                                "arguments":{"action":"unsupported_test"}}),
                            )
                        }
                        8 => {
                            assert_eq!(field("x-action-feedback"), "unsupported");
                            assert_eq!(field("x-thinking-effort"), "high");
                            assert!(!bytes.is_empty());
                            (
                                4,
                                "f3",
                                json!({"has_tool_call":true,"tool_name":"reply",
                                "should_continue_gui":true,"arguments":{"text":"继续"}}),
                            )
                        }
                        9 => {
                            assert_eq!(field("x-reuse-last-screen"), "1");
                            assert_eq!(field("x-action-feedback"), "");
                            assert!(bytes.is_empty());
                            (
                                5,
                                "f3",
                                json!({"has_tool_call":true,"tool_name":"reply","arguments":{"text":"完成"}}),
                            )
                        }
                        _ => panic!("unexpected request {i}"),
                    };
                    json!({"session_id":sid,"step":n,"parsed":parsed,"observed_frame_id":fid,
                        "rolled_back_unexecuted_step":i==7,"thinking_effort":"medium","thinking_tokens":42,
                        "thinking_budget":320,"visual_size":[1920,1088]})
                }
                "reset" => {
                    assert_eq!(v["screen_w"], 1280);
                    assert_eq!(v["screen_h"], 720);
                    sid = v["session_id"].clone();
                    assert!(sid.is_string());
                    if case == Case::Switched {
                        sid = json!("other");
                    }
                    json!({"session_id":sid,"status":"reset"})
                }
                "pre_encode_screen" => {
                    assert_eq!(v["frame_id"], format!("f{base}"));
                    audio.clear();
                    assert!(
                        B64.decode(v["screenshot"].as_str().unwrap())
                            .unwrap()
                            .starts_with(&[255, 216])
                    );
                    json!({"session_id":sid,"frame_id":format!("f{base}")})
                }
                "pre_stream_audio" => {
                    assert_eq!(v["stream_id"], format!("voice{base}"));
                    assert_eq!(v["offset_bytes"], audio.len());
                    let chunk = B64.decode(v["pcm16_delta_b64"].as_str().unwrap()).unwrap();
                    assert_eq!(chunk.len(), if audio.is_empty() { 16000 } else { 23040 });
                    audio.extend(chunk);
                    json!({"session_id":sid,"acked_bytes":audio.len()+usize::from(case==Case::BadAck)})
                }
                "step_live" => {
                    assert_eq!(v["stream_id"], format!("voice{base}"));
                    assert_eq!(v["frame_id"], format!("f{base}"));
                    assert_eq!(v["pcm16_offset_bytes"], audio.len());
                    if case == Case::Short {
                        assert_eq!(v["pcm16_16k_b64"], v["pcm16_delta_b64"]);
                    }
                    audio.extend(B64.decode(v["pcm16_delta_b64"].as_str().unwrap()).unwrap());
                    assert_eq!(audio, pcm(case));
                    let step = if case == Case::OutOfOrder {
                        9
                    } else {
                        base + 1
                    };
                    json!({"session_id":sid,"step":step,"parsed":{"has_tool_call":true,"tool_name":"computer_use","action_type":"left_click","arguments":{"action":"left_click","coordinate":[420,88]}}})
                }
                _ => {
                    assert_eq!(field("content-type"), "image/jpeg");
                    assert_eq!(field("x-session-id"), sid.as_str().unwrap());
                    assert_eq!(field("x-frame-id"), format!("f{}", base + 1));
                    assert_eq!(field("x-enable-reply-tool"), "1");
                    assert_eq!(bytes, Frame::example().unwrap().jpeg);
                    base += 2;
                    json!({"session_id":sid,"step":base,"parsed":{"has_tool_call":true,"tool_name":"computer_use","arguments":{"action":"terminate","status":"success"}}})
                }
            };
            let s = response.to_string();
            write!(conn,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",s.len()).unwrap();
            if (route == "step_live" && matches!(case, Case::Stale | Case::MissingFrame))
                || (case == Case::FailedRollback && i == 7)
                || (route == "reset" && case == Case::Switched)
                || (route == "pre_stream_audio" && case == Case::BadAck)
                || (route == "step_live" && case == Case::OutOfOrder)
            {
                break;
            }
        }
    });
    (client, handle)
}
fn pcm(case: Case) -> Vec<u8> {
    (0..if case == Case::Short { 8000 } else { 48000 })
        .map(|i| (i % 251) as u8)
        .collect()
}
async fn run(case: Case) -> Result<()> {
    let (client, server) = serve(case);
    assert_eq!(client.health().await?, "test");
    if case == Case::Oss {
        assert!(!client.enhanced());
    }
    let result = client.start(&Frame::example()?).await;
    if case == Case::Switched {
        assert!(result.is_err());
    } else {
        let mut session = result?;
        let bytes = pcm(case);
        if case == Case::Full {
            session.stream(&bytes[..25000]).await?;
        }
        let result = session.voice(&bytes).await;
        if matches!(case, Case::BadAck | Case::OutOfOrder) {
            assert!(result.is_err());
        } else {
            assert!(matches!(
                result?.decision.action,
                Some(Action::Click(_, _, 1))
            ));
            let next = session.next(Frame::example()?).await?;
            assert!(next.decision.action.is_none());
            assert_eq!(next.step, 2);
        }
    }
    server.join().unwrap();
    Ok(())
}
#[tokio::test]
async fn streamed() -> Result<()> {
    run(Case::Full).await
}
#[tokio::test]
async fn short() -> Result<()> {
    run(Case::Short).await
}
#[tokio::test]
async fn invalid_ack() -> Result<()> {
    run(Case::BadAck).await
}
#[tokio::test]
async fn session_swap() -> Result<()> {
    run(Case::Switched).await
}
#[tokio::test]
async fn out_of_order() -> Result<()> {
    run(Case::OutOfOrder).await
}
#[tokio::test]
async fn three_goals_keep_one_session_restart_audio_and_step_budget() -> Result<()> {
    let (client, server) = serve(Case::Multi);
    client.health().await?;
    let frame = Frame::example()?;
    let mut session = client.start(&frame).await?;
    assert!(session.config().continue_after_done && session.config().live_full_duplex);
    for i in 0..3 {
        if i != 0 {
            session.begin_goal(&frame).await?;
        }
        assert_eq!(session.goal_step(), 0);
        let t = session.voice(&pcm(Case::Multi)).await?;
        assert!(!t.follow_up && t.decision.action.is_some());
        assert_eq!(session.goal_step(), 1);
        let done = session.next(Frame::example()?).await?;
        assert!(done.follow_up && done.decision.action.is_none());
        assert_eq!(done.step, 2 * i + 2);
        assert_eq!(session.goal_step(), 2);
    }
    server.join().unwrap();
    Ok(())
}
fn changed_frame() -> Frame {
    // A distinct encoded payload, identical luma fingerprint.
    let mut f = Frame::example().unwrap();
    f.jpeg.splice(2..2, [0xff, 0xfe, 0, 3, 65]);
    f
}

#[tokio::test]
async fn fresh_gui_frames_hot_config_interruption_and_feedback() -> Result<()> {
    let (client, server) = serve(Case::Contract);
    client.health().await?;
    let mut session = client.start(&Frame::example()?).await?;
    let audio = vec![0; 8000];
    let t = session.voice_latest(&audio, &changed_frame()).await?;
    assert_eq!(t.observed_frame.as_deref(), Some("f0-end-1"));
    for n in 2..=3 {
        let step = session.next(changed_frame()).await?;
        assert_eq!(step.step, n);
        assert!(!step.screen_changed);
    }
    session.note_interrupted();
    let mut cfg = session.config().clone();
    cfg.thinking_effort = "high".into();
    cfg.thinking_budget = 320;
    cfg.heartbeat_seconds = 30.;
    session.configure(cfg).await?;
    session.begin_goal(&changed_frame()).await?;
    let pivot = session.voice_latest(&audio, &changed_frame()).await?;
    assert!(pivot.rolled_back && pivot.step == 3 && session.goal_step() == 1);
    assert_eq!(pivot.thinking, "med·42/320");
    assert_eq!(pivot.visual_size, Some((1920, 1088)));
    assert_eq!(pivot.decision.action, Some(Action::Screenshot));
    let interim = session.next(changed_frame()).await?;
    assert!(interim.reply_continues);
    assert_eq!(interim.decision.message, "继续");
    let done = session.next(changed_frame()).await?;
    assert!(done.follow_up && done.step == 5);
    server.join().unwrap();
    Ok(())
}

#[tokio::test]
async fn stale_observed_frame_stops_before_execution() -> Result<()> {
    for case in [Case::Stale, Case::MissingFrame] {
        let (client, server) = serve(case);
        client.health().await?;
        let mut s = client.start(&Frame::example()?).await?;
        assert!(s.voice(&[0; 8000]).await.is_err());
        assert!(!s.resumable());
        server.join().unwrap();
    }
    Ok(())
}

#[tokio::test]
async fn rejected_rollback_never_advances_a_pending_action() -> Result<()> {
    let (client, server) = serve(Case::FailedRollback);
    client.health().await?;
    let mut s = client.start(&Frame::example()?).await?;
    s.voice_latest(&[0; 8000], &changed_frame()).await?;
    s.next(changed_frame()).await?;
    s.next(changed_frame()).await?;
    s.note_interrupted();
    let mut preset = skydive_neo::config::Config::preset(1);
    preset.server_url = s.config().server_url.clone();
    s.configure(preset).await?;
    s.begin_goal(&changed_frame()).await?;
    assert!(s.voice_latest(&[0; 8000], &changed_frame()).await.is_err());
    assert_eq!(s.step(), 3);
    assert!(!s.resumable());
    server.join().unwrap();
    Ok(())
}
#[tokio::test]
async fn oss_high_effort_without_action_feedback() -> Result<()> {
    run(Case::Oss).await
}
