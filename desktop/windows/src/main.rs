#![cfg_attr(windows, windows_subsystem = "windows")]
mod glass;
mod preferences;
mod ui;

use anyhow::{Context, Result};
use skydive_neo::{
    action::{Action, parse},
    config::{Config, MOCK, profile},
    protocol::{Backend, Session, Turn},
    windows::{
        audio,
        desktop::{self, Escape, Target},
    },
};
use slint::{ComponentHandle, Model, PhysicalPosition, VecModel};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::mpsc::{self, Sender},
    time::{Duration, Instant},
};
use tokio::{sync::oneshot, task::spawn_blocking, time::sleep};
use ui::{Panel, Reply, VadBar};

const BARS: usize = 16;

fn push_level(levels: &VecModel<VadBar>, frame: audio::MeterFrame) {
    // Keep the same Slint items so their animations survive the history shift.
    for i in 1..BARS {
        levels.set_row_data(i - 1, levels.row_data(i).unwrap());
    }
    levels.set_row_data(
        BARS - 1,
        VadBar {
            level: frame.level,
            speech: frame.speech,
        },
    );
}

#[derive(Clone)]
struct Report {
    title: &'static str,
    detail: String,
    metrics: String,
    resume: Option<Session>,
    follow_up: bool,
    telemetry: Option<(String, String, String)>,
}
impl Report {
    fn message(title: &'static str, detail: String) -> Self {
        Self {
            title,
            detail,
            metrics: "未执行任何桌面操作".into(),
            telemetry: None,
            resume: None,
            follow_up: false,
        }
    }

    fn turn(session: &Session, target: Target, turn: Turn) -> Self {
        let mut detail = turn.decision.message;
        let mut title = "本轮结束";
        if let Some(action) = turn.decision.action {
            let command = target.description(&action);
            debug_assert_ne!(session.config().execution_mode, "Drive");
            title = if session.config().execution_mode == "Guide" {
                "操作引导 · 请自行操作"
            } else {
                "Dry-Run · 仅推理"
            };
            detail = format!("{command}\n{detail}");
        } else if session.config().continue_after_done && turn.follow_up {
            title = "本轮结束 · 可继续对话";
        }
        Self {
            follow_up: turn.follow_up && session.resumable(),
            resume: None,
            title,
            telemetry: Some((
                turn.context_label,
                turn.thinking,
                format!("{}ms", turn.elapsed.as_millis()),
            )),
            detail,
            metrics: format!(
                "第 {} 步    /    请求 {} ms    /    {:.1} tokens/s",
                turn.step,
                turn.elapsed.as_millis(),
                turn.tps
            ),
        }
    }
}

enum Update {
    Stage(&'static str),
    PrepareVoice(oneshot::Sender<()>),
    Listening,
    Level(audio::MeterFrame),
    Online(bool),
    Progress(u32, String, String),
    Interim(String),
    Answered(Box<(Report, Session)>),
    Finished(Box<Result<Report>>),
}

fn step_limit() -> Report {
    let mut r = Report::message("已暂停", "达到当前任务步数上限。".into());
    r.metrics = "已停止后续操作".into();
    r
}

fn interrupted(mic: &Option<tokio::sync::mpsc::Receiver<audio::MicEvent>>) -> bool {
    mic.as_ref().is_some_and(|q| !q.is_empty())
}

async fn drive_goal(
    session: &mut Session,
    mut target: Target,
    mut turn: Turn,
    overlay: glass::Overlay,
    sender: &Sender<Update>,
    mic: &Option<tokio::sync::mpsc::Receiver<audio::MicEvent>>,
) -> Result<Option<Report>> {
    let mut inputs = desktop::Inputs::default();
    let mut last = None;
    let mut repeated = 0;
    let mut empty_waits = 0;
    while let Some(action) = turn.decision.action.as_ref() {
        if session.config().execution_mode != "Drive" {
            break;
        }
        if turn.reply_continues
            || (matches!(action, Action::Screenshot) && !turn.decision.message.is_empty())
        {
            let _ = sender.send(Update::Interim(turn.decision.message.clone()));
        }
        let _ = sender.send(Update::Progress(
            session.goal_step(),
            turn.context_label.clone(),
            turn.thinking.clone(),
        ));
        if interrupted(mic) {
            if !turn.reply_continues {
                session.note_interrupted();
            }
            return Ok(None);
        }
        if !turn.screen_changed
            && last.as_ref() == Some(action)
            && matches!(
                action,
                Action::Click(..) | Action::Text(_) | Action::Keys(_) | Action::Path(..)
            )
        {
            repeated += 1;
            if repeated >= 2 {
                session.note_interrupted();
                anyhow::bail!("画面未变化且动作连续重复，已暂停");
            }
        } else {
            repeated = 0;
        }
        empty_waits = if matches!(action, Action::Wait(_)) && !turn.screen_changed {
            empty_waits + 1
        } else {
            0
        };
        if empty_waits >= 6 {
            session.note_interrupted();
            anyhow::bail!("多次等待后界面仍无变化，已暂停");
        }
        last = Some(action.clone());
        let applied = async {
            target.verify()?;
            if !matches!(action, Action::Wait(_) | Action::Screenshot) {
                overlay.clear_pointer(target, action)?;
                if interrupted(mic) {
                    return Ok::<bool, anyhow::Error>(false);
                }
                inputs.apply(target, action).await?;
            }
            Ok(true)
        }
        .await;
        session.trace_execution(matches!(applied, Ok(true)), matches!(applied, Ok(false)));
        if !matches!(applied, Ok(true)) {
            session.note_interrupted();
            applied?;
            return Ok(None);
        }
        if session.goal_step() >= session.config().max_steps_per_goal {
            return Ok(Some(step_limit()));
        }
        let delay = if turn.reply_continues {
            0
        } else {
            session.config().step_settle_ms as u64
        } + match action {
            Action::Wait(ms) => *ms,
            _ => 0,
        };
        let until = Instant::now() + Duration::from_millis(delay);
        while Instant::now() < until {
            if interrupted(mic) {
                return Ok(None);
            }
            sleep(
                until
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(20)),
            )
            .await;
        }
        if interrupted(mic) {
            return Ok(None);
        }
        let (next, frame) = overlay.capture(session.config())?;
        next.verify()?;
        if interrupted(mic) {
            return Ok(None);
        }
        let request = session.next(frame);
        turn = if inputs.holding() {
            tokio::time::timeout(Duration::from_secs(5), request)
                .await
                .context("等待超时，已释放本轮按键")??
        } else {
            request.await.context("后续推理失败，已执行动作不会重试")?
        };
        target = next;
    }
    Ok(Some(Report::turn(session, target, turn)))
}

fn listen(cfg: Config, sender: Sender<Update>) -> tokio::sync::mpsc::Receiver<audio::MicEvent> {
    // A single native stream stays open through inference, GUI steps and subsequent turns.
    let (tx, rx) = tokio::sync::mpsc::channel(1024);
    spawn_blocking(move || {
        if let Err(e) = audio::microphone(tx.clone(), &cfg, |x| {
            let _ = sender.send(Update::Level(x));
        }) {
            let _ = tx.blocking_send(audio::MicEvent::Failed(e));
        }
    });
    rx
}

async fn collect_utterance(
    session: &mut Session,
    rx: &mut tokio::sync::mpsc::Receiver<audio::MicEvent>,
    mut pcm: Vec<u8>,
) -> Result<Option<Vec<u8>>> {
    loop {
        match rx.recv().await.context("录音意外结束")? {
            audio::MicEvent::Data(bytes) => {
                pcm.extend(bytes);
                session.stream(&pcm).await?;
            }
            audio::MicEvent::End { voiced_ms } => {
                if voiced_ms < 288 && pcm.len() <= 32000 {
                    let lang = session.config().language.clone();
                    let (bytes, ambient) = spawn_blocking(move || {
                        let ambient = audio::ambient_only(&pcm, &lang);
                        (pcm, ambient)
                    })
                    .await?;
                    if ambient {
                        return Ok(None);
                    }
                    pcm = bytes;
                }
                return Ok(Some(pcm));
            }
            audio::MicEvent::Failed(e) => return Err(e),
        }
    }
}

async fn run(
    job: String,
    cfg: Config,
    slot: &mut Option<Session>,
    text: String,
    overlay: glass::Overlay,
    sender: &Sender<Update>,
) -> Result<Report> {
    if job == "demo" || (cfg.harness_id == MOCK && matches!(job.as_str(), "text" | "mic")) {
        let example = serde_json::json!({"parsed":{"has_tool_call":true,"tool_name":"computer_use","arguments":{"action":"left_click","coordinate":[420,88]}}});
        let cmd = parse(&example)?.action.context("demo")?;
        return Ok(Report::message(
            "离线预览 · 不操作桌面",
            format!(
                "示例：点击地址栏\n模型坐标 [420, 88]  →  1920 × 1080 屏幕\n{}",
                cmd.describe(1920, 1080)
            ),
        ));
    }
    let backend = Backend::configured(cfg.clone())?;
    let live = job == "mic" && cfg.live_full_duplex && cfg.continue_after_done;
    let mut mic = if job == "mic" {
        let _ = sender.send(Update::Listening);
        Some(listen(cfg.clone(), sender.clone()))
    } else {
        None
    };
    let name = backend.health().await?;
    let _ = sender.send(Update::Online(true));
    if job == "health" {
        return Ok(Report::message("服务已就绪", name));
    }
    let mut completed: Option<Report> = None;
    loop {
        let first = if let Some(rx) = mic.as_mut() {
            let Ok(event) = tokio::time::timeout(Duration::from_secs(30), rx.recv()).await else {
                return Ok(completed.unwrap_or_else(|| {
                    Report::message("收音已暂停", "30 秒内未检测到语音，未发送指令。".into())
                }));
            };
            match event.context("麦克风已停止")? {
                audio::MicEvent::Failed(e) => return Err(e),
                audio::MicEvent::Data(bytes) => bytes,
                audio::MicEvent::End { .. } => continue,
            }
        } else {
            let _ = sender.send(Update::Stage("正在合成语音"));
            let input = text.clone();
            let lang = cfg.language.clone();
            spawn_blocking(move || audio::speak_in(&input, &lang)).await??
        };
        if mic.is_some() {
            // The previous reply is a separate window. Let the UI dismiss it
            // before sampling the next turn; the microphone keeps buffering.
            let (ready, shown) = oneshot::channel();
            let _ = sender.send(Update::PrepareVoice(ready));
            shown.await.context("语音任务已取消")?;
        } else {
            let _ = sender.send(Update::Stage("正在采集主屏"));
        }
        let (mut target, frame) = overlay.capture(&cfg)?;
        target.verify()?;
        if let Some(s) = slot.as_mut().filter(|s| s.can_continue(&cfg)) {
            s.configure(cfg.clone()).await?;
            s.begin_goal(&frame).await?;
        } else {
            *slot = None;
            *slot = Some(backend.start(&frame).await?);
        }
        let s = slot.as_mut().unwrap();
        let pcm = if let Some(rx) = mic.as_mut() {
            let Some(pcm) = collect_utterance(s, rx, first).await? else {
                if live {
                    let _ = sender.send(Update::Listening);
                    continue;
                }
                return Ok(Report::message("已过滤环境音", "请重新说话".into()));
            };
            pcm
        } else {
            first
        };
        if !live {
            mic = None;
        }
        let _ = sender.send(Update::Stage("等待推理结果"));
        let turn = if job == "mic" {
            // The recording can outlast a navigation or a foreground change.
            let (latest, updated) = overlay.capture(&cfg)?;
            latest.verify()?;
            target = latest;
            s.voice_latest(&pcm, &updated).await?
        } else {
            s.voice(&pcm).await?
        };
        let Some(result) = drive_goal(s, target, turn, overlay, sender, &mic).await? else {
            let _ = sender.send(Update::Stage("收到新指令 · 正在切换任务"));
            continue;
        };
        if !live || !result.follow_up {
            return Ok(result);
        }
        let _ = sender.send(Update::Answered(Box::new((result.clone(), s.clone()))));
        completed = Some(result);
    }
}

#[derive(Default)]
struct State {
    voice_chain: bool,
    resume: Option<Session>,
    stop: Option<oneshot::Sender<()>>,
    escape: Escape,
    toast_until: Option<Instant>,
}

fn cancel(panel: &Panel, s: &mut State) {
    panel.set_listening(false);
    panel.set_controlling(false);
    s.voice_chain = false;
    panel.set_following(false);
    if let Some(stop) = s.stop.take() {
        let _ = stop.send(());
    }
    panel.set_headline("已停止".into());
    panel.set_detail("已停止后续操作，已完成的操作不会撤销。".into());
    panel.set_metrics("".into());
}

fn finish(panel: &Panel, reply: &Reply, state: &mut State, result: Result<Report>) {
    let idle_after_answer = panel.get_following() && result.as_ref().is_ok_and(|r| r.follow_up);
    panel.set_listening(false);
    panel.set_controlling(false);
    panel.set_busy(false);
    panel.set_following(false);
    if state.stop.take().is_none() {
        return;
    }
    if idle_after_answer {
        // Already presented by Update::Answered. Don't pop the same reply up
        // a second time when the 30-second microphone idle timer elapses.
        panel.set_headline("收音已暂停 · 可继续对话".into());
        return;
    }
    panel.set_failed(
        result.is_err()
            || result
                .as_ref()
                .is_ok_and(|r| r.title.starts_with("任务已暂停")),
    );
    let report = result.unwrap_or_else(|e| Report {
        title: "任务已暂停",
        detail: format!("{e:#}"),
        metrics: "请检查服务或设备后重试".into(),

        telemetry: None,
        resume: None,
        follow_up: false,
    });
    present(panel, reply, state, report);
}

fn present(panel: &Panel, reply: &Reply, state: &mut State, report: Report) {
    if let Some((ctx, thinking, latency)) = report.telemetry {
        panel.set_context_label(ctx.into());
        panel.set_thinking(thinking.into());
        panel.set_latency(latency.into());
    }
    if panel.get_failed() {
        panel.set_expanded(true);
    }
    let msg = if report.detail.is_empty() {
        report.title
    } else {
        &report.detail
    };
    reply.set_message(msg.into());
    reply.invoke_rewind();
    reply.set_failed(panel.get_failed());
    reply.set_seconds(15);
    reply.set_presented(false);
    glass::remember_foreground();
    let _ = reply.show();
    glass::install(reply.window(), true);
    place(reply.window(), 0.042);
    glass::restore_foreground();
    reply.set_presented(true);
    state.toast_until = Some(Instant::now() + Duration::from_secs(15));
    panel.set_headline(report.title.into());
    panel.set_detail(report.detail.into());
    panel.set_metrics(report.metrics.into());
    if report.resume.is_some() {
        state.resume = report.resume;
    }
}

fn place(window: &slint::Window, fraction: f32) {
    let (width, height) = desktop::display();
    window.set_position(PhysicalPosition::new(
        (width - window.size().width as i32) / 2,
        (height as f32 * fraction) as i32,
    ));
}

// Explicit local diagnostic. Never opens the microphone or a network connection.
fn overlay_test(panel: &Panel) {
    use slint::{
        LogicalPosition,
        platform::{PointerEventButton, WindowEvent},
    };
    let weak = panel.as_weak();
    let check = slint::Timer::default();
    check.start(
        slint::TimerMode::Repeated,
        Duration::from_millis(10),
        move || {
            let w = weak.unwrap();
            if !w.window().is_visible() || w.window().is_minimized() {
                std::process::exit(11);
            }
        },
    );
    for (i, (x, y)) in [(322., 102.), (427., 47.)].into_iter().enumerate() {
        let weak = panel.as_weak();
        slint::Timer::single_shot(Duration::from_millis(300 + 1300 * i as u64), move || {
            let p = weak.unwrap();
            if i > 0 && !p.get_detail().starts_with("本地画面检测成功") {
                std::process::exit(12);
            }
            let position = LogicalPosition::new(x, y);
            let button = PointerEventButton::Left;
            for event in [
                WindowEvent::PointerMoved { position },
                WindowEvent::PointerPressed { position, button },
                WindowEvent::PointerReleased { position, button },
            ] {
                p.window().dispatch_event(event);
            }
            assert!(p.get_busy());
        });
    }
    let weak = panel.as_weak();
    slint::Timer::single_shot(Duration::from_millis(3000), move || {
        check.stop();
        let p = weak.unwrap();
        if !p.get_detail().starts_with("本地画面检测成功") || p.get_busy() {
            std::process::exit(13);
        }
        slint::quit_event_loop().unwrap();
    });
}

fn main() -> Result<()> {
    desktop::init_dpi();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let panel = Panel::new()?;
    let reply = Reply::new()?;
    let close = reply.as_weak();
    reply.on_dismiss(move || {
        if let Some(r) = close.upgrade() {
            let _ = r.hide();
        }
    });
    let levels = Rc::new(VecModel::from(vec![VadBar::default(); BARS]));
    panel.set_levels(levels.clone().into());
    glass::remember_foreground();
    panel.show()?;
    let initial = panel.as_weak();
    slint::Timer::single_shot(Duration::from_millis(1), move || {
        if let Some(p) = initial.upgrade() {
            glass::install(p.window(), false);
            place(p.window(), 0.248);
        }
    });
    let check_overlay = std::env::args().nth(1).as_deref() == Some("--check-overlay");
    let smoke = std::env::args().nth(1).as_deref() == Some("--smoke");
    let mut config = if !smoke && !check_overlay && profile().exists() {
        Config::load(&profile()).unwrap_or_else(|e| {
            panel.set_failed(true);
            panel.set_headline("配置读取失败".into());
            panel.set_detail(format!("{e:#}").into());
            panel.set_expanded(true);
            Config::default()
        })
    } else {
        Config::default()
    };
    if let Ok(url) = std::env::var("SKYDIVE_SERVER_URL") {
        config.server_url = url;
    }
    panel.set_thinking(config.thinking(0, None).into());
    panel.set_offline(config.harness_id == MOCK);
    panel.set_continuous(config.live_full_duplex && config.continue_after_done);
    let config = Rc::new(RefCell::new(config));
    let prefs = preferences::setup(&panel, config.clone(), runtime.handle().clone())?;
    let pref = prefs.as_weak();
    panel.on_preferences(move || {
        if let Some(w) = pref.upgrade() {
            w.invoke_action("open".into());
        }
    });
    let state = Rc::new(RefCell::new(State::default()));
    let (tx, rx) = mpsc::channel();
    if !smoke
        && !check_overlay
        && let Ok(backend) = Backend::configured(config.borrow().clone())
    {
        let health = tx.clone();
        runtime.spawn(async move {
            let _ = health.send(Update::Online(backend.health().await.is_ok()));
        });
    }
    let weak = panel.as_weak();
    let handle = runtime.handle().clone();
    let jobs = state.clone();
    let toast = reply.as_weak();
    let pref = prefs.as_weak();
    panel.on_request(move |job| {
        let Some(panel) = weak.upgrade() else { return };
        let mut s = jobs.borrow_mut();
        if let Some(w) = pref.upgrade()
            && w.window().is_visible()
        {
            let _ = w.hide();
        }
        if job == "quit" {
            let _ = slint::quit_event_loop();
            return;
        }
        if let Some(r) = toast.upgrade() {
            let _ = r.hide();
        }
        s.toast_until = None;
        if job == "reset" {
            cancel(&panel, &mut s);
            s.resume = None;
            panel.set_headline("新对话".into());
            panel.set_detail("下一条指令将建立新的推理会话。".into());
            panel.set_prompt("".into());
            panel.set_context_label("--/131K".into());
            panel.set_thinking(config.borrow().thinking(0, None).into());
            panel.set_latency("--ms".into());
            panel.set_failed(false);
            panel.set_expanded(false);
            return;
        }
        if job == "stop" {
            cancel(&panel, &mut s);
            return;
        }
        if panel.get_busy() {
            return;
        }
        let overlay = glass::Overlay::new(panel.window());
        let cfg = config.borrow().clone();
        panel.set_following(false);
        s.voice_chain =
            matches!(job.as_str(), "mic") && cfg.live_full_duplex && cfg.continue_after_done;
        if matches!(job.as_str(), "mic" | "text") && cfg.harness_id != MOCK {
            glass::restore_foreground();
        }
        let mut previous = if matches!(job.as_str(), "mic" | "text") {
            s.resume.take()
        } else {
            None
        };
        let text = panel.get_prompt().to_string();
        if job == "text" {
            panel.set_prompt("".into());
        }
        panel.set_controlling(false);
        if job != "health" {
            panel.set_expanded(false);
        }
        panel.set_busy(true);
        panel.set_failed(false);
        panel.set_headline("处理中".into());
        panel.set_detail("请稍候…".into());
        panel.set_metrics("双击 Esc 停止".into());
        let (stop, rx) = oneshot::channel();
        s.stop = Some(stop);
        let sender = tx.clone();
        handle.spawn(async move {
            if check_overlay {
                assert_eq!(job.as_str(), "mic");
                let _ = sender.send(Update::Stage("正在采集主屏"));
                let result = async {
                    overlay.diagnose()?;
                    let _ = sender.send(Update::Listening);
                    sleep(Duration::from_millis(230)).await;
                    let _ = sender.send(Update::Progress(1, "test".into(), "test".into()));
                    overlay.diagnose()?;
                    Ok(Report::message("检查完成", "本地画面检测成功".into()))
                }
                .await;
                if let Err(e) = &result {
                    eprintln!("overlay error: {e:#}");
                }
                let _ = sender.send(Update::Finished(Box::new(result)));
                return;
            }
            let mut result = tokio::select! {
                biased;
                _=rx=>Err(anyhow::anyhow!("已停止")),
                r=run(job.to_string(),cfg,&mut previous,text,overlay,&sender)=>r,
            };
            if let Some(s) = previous.filter(|s| s.resumable()) {
                match &mut result {
                    Ok(report) => report.resume = Some(s),
                    Err(e) => {
                        s.trace_pause();
                        result = Ok(Report {
                            title: "任务已暂停 · 保留上下文",
                            detail: format!("{e:#}"),
                            resume: Some(s),
                            metrics: "请纠正指令后继续".into(),
                            telemetry: None,
                            follow_up: false,
                        });
                    }
                }
            }
            let _ = sender.send(Update::Finished(Box::new(result)));
        });
    });
    let weak = panel.as_weak();
    let timer = slint::Timer::default();
    let weak_reply = reply.as_weak();
    timer.start(
        slint::TimerMode::Repeated,
        Duration::from_millis(20),
        move || {
            let Some(panel) = weak.upgrade() else { return };
            let Some(reply) = weak_reply.upgrade() else {
                return;
            };
            let mut s = state.borrow_mut();
            if let Some(until) = s.toast_until {
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    let _ = reply.hide();
                    s.toast_until = None;
                } else {
                    reply.set_seconds(left.as_secs_f32().ceil() as i32);
                }
            }
            if s.stop.is_some() && s.escape.poll() {
                cancel(&panel, &mut s);
            }
            while let Ok(update) = rx.try_recv() {
                match update {
                    Update::PrepareVoice(ready) => {
                        if s.stop.is_some() {
                            panel.set_listening(true);
                            panel.set_controlling(false);
                            panel.set_following(false);
                            panel.set_headline("正在收音并预编码桌面".into());
                            s.resume = None;
                            s.toast_until = None;
                            let _ = reply.hide();
                            let _ = ready.send(());
                        }
                    }
                    Update::Stage(message) => {
                        if s.stop.is_some() {
                            panel.set_listening(s.voice_chain);
                            panel.set_controlling(false);
                            panel.set_following(false);
                            panel.set_headline(message.into());
                        }
                    }
                    Update::Listening if s.stop.is_some() => {
                        panel.set_listening(true);
                        panel.set_headline("请说话 · 停顿后自动发送".into());
                    }
                    Update::Level(frame) if panel.get_listening() => push_level(&levels, frame),
                    Update::Listening | Update::Level(_) => {}
                    Update::Online(ready) => panel.set_online(ready),
                    Update::Progress(step, ctx, think) => {
                        if s.stop.is_some() {
                            panel.set_controlling(true);
                            panel.set_headline(format!("正在操作 · 第 {step} 步").into());
                            if !ctx.is_empty() {
                                panel.set_context_label(ctx.into());
                                panel.set_thinking(think.into());
                            }
                        }
                    }
                    Update::Interim(message) => {
                        if s.stop.is_some() {
                            panel.set_detail(message.into());
                            panel.set_expanded(true);
                        }
                    }
                    Update::Answered(pair) => {
                        if s.stop.is_some() {
                            let (report, resume) = *pair;
                            s.resume = Some(resume);
                            present(&panel, &reply, &mut s, report);
                            panel.set_controlling(false);
                            panel.set_following(true);
                            panel.set_listening(true);
                            panel.set_headline("请继续说话 · 静音 30 秒暂停".into());
                        }
                    }
                    Update::Finished(result) => {
                        levels.set_vec(vec![VadBar::default(); BARS]);
                        finish(&panel, &reply, &mut s, *result)
                    }
                }
            }
        },
    );
    if check_overlay {
        overlay_test(&panel);
    }
    if smoke {
        let weak = panel.as_weak();
        slint::Timer::single_shot(Duration::from_millis(130), move || {
            let p = weak.unwrap();
            p.invoke_preferences();
            p.set_expanded(true);
        });
        let weak = panel.as_weak();
        let settings = prefs.as_weak();
        slint::Timer::single_shot(Duration::from_millis(500), move || {
            let p = weak.unwrap();
            if !glass::borderless(p.window())
                || p.window().size().height as f32 / p.window().scale_factor() < 300.
            {
                std::process::exit(3);
            }
            let w = settings.unwrap();
            assert!(w.window().is_visible() && w.get_page() == 1 && w.get_rows().row_count() > 15);
            for page in [0, 2, 3, 4, 5, 6, 1] {
                w.invoke_select(page);
            }
            w.invoke_action("cancel".into());
            p.invoke_request("demo".into())
        });
        let weak = panel.as_weak();
        let toast = reply.as_weak();
        slint::Timer::single_shot(Duration::from_millis(1100), move || {
            let panel = weak.unwrap();
            let reply = toast.unwrap();
            if !glass::borderless(panel.window())
                || !glass::borderless(reply.window())
                || !panel.get_detail().contains("806, 95")
                || panel.get_expanded()
                || !reply.get_message().contains("806, 95")
            {
                std::process::exit(2);
            }
            if let Some(path) = std::env::args_os().nth(2) {
                // Render only this window, never the desktop.
                let frame = panel.window().take_snapshot().unwrap();
                let mut jpeg = Vec::new();
                jpeg_encoder::Encoder::new(&mut jpeg, 95)
                    .encode(
                        frame.as_bytes(),
                        frame.width() as u16,
                        frame.height() as u16,
                        jpeg_encoder::ColorType::Rgba,
                    )
                    .unwrap();
                std::fs::write(path, jpeg).unwrap();
            }
            slint::quit_event_loop().unwrap();
        });
    }
    slint::run_event_loop()?;
    drop(panel);
    drop(timer);
    runtime.shutdown_timeout(Duration::from_secs(2));
    Ok(())
}
