use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point(f64, f64);

impl Point {
    pub fn from_pixels(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self(1000. * x as f64 / w as f64, 1000. * y as f64 / h as f64)
    }

    fn read(v: &Value) -> Result<Self> {
        let [x, y]: [f64; 2] = serde_json::from_value(v.clone()).context("缺少坐标")?;
        ensure!(
            [x, y].iter().all(|a| (0.0..=1000.0).contains(a)),
            "坐标越界"
        );
        Ok(Self(x, y))
    }

    pub fn pixels(self, w: i32, h: i32) -> (i32, i32) {
        let scale = |a: f64, n: i32| ((a * n as f64 / 1000.).round_ties_even() as i32).min(n - 1);
        (scale(self.0, w), scale(self.1, h))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Button {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Click(Point, Button, u8),
    Move(Point),
    Relative(i32, i32),
    Path(Vec<Point>, bool),
    MouseButton(Option<Point>, bool),
    KeyState(String, bool),
    Scroll(Point, i32, bool),
    Text(String),
    Keys(Vec<String>),
    Wait(u64),
    Screenshot,
}

impl Action {
    pub fn describe(&self, width: i32, height: i32) -> String {
        let xy = |p: &Point| format!("{:?}", p.pixels(width, height));
        match self {
            Self::Click(p, b, n) => format!("点击 {} · {b:?} × {n}", xy(p)),
            Self::Move(p) => format!("移动指针至 {}", xy(p)),
            Self::Path(path, drag) => format!(
                "{} · {} 个点",
                if *drag { "拖动" } else { "移动" },
                path.len()
            ),
            Self::Relative(dx, dy) => format!("移动指针 {dx}, {dy}"),
            Self::MouseButton(_, down) => format!("左键{}", if *down { "按下" } else { "释放" }),
            Self::KeyState(k, down) => format!("{} {}", k, if *down { "按下" } else { "释放" }),
            Self::Scroll(p, d, h) => {
                format!("{}滚动 {d} @ {}", if *h { "水平" } else { "垂直" }, xy(p))
            }
            Self::Text(s) => format!("输入 {s:?}"),
            Self::Keys(k) => format!("按键 {}", k.join(" + ")),
            Self::Wait(ms) => format!("等待 {ms} ms"),
            Self::Screenshot => "只截屏，不操作".into(),
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Decision {
    pub message: String,
    pub action: Option<Action>,
}

fn normalize_key(raw: &str) -> String {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "super" | "meta" | "windows" => "win",
        "control" | "cmd" | "command" => "ctrl",
        "arrowup" => "up",
        "arrowdown" => "down",
        "arrowleft" => "left",
        "arrowright" => "right",
        "page_up" | "pgup" => "pageup",
        "page_down" | "pgdn" => "pagedown",
        "del" => "delete",
        "bksp" => "backspace",
        "spacebar" => "space",
        _ => return s,
    }
    .into()
}
fn ordinary_key(k: &str) -> bool {
    matches!(
        k,
        "enter"
            | "return"
            | "escape"
            | "esc"
            | "space"
            | "tab"
            | "backspace"
            | "delete"
            | "left"
            | "right"
            | "up"
            | "down"
            | "home"
            | "end"
            | "pageup"
            | "pagedown"
    ) || (k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric())
        || k.strip_prefix('f')
            .and_then(|s| s.parse::<u8>().ok())
            .is_some_and(|n| (1..=12).contains(&n))
}

// Only consume structured tool calls from the repository's Python parser.
// Never run osworld_action, raw model text, or general tools as commands.
pub fn parse(v: &Value) -> Result<Decision> {
    let p = &v["parsed"];
    let a = &p["arguments"];
    let spoken = || {
        [
            &v["reply_text"],
            &p["spoken_response"],
            &p["action_sentence"],
        ]
        .iter()
        .filter_map(|s| s.as_str())
        .find(|s| !s.is_empty())
        .unwrap_or("")
        .to_owned()
    };
    let done = |message: String| {
        Ok(Decision {
            message,
            action: None,
        })
    };
    if p["has_tool_call"] == false {
        let msg = spoken();
        if msg.trim().is_empty() && p["osworld_action"] == "WAIT" {
            return Ok(Decision {
                message: String::new(),
                action: Some(Action::Wait(250)),
            });
        }
        return done(if msg.is_empty() {
            "本轮无动作".into()
        } else {
            msg
        });
    }
    ensure!(p["has_tool_call"] == true, "响应缺少 parsed.has_tool_call");
    if p["tool_name"] == "reply" {
        let cont = v["should_continue_gui"]
            .as_bool()
            .or(p["should_continue_gui"].as_bool())
            .or(a["continue_previous_task"].as_bool())
            .unwrap_or(false);
        let mut message = spoken();
        if message.is_empty() {
            message = a["text"].as_str().unwrap_or("").to_owned();
        }
        return Ok(Decision {
            message,
            action: cont.then_some(Action::Screenshot),
        });
    }
    ensure!(p["tool_name"] == "computer_use", "不支持该工具");
    let act = p["action_type"]
        .as_str()
        .or(a["action"].as_str())
        .context("缺少动作")?;
    ensure!(a["action"].is_null() || a["action"] == act, "动作不一致");
    let pt = || Point::read(&a["coordinate"]);
    let action = match act {
        "terminate" => {
            return done(format!(
                "任务结束 · {} {}",
                a["status"].as_str().unwrap_or("success"),
                spoken()
            ));
        }
        "call_user" => {
            return done(format!(
                "请接管 · {}",
                a["text"].as_str().unwrap_or(&spoken())
            ));
        }
        "screenshot" => Action::Screenshot,
        "wait" => {
            Action::Wait((a["time"].as_f64().unwrap_or(0.5) * 1000.).clamp(150., 5000.) as u64)
        }
        "left_click" | "double_click" | "triple_click" => Action::Click(
            pt()?,
            Button::Left,
            match act {
                "double_click" => 2,
                "triple_click" => 3,
                _ => 1,
            },
        ),
        "right_click" => Action::Click(pt()?, Button::Right, 1),
        "middle_click" => Action::Click(pt()?, Button::Middle, 1),
        "left_mouse_down" | "left_mouse_up" => Action::MouseButton(
            if a["coordinate"].is_null() {
                None
            } else {
                Some(pt()?)
            },
            act == "left_mouse_down",
        ),
        "mouse_move" | "left_click_drag" => {
            let drag = act == "left_click_drag";
            if let Some(path) = a["path"].as_array() {
                ensure!((2..=128).contains(&path.len()), "路径长度异常");
                Action::Path(path.iter().map(Point::read).collect::<Result<_>>()?, drag)
            } else if !drag && !a["delta"].is_null() {
                let [dx, dy]: [i32; 2] = serde_json::from_value(a["delta"].clone())?;
                ensure!(
                    (-1000..=1000).contains(&dx) && (-1000..=1000).contains(&dy),
                    "相对移动越界"
                );
                Action::Relative(dx, dy)
            } else if drag {
                let mut path = Vec::new();
                if !a["start_coordinate"].is_null() {
                    path.push(Point::read(&a["start_coordinate"])?);
                }
                path.push(pt()?);
                Action::Path(path, true)
            } else {
                Action::Move(pt()?)
            }
        }
        "scroll" | "hscroll" => {
            let h = act == "hscroll";
            let mut d = a["pixels"]
                .as_i64()
                .context("缺少滚动量")?
                .clamp(-3600, 3600) as i32;
            if d.abs() <= 30 {
                d *= 120;
            }
            let target = if a["coordinate"].is_null() {
                Point(500., 500.)
            } else {
                pt()?
            };
            // Win32 WHEEL and Qwen agree: positive values scroll up.
            Action::Scroll(target, d, h)
        }
        "type" => {
            let literal;
            let s = if a["text"].is_number() || a["text"].is_boolean() {
                literal = a["text"].to_string();
                literal.as_str()
            } else {
                a["text"].as_str().context("缺少文本")?
            };
            let normalized = s.replace("\r\n", "\n");
            let s = normalized.as_str();
            ensure!(
                !s.is_empty()
                    && s.chars().count() <= 4096
                    && s.lines().count() <= 100
                    && !s.chars().any(|c| (c.is_control() && c != '\n')
                        || matches!(c,'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}')),
                "文本必须为 1–4096 字且最多 100 行"
            );
            let lower = s.to_lowercase();
            ensure!(
                ![
                    "rm -rf /",
                    "mkfs",
                    "dd if=",
                    ":(){:|:&};:",
                    "diskutil erasedisk",
                    "csrutil disable",
                    "format c:",
                    "remove-item",
                    "diskpart"
                ]
                .iter()
                .any(|s| lower.contains(s)),
                "已拦截高风险文本"
            );
            Action::Text(s.into())
        }
        "key" | "key_down" | "key_up" => {
            let raw = &a["keys"];
            let keys: Vec<String> = match raw.as_str() {
                Some(s) if s.trim().starts_with('[') => serde_json::from_str(s)?,
                Some(s) => s.split('+').map(String::from).collect(),
                None => serde_json::from_value(raw.clone())?,
            };
            let keys: Vec<_> = keys.into_iter().map(|s| normalize_key(&s)).collect();
            ensure!((1..=3).contains(&keys.len()), "按键数量不支持");
            let last = keys.last().unwrap().as_str();
            if act != "key" {
                ensure!(
                    keys.len() == 1 && (ordinary_key(last) || matches!(last, "ctrl" | "shift")),
                    "按住的按键未获支持"
                );
                Action::KeyState(keys[0].clone(), act == "key_down")
            } else {
                let modifiers = &keys[..keys.len() - 1];
                let ordinary = ordinary_key(last)
                    && modifiers
                        .iter()
                        .all(|m| matches!(m.as_str(), "ctrl" | "shift"));
                let system = matches!(keys.as_slice(), [m,k] if
                    (m=="win" && k=="s") || (m=="alt" && matches!(k.as_str(),"tab"|"left"|"right"|"enter")));
                ensure!(
                    ordinary || system || (keys.len() == 1 && last == "win"),
                    "按键未获支持"
                );
                Action::Keys(keys)
            }
        }
        _ => bail!("暂不支持该动作：{act}"),
    };
    Ok(Decision {
        message: spoken(),
        action: Some(action),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn tool(args: Value) -> Result<Action> {
        parse(
            &json!({"parsed":{"has_tool_call":true,"tool_name":"computer_use","arguments":args}}),
        )?
        .action
        .context("missing")
    }
    #[test]
    fn coordinate_and_edges() {
        assert_eq!(
            tool(json!({"action":"left_click","coordinate":[420,88]})).unwrap(),
            Action::Click(Point(420., 88.), Button::Left, 1)
        );
        assert_eq!(Point(420., 88.).pixels(1920, 1080), (806, 95));
        assert_eq!(Point(1000., 0.).pixels(2560, 1440), (2559, 0));
        assert!(tool(json!({"action":"left_click","coordinate":[-1,900]})).is_err());
    }
    #[test]
    fn wheel_direction() {
        assert_eq!(
            tool(json!({"action":"scroll","pixels":-3})).unwrap(),
            Action::Scroll(Point(500., 500.), -360, false)
        );
    }
    #[test]
    fn windows_keys() {
        assert_eq!(
            tool(json!({"action":"key","keys":["Ctrl","C"]})).unwrap(),
            Action::Keys(vec!["ctrl".into(), "c".into()])
        );
        assert!(tool(json!({"action":"key","keys":["win","r"]})).is_err());
        assert!(tool(json!({"action":"type","text":"x\0"})).is_err());
        assert!(tool(json!({"action":"type","text":"rm -rf /"})).is_err());
    }
    #[test]
    fn extended_schema() -> Result<()> {
        for key in [
            json!("Ctrl+L"),
            json!(["win", "s"]),
            json!(["alt", "tab"]),
            json!(["F5"]),
        ] {
            tool(json!({"action":"key","keys":key}))?;
        }
        for a in [
            "key_down",
            "key_up",
            "left_mouse_down",
            "left_mouse_up",
            "left_click_drag",
        ] {
            tool(json!({"action":a,"coordinate":[450,420],"keys":["a"]}))?;
        }
        assert!(matches!(
            tool(json!({"action":"mouse_move","delta":[-2,7]}))?,
            Action::Relative(-2, 7)
        ));
        assert!(tool(json!({"action":"left_click_drag","path":[[1,2],[1001,200]]})).is_err());
        assert_eq!(
            tool(json!({"action":"type","text":123}))?,
            Action::Text("123".into())
        );
        tool(json!({"action":"type","text":"one\ntwo"}))?;
        assert!(tool(json!({"action":"type","text":"x".repeat(4097)})).is_err());
        assert!(matches!(
            parse(&json!({"parsed":{"has_tool_call":false,"osworld_action":"WAIT"}}))?.action,
            Some(Action::Wait(_))
        ));
        Ok(())
    }
    #[test]
    fn fail_closed() {
        assert!(parse(&json!({"raw_output":"click 1 2"})).is_err());
        assert!(tool(json!({"action":"run"})).is_err());
        assert!(parse(&json!({"parsed":{"has_tool_call":true,"tool_name":"shell"}})).is_err());
        assert_eq!(
            parse(&json!({"parsed":{"has_tool_call":false,"osworld_action":"anything"}}))
                .unwrap()
                .action,
            None
        );
    }
    #[test]
    fn reply_continue_and_stop() {
        let mut v = json!({"parsed":{"has_tool_call":true,"tool_name":"reply","arguments":{"text":"稍候","continue_previous_task":true}}});
        assert_eq!(parse(&v).unwrap().action, Some(Action::Screenshot));
        v["should_continue_gui"] = json!(false);
        assert_eq!(parse(&v).unwrap().action, None);
        assert!(tool(json!({"action":"terminate"})).is_err());
    }
}
