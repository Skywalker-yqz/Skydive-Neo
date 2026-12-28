use crate::{glass, ui::Panel};
use anyhow::{Result, ensure};
use serde_json::Value;
use skydive_neo::{
    config::{self, Config, Control, FIELDS, MOCK, OPENAI, REST},
    protocol::Backend,
    windows::audio,
};
use slint::{ComponentHandle, Model, SharedString, VecModel};
use std::{cell::RefCell, path::PathBuf, rc::Rc};

slint::slint! {
    #[edition = "1.19"]
    import { ScrollView, ComboBox, Palette, AboutSlint } from "std-widgets.slint";
    export struct Entry {
        key:string, label:string, hint:string, group:string, kind:string, val:string,
        choices:[string], idx:int, ratio:float, pos:int,locked:bool
    }
    component Chip inherits Rectangle{
        in property<string> label;
        in property<bool> primary;
        callback hit();
        border-radius:8px; height:32px;
        background: tap.pressed ? #5d7a92 : primary ? (tap.has-hover ? #adf2ff : #85def2) : tap.has-hover ? #374559 : #293344;
        animate background { duration:120ms; }
        Text{ text:root.label;color:root.primary ? #0e2233 : #e4edf6; font-weight:500; font-size:12px;
            horizontal-alignment:center;vertical-alignment:center; }
        tap:=TouchArea{mouse-cursor:pointer; clicked=>{root.hit();}}
    }
    export component Preferences inherits Window{
        title:"SkydiveNeo  ·  设置";
        always-on-top:true; background:#161d29;
        width:800px;height:580px;default-font-family:"Microsoft YaHei UI";
        init=>{Palette.color-scheme=ColorScheme.dark;}
        in property <[Entry]> rows;
        in property<int> total;
        in property<string> note;
        in property<string> description;
        in property<string> status;
        in property<bool> error;
        in property<int> page:1;
        callback select(int);
        callback action(string);
        callback edit(int,string);
        callback slide(int,float);
        property<[string]> titles:["通用","超参数","底层 Harness","语音与 VAD","本地诊断","安全与快捷键","关于 SkydiveNeo"];
        Rectangle{
            x:0;y:0;width:182px;background:#111824;
            Text{x:22px;y:24px;text:"SkydiveNeo";color:#eff7ff;font-size:20px;font-weight:700;font-family:"Segoe UI";}
            Text{x:23px;y:55px;text:"WINDOWS   /   设置";color:#839ab5;font-size:10px;}
            for title[i] in root.titles:Rectangle{
                x:12px;y:93px + i*46px; width:158px;height:39px;border-radius:9px;
                background:root.page==i ? #24394d : nav.has-hover ? #212b39 : transparent;
                animate background{duration:125ms;}
                Rectangle{x:13px;width:4px;height:root.page==i?15px:4px;border-radius:2px;
                    background:root.page==i?#8ceafe:#6e849d;animate height{duration:150ms;}}
                Text{x:27px;text:title;color:root.page==i?#a2ebff:#c2ccdc;font-size:13px;vertical-alignment:center;}
                nav:=TouchArea{mouse-cursor:pointer;clicked=>{list.content-y=0px;root.select(i);}}
            }
            Text{x:22px;y:522px;text:"推理服务";font-size:11px;color:#8596af;}
            Text{x:22px;y:543px;width:142px;text:root.status;font-size:12px;color:#9fdde8;overflow:elide;}
        }
        Text{x:206px;y:21px;text:root.titles[root.page];font-size:22px;font-weight:700;color:#f5f8ff;}
        Chip{x:598px;y:20px;width:84px;label:"导入 JSON";hit=>{root.action("import");}}
        Chip{x:690px;y:20px;width:84px;label:"导出 JSON";hit=>{root.action("export");}}
        if root.page==1: HorizontalLayout{
            x:206px;y:69px;width:568px;height:34px;spacing:8px;
            for name[i] in ["Skydive-Neo","OSWorld 1080P 高精度","Non-Thinking 超低延迟"]:Chip{
                label:name;hit=>{root.action("preset"+i);list.content-y=0px;}
            }
        }
        if root.page==3:Chip{x:498px;y:20px;width:92px;label:"刷新设备";hit=>{root.action("refresh");}}
        list:=ScrollView{
            x:202px;y:root.page==1?115px:66px;width:588px;height:509px - self.y;
            content-width:self.visible-width;content-height:root.total*1px;
            for row[i] in root.rows:Rectangle{
                x:4px;y:row.pos*1px;width:568px;height:51px;
                background:#202a39;border-radius:8px;
                if row.group!="":Text{x:1px;y:-30px;height:27px;color:#8fd8ed;font-size:12px;font-weight:600;text:row.group;vertical-alignment:center;}
                Text{x:14px;y:6px;text:row.label;color:row.locked?#96a6b9:#e8eef8;font-size:13px;}
                Text{x:14px;y:27px;text:row.hint;color:#9aacbf;font-size:11px;}
                if row.kind=="text": Rectangle{
                    x:242px;width:312px;height:33px;border-radius:6px;background:#131d2b;clip:true;
                    border-width:1px;border-color:input.has-focus ? #85def2 : #354558;
                    input:=TextInput{x:9px;width:parent.width - 18px;height:33px;single-line:true;text:row.val;color:white;font-size:12px;
                        vertical-alignment:center;edited=>{root.edit(i,self.text);}}
                }
                if row.kind=="pick":ComboBox{
                    x:268px;width:286px;height:32px;model:row.choices;current-index:row.idx;enabled:!row.locked;
                    selected(value)=>{root.edit(i,value);}
                }
                if row.kind=="read":Text{
                    x:390px;width:160px;text:row.val=="true"?"开 · 仅配置":row.val=="false"?"关 · 仅配置":row.val;
                    horizontal-alignment:right;vertical-alignment:center;color:#9aacbf;font-size:12px;
                }
                if row.kind=="switch":Rectangle{
                    x:510px;width:42px;height:24px;border-radius:12px;
                    background:row.val=="true"?#82deef:#45546a;
                    animate background{duration:130ms;}
                    Rectangle{x:row.val=="true"?21px:3px;width:18px;height:18px;border-radius:9px;
                        background:row.val=="true"?#162335:white;animate x{duration:130ms;easing:ease-out;}}
                    TouchArea{mouse-cursor:pointer;clicked=>{root.edit(i,row.val=="true"?"false":"true");}}
                }
                if row.kind=="number":Rectangle{
                    x:271px;width:282px;height:34px;opacity:row.locked?0.42:1;
                    Rectangle{x:4px;width:142px;height:4px;border-radius:2px;background:#415168;
                        Rectangle{x:0;width:parent.width*row.ratio;background:#83ddef;border-radius:2px;}
                        Rectangle{x:parent.width*row.ratio - 6px;width:12px;height:12px;border-radius:6px;background:#a4ebfa;}
                    }
                    TouchArea{x:0;width:151px;mouse-cursor:pointer;enabled:!row.locked;
                        pointer-event(e)=>{if e.kind==PointerEventKind.down{root.slide(i,(self.mouse-x - 4px)/142px);}}
                        moved=>{if self.pressed{root.slide(i,(self.mouse-x - 4px)/142px);}}
                    }
                    Chip{x:161px;width:26px;height:27px;label:"−";hit=>{if !row.locked{root.slide(i,-2);}}}
                    Text{x:188px;width:66px;text:row.val;color:#d6e9fa;font-size:13px;font-family:"Consolas";
                        horizontal-alignment:center;vertical-alignment:center;}
                    Chip{x:255px;width:26px;height:27px;label:"+";hit=>{if !row.locked{root.slide(i,2);}}}
                }
            }
            if root.description!="":Rectangle{
                x:4px;y:root.total*1px - 153px;width:568px;height:146px;background:#1d2939;border-radius:10px;
                Text{x:16px;y:12px;width:536px;height:110px;wrap:word-wrap;vertical-alignment:top;font-size:13px;color:#b9cde1;text:root.description;}
                if root.page==6: AboutSlint { x:16px; y:92px; width:536px; height:48px; }
                if root.page==2: Chip{x:16px;y:99px;width:112px;label:"检测连接";hit=>{root.action("check");}}
            }
        }
        Rectangle{x:182px;y:518px;width:618px;height:1px;background:#303b4b;}
        Text{x:205px;y:526px;width:368px;height:46px;font-size:11px;vertical-alignment:center;wrap:char-wrap;overflow:elide;
             color:root.error?#ffac9e:#afc3d8;text:root.note;}
        Chip{x:590px;y:533px;width:75px;label:"取消";hit=>{root.action("cancel");}}
        Chip{x:673px;y:533px;width:101px;primary:true;label:"保存并应用";hit=>{root.action("save");}}
    }
}
struct Editor {
    draft: Value,
    rows: Rc<VecModel<Entry>>,
    mics: Vec<String>,
}
fn strings(v: &[String]) -> slint::ModelRc<SharedString> {
    Rc::new(VecModel::from(
        v.iter()
            .map(|v| SharedString::from(v.as_str()))
            .collect::<Vec<_>>(),
    ))
    .into()
}
fn harness_info(id: &str) -> &'static str {
    match id {
        REST => {
            "Simple REST  ·  单通道\n完整 JPEG 与语音通过 JSON 发送，不使用屏幕预编码或音频预送。"
        }
        OPENAI => {
            "OpenAI 兼容 VLM / Omni\n使用 /v1/models 和 /v1/chat/completions，需支持图片和 WAV 音频。\n支持文字回复与单条 JSON 动作。通过本地隧道访问。"
        }
        MOCK => "Local Mock  ·  离线演示\n仅解析示例动作，不连接服务、不采集桌面或麦克风。",
        _ => {
            "Skydive-Neo Duplex\n句末校准屏幕  /  实时音频预送  /  逐步截图\n普通调参在下一轮热更新。更换服务或 Harness 将重建会话。"
        }
    }
}
impl Editor {
    fn new(cfg: &Config) -> Self {
        Self {
            draft: serde_json::to_value(cfg).unwrap(),
            rows: Rc::new(VecModel::default()),
            mics: vec!["default".into()],
        }
    }
    fn config(&self) -> Result<Config> {
        let mut c: Config = serde_json::from_value(self.draft.clone())?;
        c.server_url = c.server_url.trim().to_string();
        c.validate()?;
        Ok(c)
    }
    fn show(&mut self, w: &Preferences, page: i32) {
        w.set_page(page);
        let mut y = 0;
        let mut group = "";
        let mut rows = vec![];
        let c = &self.draft;
        for f in FIELDS.iter().filter(|f| f.pane == page) {
            let section = if group != f.group {
                group = f.group;
                y += 34;
                group
            } else {
                ""
            };
            let val = &c[f.key];
            let raw = val
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| val.to_string());
            let locked = (f.key == "topP" && c["harnessId"] != config::OPENAI)
                || ((f.key == "thinkingBudget" || f.key == "thinkingEffort")
                    && c["thinkingMode"] == "non-thinking")
                || (f.key == "indoorMicGain" && c["enableIndoorGain"] == false);
            let mut row = Entry {
                key: f.key.into(),
                label: f.label.into(),
                hint: f.hint.into(),
                val: raw.as_str().into(),
                group: section.into(),
                pos: y,
                locked,
                ..Default::default()
            };
            row.kind = match f.control {
                Control::Switch => "switch",
                Control::ReadOnly => {
                    row.locked = true;
                    if f.key == "confirmRiskyActions" {
                        row.val = "直接执行".into();
                    }
                    "read"
                }
                Control::Edit => "text",
                Control::Mic | Control::Choice(_) => {
                    let mut options = match f.control {
                        Control::Choice(list) => {
                            list.iter().map(|x| x.to_string()).collect::<Vec<_>>()
                        }
                        _ => self.mics.clone(),
                    };
                    if !options.contains(&raw) {
                        options.push(raw.clone());
                    }
                    row.idx = options.iter().position(|x| x == &raw).unwrap_or_default() as i32;
                    if f.key == "selectedMicDeviceUID" {
                        options[0] = "系统默认麦克风".into();
                    }
                    row.choices = strings(&options);
                    "pick"
                }
                Control::Number(min, max, step) => {
                    let x = val.as_f64().unwrap();
                    row.ratio = ((x - min) / (max - min)) as f32;
                    if step < 1. {
                        row.val = format!("{x:.2}").into();
                    }
                    "number"
                }
            }
            .into();
            rows.push(row);
            y += 55;
        }
        let description = match page {
            0 => {
                "Drive：直接连续执行支持的动作，不逐步询问。Guide：显示建议。Dry-Run：仅推理。\n多轮语音仅在点击开始后收音。上轮完成后可直接说下一条指令，点停止或双击 Esc 停止收音。"
            }
            2 => harness_info(c["harnessId"].as_str().unwrap()),
            4 => {
                "默认不保存屏幕或语音。可导入两端通用的参数。\n可通过 SKYDIVE_TRACE_DIR 启用本地性能指标。"
            }
            5 => {
                "Esc × 2   ·   紧急停止（550 ms 内）\nEnter   ·   发送输入框指令\nDrive 直接执行动作；若希望只查看建议，请选择 Guide 或 Dry-Run。\nMac 版的全局按住说话及隐藏快捷键在 Windows 未注册。"
            }
            6 => {
                "SkydiveNeo  ·  Windows  /  Rust + Slint\nSkydive-Neo  ·  多 Harness 推理  /  WASAPI 16 kHz  /  Silero VAD\n配置保存在 %LOCALAPPDATA%\\SkydiveNeo\\desktop-profile.json。\n默认不在本地保存屏幕或录音。"
            }
            _ => "",
        };
        w.set_description(description.into());
        w.set_total(y + if description.is_empty() { 6 } else { 166 });
        self.rows.set_vec(rows);
    }
    fn devices(&mut self) {
        self.mics = vec!["default".into()];
        self.mics.extend(audio::input_names());
    }
    fn slide(&mut self, i: usize, ratio: f32) {
        let Some(mut row) = self.rows.row_data(i) else {
            return;
        };
        let Some(f) = FIELDS.iter().find(|f| f.key == row.key.as_str()) else {
            return;
        };
        let Control::Number(lo, hi, step) = f.control else {
            return;
        };
        let current = self.draft[f.key].as_f64().unwrap();
        let value = if ratio.abs() == 2. {
            current + step * ratio.signum() as f64
        } else {
            let fraction = ratio.clamp(0., 1.) as f64;
            if fraction == 1. {
                hi
            } else {
                lo + ((hi - lo) * fraction / step).round() * step
            }
        };
        let v = (value.clamp(lo, hi) * 100.).round() / 100.;
        let n = &mut self.draft[f.key];
        *n = if n.is_u64() {
            Value::from(v as u32)
        } else {
            Value::from(v)
        };
        row.val = if step < 1. {
            format!("{v:.2}")
        } else {
            format!("{v:.0}")
        }
        .into();
        row.ratio = ((v - lo) / (hi - lo)) as f32;
        self.rows.set_row_data(i, row);
    }
}
fn note(w: &Preferences, msg: &str, error: bool) {
    w.set_error(error);
    w.set_note(msg.into());
}
fn file_dialog(w: &Preferences, save: bool) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::{Win32::UI::Controls::Dialogs::*, core::w};
    let mut buffer = vec![0u16; 32768];
    if save {
        for (a, b) in buffer
            .iter_mut()
            .zip("skydiveneo_hyperparams.json".encode_utf16())
        {
            *a = b;
        }
    }
    let mut dlg = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        hwndOwner: glass::hwnd(w.window())?,
        lpstrFilter: w!("JSON\0*.json\0"),
        lpstrDefExt: w!("json"),
        lpstrFile: buffer.as_mut_ptr(),
        nMaxFile: buffer.len() as u32,
        Flags: OFN_NOCHANGEDIR
            | OFN_PATHMUSTEXIST
            | OFN_EXPLORER
            | if save {
                OFN_OVERWRITEPROMPT
            } else {
                OFN_FILEMUSTEXIST
            },
        ..Default::default()
    };
    let ok = unsafe {
        if save {
            GetSaveFileNameW(&mut dlg)
        } else {
            GetOpenFileNameW(&mut dlg)
        }
    };
    if ok == 0 {
        return None;
    }
    Some(std::ffi::OsString::from_wide(&buffer[..buffer.iter().position(|x| *x == 0)?]).into())
}

pub fn setup(
    panel: &Panel,
    cfg: Rc<RefCell<Config>>,
    handle: tokio::runtime::Handle,
) -> Result<Preferences> {
    let prefs = Preferences::new()?;
    let editor = Rc::new(RefCell::new(Editor::new(&cfg.borrow())));
    prefs.set_rows(editor.borrow().rows.clone().into());
    let weak = prefs.as_weak();
    let ed = editor.clone();
    prefs.on_select(move |page| {
        let w = weak.unwrap();
        let mut ed = ed.borrow_mut();
        if page == 3 {
            ed.devices();
        }
        ed.show(&w, page);
    });
    let weak = prefs.as_weak();
    let ed = editor.clone();
    prefs.on_edit(move |i, value| {
        let mut ed = ed.borrow_mut();
        let Some(row) = ed.rows.row_data(i as usize) else {
            return;
        };
        let key = row.key.as_str();
        let v = &mut ed.draft[key];
        *v = if v.is_boolean() {
            Value::Bool(value == "true")
        } else if v.is_u64() {
            Value::from(value.parse::<u32>().unwrap_or_default())
        } else if key == "selectedMicDeviceUID" && value == "系统默认麦克风" {
            Value::from("default")
        } else {
            Value::from(value.as_str())
        };
        let w = weak.unwrap();
        if row.kind != "text" {
            ed.show(&w, w.get_page());
        }
        note(&w, "尚未应用 · 保存后对新任务生效", false);
    });
    let weak = prefs.as_weak();
    let ed = editor.clone();
    prefs.on_slide(move |i, x| {
        ed.borrow_mut().slide(i as usize, x);
        note(&weak.unwrap(), "尚未应用 · 保存后对新任务生效", false);
    });
    let weak = prefs.as_weak();
    let owner = panel.as_weak();
    prefs.on_action(move |cmd| {
        let w = weak.unwrap();
        let panel = owner.unwrap();
        let result = (|| -> Result<()> {
            match cmd.as_str() {
                "open" => {
                    if w.window().is_visible() {
                        w.hide()?;
                    }
                    let mut ed = editor.borrow_mut();
                    ed.draft = serde_json::to_value(&*cfg.borrow())?;
                    ed.show(&w, 1);
                    w.set_status(
                        if panel.get_online() {
                            "已连接"
                        } else {
                            "未连接"
                        }
                        .into(),
                    );
                    note(&w, "修改仅在保存后生效，取消将放弃本次更改。", false);
                    w.show()?;
                }
                "cancel" => w.hide()?,
                "refresh" => {
                    let mut ed = editor.borrow_mut();
                    ed.devices();
                    ed.show(&w, 3);
                }
                "import" => {
                    if let Some(path) = file_dialog(&w, false) {
                        let c = Config::load(&path)?;
                        let mut ed = editor.borrow_mut();
                        ed.draft = serde_json::to_value(c)?;
                        ed.show(&w, w.get_page());
                        note(&w, "已读入 JSON · 请核对后保存并应用", false);
                    }
                }
                "export" => {
                    let c = editor.borrow().config()?;
                    if let Some(path) = file_dialog(&w, true) {
                        c.save(&path)?;
                        note(&w, "JSON 导出完成", false);
                    }
                }
                "save" | "check" => {
                    let c = editor.borrow().config()?;
                    let backend = Backend::configured(c.clone())?;
                    let save = cmd == "save";
                    if save {
                        ensure!(!panel.get_busy(), "请先处理当前任务再应用");
                        c.save(&config::profile())?;
                        let keep = cfg.borrow().keeps_session_with(&c);
                        *cfg.borrow_mut() = c.clone();
                        panel.set_online(false);
                        panel.set_thinking(c.thinking(0, None).into());
                        if !keep {
                            panel.set_context_label("--/131K".into());
                            panel.set_latency("--ms".into());
                        }
                        panel.set_failed(false);
                        panel.set_offline(c.harness_id == MOCK);
                        panel.set_continuous(c.live_full_duplex && c.continue_after_done);
                        w.hide()?;
                    } else {
                        note(&w, "正在检查服务…", false);
                    }
                    let weak = w.as_weak();
                    let p = panel.as_weak();
                    handle.spawn(async move {
                        let result = backend.health().await;
                        if save {
                            let _ = p.upgrade_in_event_loop(move |p| p.set_online(result.is_ok()));
                        } else {
                            let _ = weak.upgrade_in_event_loop(move |w| match result {
                                Ok(name) => note(&w, &format!("检测成功 · {name}"), false),
                                Err(e) => note(&w, &format!("连接失败：{e}"), true),
                            });
                        }
                    });
                }
                x if x.starts_with("preset") => {
                    let mut ed = editor.borrow_mut();
                    let mut preset = serde_json::to_value(Config::preset(x[6..].parse()?))?;
                    for f in FIELDS.iter().filter(|f| {
                        f.pane == 4 || matches!(f.key, "serverURL" | "selectedMicDeviceUID")
                    }) {
                        preset[f.key] = ed.draft[f.key].clone();
                    }
                    ed.draft = preset;
                    ed.show(&w, 1);
                    note(
                        &w,
                        "已载入预设 · 保留服务地址与录音设备，请保存并应用",
                        false,
                    );
                }
                _ => {}
            }
            Ok(())
        })();
        if let Err(e) = result {
            note(&w, &format!("{e:#}"), true);
        }
    });
    Ok(prefs)
}
