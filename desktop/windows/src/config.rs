//! Profile interchange uses the exact Swift HyperparameterConfig JSON keys.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const DUPLEX: &str = "skydive-neo-duplex";
pub const REST: &str = "skydive-neo-rest";
pub const OPENAI: &str = "openai-compatible-vlm";
pub const MOCK: &str = "local-dryrun-mock";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct Config {
    pub harness_id: String,
    #[serde(rename = "serverURL")]
    pub server_url: String,
    pub protocol_version: String,
    pub language: String,
    pub temperature: f64,
    pub top_p: f64,
    pub max_new_tokens: u32,
    pub max_steps_per_goal: u32,
    pub fast_direct_tool_call: bool,
    pub thinking_mode: String,
    pub thinking_effort: String,
    pub thinking_budget: u32,
    pub image_max: u32,
    pub fold_size: u32,
    pub compress_threshold_ratio: f64,
    pub keep_recent_tool_rounds: u32,
    pub execution_mode: String,
    pub live_full_duplex: bool,
    pub enable_audio_understanding: bool,
    pub resolution_mode: String,
    pub enable_reply_tool: bool,
    pub disable_wait_tool: bool,
    pub wait_cap_ms: u32,
    pub step_settle_ms: u32,
    pub continue_after_done: bool,
    pub adapt_ctrl_to_cmd_on_mac: bool,
    pub show_companion_cursor: bool,
    pub follow_cursor_when_idle: bool,
    pub confirm_risky_actions: bool,
    pub max_edge: u32,
    pub jpeg_quality: u32,
    pub change_gate_threshold: f64,
    pub heartbeat_seconds: f64,
    pub pre_stream_first_bytes: u32,
    pub pre_stream_step_bytes: u32,
    #[serde(rename = "selectedMicDeviceUID")]
    pub selected_mic_device_uid: String,
    pub capture_system_audio: bool,
    pub enable_indoor_gain: bool,
    pub indoor_mic_gain: f64,
    pub vad_onset_threshold: f64,
    pub vad_offset_threshold: f64,
    pub vad_min_speech_ms: u32,
    pub vad_hangover_ms: u32,
    pub vad_pre_roll_ms: u32,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            harness_id: "skydive-neo-duplex".into(),
            server_url: "http://127.0.0.1:18710".into(),
            protocol_version: "v3".into(),
            language: "zh".into(),
            temperature: 0.0,
            top_p: 0.90,
            max_new_tokens: 2048,
            max_steps_per_goal: 128,
            fast_direct_tool_call: true,
            thinking_mode: "thinking".into(),
            thinking_effort: "medium".into(),
            thinking_budget: 200,
            image_max: 24,
            fold_size: 16,
            compress_threshold_ratio: 0.80,
            keep_recent_tool_rounds: 20,
            execution_mode: "Dry-Run".into(),
            live_full_duplex: true,
            enable_audio_understanding: false,
            resolution_mode: "auto".into(),
            enable_reply_tool: true,
            disable_wait_tool: false,
            wait_cap_ms: 500,
            step_settle_ms: 250,
            continue_after_done: true,
            adapt_ctrl_to_cmd_on_mac: true,
            show_companion_cursor: false,
            follow_cursor_when_idle: false,
            confirm_risky_actions: false,
            max_edge: 1280,
            jpeg_quality: 85,
            change_gate_threshold: 1.5,
            heartbeat_seconds: 2.0,
            pre_stream_first_bytes: 16000,
            pre_stream_step_bytes: 23040,
            selected_mic_device_uid: "default".into(),
            capture_system_audio: false,
            enable_indoor_gain: true,
            indoor_mic_gain: 2.8,
            vad_onset_threshold: 0.50,
            vad_offset_threshold: 0.30,
            vad_min_speech_ms: 128,
            vad_hangover_ms: 192,
            vad_pre_roll_ms: 224,
        }
    }
}

pub fn app_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("SkydiveNeo")
}
pub fn profile() -> PathBuf {
    app_dir().join("desktop-profile.json")
}

impl Config {
    pub fn keeps_session_with(&self, next: &Self) -> bool {
        self.continue_after_done
            && next.continue_after_done
            && self.harness_id == next.harness_id
            && self.server_url == next.server_url
            && self.protocol_version == next.protocol_version
    }

    pub fn preset(index: i32) -> Self {
        match index {
            1 => Self {
                temperature: 0.70,
                thinking_effort: "high".into(),
                thinking_budget: 320,
                max_edge: 1920,
                jpeg_quality: 86,
                max_steps_per_goal: 100,
                image_max: 32,
                fold_size: 20,
                ..Self::default()
            },
            2 => Self {
                thinking_mode: "non-thinking".into(),
                thinking_effort: "low".into(),
                thinking_budget: 32,
                disable_wait_tool: true,
                step_settle_ms: 160,
                vad_hangover_ms: 160,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
    pub fn thinking(&self, used: u64, limit: Option<u64>) -> String {
        if self.thinking_mode == "non-thinking" {
            return "off·0".into();
        }
        let tag = match self.thinking_effort.as_str() {
            "medium" => "med",
            "xhigh" => "xh",
            s => s,
        };
        let budget = limit.unwrap_or(self.thinking_budget as u64);
        if used == 0 {
            format!("{tag}·{budget}")
        } else {
            format!("{tag}·{used}/{budget}")
        }
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(fs::metadata(path)?.len() <= 131072, "配置文件过大");
        let raw = fs::read_to_string(path)?;
        Self::decode(&raw)
    }
    fn decode(raw: &str) -> Result<Self> {
        let mut c: Self =
            serde_json::from_str(raw.trim_start_matches('\u{feff}')).context("配置格式错误")?;
        // Keep the Mac interchange key, but it cannot override the Windows execution mode.
        c.confirm_risky_actions = false;
        c.validate()?;
        Ok(c)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        if path == profile() {
            fs::create_dir_all(app_dir())?;
            let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
            fs::write(&tmp, bytes)?;
            fs::rename(tmp, path)?;
        } else {
            ensure!(
                path.extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("json")),
                "请保存为 JSON"
            );
            fs::write(path, bytes)?;
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        let obj = serde_json::to_value(self)?;
        for f in FIELDS {
            let v = &obj[f.key];
            let ok = match f.control {
                Control::Number(min, max, _) => {
                    v.as_f64().is_some_and(|x| (min..=max).contains(&x))
                }
                Control::Choice(list) => list
                    .iter()
                    .any(|k| v == *k || v.as_u64().is_some_and(|x| x.to_string() == *k)),
                _ => {
                    !v.is_null()
                        && v.as_str()
                            .is_none_or(|s| s.len() < 4096 && !s.contains('\0'))
                }
            };
            ensure!(ok, "{} 参数超出范围", f.label);
        }
        ensure!(
            self.vad_offset_threshold <= self.vad_onset_threshold,
            "VAD 保持阈值应不高于起始阈值"
        );
        ensure!(
            self.pre_stream_first_bytes.is_multiple_of(2)
                && self.pre_stream_step_bytes.is_multiple_of(2),
            "PCM16 分块长度须为偶数"
        );
        ensure!(
            self.fold_size <= self.image_max,
            "折叠批量不能大于活跃截图数"
        );
        if self.harness_id != MOCK {
            crate::protocol::endpoint(&self.server_url)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub enum Control {
    Number(f64, f64, f64),
    Choice(&'static [&'static str]),
    Switch,
    Edit,
    Mic,
    ReadOnly,
}
pub struct Field {
    pub pane: i32,
    pub group: &'static str,
    pub key: &'static str,
    pub label: &'static str,
    pub hint: &'static str,
    pub control: Control,
}
use Control::*;
macro_rules! rows {
    ($( $page:literal, $group:literal => { $( $key:literal, $label:literal, $hint:literal, $editor:expr; )* } )*) => {
        pub const FIELDS:&[Field]=&[$($(Field{pane:$page,group:$group,key:$key,label:$label,hint:$hint,control:$editor},)*)*];
    };
}
rows! {
0,"执行与交互"=>{
    "executionMode","执行模式","Drive 连续运行 · Guide 引导 · Dry-Run 推理",Choice(&["Drive","Guide","Dry-Run"]);
    "stepSettleMs","操作后等待","step_settle_ms  ·  毫秒",Number(60.,1000.,20.);
    "liveFullDuplex","连续语音对话","点击话筒启动 · 静音 30 秒暂停 · 需保留上下文",Switch;
    "showCompanionCursor","伴随光标","仅保留 Mac 配置",ReadOnly;
    "followCursorWhenIdle","空闲跟随光标","仅保留 Mac 配置",ReadOnly;
}
1,"生成与采样"=>{
    "temperature","采样温度","temperature",Number(0.,1.5,0.05);
    "topP","核采样阈值","top_p  ·  OpenAI 兼容接口使用",Number(0.1,1.,0.05);
    "maxNewTokens","单步生成上限","max_new_tokens",Number(64.,8192.,128.);
    "maxStepsPerGoal","每个目标最大步数","max_steps",Number(4.,512.,4.);
    "fastDirectToolCall","快速直接调用工具","由服务端选择解码路径",ReadOnly;
}
1,"两阶段思考"=>{
    "thinkingMode","思考模式","thinking_mode",Choice(&["thinking","non-thinking"]);
    "thinkingEffort","思考强度","OSS · medium → low / xhigh → high",Choice(&["low","medium","high","xhigh"]);
    "thinkingBudget","思考预算","thinking_budget  ·  tokens",Number(32.,1024.,16.);
}
1,"128K 上下文与视觉折叠"=>{
    "imageMax","活跃截图上限","image_max",Number(4.,64.,2.);
    "foldSize","单批折叠张数","fold_size",Number(1.,48.,2.);
    "compressThresholdRatio","上下文压缩阈值","compress_threshold_ratio",Number(0.5,0.95,0.05);
    "keepRecentToolRounds","保留最近交互轮数","keep_recent_tool_rounds",Number(6.,60.,2.);
}
1,"工具与任务"=>{
    "enableAudioUnderstanding","环境音理解","enable_audio_cap  ·  OSS",Switch;
    "resolutionMode","自动分辨率","仅保留 macOS 配置，Windows 采用 maxEdge",ReadOnly;
    "enableReplyTool","启用回复工具","enable_reply_tool",Switch;
    "disableWaitTool","禁用等待工具","disable_wait_tool",Switch;
    "waitCapMs","单次等待上限","wait_cap_ms  ·  毫秒",Number(100.,5000.,100.);
    "continueAfterDone","完成后保留上下文","continue_after_done  ·  新对话清空",Switch;
    "adaptCtrlToCmdOnMac","Ctrl 映射为 Cmd","仅限 macOS · Windows 保留 Ctrl",ReadOnly;
}
1,"屏幕与音频传输"=>{
    "maxEdge","截图最大长边","上传像素 · 旧后端的视觉上限为 720P",Choice(&["960","1280","1600","1920"]);
    "jpegQuality","JPEG 质量","jpeg_quality",Number(45.,95.,1.);
    "changeGateThreshold","亮度帧差阈值","仅用于诊断 · 不跳过操作后的截图",Number(0.4,6.,0.2);
    "heartbeatSeconds","画面心跳间隔","仅限回复后续跑且画面完全相同 · 秒",Number(0.2,30.,0.2);
    "preStreamFirstBytes","音频首包","pre_stream_first_bytes  ·  字节",Number(1024.,128000.,1024.);
    "preStreamStepBytes","音频增量包","pre_stream_step_bytes  ·  字节",Number(1024.,128000.,1024.);
}
2,"推理适配器"=>{
    "harnessId","当前 Harness","切换后点击应用生效",Choice(&[DUPLEX,REST,OPENAI,MOCK]);
    "serverURL","Server URL","仅本机 HTTP 隧道",Edit;
    "protocolVersion","协议版本","protocol  ·  v3 推荐",Choice(&["v3","v2","v1","auto"]);
}
3,"输入设备与交互"=>{
    "selectedMicDeviceUID","麦克风设备","Windows 音频输入",Mic;
    "language","交互语言","中文 / 中英混说 · English",Choice(&["zh","en"]);
    "captureSystemAudio","混合系统音频","当前仅使用所选麦克风",ReadOnly;
}
3,"室内增益与 Silero VAD"=>{
    "enableIndoorGain","自适应室内增益","Tanh 软限幅",Switch;
    "indoorMicGain","基础增益倍数","indoor_gain",Number(1.,3.8,0.1);
    "vadOnsetThreshold","语音起始阈值","vad_onset",Number(0.25,0.85,0.05);
    "vadOffsetThreshold","语音保持阈值","vad_offset",Number(0.15,0.7,0.05);
    "vadMinSpeechMs","最短语音时长","vad_min_speech_ms  ·  毫秒",Number(32.,1024.,32.);
    "vadHangoverMs","句尾静音等待","vad_hangover_ms  ·  毫秒",Number(96.,480.,32.);
    "vadPreRollMs","语音预留","vad_pre_roll_ms  ·  毫秒",Number(0.,1024.,32.);
}
5,"安全与权限"=>{
    "confirmRiskyActions","Drive 执行方式","直接执行支持的动作 · 双击 Esc 停止",ReadOnly;
}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hot_settings_do_not_reset_the_conversation() {
        let cfg = Config::default();
        let mut changed = Config::preset(1);
        assert!(cfg.keeps_session_with(&changed));
        changed.continue_after_done = false;
        assert!(!cfg.keeps_session_with(&changed));
        changed.continue_after_done = true;
        changed.protocol_version = "v1".into();
        assert!(!cfg.keeps_session_with(&changed));
        changed.protocol_version = cfg.protocol_version.clone();
        changed.harness_id = REST.into();
        assert!(!cfg.keeps_session_with(&changed));
    }

    #[test]
    fn legacy_check_flag_does_not_override_execution_mode() -> Result<()> {
        for mode in ["Drive", "Guide", "Dry-Run"] {
            let old = serde_json::json!({"executionMode":mode,"confirmRiskyActions":true});
            let cfg = Config::decode(&old.to_string())?;
            assert_eq!(cfg.execution_mode, mode);
            assert!(!cfg.confirm_risky_actions);
            assert!(cfg.continue_after_done);
        }
        Ok(())
    }
    #[test]
    fn matches_mac_fields_and_presets() -> Result<()> {
        let swift = include_str!("../../macos/Sources/SkydiveCore/Hyperparameters.swift");
        let keys: std::collections::BTreeSet<_> = swift
            .lines()
            .filter_map(|line| {
                let (k, v) = line.trim().strip_prefix("public var ")?.split_once(':')?;
                v.contains(" = ").then_some(k)
            })
            .collect();
        assert_eq!(FIELDS.len(), keys.len());
        assert_eq!(
            FIELDS
                .iter()
                .map(|f| f.key)
                .collect::<std::collections::BTreeSet<_>>(),
            keys
        );
        for i in 0..3 {
            let c = Config::preset(i);
            c.validate()?;
            let obj = serde_json::to_value(&c)?;
            assert_eq!(obj.as_object().unwrap().len(), keys.len());
            assert!(keys.iter().all(|key| obj.get(*key).is_some()));
            assert_eq!(serde_json::from_value::<Config>(obj)?, c);
        }
        Ok(())
    }
    #[test]
    fn invalid_settings_rejected() {
        for raw in [
            r#"{"temperature":9}"#,
            r#"{"preStreamStepBytes":1025}"#,
            r#"{"serverURL":"https://example.org"}"#,
            r#"{"vadOffsetThreshold":0.6}"#,
        ] {
            assert!(
                serde_json::from_str::<Config>(raw)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
    }
}
