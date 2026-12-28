use crate::config::Config;
use anyhow::{Context, Result, bail, ensure};
use cpal::{
    FromSample, SampleFormat, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use ort::{session::Session, value::Tensor};
use std::{
    io::Write,
    os::windows::process::CommandExt,
    process::{Command, Stdio},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

// The server's first turn accepts waveforms only. Pass user text as data on stdin, never as script.
pub fn speak(text: &str) -> Result<Vec<u8>> {
    speak_in(
        text,
        if text.chars().any(|x| ('\u{4e00}'..='\u{9fff}').contains(&x)) {
            "zh"
        } else {
            "en"
        },
    )
}
pub fn speak_in(text: &str, language: &str) -> Result<Vec<u8>> {
    ensure!(
        (1..=1024).contains(&text.trim().chars().count()),
        "请输入 1–1024 字，合成后最长 30 秒"
    );
    let script = r#"
$ErrorActionPreference='Stop'
[Console]::InputEncoding=[Text.UTF8Encoding]::new($false)
$t=[Console]::In.ReadToEnd()
Add-Type -AssemblyName System.Speech
$s=New-Object System.Speech.Synthesis.SpeechSynthesizer
$m=New-Object IO.MemoryStream
$f=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,16,1)
$culture=$env:SKYDIVE_TTS_LANG
$voice=$s.GetInstalledVoices() | Where-Object {$_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq $culture} | Select-Object -First 1
if(!$voice){throw 'Missing language voice'}
$s.SelectVoice($voice.VoiceInfo.Name)
$s.SetOutputToAudioStream($m,$f)
$s.Speak($t)
$s.SetOutputToNull()
$b=$m.ToArray()
[Console]::OpenStandardOutput().Write($b,0,$b.Length)
"#;
    let mut child = Command::new(
        std::path::PathBuf::from(std::env::var_os("SystemRoot").context("SystemRoot")?)
            .join(r"System32\WindowsPowerShell\v1.0\powershell.exe"),
    )
    .args(["-NoProfile", "-NonInteractive", "-Command", script])
    .env(
        "SKYDIVE_TTS_LANG",
        if language == "zh" { "zh" } else { "en" },
    )
    .creation_flags(0x08000000)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()?;
    child
        .stdin
        .take()
        .context("TTS stdin")?
        .write_all(text.as_bytes())?;
    let out = child.wait_with_output()?;
    ensure!(
        out.status.success(),
        "系统语音合成失败，请检查对应语言包或使用麦克风"
    );
    ensure!(
        !out.stdout.is_empty() && out.stdout.len() <= 960000 && out.stdout.len().is_multiple_of(2),
        "语音合成为空或超过 30 秒"
    );
    Ok(out.stdout)
}

pub struct Silero {
    model: Session,
    context: [f32; 64],
    state: Vec<f32>,
}

impl Silero {
    pub fn new() -> Result<Self> {
        // ort only keeps a Weak reference and never permits a second build.
        // Share the runtime, not a session or its recurrent speech state.
        static ENV: OnceLock<Result<ort::environment::Environment>> = OnceLock::new();
        let env = ENV
            .get_or_init(|| {
                let dll = if let Some(path) = std::env::var_os("SKYDIVE_ORT_DLL") {
                    let path = std::path::PathBuf::from(path);
                    anyhow::ensure!(
                        path.is_absolute() && path.is_file(),
                        "SKYDIVE_ORT_DLL must name an existing absolute path"
                    );
                    path
                } else {
                    std::path::PathBuf::from(std::env::var_os("SystemRoot").context("SystemRoot")?)
                        .join(r"System32\onnxruntime.dll")
                };
                Ok(ort::init_from(dll)?.build()?)
            })
            .as_ref()
            .map_err(|e| anyhow::anyhow!("ONNX Runtime: {e:#}"))?;
        let model = Session::builder(env)?
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_memory(include_bytes!("../../../Resources/models/silero_vad.onnx"))?;
        Ok(Self {
            model,
            context: [0.; 64],
            state: vec![0.; 256],
        })
    }

    pub fn probability(&mut self, frame: &[f32; 512]) -> Result<f32> {
        let mut x = self.context.to_vec();
        x.extend_from_slice(frame);
        let outputs = self.model.run(ort::inputs! {
            "input"=>Tensor::from_array(([1,576],x))?,
            "state"=>Tensor::from_array(([2,1,128],self.state.clone()))?,
            "sr"=>Tensor::from_array(([] as [usize;0],vec![16000i64]))?
        })?;
        let p = outputs["output"].try_extract_tensor::<f32>()?.1[0];
        self.state
            .copy_from_slice(outputs["stateN"].try_extract_tensor::<f32>()?.1);
        self.context.copy_from_slice(&frame[448..]);
        Ok(p)
    }
}

// Integrate over each 16 kHz bin. Keep fractional phase across WASAPI callbacks.
struct Resampler {
    rate: u32,
    phase: u32,
    sum: f32,
}
impl Resampler {
    fn feed(&mut self, sample: f32, out: &mut Vec<f32>) {
        let mut left = 16000;
        while left > 0 {
            let part = left.min(self.rate - self.phase);
            self.phase += part;
            self.sum += sample * part as f32;
            left -= part;
            if self.phase == self.rate {
                out.push(self.sum / self.rate as f32);
                self.phase = 0;
                self.sum = 0.;
            }
        }
    }
}

fn open<T: SizedSample>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: std::sync::mpsc::SyncSender<Result<Vec<f32>>>,
    lost: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    f32: FromSample<T>,
{
    let mut resampler = Resampler {
        rate: config.sample_rate.0,
        phase: 0,
        sum: 0.,
    };
    let channels = config.channels as usize;
    let err = tx.clone();
    let error_lost = lost.clone();
    Ok(device.build_input_stream(
        config,
        move |buf: &[T], _| {
            let mut out = Vec::with_capacity(buf.len() / channels);
            for frame in buf.chunks_exact(channels) {
                let value =
                    frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32;
                resampler.feed(value, &mut out);
            }
            if tx.try_send(Ok(out)).is_err() {
                lost.store(true, Ordering::Relaxed);
            }
        },
        move |e| {
            if err.try_send(Err(e.into())).is_err() {
                error_lost.store(true, Ordering::Relaxed);
            }
        },
        None,
    )?)
}

pub fn input_names() -> Vec<String> {
    cpal::default_host()
        .input_devices()
        .into_iter()
        .flatten()
        .filter_map(|d| d.name().ok())
        .collect()
}

#[derive(Default)]
struct IndoorGain {
    floor: f32,
    quiet: u32,
}
impl IndoorGain {
    fn process(&mut self, frame: &mut [f32; 512], base: f32, active: bool) {
        let rms = (frame.iter().map(|v| v * v).sum::<f32>() / 512.).sqrt();
        let gain = if self.floor > 0. {
            (0.0045 / self.floor).clamp(1., base)
        } else {
            base
        };
        if !active && (0.00025..=0.08).contains(&rms) {
            self.quiet += 1;
            let alpha = match self.quiet {
                1 => 1.,
                2..=24 => 0.08,
                _ => 0.03,
            };
            self.floor += alpha * (rms - self.floor);
        }
        for x in frame {
            let y = *x * gain;
            *x = if y.abs() <= 0.85 {
                y
            } else {
                y.signum() * (0.85 + 0.14 * ((y.abs() - 0.85) / 0.14).tanh())
            };
        }
    }
}

/// One 32 ms bin. Loudness controls bar height; Silero decides the highlight.
#[derive(Debug, Clone, Copy)]
pub struct MeterFrame {
    pub level: f32,
    pub speech: bool,
}

impl MeterFrame {
    fn from_frame(frame: &[f32; 512], probability: f32, active: bool, cfg: &Config) -> Self {
        let rms = (frame.iter().map(|x| x * x).sum::<f32>() / frame.len() as f32).sqrt();
        Self {
            level: (rms * 10.).sqrt().min(1.),
            speech: probability
                >= if active {
                    cfg.vad_offset_threshold
                } else {
                    cfg.vad_onset_threshold
                } as f32,
        }
    }
}

/// Local-only speech check for brief ambiguous triggers. A missing recognizer,
/// timeout or OS failure must not discard speech or stop the microphone loop.
pub fn ambient_only(pcm: &[u8], language: &str) -> bool {
    let script = r#"
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$sr=[System.Speech.Recognition.SpeechRecognitionEngine]
$r=$sr::InstalledRecognizers() | Where-Object {$_.Culture.TwoLetterISOLanguageName -eq $env:SKYDIVE_ASR_LANG} | Select-Object -First 1
if(!$r){exit 2}
$e=$sr::new($r)
$e.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
$m=[IO.MemoryStream]::new()
[Console]::OpenStandardInput().CopyTo($m)
$m.Position=0
$e.SetInputToAudioStream($m,[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,16,1))
$p=$e.Recognize()
$e.Dispose()
if($null -eq $p -or [string]::IsNullOrWhiteSpace($p.Text)){exit 3}
exit 0
"#;
    let Some(root) = std::env::var_os("SystemRoot") else {
        return false;
    };
    let Ok(mut child) = Command::new(
        std::path::PathBuf::from(root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"),
    )
    .args(["-NoProfile", "-NonInteractive", "-Command", script])
    .env("SKYDIVE_ASR_LANG", language)
    .creation_flags(0x08000000)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::null())
    .spawn() else {
        return false;
    };
    let bytes = pcm.to_vec();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&bytes));
    let start = Instant::now();
    let filtered = loop {
        match child.try_wait() {
            Ok(Some(code)) => break code.code() == Some(3),
            Ok(None) if start.elapsed() < Duration::from_millis(1800) => {
                std::thread::sleep(Duration::from_millis(12))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };
    filtered && matches!(writer.join(), Ok(Ok(())))
}

pub enum MicEvent {
    Data(Vec<u8>),
    End { voiced_ms: u32 },
    Failed(anyhow::Error),
}

/// Frame accounting is independent of CPAL so queue boundaries can be tested
/// without opening the microphone. Only complete VAD utterances reach inference.
#[derive(Default)]
struct Segmenter {
    onset: u32,
    silent: u32,
    voiced: u32,
    sent: usize,
    active: bool,
    pre: std::collections::VecDeque<Vec<u8>>,
}

impl Segmenter {
    fn push(
        &mut self,
        frame: &[f32; 512],
        speech: bool,
        cfg: &Config,
        tx: &mpsc::Sender<MicEvent>,
    ) -> Result<bool> {
        let mut bytes: Vec<u8> = frame
            .iter()
            .flat_map(|v| ((v * 32767.) as i16).to_le_bytes())
            .collect();
        if !self.active {
            let onset_frames = cfg.vad_min_speech_ms.div_ceil(32);
            let pre_frames = (cfg.vad_pre_roll_ms.div_ceil(32) + onset_frames) as usize;
            self.onset = if speech { self.onset + 1 } else { 0 };
            self.pre.push_back(bytes);
            if self.pre.len() > pre_frames {
                self.pre.pop_front();
            }
            if self.onset < onset_frames {
                return Ok(false);
            }
            self.active = true;
            self.voiced = self.onset;
            bytes = self.pre.drain(..).flatten().collect();
        } else if speech {
            self.voiced += 1;
        }
        self.sent += bytes.len();
        ensure!(self.sent <= 960000, "语音超过 30 秒，请分段说话");
        tx.try_send(MicEvent::Data(bytes))
            .map_err(|_| anyhow::anyhow!("录音积压，已停止以避免截断"))?;
        self.silent = if speech { 0 } else { self.silent + 1 };
        if self.silent >= cfg.vad_hangover_ms.div_ceil(32) {
            tx.try_send(MicEvent::End {
                voiced_ms: self.voiced * 32,
            })
            .map_err(|_| anyhow::anyhow!("录音积压"))?;
            *self = Self::default();
            return Ok(true);
        }
        Ok(false)
    }
}

// Run on a blocking worker. Dropping the receiver cancels capture (including during silence).
pub fn microphone(
    tx: mpsc::Sender<MicEvent>,
    settings: &Config,
    mut meter: impl FnMut(MeterFrame),
) -> Result<()> {
    let host = cpal::default_host();
    let dev = if settings.selected_mic_device_uid == "default" {
        host.default_input_device().context("没有默认麦克风")?
    } else {
        host.input_devices()?
            .find(|d| d.name().ok().as_ref() == Some(&settings.selected_mic_device_uid))
            .context("所选麦克风不可用，请在语音与 VAD 中重新选择")?
    };
    let mut gain = IndoorGain::default();
    let cfg = dev.default_input_config()?;
    let (send, recv) = std::sync::mpsc::sync_channel(64);
    let lost = Arc::new(AtomicBool::new(false));
    let stream = match cfg.sample_format() {
        SampleFormat::F32 => open::<f32>(&dev, &cfg.config(), send, lost.clone())?,
        SampleFormat::I16 => open::<i16>(&dev, &cfg.config(), send, lost.clone())?,
        SampleFormat::U16 => open::<u16>(&dev, &cfg.config(), send, lost.clone())?,
        _ => bail!("不支持该设备的音频格式"),
    };
    stream.play()?;
    let mut vad = Silero::new()?;
    let mut pending = Vec::new();
    let mut segment = Segmenter::default();
    while !tx.is_closed() {
        let batch = recv
            .recv_timeout(Duration::from_secs(1))
            .context("麦克风无响应")??;
        ensure!(!lost.load(Ordering::Relaxed), "录音数据不完整，请重新说话");
        pending.extend(batch);
        while pending.len() >= 512 {
            let frame: &mut [f32; 512] = (&mut pending[..512]).try_into()?;
            if settings.enable_indoor_gain {
                gain.process(
                    frame,
                    settings.indoor_mic_gain as f32,
                    segment.active || segment.onset > 0,
                );
            }
            let p = vad.probability(frame)?;
            let bin = MeterFrame::from_frame(frame, p, segment.active, settings);
            meter(bin);
            let end = segment.push(frame, bin.speech, settings, &tx)?;
            pending.drain(..512);
            if end && !(settings.live_full_duplex && settings.continue_after_done) {
                return Ok(());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn queued_utterances_have_independent_pre_roll_and_end_markers() -> Result<()> {
        let cfg = Config {
            vad_min_speech_ms: 64,
            vad_hangover_ms: 96,
            vad_pre_roll_ms: 32,
            ..Config::default()
        };
        let (tx, mut rx) = mpsc::channel(32);
        let mut gate = Segmenter::default();
        for amp in [0.25, 0.75] {
            for speech in [true, false, true, true, true, false, false] {
                assert!(!gate.push(&[amp; 512], speech, &cfg, &tx)?);
            }
            assert!(gate.push(&[amp; 512], false, &cfg, &tx)?);
        }
        for amp in [0.25, 0.75] {
            let mut n = 0;
            loop {
                match rx.try_recv()? {
                    MicEvent::Data(b) => {
                        assert!(
                            b.as_chunks::<2>()
                                .0
                                .iter()
                                .all(|p| i16::from_le_bytes(*p) == (32767. * amp) as i16)
                        );
                        n += b.len();
                    }
                    MicEvent::End { voiced_ms } => {
                        assert_eq!(voiced_ms, 96);
                        break;
                    }
                    MicEvent::Failed(e) => return Err(e),
                }
            }
            assert_eq!(n, 7 * 1024);
        }
        assert!(rx.is_empty());
        Ok(())
    }
    #[test]
    fn full_audio_queue_is_an_error_not_a_truncated_command() {
        let cfg = Config {
            vad_min_speech_ms: 32,
            ..Config::default()
        };
        let (tx, _rx) = mpsc::channel(1);
        let mut gate = Segmenter::default();
        assert!(gate.push(&[0.25; 512], true, &cfg, &tx).is_ok());
        assert!(gate.push(&[0.25; 512], true, &cfg, &tx).is_err());
    }
    #[test]
    fn meter_tracks_level_and_vad_separately() {
        let cfg = Config::default();
        let silence = MeterFrame::from_frame(&[0.; 512], 0., false, &cfg);
        assert_eq!(silence.level, 0.);
        assert!(!silence.speech);
        let noise = MeterFrame::from_frame(&[0.8; 512], 0.1, false, &cfg);
        assert_eq!(noise.level, 1.);
        assert!(!noise.speech);
        let quiet = [0.01; 512];
        let speech = MeterFrame::from_frame(&quiet, 0.5, false, &cfg);
        assert!(speech.speech && speech.level > 0. && speech.level < noise.level);
        assert!(!MeterFrame::from_frame(&quiet, 0.4, false, &cfg).speech);
        assert!(MeterFrame::from_frame(&quiet, 0.4, true, &cfg).speech);
        assert!(!MeterFrame::from_frame(&quiet, 0.29, true, &cfg).speech);
    }
    #[test]
    fn sample_rate() {
        for rate in [44100, 48000, 16000, 8000] {
            let mut r = Resampler {
                rate,
                phase: 0,
                sum: 0.,
            };
            let mut samples = vec![];
            for _ in 0..rate {
                r.feed(0.5, &mut samples);
            }
            assert_eq!(samples.len(), 16000);
            assert!(samples.iter().all(|&x| x == 0.5));
        }
    }
    #[test]
    #[ignore = "requires Windows ONNX Runtime 1.17+"]
    fn real_silero() -> Result<()> {
        // Reopen after each utterance, including on different worker threads.
        for _ in 0..4 {
            let mut v = Silero::new()?;
            for _ in 0..5 {
                assert!(v.probability(&[0.; 512])? < 0.3);
            }
        }
        let workers = (0..3)
            .map(|_| std::thread::spawn(Silero::new))
            .collect::<Vec<_>>();
        for worker in workers {
            let mut v = worker.join().unwrap()?;
            assert!(v.probability(&[0.; 512])? < 0.3);
        }
        Ok(())
    }
}
