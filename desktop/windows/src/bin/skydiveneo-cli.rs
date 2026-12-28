use anyhow::{Context, Result, bail};
#[cfg(windows)]
use skydive_neo::windows::{audio, desktop};
use skydive_neo::{
    media::{Frame, wav_pcm},
    protocol::{Backend, DEFAULT_URL},
};

// Direct SSH connection to the user's server or SSH config alias.
fn tunnel_args(host: &str, local: u16, remote: u16) -> Result<Vec<String>> {
    anyhow::ensure!(
        !host.is_empty()
            && !host.starts_with('-')
            && host
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_.-@".contains(&c)),
        "Specify [user@]host or an SSH alias"
    );
    anyhow::ensure!(local > 0 && remote > 0, "Both ports must be positive");
    Ok(vec![
        "-N".into(),
        "-T".into(),
        "-a".into(),
        "-o".into(),
        "ExitOnForwardFailure=yes".into(),
        "-o".into(),
        "ServerAliveInterval=15".into(),
        "-o".into(),
        "ServerAliveCountMax=3".into(),
        "-L".into(),
        format!("127.0.0.1:{local}:127.0.0.1:{remote}"),
        host.into(),
    ])
}
#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let url = std::env::var("SKYDIVE_SERVER_URL").unwrap_or_else(|_| DEFAULT_URL.into());
    let backend = Backend::new(&url)?;
    #[cfg(windows)]
    desktop::init_dpi();
    match args.first().map(String::as_str) {
        Some("tunnel") => {
            anyhow::ensure!(
                args.len() <= 5,
                "tunnel <host> [remote-port [local-port [ssh-config]]]"
            );
            let remote = args
                .get(2)
                .map(|s| s.parse::<u16>())
                .transpose()?
                .unwrap_or(18710);
            let local = args
                .get(3)
                .map(|s| s.parse::<u16>())
                .transpose()?
                .unwrap_or(18710);
            let forward = tunnel_args(
                args.get(1)
                    .context("tunnel <host> [remote-port [local-port [ssh-config]]]")?,
                local,
                remote,
            )?;
            let mut ssh = std::process::Command::new("ssh");
            if let Some(config) = args.get(4) {
                ssh.arg("-F").arg(config);
            }
            let status = ssh.args(forward).status()?;
            anyhow::ensure!(status.success(), "SSH 隧道已退出：{status}");
        }
        Some("health") => println!("OK · {}", backend.health().await?),
        #[cfg(windows)]
        Some("desktop-test") => {
            println!("Backend: {}", backend.health().await?);
            let pcm = audio::speak(
                "请只用一句话描述当前屏幕上最显眼的应用和界面布局，不要复述私人内容，也不要执行任何鼠标键盘操作。",
            )?;
            let (screen, frame) = desktop::capture()?;
            println!(
                "Live desktop {}x{} -> {}x{}, {} bytes; audio {} ms",
                screen.width,
                screen.height,
                frame.width,
                frame.height,
                frame.jpeg.len(),
                pcm.len() / 32
            );
            let start = std::time::Instant::now();
            let mut session = backend.start(&frame).await?;
            let t = session.voice(&pcm).await?;
            println!(
                "Step {}: EOT {} ms, total {} ms, {:.1} tokens/s. No input executed.",
                t.step,
                t.elapsed.as_millis(),
                start.elapsed().as_millis(),
                t.tps
            );
            println!(
                "Reply: {} / suggested input: {}",
                t.decision.message,
                t.decision.action.is_some()
            );
        }
        #[cfg(windows)]
        Some("capture-check") => {
            let (t, f) = desktop::capture()?;
            println!(
                "{}x{} -> {}x{} JPEG, {} bytes (not saved or sent)",
                t.width,
                t.height,
                f.width,
                f.height,
                f.jpeg.len()
            );
        }
        #[cfg(windows)]
        Some("audio-check") => {
            let pcm = audio::speak(args.get(1).map_or("请点击蓝色按钮", String::as_str))?;
            let mut v = audio::Silero::new()?;
            let mut peak = 0f32;
            for frame in pcm.as_chunks::<1024>().0 {
                let mut x = [0.; 512];
                for (s, bytes) in x.iter_mut().zip(frame.as_chunks::<2>().0) {
                    *s = i16::from_le_bytes(*bytes) as f32 / 32768.;
                }
                peak = peak.max(v.probability(&x)?);
            }
            println!("TTS: {} ms / Silero peak {peak:.3}", pcm.len() / 32);
            anyhow::ensure!(peak > 0.5, "未识别到语音");
        }
        Some("wav") => {
            let bytes = std::fs::read(args.get(1).context("wav <file>")?)?;
            let pcm = wav_pcm(&bytes)?;
            let frame = Frame::example()?;
            backend.health().await?;
            let mut s = backend.start(&frame).await?;
            let t = s.voice(&pcm).await?;
            println!("Dry run: {:?}, {} ms", t.decision, t.elapsed.as_millis());
        }
        _ => bail!(
            "skydiveneo-cli tunnel <host> [remote-port [local-port [ssh-config]]] | health | desktop-test | capture-check | audio-check [text] | wav <file>"
        ),
    }
    Ok(())
}

#[test]
fn tunnel_loopback() {
    assert!(tunnel_args("-F other", 18710, 18710).is_err());
    let args = tunnel_args("user@server", 18710, 18086).unwrap();
    assert_eq!(args[args.len() - 2], "127.0.0.1:18710:127.0.0.1:18086");
    assert_eq!(args.last().unwrap(), "user@server");
}
