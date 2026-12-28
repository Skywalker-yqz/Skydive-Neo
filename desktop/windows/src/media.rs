use anyhow::{Result, ensure};
use jpeg_encoder::{ColorType, Encoder};

pub struct Frame {
    pub width: u16,
    pub height: u16,
    pub jpeg: Vec<u8>,
    pub(crate) luma: Vec<u8>,
}

impl Frame {
    pub fn bgra(width: u16, height: u16, pixels: &[u8]) -> Result<Self> {
        Self::encode(width, height, pixels, 85)
    }

    pub fn encode(width: u16, height: u16, pixels: &[u8], quality: u8) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && pixels.len() == width as usize * height as usize * 4,
            "帧尺寸不匹配"
        );
        let mut jpeg = Vec::new();
        Encoder::new(&mut jpeg, quality).encode(pixels, width, height, ColorType::Bgra)?;
        let mut luma = Vec::with_capacity(96 * 60);
        for y in 0..60 {
            for x in 0..96 {
                let offset =
                    4 * ((y * height as usize / 60) * width as usize + x * width as usize / 96);
                let p = &pixels[offset..];
                luma.push(((29 * p[0] as u32 + 150 * p[1] as u32 + 77 * p[2] as u32) >> 8) as u8);
            }
        }
        Ok(Self {
            width,
            height,
            jpeg,
            luma,
        })
    }

    pub fn example() -> Result<Self> {
        // Synthetic blue target, analogous to make_test_desktop_jpeg. Never reads the desktop.
        let mut pixels = [46, 32, 26, 255].repeat(1280 * 720);
        for row in &mut pixels.as_chunks_mut::<5120>().0[310..370] {
            for px in &mut row.as_chunks_mut::<4>().0[500..780] {
                px.copy_from_slice(&[232, 120, 48, 255]);
            }
        }
        Self::bgra(1280, 720, &pixels)
    }
}

pub fn wav_pcm(data: &[u8]) -> Result<Vec<u8>> {
    let mut reader = hound::WavReader::new(data)?;
    let spec = reader.spec();
    ensure!(
        spec.sample_rate == 16000
            && spec.channels == 1
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "需要单声道 16kHz PCM16 WAV"
    );
    ensure!(
        (1..=480000).contains(&reader.duration()),
        "语音应在 30 秒以内"
    );
    let mut bytes = Vec::new();
    for s in reader.samples::<i16>() {
        bytes.extend(s?.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jpeg() {
        let f = Frame::example().unwrap();
        assert!(f.jpeg.starts_with(&[255, 216]));
        assert!(f.jpeg.ends_with(&[255, 217]));
        assert!(Frame::bgra(5, 5, &[]).is_err());
    }
    #[test]
    fn audio() {
        assert!(wav_pcm(b"oops").is_err());
        let mut buf = std::io::Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(
            &mut buf,
            hound::WavSpec {
                channels: 1,
                sample_rate: 16000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        w.write_sample(0x1234i16).unwrap();
        w.finalize().unwrap();
        assert_eq!(wav_pcm(buf.get_ref()).unwrap(), vec![0x34, 0x12]);
    }
}
