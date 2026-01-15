//! Audio file I/O module
//! Supports reading and writing WAV files

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::path::Path;

/// Audio data with metadata
#[derive(Debug, Clone)]
pub struct AudioData {
    /// Audio samples (interleaved if stereo)
    pub samples: Vec<f32>,
    /// Sample rate in Hz
    pub sample_rate: u32,
    /// Number of channels (1 = mono, 2 = stereo)
    pub channels: u16,
}

impl AudioData {
    /// Create new audio data
    pub fn new(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Self {
        Self {
            samples,
            sample_rate,
            channels,
        }
    }

    /// Get number of samples per channel
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels as usize
    }

    /// Get duration in seconds
    pub fn duration(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }

    /// Extract single channel (0-indexed)
    pub fn get_channel(&self, ch: usize) -> Vec<f32> {
        if ch >= self.channels as usize {
            return vec![];
        }
        self.samples
            .iter()
            .skip(ch)
            .step_by(self.channels as usize)
            .copied()
            .collect()
    }

    /// Create mono mixdown
    pub fn to_mono(&self) -> Vec<f32> {
        if self.channels == 1 {
            return self.samples.clone();
        }

        let frames = self.frames();
        let mut mono = Vec::with_capacity(frames);
        let ch = self.channels as usize;

        for i in 0..frames {
            let mut sum = 0.0;
            for c in 0..ch {
                sum += self.samples[i * ch + c];
            }
            mono.push(sum / ch as f32);
        }
        mono
    }

    /// Create stereo from mono samples
    pub fn from_mono(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            samples,
            sample_rate,
            channels: 1,
        }
    }

    /// Create stereo from separate channels
    pub fn from_stereo(left: &[f32], right: &[f32], sample_rate: u32) -> Self {
        assert_eq!(left.len(), right.len(), "Channel lengths must match");
        let mut samples = Vec::with_capacity(left.len() * 2);
        for (&l, &r) in left.iter().zip(right.iter()) {
            samples.push(l);
            samples.push(r);
        }
        Self {
            samples,
            sample_rate,
            channels: 2,
        }
    }
}

/// Read WAV file
pub fn read_wav<P: AsRef<Path>>(path: P) -> Result<AudioData, String> {
    let reader =
        WavReader::open(path.as_ref()).map_err(|e| format!("Failed to open WAV file: {}", e))?;

    let spec = reader.spec();
    let sample_rate = spec.sample_rate;
    let channels = spec.channels;

    let samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader
            .into_samples::<f32>()
            .map(|s| s.unwrap_or(0.0))
            .collect(),
        SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            let max_val = (1u32 << (bits - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.unwrap_or(0) as f32 / max_val)
                .collect()
        }
    };

    Ok(AudioData {
        samples,
        sample_rate,
        channels,
    })
}

/// Write WAV file
pub fn write_wav<P: AsRef<Path>>(path: P, audio: &AudioData) -> Result<(), String> {
    let spec = WavSpec {
        channels: audio.channels,
        sample_rate: audio.sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };

    let mut writer = WavWriter::create(path.as_ref(), spec)
        .map_err(|e| format!("Failed to create WAV file: {}", e))?;

    for &sample in &audio.samples {
        writer
            .write_sample(sample)
            .map_err(|e| format!("Failed to write sample: {}", e))?;
    }

    writer
        .finalize()
        .map_err(|e| format!("Failed to finalize WAV file: {}", e))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_data_mono() {
        let samples = vec![0.0, 0.5, 1.0, -1.0];
        let audio = AudioData::new(samples.clone(), 44100, 1);

        assert_eq!(audio.frames(), 4);
        assert_eq!(audio.channels, 1);
        assert!((audio.duration() - 4.0 / 44100.0).abs() < 1e-6);
        assert_eq!(audio.to_mono(), samples);
    }

    #[test]
    fn test_audio_data_stereo() {
        let samples = vec![0.0, 0.1, 0.5, 0.6, 1.0, 1.1];
        let audio = AudioData::new(samples, 44100, 2);

        assert_eq!(audio.frames(), 3);
        assert_eq!(audio.get_channel(0), vec![0.0, 0.5, 1.0]);
        assert_eq!(audio.get_channel(1), vec![0.1, 0.6, 1.1]);

        let mono = audio.to_mono();
        assert!((mono[0] - 0.05).abs() < 1e-6);
        assert!((mono[1] - 0.55).abs() < 1e-6);
        assert!((mono[2] - 1.05).abs() < 1e-6);
    }

    #[test]
    fn test_from_stereo() {
        let left = vec![0.0, 0.5, 1.0];
        let right = vec![0.1, 0.6, 1.1];
        let audio = AudioData::from_stereo(&left, &right, 48000);

        assert_eq!(audio.channels, 2);
        assert_eq!(audio.sample_rate, 48000);
        assert_eq!(audio.samples, vec![0.0, 0.1, 0.5, 0.6, 1.0, 1.1]);
    }
}
