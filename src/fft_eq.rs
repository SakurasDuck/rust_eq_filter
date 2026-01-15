//! FFT-based Equalizer
//!
//! This module implements an FFT-based equalizer using Short-Time Fourier Transform (STFT).
//! Audio is processed in overlapping blocks, transformed to frequency domain, multiplied
//! by a gain curve, and transformed back using overlap-add reconstruction.

use rustfft::{num_complex::Complex, FftPlanner};
use std::f64::consts::PI;

use crate::frequency_response::FrequencyPoint;

/// FFT-based Equalizer
pub struct FftEq {
    /// FFT size (must be power of 2)
    pub fft_size: usize,
    /// Hop size (typically fft_size / 4 for 75% overlap)
    pub hop_size: usize,
    /// Sample rate in Hz
    sample_rate: f64,
    /// Gain curve in linear scale (one value per FFT bin)
    gain_curve: Vec<f64>,
    /// Analysis window (Hann)
    window: Vec<f64>,
    /// Synthesis window (for overlap-add)
    synthesis_window: Vec<f64>,
    /// Input buffer for accumulating samples
    input_buffer: Vec<f64>,
    /// Output buffer for overlap-add accumulation
    output_buffer: Vec<f64>,
    /// Number of audio channels
    channels: usize,
    /// Per-channel input buffers
    channel_inputs: Vec<Vec<f64>>,
    /// Per-channel output buffers
    channel_outputs: Vec<Vec<f64>>,
    /// Target frequency response points
    target_points: Vec<(f64, f64)>, // (freq_hz, gain_db)
    /// Whether gain curve needs update
    dirty: bool,
}

impl FftEq {
    /// Create a new FFT-based EQ
    ///
    /// # Arguments
    /// * `fft_size` - FFT block size (512, 1024, 2048, 4096 recommended)
    /// * `sample_rate` - Audio sample rate in Hz
    pub fn new(fft_size: usize, sample_rate: f64) -> Self {
        let fft_size = fft_size.next_power_of_two().max(256);
        let hop_size = fft_size / 4; // 75% overlap

        // Create Hann window
        let window = hann_window(fft_size);

        // Synthesis window (for perfect reconstruction with 75% overlap)
        let synthesis_window = window.clone();

        Self {
            fft_size,
            hop_size,
            sample_rate,
            gain_curve: vec![1.0; fft_size / 2 + 1],
            window,
            synthesis_window,
            input_buffer: vec![0.0; fft_size],
            output_buffer: vec![0.0; fft_size * 2],
            channels: 1,
            channel_inputs: vec![vec![0.0; fft_size]],
            channel_outputs: vec![vec![0.0; fft_size * 2]],
            target_points: vec![],
            dirty: true,
        }
    }

    /// Set number of audio channels
    pub fn set_channels(&mut self, channels: usize) {
        if self.channels != channels {
            self.channels = channels;
            self.channel_inputs = vec![vec![0.0; self.fft_size]; channels];
            self.channel_outputs = vec![vec![0.0; self.fft_size * 2]; channels];
        }
    }

    /// Get the processing latency in samples
    pub fn latency_samples(&self) -> usize {
        self.fft_size
    }

    /// Get the processing latency in seconds
    pub fn latency_seconds(&self) -> f64 {
        self.fft_size as f64 / self.sample_rate
    }

    /// Set a flat gain for all frequencies
    pub fn set_flat_gain(&mut self, gain_db: f64) {
        let gain_linear = 10.0_f64.powf(gain_db / 20.0);
        self.gain_curve = vec![gain_linear; self.fft_size / 2 + 1];
        self.dirty = false;
    }

    /// Add a target frequency-gain point
    pub fn add_target_point(&mut self, freq: f64, gain_db: f64) {
        self.target_points.push((freq, gain_db));
        self.target_points
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        self.dirty = true;
    }

    /// Set all target points at once
    pub fn set_target_points(&mut self, points: Vec<(f64, f64)>) {
        self.target_points = points;
        self.target_points
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        self.dirty = true;
    }

    /// Clear all target points (reset to flat)
    pub fn clear_target_points(&mut self) {
        self.target_points.clear();
        self.dirty = true;
    }

    /// Update gain curve from target points
    fn update_gain_curve(&mut self) {
        let num_bins = self.fft_size / 2 + 1;
        let bin_freq = self.sample_rate / self.fft_size as f64;

        if self.target_points.is_empty() {
            // Flat response
            self.gain_curve = vec![1.0; num_bins];
        } else {
            self.gain_curve = (0..num_bins)
                .map(|bin| {
                    let freq = bin as f64 * bin_freq;
                    let gain_db = self.interpolate_gain(freq);
                    10.0_f64.powf(gain_db / 20.0)
                })
                .collect();
        }

        self.dirty = false;
    }

    /// Interpolate gain at a frequency from target points
    fn interpolate_gain(&self, freq: f64) -> f64 {
        if self.target_points.is_empty() {
            return 0.0;
        }
        if self.target_points.len() == 1 {
            return self.target_points[0].1;
        }

        // Edge cases
        if freq <= self.target_points[0].0 {
            return self.target_points[0].1;
        }
        if freq >= self.target_points.last().unwrap().0 {
            return self.target_points.last().unwrap().1;
        }

        // Find surrounding points and interpolate in log frequency space
        for i in 0..self.target_points.len() - 1 {
            let (f1, g1) = self.target_points[i];
            let (f2, g2) = self.target_points[i + 1];

            if freq >= f1 && freq <= f2 {
                let log_f1 = f1.max(1.0).log10();
                let log_f2 = f2.max(1.0).log10();
                let log_freq = freq.max(1.0).log10();

                let t = (log_freq - log_f1) / (log_f2 - log_f1);
                return g1 + t * (g2 - g1);
            }
        }

        0.0
    }

    /// Ensure gain curve is up to date
    pub fn ensure_updated(&mut self) {
        if self.dirty {
            self.update_gain_curve();
        }
    }

    /// Process a single block for Overlap-Add (uses instance state)
    pub fn process_valid_block(&mut self, input: &[f64], output: &mut [f64]) {
        self.ensure_updated();
        Self::process_block_static(
            input,
            output,
            &self.gain_curve,
            &self.window,
            &self.synthesis_window,
            self.fft_size,
        );
    }

    /// Process a single block using STFT (static method to avoid borrow issues)
    fn process_block_static(
        input: &[f64],
        output: &mut [f64],
        gain_curve: &[f64],
        window: &[f64],
        synthesis_window: &[f64],
        fft_size: usize,
    ) {
        let n = fft_size;

        // Apply analysis window
        let mut windowed: Vec<Complex<f64>> = input
            .iter()
            .zip(window.iter())
            .map(|(&x, &w)| Complex::new(x * w, 0.0))
            .collect();

        // Forward FFT
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(n);
        fft.process(&mut windowed);

        // Apply gain curve
        for i in 0..n / 2 + 1 {
            windowed[i] *= gain_curve[i];
            // Mirror for negative frequencies
            if i > 0 && i < n / 2 {
                windowed[n - i] = windowed[i].conj();
            }
        }

        // Inverse FFT
        let ifft = planner.plan_fft_inverse(n);
        ifft.process(&mut windowed);

        // Normalize and apply synthesis window
        let norm = 1.0 / n as f64;
        for (i, c) in windowed.iter().enumerate() {
            output[i] = c.re * norm * synthesis_window[i];
        }
    }

    /// Process a buffer of samples
    /// Note: This introduces latency equal to fft_size samples
    pub fn process_buffer(&mut self, input: &[f32]) -> Vec<f32> {
        self.ensure_updated();

        let frames = input.len() / self.channels;
        let mut output = vec![0.0f32; input.len()];

        // Clone needed data to avoid borrow issues
        let gain_curve = self.gain_curve.clone();
        let window = self.window.clone();
        let synthesis_window = self.synthesis_window.clone();
        let fft_size = self.fft_size;
        let hop_size = self.hop_size;

        // Process each channel
        for ch in 0..self.channels {
            // Extract channel samples
            let channel_input: Vec<f64> = (0..frames)
                .map(|i| input[i * self.channels + ch] as f64)
                .collect();

            let channel_output = Self::process_channel_static(
                &channel_input,
                &mut self.channel_inputs[ch],
                &mut self.channel_outputs[ch],
                &gain_curve,
                &window,
                &synthesis_window,
                fft_size,
                hop_size,
            );

            // Interleave back
            for (i, &sample) in channel_output.iter().enumerate().take(frames) {
                output[i * self.channels + ch] = sample as f32;
            }
        }

        output
    }

    /// Process a single channel's samples (static to avoid borrow issues)
    fn process_channel_static(
        input: &[f64],
        input_buf: &mut [f64],
        output_buf: &mut [f64],
        gain_curve: &[f64],
        window: &[f64],
        synthesis_window: &[f64],
        fft_size: usize,
        hop_size: usize,
    ) -> Vec<f64> {
        let mut result = Vec::with_capacity(input.len());
        let mut temp_output = vec![0.0; fft_size];

        for &sample in input {
            // Shift input buffer and add new sample
            input_buf.copy_within(1.., 0);
            input_buf[fft_size - 1] = sample;

            // Process block
            Self::process_block_static(
                input_buf,
                &mut temp_output,
                gain_curve,
                window,
                synthesis_window,
                fft_size,
            );

            // Overlap-add
            output_buf.copy_within(1.., 0);
            output_buf[fft_size - 1] = 0.0;
            for i in 0..fft_size {
                output_buf[i] += temp_output[i] / (fft_size / hop_size) as f64;
            }

            result.push(output_buf[0]);
        }

        result
    }

    /// Process buffer in-place
    pub fn process_buffer_inplace(&mut self, buffer: &mut [f32]) {
        let processed = self.process_buffer(buffer);
        buffer.copy_from_slice(&processed);
    }

    /// Get the current gain curve for visualization
    pub fn get_response(&self, num_points: usize) -> Vec<FrequencyPoint> {
        let min_freq = 20.0_f64;
        let max_freq = (self.sample_rate / 2.0).min(20000.0);
        let log_min = min_freq.log10();
        let log_max = max_freq.log10();

        (0..num_points)
            .map(|i| {
                let t = i as f64 / (num_points - 1) as f64;
                let freq = 10.0_f64.powf(log_min + t * (log_max - log_min));

                // Find the corresponding FFT bin
                let bin_freq = self.sample_rate / self.fft_size as f64;
                let bin = ((freq / bin_freq).round() as usize).min(self.fft_size / 2);

                let gain_linear = self.gain_curve[bin];
                let magnitude_db = if gain_linear > 1e-10 {
                    20.0 * gain_linear.log10()
                } else {
                    -200.0
                };

                FrequencyPoint {
                    frequency: freq,
                    magnitude_db,
                    phase_rad: 0.0, // FFT-based EQ can be zero-phase
                }
            })
            .collect()
    }
}

/// Hann window function
fn hann_window(size: usize) -> Vec<f64> {
    (0..size)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (size - 1) as f64).cos()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_window() {
        let window = hann_window(64);
        assert_eq!(window.len(), 64);

        // Window should be symmetric
        for i in 0..32 {
            assert!((window[i] - window[63 - i]).abs() < 1e-10);
        }

        // Endpoints should be near zero
        assert!(window[0] < 0.01);

        // Peak should be at center
        assert!(window[32] > 0.99);
    }

    #[test]
    fn test_fft_eq_creation() {
        let eq = FftEq::new(1024, 44100.0);

        assert_eq!(eq.fft_size, 1024);
        assert_eq!(eq.hop_size, 256);
        assert_eq!(eq.gain_curve.len(), 513); // fft_size/2 + 1
    }

    #[test]
    fn test_fft_eq_latency() {
        let eq = FftEq::new(2048, 44100.0);

        assert_eq!(eq.latency_samples(), 2048);
        assert!((eq.latency_seconds() - 2048.0 / 44100.0).abs() < 1e-6);
    }

    #[test]
    fn test_fft_eq_flat_response() {
        let mut eq = FftEq::new(512, 44100.0);
        eq.set_flat_gain(0.0);

        // All gains should be 1.0 (0 dB)
        for &gain in &eq.gain_curve {
            assert!((gain - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_fft_eq_with_targets() {
        let mut eq = FftEq::new(1024, 44100.0);
        eq.add_target_point(100.0, 6.0);
        eq.add_target_point(1000.0, 0.0);
        eq.add_target_point(10000.0, -6.0);
        eq.ensure_updated();

        // Check that gain curve was computed
        assert!(!eq.gain_curve.is_empty());

        // Low frequency should have higher gain
        assert!(eq.gain_curve[2] > eq.gain_curve[100]);
    }

    #[test]
    fn test_fft_eq_process() {
        let mut eq = FftEq::new(256, 44100.0);
        eq.set_channels(1);
        eq.set_flat_gain(0.0);

        // Process some samples
        let input: Vec<f32> = (0..512).map(|i| (i as f32 * 0.01).sin()).collect();
        let output = eq.process_buffer(&input);

        assert_eq!(input.len(), output.len());
    }

    #[test]
    fn test_fft_eq_stereo() {
        let mut eq = FftEq::new(256, 44100.0);
        eq.set_channels(2);

        // Interleaved stereo
        let input = vec![0.5f32, -0.5, 0.3, -0.3, 0.1, -0.1, 0.0, 0.0];
        let output = eq.process_buffer(&input);

        assert_eq!(input.len(), output.len());
    }

    #[test]
    fn test_fft_eq_response() {
        let mut eq = FftEq::new(1024, 44100.0);
        eq.add_target_point(1000.0, 6.0);
        eq.ensure_updated();

        let response = eq.get_response(100);
        assert_eq!(response.len(), 100);

        // At least some points should have positive gain
        let has_boost = response.iter().any(|p| p.magnitude_db > 0.0);
        assert!(has_boost);
    }
}
