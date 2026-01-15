//! FIR-based Equalizer
//!
//! This module implements a FIR (Finite Impulse Response) filter-based equalizer.
//! FIR filters can achieve linear phase response, meaning no phase distortion.

use rustfft::{num_complex::Complex, FftPlanner};
use std::f64::consts::PI;

use crate::frequency_response::FrequencyPoint;

/// Target frequency-gain pair for FIR design
#[derive(Debug, Clone, Copy)]
pub struct TargetPoint {
    /// Frequency in Hz
    pub frequency: f64,
    /// Gain in dB
    pub gain_db: f64,
}

impl TargetPoint {
    pub fn new(frequency: f64, gain_db: f64) -> Self {
        Self { frequency, gain_db }
    }
}

/// FIR Equalizer using frequency sampling method
pub struct FirEq {
    /// FIR filter coefficients
    coeffs: Vec<f64>,
    /// Filter order (number of taps - 1)
    order: usize,
    /// Sample rate in Hz
    sample_rate: f64,
    /// Target frequency response points
    pub target_response: Vec<TargetPoint>,
    /// Delay line for filtering
    delay_line: Vec<f64>,
    /// Current position in delay line
    delay_pos: usize,
    /// Number of audio channels
    channels: usize,
    /// Delay lines per channel
    channel_delays: Vec<Vec<f64>>,
    /// Position per channel
    channel_pos: Vec<usize>,
    /// Whether coefficients need recalculation
    dirty: bool,
}

impl FirEq {
    /// Create a new FIR EQ with specified order
    /// Higher order = better frequency resolution but more latency
    pub fn new(order: usize, sample_rate: f64) -> Self {
        let order = order.max(16); // Minimum order
        let num_taps = order + 1;

        // Initialize with passthrough filter (delta function)
        let mut coeffs = vec![0.0; num_taps];
        coeffs[order / 2] = 1.0;

        Self {
            coeffs,
            order,
            sample_rate,
            target_response: vec![],
            delay_line: vec![0.0; num_taps],
            delay_pos: 0,
            channels: 1,
            channel_delays: vec![vec![0.0; num_taps]],
            channel_pos: vec![0],
            dirty: false, // Start with valid passthrough
        }
    }

    /// Set number of audio channels
    pub fn set_channels(&mut self, channels: usize) {
        if self.channels != channels {
            self.channels = channels;
            let num_taps = self.order + 1;
            self.channel_delays = vec![vec![0.0; num_taps]; channels];
            self.channel_pos = vec![0; channels];
        }
    }

    /// Set target frequency response
    pub fn set_target_response(&mut self, points: Vec<TargetPoint>) {
        self.target_response = points;
        self.dirty = true;
    }

    /// Add a target point
    pub fn add_target_point(&mut self, freq: f64, gain_db: f64) {
        self.target_response.push(TargetPoint::new(freq, gain_db));
        self.target_response
            .sort_by(|a, b| a.frequency.partial_cmp(&b.frequency).unwrap());
        self.dirty = true;
    }

    /// Clear all target points (reset to flat)
    pub fn clear_target_points(&mut self) {
        self.target_response.clear();
        self.dirty = true;
    }

    /// Get the filter latency in samples
    pub fn latency_samples(&self) -> usize {
        self.order / 2
    }

    /// Get the filter latency in seconds
    pub fn latency_seconds(&self) -> f64 {
        self.latency_samples() as f64 / self.sample_rate
    }

    /// Design FIR coefficients using frequency sampling method
    pub fn design_filter(&mut self) {
        let num_taps = self.order + 1;
        let _nyquist = self.sample_rate / 2.0;

        // If no target response, create flat response
        if self.target_response.is_empty() {
            self.coeffs = vec![0.0; num_taps];
            self.coeffs[self.order / 2] = 1.0; // Delta function = passthrough
            self.dirty = false;
            return;
        }

        // Create frequency domain representation
        // We need power-of-2 FFT size >= num_taps
        let fft_size = num_taps.next_power_of_two() * 2;
        let mut freq_response: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); fft_size];

        // Interpolate target response to FFT bins
        for i in 0..fft_size / 2 + 1 {
            let freq = i as f64 * self.sample_rate / fft_size as f64;
            let gain_db = self.interpolate_gain(freq);
            let gain_linear = 10.0_f64.powf(gain_db / 20.0);

            // Zero phase (linear phase FIR)
            freq_response[i] = Complex::new(gain_linear, 0.0);

            // Mirror for negative frequencies (except DC and Nyquist)
            if i > 0 && i < fft_size / 2 {
                freq_response[fft_size - i] = freq_response[i];
            }
        }

        // IFFT to get impulse response
        let mut planner = FftPlanner::new();
        let ifft = planner.plan_fft_inverse(fft_size);
        ifft.process(&mut freq_response);

        // Normalize by FFT size
        for c in freq_response.iter_mut() {
            *c /= fft_size as f64;
        }

        // Extract real part and apply window
        // Circular shift to center the impulse response
        let mut impulse: Vec<f64> = vec![0.0; num_taps];
        let half = num_taps / 2;

        for i in 0..num_taps {
            let src_idx = if i < half {
                fft_size - half + i
            } else {
                i - half
            };
            impulse[i] = freq_response[src_idx % fft_size].re;
        }

        // Apply Kaiser window
        let beta = 6.0; // Good balance between main lobe width and sidelobe level
        let window = kaiser_window(num_taps, beta);

        for i in 0..num_taps {
            impulse[i] *= window[i];
        }

        // Normalize for unity gain at DC
        // Normalize for unity gain at DC
        let sum: f64 = impulse.iter().sum();
        if sum.abs() > 1e-10 {
            for coeff in impulse.iter_mut() {
                *coeff /= sum;
            }
        }

        self.coeffs = impulse;
        self.dirty = false;
    }

    /// Interpolate gain at a given frequency from target points
    fn interpolate_gain(&self, freq: f64) -> f64 {
        if self.target_response.is_empty() {
            return 0.0;
        }
        if self.target_response.len() == 1 {
            return self.target_response[0].gain_db;
        }

        // Find surrounding points
        let mut lower_idx = 0;
        let mut upper_idx = self.target_response.len() - 1;

        for (i, point) in self.target_response.iter().enumerate() {
            if point.frequency <= freq {
                lower_idx = i;
            }
            if point.frequency >= freq && i < upper_idx {
                upper_idx = i;
                break;
            }
        }

        // Edge cases
        if freq <= self.target_response[0].frequency {
            return self.target_response[0].gain_db;
        }
        if freq >= self.target_response.last().unwrap().frequency {
            return self.target_response.last().unwrap().gain_db;
        }

        // Linear interpolation in log frequency space
        let lower = &self.target_response[lower_idx];
        let upper = &self.target_response[upper_idx];

        if lower_idx == upper_idx {
            return lower.gain_db;
        }

        let log_freq = freq.log10();
        let log_lower = lower.frequency.log10();
        let log_upper = upper.frequency.log10();

        let t = (log_freq - log_lower) / (log_upper - log_lower);
        lower.gain_db + t * (upper.gain_db - lower.gain_db)
    }

    /// Reset filter state
    pub fn reset_state(&mut self) {
        let num_taps = self.order + 1;
        self.delay_line = vec![0.0; num_taps];
        self.delay_pos = 0;
        self.channel_delays = vec![vec![0.0; num_taps]; self.channels];
        self.channel_pos = vec![0; self.channels];
    }

    /// Ensure filter is designed
    fn ensure_updated(&mut self) {
        if self.dirty {
            self.design_filter();
        }
    }

    /// Process a single sample using circular buffer
    pub fn process_sample(&mut self, input: f32, channel: usize) -> f32 {
        self.ensure_updated();

        let num_taps = self.coeffs.len();

        // Ensure we have delay line for this channel
        if channel >= self.channel_delays.len() {
            return input; // Fallback: passthrough
        }

        let delay = &mut self.channel_delays[channel];

        // Ensure delay line matches coefficient count
        if delay.len() != num_taps {
            *delay = vec![0.0; num_taps];
            self.channel_pos[channel] = 0;
        }

        let pos = &mut self.channel_pos[channel];

        // Insert new sample at current position (circular buffer)
        delay[*pos] = input as f64;

        // Convolve using circular buffer
        // h[0] * x[n], h[1] * x[n-1], h[2] * x[n-2], ...
        // x[n] is at delay[pos], x[n-1] is at delay[pos-1], etc.
        let mut output = 0.0;
        for i in 0..num_taps {
            // delay_idx goes backwards from pos for older samples
            let delay_idx = (*pos + num_taps - i) % num_taps;
            output += delay[delay_idx] * self.coeffs[i];
        }

        // Advance position for next sample
        *pos = (*pos + 1) % num_taps;

        output as f32
    }

    /// Process a buffer in-place
    pub fn process_buffer_inplace(&mut self, buffer: &mut [f32]) {
        self.ensure_updated();

        let frames = buffer.len() / self.channels;
        for frame in 0..frames {
            for ch in 0..self.channels {
                let idx = frame * self.channels + ch;
                buffer[idx] = self.process_sample(buffer[idx], ch);
            }
        }
    }

    /// Process a buffer and return new buffer
    pub fn process_buffer(&mut self, input: &[f32]) -> Vec<f32> {
        let mut output = input.to_vec();
        self.process_buffer_inplace(&mut output);
        output
    }

    /// Get the actual filter frequency response for visualization
    pub fn get_response(&self, num_points: usize) -> Vec<FrequencyPoint> {
        let min_freq = 20.0_f64;
        let max_freq = (self.sample_rate / 2.0).min(20000.0);
        let log_min = min_freq.log10();
        let log_max = max_freq.log10();

        (0..num_points)
            .map(|i| {
                let t = i as f64 / (num_points - 1) as f64;
                let freq = 10.0_f64.powf(log_min + t * (log_max - log_min));

                // Calculate frequency response at this frequency
                let omega = 2.0 * PI * freq / self.sample_rate;

                // H(e^jw) = sum(h[n] * e^(-jwn))
                let mut real = 0.0;
                let mut imag = 0.0;

                for (n, &h) in self.coeffs.iter().enumerate() {
                    let angle = omega * n as f64;
                    real += h * angle.cos();
                    imag -= h * angle.sin();
                }

                let magnitude = (real * real + imag * imag).sqrt();
                let magnitude_db = if magnitude > 1e-10 {
                    20.0 * magnitude.log10()
                } else {
                    -200.0
                };

                let phase_rad = imag.atan2(real);

                FrequencyPoint {
                    frequency: freq,
                    magnitude_db,
                    phase_rad,
                }
            })
            .collect()
    }

    /// Get the filter coefficients
    pub fn get_coefficients(&self) -> &[f64] {
        &self.coeffs
    }
}

/// Kaiser window function
fn kaiser_window(size: usize, beta: f64) -> Vec<f64> {
    let mut window = vec![0.0; size];
    let m = (size - 1) as f64;
    let i0_beta = bessel_i0(beta);

    for i in 0..size {
        let n = 2.0 * i as f64 / m - 1.0;
        let arg = beta * (1.0 - n * n).sqrt();
        window[i] = bessel_i0(arg) / i0_beta;
    }

    window
}

/// Modified Bessel function of the first kind, order 0
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let x2 = x * x / 4.0;

    for k in 1..50 {
        term *= x2 / (k * k) as f64;
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }

    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kaiser_window() {
        let window = kaiser_window(64, 6.0);
        assert_eq!(window.len(), 64);

        // Window should be symmetric
        for i in 0..32 {
            assert!((window[i] - window[63 - i]).abs() < 1e-10);
        }

        // Peak should be at center
        assert!(window[31] > window[0]);
        assert!(window[32] > window[0]);
    }

    #[test]
    fn test_bessel_i0() {
        // I0(0) = 1
        assert!((bessel_i0(0.0) - 1.0).abs() < 1e-10);

        // I0(1) ≈ 1.2661
        assert!((bessel_i0(1.0) - 1.2660658).abs() < 1e-5);
    }

    #[test]
    fn test_fir_eq_passthrough() {
        let mut eq = FirEq::new(64, 44100.0);
        eq.set_channels(1);
        // No target response = passthrough
        eq.design_filter();

        // Delta impulse response
        let mid = eq.order / 2;
        assert!((eq.coeffs[mid] - 1.0).abs() < 0.1);

        // Process some samples
        let input = vec![1.0f32, 0.0, 0.0, 0.0, 0.0];
        let output = eq.process_buffer(&input);
        assert_eq!(input.len(), output.len());
    }

    #[test]
    fn test_fir_eq_with_target() {
        let mut eq = FirEq::new(128, 44100.0);
        eq.set_channels(1);
        eq.add_target_point(100.0, 6.0);
        eq.add_target_point(1000.0, 0.0);
        eq.add_target_point(10000.0, -6.0);
        eq.design_filter();

        // Verify coefficients were computed
        assert!(!eq.coeffs.is_empty());

        // Get frequency response
        let response = eq.get_response(100);
        assert_eq!(response.len(), 100);
    }

    #[test]
    fn test_fir_eq_latency() {
        let eq = FirEq::new(256, 44100.0);

        assert_eq!(eq.latency_samples(), 128);
        assert!((eq.latency_seconds() - 128.0 / 44100.0).abs() < 1e-6);
    }

    #[test]
    fn test_fir_eq_stereo() {
        let mut eq = FirEq::new(64, 44100.0);
        eq.set_channels(2);
        eq.add_target_point(1000.0, 3.0);

        // Interleaved stereo
        let input = vec![0.5f32, -0.5, 0.3, -0.3, 0.1, -0.1];
        let output = eq.process_buffer(&input);

        assert_eq!(input.len(), output.len());
    }
}
