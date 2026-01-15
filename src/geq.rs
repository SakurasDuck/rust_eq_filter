use crate::biquad::{BiquadCoeffs, FilterType};
use crate::frequency_response::{calculate_point_single, FrequencyPoint};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeqBand {
    pub filter_type: FilterType,
    pub frequency: f64,
    pub q: f64,
    pub gain_db: f64,
    pub enabled: bool,
}

impl Default for GeqBand {
    fn default() -> Self {
        Self {
            filter_type: FilterType::PeakingEQ,
            frequency: 1000.0,
            q: 1.414,
            gain_db: 0.0,
            enabled: true,
        }
    }
}

/// Biquad filter state for real-time processing
#[derive(Debug, Clone, Copy, Default)]
pub struct BiquadState {
    x1: f64, // x[n-1]
    x2: f64, // x[n-2]
    y1: f64, // y[n-1]
    y2: f64, // y[n-2]
}

impl BiquadState {
    /// Reset filter state to zero
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// Process a single sample through the biquad filter
    /// y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
    #[inline]
    pub fn process(&mut self, input: f64, coeffs: &BiquadCoeffs) -> f64 {
        let output = coeffs.b0 * input + coeffs.b1 * self.x1 + coeffs.b2 * self.x2
            - coeffs.a1 * self.y1
            - coeffs.a2 * self.y2;

        // Update delay line
        self.x2 = self.x1;
        self.x1 = input;
        self.y2 = self.y1;
        self.y1 = output;

        output
    }
}

/// Graphic Equalizer with real-time processing support
pub struct Geq {
    pub bands: Vec<GeqBand>,
    pub sample_rate: f64,
    /// Cached coefficients for each band
    coeffs: Vec<BiquadCoeffs>,
    /// Filter states for each band (per channel)
    states: Vec<Vec<BiquadState>>,
    /// Number of audio channels
    channels: usize,
    /// Whether coefficients need recalculation
    dirty: bool,
}

impl Default for Geq {
    fn default() -> Self {
        Self {
            bands: vec![],
            sample_rate: 44100.0,
            coeffs: vec![],
            states: vec![],
            channels: 2,
            dirty: true,
        }
    }
}

impl Geq {
    /// Create a new GEQ with specified number of bands
    pub fn new(num_bands: usize, sample_rate: f64) -> Self {
        let mut bands = Vec::with_capacity(num_bands);
        // Logarithmic frequency spacing from 31.5 Hz to 16 kHz
        let min_freq: f64 = 31.5;
        let max_freq: f64 = 16000.0;
        let log_min = min_freq.log10();
        let log_max = max_freq.log10();

        for i in 0..num_bands {
            let t = if num_bands > 1 {
                i as f64 / (num_bands - 1) as f64
            } else {
                0.5
            };
            let freq = 10.0_f64.powf(log_min + t * (log_max - log_min));

            bands.push(GeqBand {
                frequency: freq,
                ..Default::default()
            });
        }

        let mut geq = Self {
            bands,
            sample_rate,
            coeffs: vec![],
            states: vec![],
            channels: 2,
            dirty: true,
        };
        geq.update_coefficients();
        geq
    }

    /// Set number of audio channels and reset states
    pub fn set_channels(&mut self, channels: usize) {
        if self.channels != channels {
            self.channels = channels;
            self.reset_states();
        }
    }

    /// Update a band's gain and mark coefficients as dirty
    pub fn set_band_gain(&mut self, band_index: usize, gain_db: f64) {
        if let Some(band) = self.bands.get_mut(band_index) {
            band.gain_db = gain_db;
            self.dirty = true;
        }
    }

    /// Recalculate filter coefficients for all bands
    pub fn update_coefficients(&mut self) {
        self.coeffs.clear();
        for band in &self.bands {
            let coeffs = if band.enabled && band.gain_db.abs() > 0.001 {
                BiquadCoeffs::calculate(
                    band.filter_type,
                    band.frequency,
                    band.q,
                    band.gain_db,
                    self.sample_rate,
                )
            } else {
                // Passthrough: y = x
                BiquadCoeffs::default()
            };
            self.coeffs.push(coeffs);
        }
        self.reset_states();
        self.dirty = false;
    }

    /// Reset all filter states
    fn reset_states(&mut self) {
        self.states.clear();
        for _ in 0..self.bands.len() {
            self.states
                .push(vec![BiquadState::default(); self.channels]);
        }
    }

    /// Ensure coefficients are up to date
    fn ensure_updated(&mut self) {
        if self.dirty {
            self.update_coefficients();
        }
    }

    /// Process a single sample through all active bands
    /// Input and output are f32 for audio compatibility
    pub fn process_sample(&mut self, input: f32, channel: usize) -> f32 {
        self.ensure_updated();

        let mut sample = input as f64;

        for (i, coeffs) in self.coeffs.iter().enumerate() {
            // Skip passthrough filters
            if coeffs.b0 == 1.0
                && coeffs.b1 == 0.0
                && coeffs.b2 == 0.0
                && coeffs.a1 == 0.0
                && coeffs.a2 == 0.0
            {
                continue;
            }

            if let Some(state) = self.states.get_mut(i).and_then(|s| s.get_mut(channel)) {
                sample = state.process(sample, coeffs);
            }
        }

        sample as f32
    }

    /// Process a buffer of interleaved samples in-place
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

    /// Process a buffer and return a new processed buffer
    pub fn process_buffer(&mut self, input: &[f32]) -> Vec<f32> {
        let mut output = input.to_vec();
        self.process_buffer_inplace(&mut output);
        output
    }

    /// Calculate total response for all active bands (for visualization)
    pub fn calculate_response(&self, num_points: usize, log_scale: bool) -> Vec<FrequencyPoint> {
        let nyquist = self.sample_rate / 2.0;
        let min_freq = 20.0_f64;
        let max_freq = nyquist.min(20000.0);

        let frequencies: Vec<f64> = if log_scale {
            let log_min = min_freq.log10();
            let log_max = max_freq.log10();
            (0..num_points)
                .map(|i| {
                    let t = i as f64 / (num_points - 1) as f64;
                    10.0_f64.powf(log_min + t * (log_max - log_min))
                })
                .collect()
        } else {
            (0..num_points)
                .map(|i| min_freq + (max_freq - min_freq) * i as f64 / (num_points - 1) as f64)
                .collect()
        };

        frequencies
            .into_iter()
            .map(|freq| {
                let mut total_db = 0.0;
                let mut total_phase_rad = 0.0;

                for band in &self.bands {
                    if band.enabled && band.gain_db.abs() > 0.001 {
                        let coeffs = BiquadCoeffs::calculate(
                            band.filter_type,
                            band.frequency,
                            band.q,
                            band.gain_db,
                            self.sample_rate,
                        );
                        let point = calculate_point_single(&coeffs, freq, self.sample_rate);
                        total_db += point.magnitude_db;
                        total_phase_rad += point.phase_rad;
                    }
                }

                FrequencyPoint {
                    frequency: freq,
                    magnitude_db: total_db,
                    phase_rad: total_phase_rad,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_geq_init() {
        let geq = Geq::new(10, 44100.0);
        assert_eq!(geq.bands.len(), 10);
        // Check first and last freq roughly
        assert!((geq.bands[0].frequency - 31.5).abs() < 1.0);
        assert!((geq.bands[9].frequency - 16000.0).abs() < 1.0);
    }

    #[test]
    fn test_geq_response_flat() {
        let geq = Geq::new(5, 44100.0);
        // Default is 0 gain, so should be flat 0 dB
        let response = geq.calculate_response(10, false);
        for point in response {
            assert!(point.magnitude_db.abs() < 1e-5);
        }
    }

    #[test]
    fn test_biquad_state_process() {
        let mut state = BiquadState::default();
        // Passthrough filter: y = x
        let coeffs = BiquadCoeffs::default();

        let output = state.process(1.0, &coeffs);
        assert!((output - 1.0).abs() < 1e-10);

        let output2 = state.process(0.5, &coeffs);
        assert!((output2 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_geq_process_passthrough() {
        let mut geq = Geq::new(5, 44100.0);
        geq.set_channels(1);

        // With all gains at 0, should pass through unchanged
        let input = vec![0.0f32, 0.5, 1.0, -1.0, 0.25];
        let output = geq.process_buffer(&input);

        for (i, (&inp, &out)) in input.iter().zip(output.iter()).enumerate() {
            assert!(
                (inp - out).abs() < 1e-5,
                "Sample {} mismatch: input={}, output={}",
                i,
                inp,
                out
            );
        }
    }

    #[test]
    fn test_geq_process_with_gain() {
        let mut geq = Geq::new(5, 44100.0);
        geq.set_channels(1);

        // Set +6dB gain on middle band (1000 Hz)
        geq.set_band_gain(2, 6.0);
        geq.update_coefficients();

        // Process some samples - we just verify it doesn't crash
        // and produces different output than input
        let input: Vec<f32> = (0..100).map(|i| (i as f32 * 0.1).sin()).collect();
        let output = geq.process_buffer(&input);

        assert_eq!(input.len(), output.len());

        // At least some samples should be different
        let mut different = false;
        for (&inp, &out) in input.iter().zip(output.iter()) {
            if (inp - out).abs() > 1e-6 {
                different = true;
                break;
            }
        }
        assert!(
            different,
            "Output should differ from input when gain is applied"
        );
    }

    #[test]
    fn test_geq_stereo_processing() {
        let mut geq = Geq::new(3, 44100.0);
        geq.set_channels(2);
        geq.set_band_gain(1, 3.0); // +3dB on middle band

        // Interleaved stereo: L0, R0, L1, R1, ...
        let input = vec![0.5f32, -0.5, 0.3, -0.3, 0.1, -0.1];
        let output = geq.process_buffer(&input);

        assert_eq!(input.len(), output.len());

        // Left and right channels should be processed independently
        // but with same filter, so output should maintain stereo structure
    }

    #[test]
    fn test_geq_inplace_processing() {
        let mut geq = Geq::new(3, 44100.0);
        geq.set_channels(1);

        let mut buffer = vec![0.1f32, 0.2, 0.3, 0.4, 0.5];
        let original = buffer.clone();

        geq.process_buffer_inplace(&mut buffer);

        // With 0 gain, should be unchanged (passthrough)
        for (i, (&orig, &processed)) in original.iter().zip(buffer.iter()).enumerate() {
            assert!(
                (orig - processed).abs() < 1e-5,
                "Sample {} mismatch after inplace processing",
                i
            );
        }
    }
}
