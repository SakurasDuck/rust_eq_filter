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

pub struct Geq {
    pub bands: Vec<GeqBand>,
    pub sample_rate: f64,
}

impl Default for Geq {
    fn default() -> Self {
        Self {
            bands: vec![],
            sample_rate: 44100.0,
        }
    }
}

impl Geq {
    pub fn new(num_bands: usize, sample_rate: f64) -> Self {
        let mut bands = Vec::with_capacity(num_bands);
        // Standard ISO 1/3 octave or similar spacing can be used,
        // but for a generic 1-15 band GEQ, we can just space them logarithmically.
        let min_freq: f64 = 31.5; // Hz
        let max_freq: f64 = 16000.0; // Hz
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

        Self { bands, sample_rate }
    }

    /// Calculate total response for all active bands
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
                    phase_rad: total_phase_rad, // Simplified phase summation (series cascade approximation)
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
}
