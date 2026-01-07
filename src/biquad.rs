//! Biquad filter coefficient calculation
//! Based on RBJ Audio EQ Cookbook formulas

use std::f64::consts::PI;

/// Supported filter types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
    PeakingEQ,
    LowShelf,
    HighShelf,
}

impl FilterType {
    pub const ALL: [FilterType; 7] = [
        FilterType::Lowpass,
        FilterType::Highpass,
        FilterType::Bandpass,
        FilterType::Notch,
        FilterType::PeakingEQ,
        FilterType::LowShelf,
        FilterType::HighShelf,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            FilterType::Lowpass => "Lowpass",
            FilterType::Highpass => "Highpass",
            FilterType::Bandpass => "Bandpass",
            FilterType::Notch => "Notch",
            FilterType::PeakingEQ => "Peaking EQ",
            FilterType::LowShelf => "Low Shelf",
            FilterType::HighShelf => "High Shelf",
        }
    }
}

/// Biquad filter coefficients (a0 normalized to 1)
#[derive(Debug, Clone, Copy)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Default for BiquadCoeffs {
    fn default() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }
}

impl BiquadCoeffs {
    /// Calculate biquad coefficients using RBJ Audio EQ Cookbook formulas
    ///
    /// # Arguments
    /// * `filter_type` - Type of filter
    /// * `fc` - Cutoff/center frequency in Hz
    /// * `q` - Quality factor (0.1 to 20)
    /// * `gain_db` - Gain in dB (for peaking/shelf filters)
    /// * `sample_rate` - Sample rate in Hz
    pub fn calculate(
        filter_type: FilterType,
        fc: f64,
        q: f64,
        gain_db: f64,
        sample_rate: f64,
    ) -> Self {
        // Clamp frequency to valid range
        let fc = fc.clamp(1.0, sample_rate / 2.0 - 1.0);
        let q = q.clamp(0.1, 20.0);

        let omega = 2.0 * PI * fc / sample_rate;
        let sin_omega = omega.sin();
        let cos_omega = omega.cos();
        let alpha = sin_omega / (2.0 * q);

        // For shelf and peaking filters
        let a = 10.0_f64.powf(gain_db / 40.0); // sqrt(10^(dB/20))
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let (b0, b1, b2, a0, a1, a2) = match filter_type {
            FilterType::Lowpass => {
                let b1 = 1.0 - cos_omega;
                let b0 = b1 / 2.0;
                let b2 = b0;
                let a0 = 1.0 + alpha;
                let a1 = -2.0 * cos_omega;
                let a2 = 1.0 - alpha;
                (b0, b1, b2, a0, a1, a2)
            }
            FilterType::Highpass => {
                let b1 = -(1.0 + cos_omega);
                let b0 = (1.0 + cos_omega) / 2.0;
                let b2 = b0;
                let a0 = 1.0 + alpha;
                let a1 = -2.0 * cos_omega;
                let a2 = 1.0 - alpha;
                (b0, b1, b2, a0, a1, a2)
            }
            FilterType::Bandpass => {
                let b0 = alpha;
                let b1 = 0.0;
                let b2 = -alpha;
                let a0 = 1.0 + alpha;
                let a1 = -2.0 * cos_omega;
                let a2 = 1.0 - alpha;
                (b0, b1, b2, a0, a1, a2)
            }
            FilterType::Notch => {
                let b0 = 1.0;
                let b1 = -2.0 * cos_omega;
                let b2 = 1.0;
                let a0 = 1.0 + alpha;
                let a1 = -2.0 * cos_omega;
                let a2 = 1.0 - alpha;
                (b0, b1, b2, a0, a1, a2)
            }
            FilterType::PeakingEQ => {
                let b0 = 1.0 + alpha * a;
                let b1 = -2.0 * cos_omega;
                let b2 = 1.0 - alpha * a;
                let a0 = 1.0 + alpha / a;
                let a1 = -2.0 * cos_omega;
                let a2 = 1.0 - alpha / a;
                (b0, b1, b2, a0, a1, a2)
            }
            FilterType::LowShelf => {
                let b0 = a * ((a + 1.0) - (a - 1.0) * cos_omega + two_sqrt_a_alpha);
                let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_omega);
                let b2 = a * ((a + 1.0) - (a - 1.0) * cos_omega - two_sqrt_a_alpha);
                let a0 = (a + 1.0) + (a - 1.0) * cos_omega + two_sqrt_a_alpha;
                let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_omega);
                let a2 = (a + 1.0) + (a - 1.0) * cos_omega - two_sqrt_a_alpha;
                (b0, b1, b2, a0, a1, a2)
            }
            FilterType::HighShelf => {
                let b0 = a * ((a + 1.0) + (a - 1.0) * cos_omega + two_sqrt_a_alpha);
                let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_omega);
                let b2 = a * ((a + 1.0) + (a - 1.0) * cos_omega - two_sqrt_a_alpha);
                let a0 = (a + 1.0) - (a - 1.0) * cos_omega + two_sqrt_a_alpha;
                let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_omega);
                let a2 = (a + 1.0) - (a - 1.0) * cos_omega - two_sqrt_a_alpha;
                (b0, b1, b2, a0, a1, a2)
            }
        };

        // Normalize by a0
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }
    pub fn to_cram(&self, shift: u8) -> [i32; 5] {
        let fix = |v: f64| fix24(v, shift);

        // Spec Mapping:
        // C[0] = a2 (RBJ b2)
        // C[1] = a1 (RBJ b1)
        // C[2] = -b2 (RBJ -a2)
        // C[3] = -b1 (RBJ -a1)
        // C[4] = a0 (RBJ b0)

        [
            fix(self.b2),
            fix(self.b1),
            fix(-self.a2),
            fix(-self.a1),
            fix(self.b0),
        ]
    }
}

/// Convert float to 24-bit fixed point with specified shift
/// Range: [-2^shift, 2^shift)
fn fix24(value: f64, shift: u8) -> i32 {
    let scale = 2.0_f64.powi(23 - shift as i32);
    let scaled = value * scale;

    // Clamp to 24-bit signed range [-8388608, 8388607]
    let max = 8388607.0;
    let min = -8388608.0;

    scaled.round().clamp(min, max) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fix24_conversion() {
        // Shift 1: Range +/- 2.0. Scale = 2^22 = 4194304
        let shift = 1;

        assert_eq!(fix24(0.0, shift), 0);
        assert_eq!(fix24(1.0, shift), 4194304);
        assert_eq!(fix24(-1.0, shift), -4194304);
        assert_eq!(fix24(1.5, shift), 6291456); // 1.5 * 2^22

        // Saturation
        assert_eq!(fix24(2.0, shift), 8388607); // Max pos (saturated slightly below 2.0 strictly speaking if 2^23 was limit, but range is usually exclusive at top, here we clamp)
        assert_eq!(fix24(3.0, shift), 8388607);
        assert_eq!(fix24(-2.0, shift), -8388608);
        assert_eq!(fix24(-3.0, shift), -8388608);
    }

    #[test]
    fn test_to_cram_passthrough() {
        // Identity filter coeffs: b0=1, a0=1, others 0
        let coeffs = BiquadCoeffs {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };

        // Shift 1
        let cram = coeffs.to_cram(1);
        // Expect: [b2, b1, -a2, -a1, b0] -> [0, 0, 0, 0, 1.0]
        // 1.0 @ Shift 1 = 4194304
        assert_eq!(cram, [0, 0, 0, 0, 4194304]);
    }
}
