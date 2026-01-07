//! Frequency response calculation for biquad filters

use num_complex::Complex64;
use std::f64::consts::PI;

use crate::biquad::BiquadCoeffs;

/// Result of frequency response calculation at a single frequency
#[derive(Debug, Clone, Copy)]
pub struct FrequencyPoint {
    pub frequency: f64,    // Hz
    pub magnitude_db: f64, // dB
    pub phase_rad: f64,    // radians
}

/// Calculate frequency response for a biquad filter
///
/// # Arguments
/// * `coeffs` - Biquad filter coefficients
/// * `sample_rate` - Sample rate in Hz
/// * `num_points` - Number of frequency points to calculate
/// * `log_scale` - Use logarithmic frequency spacing if true
///
/// # Returns
/// Vector of frequency response points from 20Hz to Nyquist
pub fn calculate_response(
    coeffs: &BiquadCoeffs,
    sample_rate: f64,
    num_points: usize,
    log_scale: bool,
) -> Vec<FrequencyPoint> {
    let nyquist = sample_rate / 2.0;
    let min_freq = 20.0_f64;
    let max_freq = nyquist.min(20000.0);

    let frequencies: Vec<f64> = if log_scale {
        // Logarithmic spacing (better for audio visualization)
        let log_min = min_freq.log10();
        let log_max = max_freq.log10();
        (0..num_points)
            .map(|i| {
                let t = i as f64 / (num_points - 1) as f64;
                10.0_f64.powf(log_min + t * (log_max - log_min))
            })
            .collect()
    } else {
        // Linear spacing
        (0..num_points)
            .map(|i| min_freq + (max_freq - min_freq) * i as f64 / (num_points - 1) as f64)
            .collect()
    };

    frequencies
        .into_iter()
        .map(|freq| calculate_point_single(coeffs, freq, sample_rate))
        .collect()
}

/// Calculate frequency response at a single frequency point
pub fn calculate_point_single(
    coeffs: &BiquadCoeffs,
    frequency: f64,
    sample_rate: f64,
) -> FrequencyPoint {
    // Normalized angular frequency
    let omega = 2.0 * PI * frequency / sample_rate;

    // z = e^(j*omega)
    let z = Complex64::new(0.0, omega).exp();
    let z_inv = z.inv(); // z^-1
    let z_inv2 = z_inv * z_inv; // z^-2

    // H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)
    let numerator = Complex64::new(coeffs.b0, 0.0)
        + Complex64::new(coeffs.b1, 0.0) * z_inv
        + Complex64::new(coeffs.b2, 0.0) * z_inv2;

    let denominator = Complex64::new(1.0, 0.0)
        + Complex64::new(coeffs.a1, 0.0) * z_inv
        + Complex64::new(coeffs.a2, 0.0) * z_inv2;

    let h = numerator / denominator;

    // Magnitude in dB
    let magnitude = h.norm();
    let magnitude_db = if magnitude > 1e-10 {
        20.0 * magnitude.log10()
    } else {
        -200.0 // Floor for very small values
    };

    // Phase in radians
    let phase_rad = h.arg();

    FrequencyPoint {
        frequency,
        magnitude_db,
        phase_rad,
    }
}
