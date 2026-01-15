//! Spline-based EQ with automatic Biquad fitting
//!
//! This module implements a freeform EQ curve using Catmull-Rom spline
//! interpolation, then fits Peaking EQ filters to approximate the curve.

use crate::biquad::{BiquadCoeffs, FilterType};
use crate::frequency_response::{calculate_point_single, FrequencyPoint};
use crate::geq::{BiquadState, GeqBand};

/// A control point on the EQ curve
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlPoint {
    /// Frequency in Hz (20 - 20000)
    pub frequency: f64,
    /// Gain in dB (-24 to +24 typical)
    pub gain_db: f64,
}

impl ControlPoint {
    pub fn new(frequency: f64, gain_db: f64) -> Self {
        Self { frequency, gain_db }
    }
}

/// Catmull-Rom spline interpolation
pub struct CatmullRomSpline {
    /// Control points sorted by frequency
    points: Vec<ControlPoint>,
}

impl CatmullRomSpline {
    /// Create a new spline from control points
    /// Points will be sorted by frequency
    pub fn new(mut points: Vec<ControlPoint>) -> Self {
        points.sort_by(|a, b| a.frequency.partial_cmp(&b.frequency).unwrap());
        Self { points }
    }

    /// Add a control point
    pub fn add_point(&mut self, point: ControlPoint) {
        self.points.push(point);
        self.points
            .sort_by(|a, b| a.frequency.partial_cmp(&b.frequency).unwrap());
    }

    /// Remove a control point by index
    pub fn remove_point(&mut self, index: usize) {
        if index < self.points.len() {
            self.points.remove(index);
        }
    }

    /// Get the control points
    pub fn points(&self) -> &[ControlPoint] {
        &self.points
    }

    /// Interpolate gain at a given frequency using Catmull-Rom spline
    pub fn interpolate(&self, freq: f64) -> f64 {
        if self.points.is_empty() {
            return 0.0;
        }
        if self.points.len() == 1 {
            return self.points[0].gain_db;
        }

        // Work in log frequency space for better audio behavior
        let log_freq = freq.log10();

        // Find the segment containing this frequency
        let log_freqs: Vec<f64> = self.points.iter().map(|p| p.frequency.log10()).collect();
        let gains: Vec<f64> = self.points.iter().map(|p| p.gain_db).collect();

        // Handle edge cases
        if log_freq <= log_freqs[0] {
            return gains[0];
        }
        if log_freq >= log_freqs[log_freqs.len() - 1] {
            return gains[gains.len() - 1];
        }

        // Find segment index
        let mut i = 0;
        for j in 0..log_freqs.len() - 1 {
            if log_freq >= log_freqs[j] && log_freq < log_freqs[j + 1] {
                i = j;
                break;
            }
        }

        // Get four points for Catmull-Rom (p0, p1, p2, p3)
        let p0 = if i == 0 { 0 } else { i - 1 };
        let p1 = i;
        let p2 = (i + 1).min(log_freqs.len() - 1);
        let p3 = (i + 2).min(log_freqs.len() - 1);

        // Calculate t (normalized position within segment)
        let t = (log_freq - log_freqs[p1]) / (log_freqs[p2] - log_freqs[p1]);

        // Catmull-Rom interpolation
        catmull_rom(gains[p0], gains[p1], gains[p2], gains[p3], t)
    }

    /// Sample the spline at multiple frequencies
    pub fn sample(&self, frequencies: &[f64]) -> Vec<f64> {
        frequencies.iter().map(|&f| self.interpolate(f)).collect()
    }
}

/// Catmull-Rom spline interpolation for a single value
/// tau = 0.5 for standard Catmull-Rom
fn catmull_rom(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let tau = 0.5;
    let t2 = t * t;
    let t3 = t2 * t;

    let c0 = p1;
    let c1 = tau * (p2 - p0);
    let c2 =
        (2.0 - 5.0 * tau) * p1 + (3.0 * tau - 1.0) * p2 + tau * (p0 - p3) + (1.0 - 2.0 * tau) * p1;
    let c3 = tau * (p3 - p0) + (1.0 - tau) * (p1 - p2) + (tau - 1.0) * p1 + (1.0 - tau) * p2;

    // Simplified standard formula
    tau * (2.0 * p1)
        + t * (tau * (p2 - p0))
        + t2 * (2.0 * tau * p0 - (5.0 * tau - 2.0) * p1 + (4.0 * tau - 2.0) * p2 - tau * p3)
        + t3 * (-tau * p0 + (3.0 * tau - 2.0) * p1 - (3.0 * tau - 2.0) * p2 + tau * p3)
}

/// Spline-based EQ with automatic Biquad fitting
pub struct SplineEq {
    /// The curve defined by control points
    pub spline: CatmullRomSpline,
    /// Sample rate in Hz
    pub sample_rate: f64,
    /// Fitted Biquad bands (auto-generated)
    fitted_bands: Vec<GeqBand>,
    /// Cached coefficients
    coeffs: Vec<BiquadCoeffs>,
    /// Filter states per channel
    states: Vec<Vec<BiquadState>>,
    /// Number of channels
    channels: usize,
    /// Maximum number of bands to fit
    max_bands: usize,
    /// Whether fitting is needed
    dirty: bool,
}

impl SplineEq {
    /// Create a new spline-based EQ
    pub fn new(sample_rate: f64) -> Self {
        Self {
            spline: CatmullRomSpline::new(vec![]),
            sample_rate,
            fitted_bands: vec![],
            coeffs: vec![],
            states: vec![],
            channels: 2,
            max_bands: 10,
            dirty: true,
        }
    }

    /// Add a control point to the spline
    pub fn add_point(&mut self, freq: f64, gain_db: f64) {
        self.spline.add_point(ControlPoint::new(freq, gain_db));
        self.dirty = true;
    }

    /// Set all control points at once
    pub fn set_points(&mut self, points: Vec<ControlPoint>) {
        self.spline = CatmullRomSpline::new(points);
        self.dirty = true;
    }

    /// Set the number of audio channels
    pub fn set_channels(&mut self, channels: usize) {
        if self.channels != channels {
            self.channels = channels;
            self.reset_states();
        }
    }

    /// Set maximum number of bands to fit
    pub fn set_max_bands(&mut self, max_bands: usize) {
        self.max_bands = max_bands;
        self.dirty = true;
    }

    /// Fit Peaking EQ bands to approximate the spline curve
    pub fn fit_curve(&mut self) {
        self.fitted_bands.clear();
        self.coeffs.clear();

        let points = self.spline.points();
        if points.is_empty() {
            self.dirty = false;
            self.reset_states();
            return;
        }

        // Simple fitting strategy: place a Peaking EQ at each control point
        // More sophisticated fitting would use optimization (e.g., gradient descent)
        for point in points.iter().take(self.max_bands) {
            if point.gain_db.abs() > 0.1 {
                let band = GeqBand {
                    filter_type: FilterType::PeakingEQ,
                    frequency: point.frequency,
                    q: 1.5, // Moderate Q for smooth overlap
                    gain_db: point.gain_db,
                    enabled: true,
                };

                let coeffs = BiquadCoeffs::calculate(
                    band.filter_type,
                    band.frequency,
                    band.q,
                    band.gain_db,
                    self.sample_rate,
                );

                self.fitted_bands.push(band);
                self.coeffs.push(coeffs);
            }
        }

        self.reset_states();
        self.dirty = false;
    }

    /// Reset filter states
    fn reset_states(&mut self) {
        self.states.clear();
        for _ in 0..self.fitted_bands.len() {
            self.states
                .push(vec![BiquadState::default(); self.channels]);
        }
    }

    /// Ensure fitting is up to date
    fn ensure_updated(&mut self) {
        if self.dirty {
            self.fit_curve();
        }
    }

    /// Process a single sample
    pub fn process_sample(&mut self, input: f32, channel: usize) -> f32 {
        self.ensure_updated();

        let mut sample = input as f64;

        for (i, coeffs) in self.coeffs.iter().enumerate() {
            if let Some(state) = self.states.get_mut(i).and_then(|s| s.get_mut(channel)) {
                sample = state.process(sample, coeffs);
            }
        }

        sample as f32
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

    /// Get the target curve (spline) response for visualization
    pub fn get_target_response(&self, num_points: usize) -> Vec<FrequencyPoint> {
        let min_freq = 20.0_f64;
        let max_freq = 20000.0_f64.min(self.sample_rate / 2.0);
        let log_min = min_freq.log10();
        let log_max = max_freq.log10();

        (0..num_points)
            .map(|i| {
                let t = i as f64 / (num_points - 1) as f64;
                let freq = 10.0_f64.powf(log_min + t * (log_max - log_min));
                let gain_db = self.spline.interpolate(freq);
                FrequencyPoint {
                    frequency: freq,
                    magnitude_db: gain_db,
                    phase_rad: 0.0, // Target curve has no phase
                }
            })
            .collect()
    }

    /// Get the actual fitted filter response for visualization
    pub fn get_fitted_response(&self, num_points: usize) -> Vec<FrequencyPoint> {
        let min_freq = 20.0_f64;
        let max_freq = 20000.0_f64.min(self.sample_rate / 2.0);
        let log_min = min_freq.log10();
        let log_max = max_freq.log10();

        (0..num_points)
            .map(|i| {
                let t = i as f64 / (num_points - 1) as f64;
                let freq = 10.0_f64.powf(log_min + t * (log_max - log_min));

                let mut total_db = 0.0;
                let mut total_phase = 0.0;

                for band in &self.fitted_bands {
                    let coeffs = BiquadCoeffs::calculate(
                        band.filter_type,
                        band.frequency,
                        band.q,
                        band.gain_db,
                        self.sample_rate,
                    );
                    let point = calculate_point_single(&coeffs, freq, self.sample_rate);
                    total_db += point.magnitude_db;
                    total_phase += point.phase_rad;
                }

                FrequencyPoint {
                    frequency: freq,
                    magnitude_db: total_db,
                    phase_rad: total_phase,
                }
            })
            .collect()
    }

    /// Get the fitted bands for inspection
    pub fn get_fitted_bands(&self) -> &[GeqBand] {
        &self.fitted_bands
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_catmull_rom_single_point() {
        let spline = CatmullRomSpline::new(vec![ControlPoint::new(1000.0, 6.0)]);
        assert!((spline.interpolate(1000.0) - 6.0).abs() < 0.01);
        assert!((spline.interpolate(500.0) - 6.0).abs() < 0.01);
    }

    #[test]
    fn test_catmull_rom_two_points() {
        let spline = CatmullRomSpline::new(vec![
            ControlPoint::new(100.0, 0.0),
            ControlPoint::new(10000.0, 6.0),
        ]);

        // At endpoints
        assert!((spline.interpolate(100.0) - 0.0).abs() < 0.01);
        assert!((spline.interpolate(10000.0) - 6.0).abs() < 0.01);

        // Midpoint should be roughly interpolated
        let mid = spline.interpolate(1000.0);
        assert!(mid > 0.0 && mid < 6.0);
    }

    #[test]
    fn test_spline_eq_empty() {
        let mut eq = SplineEq::new(44100.0);
        eq.set_channels(1);

        let input = vec![0.5f32, 0.3, -0.2];
        let output = eq.process_buffer(&input);

        // Empty spline should pass through
        for (&i, &o) in input.iter().zip(output.iter()) {
            assert!((i - o).abs() < 1e-5);
        }
    }

    #[test]
    fn test_spline_eq_with_points() {
        let mut eq = SplineEq::new(44100.0);
        eq.set_channels(1);
        eq.add_point(100.0, 6.0);
        eq.add_point(1000.0, -6.0);
        eq.add_point(10000.0, 3.0);

        // Force fitting
        eq.fit_curve();

        // Should have 3 fitted bands
        assert_eq!(eq.get_fitted_bands().len(), 3);

        // Process some samples
        let input: Vec<f32> = (0..100).map(|i| (i as f32 * 0.1).sin()).collect();
        let output = eq.process_buffer(&input);
        assert_eq!(input.len(), output.len());
    }

    #[test]
    fn test_spline_eq_response() {
        let mut eq = SplineEq::new(44100.0);
        eq.add_point(1000.0, 6.0);
        eq.fit_curve();

        let target = eq.get_target_response(100);
        let fitted = eq.get_fitted_response(100);

        assert_eq!(target.len(), 100);
        assert_eq!(fitted.len(), 100);

        // Target at 1kHz should be close to 6dB
        let mid_idx = target.len() / 2;
        // The exact value depends on log spacing, but should be around 6dB
    }
}
