//! Real-time audio player with EQ processing
//!
//! Supports MP3, FLAC, OGG, WAV formats via rodio.
//! Supports multiple EQ algorithms: Biquad, Spline+IIR, FIR, FFT.

use rodio::{Decoder, OutputStream, OutputStreamHandle, Sink, Source};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::app::EqAlgorithm;
use crate::biquad::{BiquadCoeffs, FilterType};
use crate::fft_eq::FftEq;
use crate::fir_eq::FirEq;
use crate::geq::{BiquadState, Geq};
use crate::spline_eq::SplineEq;

/// Shared EQ parameters for real-time updates
#[derive(Clone)]
pub struct EqParams {
    /// Band parameters: (frequency, q, gain_db)
    pub bands: Vec<(f64, f64, f64)>,
    /// Sample rate
    pub sample_rate: f64,
    /// Whether EQ is enabled
    pub enabled: bool,
    /// Which algorithm to use
    pub algorithm: EqAlgorithm,
}

impl Default for EqParams {
    fn default() -> Self {
        Self {
            bands: vec![],
            sample_rate: 44100.0,
            enabled: true,
            algorithm: EqAlgorithm::Biquad,
        }
    }
}

impl EqParams {
    /// Create from Geq
    #[allow(dead_code)]
    pub fn from_geq(geq: &Geq, algorithm: EqAlgorithm) -> Self {
        Self {
            bands: geq
                .bands
                .iter()
                .filter(|b| b.enabled)
                .map(|b| (b.frequency, b.q, b.gain_db))
                .collect(),
            sample_rate: geq.sample_rate,
            enabled: true,
            algorithm,
        }
    }
}

/// EQ processor that implements rodio::Source
/// Now supports multiple algorithms: Biquad, Spline+IIR, FIR, FFT
pub struct EqSource<S: Source<Item = f32>> {
    inner: S,
    params: Arc<Mutex<EqParams>>,
    // Biquad/SplineIir state
    biquad_states: Vec<BiquadState>,
    biquad_coeffs: Vec<BiquadCoeffs>,
    spline_eq: Option<SplineEq>,
    // FIR state
    fir_eq: Option<FirEq>,
    // FFT state
    fft_eq: Option<FftEq>,
    fft_input_buffer: Vec<Vec<f64>>,
    fft_output_buffer: Vec<Vec<f64>>,
    fft_scratch_buffer: Vec<Vec<f64>>,
    fft_hop_counters: Vec<usize>,
    // Common
    channels: u16,
    current_channel: u16,
    current_algorithm: EqAlgorithm,
}

impl<S: Source<Item = f32>> EqSource<S> {
    pub fn new(source: S, params: Arc<Mutex<EqParams>>) -> Self {
        let channels = source.channels();
        let sample_rate = source.sample_rate() as f64;

        // Initialize FIR and FFT processors (256 taps = ~6ms latency at 44.1kHz)
        let mut fir_eq = Some(FirEq::new(256, sample_rate));
        if let Some(ref mut fir) = fir_eq {
            fir.set_channels(channels as usize);
        }

        let fft_size = 2048;
        let mut fft_eq = Some(FftEq::new(fft_size, sample_rate));
        if let Some(ref mut fft) = fft_eq {
            fft.set_channels(channels as usize);
        }

        Self {
            inner: source,
            params,
            biquad_states: vec![],
            biquad_coeffs: vec![],
            spline_eq: Some(SplineEq::new(sample_rate)),
            fir_eq,
            fft_eq,
            // Pre-fill input with zeros so we have a full history buffer right away
            fft_input_buffer: vec![vec![0.0; fft_size]; channels as usize],
            // Output buffer needs to be zeroed
            fft_output_buffer: vec![vec![0.0; fft_size]; channels as usize],
            fft_scratch_buffer: vec![vec![0.0; fft_size]; channels as usize],
            fft_hop_counters: vec![0; channels as usize],
            channels,
            current_channel: 0,
            current_algorithm: EqAlgorithm::Biquad,
        }
    }

    fn update_coefficients(&mut self) {
        let params = self.params.lock().unwrap();
        let algorithm = params.algorithm;
        let sample_rate = params.sample_rate;

        // Collect active bands
        let active_bands: Vec<_> = params
            .bands
            .iter()
            .filter(|(_, _, g)| g.abs() > 0.01)
            .cloned()
            .collect();

        drop(params); // Release lock early

        // Track if algorithm changed
        if algorithm != self.current_algorithm {
            self.current_algorithm = algorithm;
            // Reset states on algorithm change
            self.biquad_states.clear();

            // Clear FFT buffers on switch
            if algorithm == EqAlgorithm::Fft {
                for buf in &mut self.fft_input_buffer {
                    for x in buf.iter_mut() {
                        *x = 0.0;
                    }
                }
                for buf in &mut self.fft_output_buffer {
                    for x in buf.iter_mut() {
                        *x = 0.0;
                    }
                }
                for x in self.fft_hop_counters.iter_mut() {
                    *x = 0;
                }
            }
        }

        match algorithm {
            EqAlgorithm::Biquad => {
                // Calculate Biquad coefficients
                let states_per_band = self.channels as usize;
                let needed_states = active_bands.len() * states_per_band;

                if self.biquad_states.len() != needed_states {
                    self.biquad_states
                        .resize(needed_states, BiquadState::default());
                }

                self.biquad_coeffs.clear();
                for (freq, q, gain_db) in &active_bands {
                    let coeffs = BiquadCoeffs::calculate(
                        FilterType::PeakingEQ,
                        *freq,
                        *q,
                        *gain_db,
                        sample_rate,
                    );
                    self.biquad_coeffs.push(coeffs);
                }
            }
            EqAlgorithm::SplineIir => {
                if let Some(ref mut spline) = self.spline_eq {
                    use crate::spline_eq::ControlPoint;
                    spline.set_channels(self.channels as usize);
                    // Use set_points to replace all points
                    let points: Vec<ControlPoint> = active_bands
                        .iter()
                        .map(|(freq, _, gain_db)| ControlPoint::new(*freq, *gain_db))
                        .collect();
                    spline.set_points(points);
                    spline.fit_curve();
                }
            }
            EqAlgorithm::Fir => {
                // Update FIR target points - the FirEq will only redesign if dirty
                if let Some(ref mut fir) = self.fir_eq {
                    // Build new target points
                    let new_points: Vec<(f64, f64)> = active_bands
                        .iter()
                        .map(|(freq, _, gain_db)| (*freq, *gain_db))
                        .collect();

                    // Only update if points changed
                    let current_points: Vec<(f64, f64)> = fir
                        .target_response
                        .iter()
                        .map(|p| (p.frequency, p.gain_db))
                        .collect();

                    if new_points != current_points {
                        fir.clear_target_points();
                        for (freq, gain_db) in &new_points {
                            fir.add_target_point(*freq, *gain_db);
                        }
                        // design_filter will be called lazily by ensure_updated in process_sample
                    }
                }
            }
            EqAlgorithm::Fft => {
                // Update FFT target points
                if let Some(ref mut fft) = self.fft_eq {
                    fft.clear_target_points();
                    for (freq, _q, gain_db) in &active_bands {
                        fft.add_target_point(*freq, *gain_db);
                    }
                }
            }
        }
    }

    fn process_sample(&mut self, sample: f32, channel: u16) -> f32 {
        match self.current_algorithm {
            EqAlgorithm::Biquad => self.process_biquad(sample, channel),
            EqAlgorithm::SplineIir => self.process_spline(sample, channel),
            EqAlgorithm::Fir => self.process_fir(sample, channel),
            EqAlgorithm::Fft => self.process_fft(sample, channel),
        }
    }

    fn process_biquad(&mut self, sample: f32, channel: u16) -> f32 {
        if self.biquad_coeffs.is_empty() {
            return sample;
        }

        let mut output = sample as f64;

        for (i, coeffs) in self.biquad_coeffs.iter().enumerate() {
            let state_idx = i * self.channels as usize + channel as usize;
            if let Some(state) = self.biquad_states.get_mut(state_idx) {
                output = state.process(output, coeffs);
            }
        }

        // Soft clip
        (output.clamp(-1.5, 1.5) * 0.9) as f32
    }

    fn process_spline(&mut self, sample: f32, channel: u16) -> f32 {
        if let Some(ref mut spline) = self.spline_eq {
            let output = spline.process_sample(sample, channel as usize);
            (output.clamp(-1.5, 1.5) * 0.9) as f32
        } else {
            sample
        }
    }

    #[allow(unused_variables)]
    fn process_fir(&mut self, sample: f32, channel: u16) -> f32 {
        if let Some(ref mut fir) = self.fir_eq {
            let output = fir.process_sample(sample, channel as usize);
            (output.clamp(-1.5, 1.5) * 0.9) as f32
        } else {
            sample
        }
    }

    #[allow(unused_variables)]
    fn process_fft(&mut self, sample: f32, channel: u16) -> f32 {
        let channel_idx = channel as usize;

        if let Some(ref mut fft) = self.fft_eq {
            let fft_size = fft.fft_size;
            let hop_size = fft.hop_size;

            // 1. Input Buffer Management
            let input_buf = &mut self.fft_input_buffer[channel_idx];
            // Shift history
            input_buf.copy_within(1.., 0);
            input_buf[fft_size - 1] = sample as f64;

            // 2. Overlap-Add Processing
            self.fft_hop_counters[channel_idx] += 1;

            let output_buf = &mut self.fft_output_buffer[channel_idx];

            if self.fft_hop_counters[channel_idx] >= hop_size {
                // Process valid block
                // Use scratch buffer to avoid allocation
                let block_output = &mut self.fft_scratch_buffer[channel_idx];

                fft.process_valid_block(input_buf, block_output);

                // Accumulate (Overlap-Add)
                // Assuming synthesis windowing handles reconstruction perfectly (sum to 1)
                // But typically STFT requires scaling by (N / hop) if not handled in window normalization
                // FftEq::process_block_static uses 1/N norm.
                // If using Hanning windows with 50% overlap, sum is uniform.
                // We simply add.
                for i in 0..fft_size {
                    output_buf[i] += block_output[i];
                }

                self.fft_hop_counters[channel_idx] = 0;
            }

            // 3. Output
            let out_sample = output_buf[0];
            output_buf.copy_within(1.., 0);
            output_buf[fft_size - 1] = 0.0; // Clear entering sample

            (out_sample.clamp(-1.5, 1.5) * 0.9) as f32
        } else {
            sample
        }
    }
}

impl<S: Source<Item = f32>> Iterator for EqSource<S> {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        // Periodically update coefficients (every frame start)
        if self.current_channel == 0 {
            self.update_coefficients();
        }

        let sample = self.inner.next()?;

        let params = self.params.lock().unwrap();
        let enabled = params.enabled;
        drop(params);

        let has_active_eq = match self.current_algorithm {
            EqAlgorithm::Biquad | EqAlgorithm::SplineIir => !self.biquad_coeffs.is_empty(),
            EqAlgorithm::Fir => self.fir_eq.is_some(),
            EqAlgorithm::Fft => self.fft_eq.is_some(),
        };

        let output = if enabled && has_active_eq {
            self.process_sample(sample, self.current_channel)
        } else {
            sample
        };

        self.current_channel = (self.current_channel + 1) % self.channels;
        Some(output)
    }
}

impl<S: Source<Item = f32>> Source for EqSource<S> {
    fn current_frame_len(&self) -> Option<usize> {
        self.inner.current_frame_len()
    }

    fn channels(&self) -> u16 {
        self.inner.channels()
    }

    fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    fn total_duration(&self) -> Option<Duration> {
        self.inner.total_duration()
    }
}

/// Test tone generator (white noise)
pub struct NoiseSource {
    sample_rate: u32,
    channels: u16,
    rng_state: u64,
}

impl NoiseSource {
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
            rng_state: 12345,
        }
    }

    fn next_random(&mut self) -> f32 {
        // Simple LCG random
        self.rng_state = self
            .rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
        let value = ((self.rng_state >> 33) as i32) as f32 / (i32::MAX as f32);
        value * 0.3 // Reduce volume
    }
}

impl Iterator for NoiseSource {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.next_random())
    }
}

impl Source for NoiseSource {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        None // Infinite
    }
}

/// Sweep tone generator (sine sweep from 20Hz to 20kHz)
pub struct SweepSource {
    sample_rate: u32,
    channels: u16,
    phase: f64,
    frequency: f64,
    sweep_rate: f64,
    current_sample: u64,
}

impl SweepSource {
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
            phase: 0.0,
            frequency: 20.0,
            sweep_rate: 0.0001, // Slow sweep
            current_sample: 0,
        }
    }
}

impl Iterator for SweepSource {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let sample = (self.phase * std::f64::consts::TAU).sin() as f32 * 0.5;

        self.phase += self.frequency / self.sample_rate as f64;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        // Logarithmic sweep
        self.frequency *= 1.0 + self.sweep_rate;
        if self.frequency > 20000.0 {
            self.frequency = 20.0;
        }

        self.current_sample += 1;
        Some(sample)
    }
}

impl Source for SweepSource {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

/// Audio player state
pub enum PlaybackState {
    Stopped,
    Playing,
    Paused,
}

/// Audio player with real-time EQ
pub struct AudioPlayer {
    _stream: OutputStream,
    stream_handle: OutputStreamHandle,
    sink: Option<Sink>,
    pub eq_params: Arc<Mutex<EqParams>>,
    pub state: PlaybackState,
    pub current_file: Option<PathBuf>,
    pub volume: f32,
}

impl AudioPlayer {
    /// Create a new audio player
    pub fn new() -> Result<Self, String> {
        let (stream, stream_handle) = OutputStream::try_default()
            .map_err(|e| format!("Failed to open audio output: {}", e))?;

        Ok(Self {
            _stream: stream,
            stream_handle,
            sink: None,
            eq_params: Arc::new(Mutex::new(EqParams::default())),
            state: PlaybackState::Stopped,
            current_file: None,
            volume: 0.5,
        })
    }

    /// Load and play an audio file
    pub fn play_file(&mut self, path: &PathBuf) -> Result<(), String> {
        self.stop();

        let file = File::open(path).map_err(|e| format!("Failed to open file: {}", e))?;

        let reader = BufReader::new(file);
        let source = Decoder::new(reader).map_err(|e| format!("Failed to decode audio: {}", e))?;

        // Update sample rate in params
        {
            let mut params = self.eq_params.lock().unwrap();
            params.sample_rate = source.sample_rate() as f64;
        }

        // Wrap with EQ processor
        let eq_source = EqSource::new(source.convert_samples::<f32>(), Arc::clone(&self.eq_params));

        let sink = Sink::try_new(&self.stream_handle)
            .map_err(|e| format!("Failed to create sink: {}", e))?;

        sink.set_volume(self.volume);
        sink.append(eq_source);

        self.sink = Some(sink);
        self.state = PlaybackState::Playing;
        self.current_file = Some(path.clone());

        Ok(())
    }

    /// Play white noise test tone
    pub fn play_noise(&mut self) {
        self.stop();

        let noise = NoiseSource::new(44100, 2);
        let eq_source = EqSource::new(noise, Arc::clone(&self.eq_params));

        if let Ok(sink) = Sink::try_new(&self.stream_handle) {
            sink.set_volume(self.volume);
            sink.append(eq_source);
            self.sink = Some(sink);
            self.state = PlaybackState::Playing;
            self.current_file = None;
        }
    }

    /// Play sweep tone
    pub fn play_sweep(&mut self) {
        self.stop();

        let sweep = SweepSource::new(44100, 2);
        let eq_source = EqSource::new(sweep, Arc::clone(&self.eq_params));

        if let Ok(sink) = Sink::try_new(&self.stream_handle) {
            sink.set_volume(self.volume);
            sink.append(eq_source);
            self.sink = Some(sink);
            self.state = PlaybackState::Playing;
            self.current_file = None;
        }
    }

    /// Pause playback
    pub fn pause(&mut self) {
        if let Some(sink) = &self.sink {
            sink.pause();
            self.state = PlaybackState::Paused;
        }
    }

    /// Resume playback
    pub fn resume(&mut self) {
        if let Some(sink) = &self.sink {
            sink.play();
            self.state = PlaybackState::Playing;
        }
    }

    /// Stop playback
    pub fn stop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
        self.state = PlaybackState::Stopped;
    }

    /// Set volume (0.0 to 1.0)
    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
        if let Some(sink) = &self.sink {
            sink.set_volume(self.volume);
        }
    }

    /// Update EQ parameters from Geq
    pub fn update_eq_from_geq(&self, geq: &Geq, algorithm: EqAlgorithm) {
        let mut params = self.eq_params.lock().unwrap();
        params.bands = geq
            .bands
            .iter()
            .filter(|b| b.enabled)
            .map(|b| (b.frequency, b.q, b.gain_db))
            .collect();
        params.sample_rate = geq.sample_rate;
        params.algorithm = algorithm;
    }

    /// Update EQ parameters from single filter
    pub fn update_eq_single(
        &self,
        freq: f64,
        q: f64,
        gain_db: f64,
        sample_rate: f64,
        algorithm: EqAlgorithm,
    ) {
        let mut params = self.eq_params.lock().unwrap();
        params.bands = vec![(freq, q, gain_db)];
        params.sample_rate = sample_rate;
        params.algorithm = algorithm;
    }

    /// Enable/disable EQ
    pub fn set_eq_enabled(&self, enabled: bool) {
        let mut params = self.eq_params.lock().unwrap();
        params.enabled = enabled;
    }

    /// Check if currently playing
    pub fn is_playing(&self) -> bool {
        matches!(self.state, PlaybackState::Playing)
    }

    /// Check if playback finished
    pub fn is_finished(&self) -> bool {
        if let Some(sink) = &self.sink {
            sink.empty()
        } else {
            true
        }
    }
}

impl Default for AudioPlayer {
    fn default() -> Self {
        Self::new().unwrap_or_else(|_| {
            // Fallback with dummy values - will fail on play
            panic!("Failed to initialize audio output")
        })
    }
}
