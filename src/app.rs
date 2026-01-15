//! GUI Application for IIR Filter Frequency Response Viewer

use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints, Points};

use crate::audio_player::AudioPlayer;
use crate::biquad::{BiquadCoeffs, FilterType};
use crate::fft_eq::FftEq;
use crate::fir_eq::FirEq;
use crate::frequency_response::{calculate_response, FrequencyPoint};
use crate::geq::Geq;
use crate::spline_eq::{ControlPoint, SplineEq};

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum AppMode {
    Single,
    Geq,
}

/// EQ Algorithm type for real-time processing
#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum EqAlgorithm {
    /// Cascaded Biquad filters (lowest latency)
    Biquad,
    /// Spline curve + auto-fit IIR (smooth curve)
    SplineIir,
    /// FIR filter (linear phase, higher latency)
    Fir,
    /// FFT-based (highest flexibility, highest latency)
    Fft,
}

impl EqAlgorithm {
    pub const ALL: [EqAlgorithm; 4] = [
        EqAlgorithm::Biquad,
        EqAlgorithm::SplineIir,
        EqAlgorithm::Fir,
        EqAlgorithm::Fft,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            EqAlgorithm::Biquad => "Biquad (IIR)",
            EqAlgorithm::SplineIir => "Spline+IIR",
            EqAlgorithm::Fir => "FIR (Linear Phase)",
            EqAlgorithm::Fft => "FFT-based",
        }
    }

    pub fn latency_hint(&self) -> &'static str {
        match self {
            EqAlgorithm::Biquad => "~0ms",
            EqAlgorithm::SplineIir => "~0ms",
            EqAlgorithm::Fir => "~6ms",
            EqAlgorithm::Fft => "~46ms",
        }
    }
}

/// Main application state
pub struct FilterApp {
    mode: AppMode,

    // Single Filter State
    filter_type: FilterType,
    frequency: f64, // Hz (20-20000)
    q: f64,         // Quality factor (0.1-20)
    gain_db: f64,   // dB (-24 to +24)

    // GEQ State
    geq: Geq,
    selected_band_index: usize,
    eq_algorithm: EqAlgorithm,

    sample_rate: f64, // Hz
    show_phase: bool,
    // Cached response data
    response: Vec<FrequencyPoint>,
    needs_update: bool,
    // Drag state
    is_dragging: bool,

    // Audio Player
    audio_player: Option<AudioPlayer>,
    audio_error: Option<String>,
    eq_enabled: bool,
}

impl Default for FilterApp {
    fn default() -> Self {
        let sample_rate = 44100.0;
        let audio_player = AudioPlayer::new().ok();
        let audio_error = if audio_player.is_none() {
            Some("Audio output unavailable".to_string())
        } else {
            None
        };

        let mut app = Self {
            mode: AppMode::Single,
            filter_type: FilterType::PeakingEQ,
            frequency: 1000.0,
            q: 1.414,
            gain_db: 6.0,

            geq: Geq::new(8, sample_rate),
            selected_band_index: 0,
            eq_algorithm: EqAlgorithm::Biquad,

            sample_rate,
            show_phase: false,
            response: Vec::new(),
            needs_update: true,
            is_dragging: false,

            audio_player,
            audio_error,
            eq_enabled: true,
        };
        app.update_response();
        app
    }
}

impl FilterApp {
    fn update_response(&mut self) {
        if self.needs_update {
            match self.mode {
                AppMode::Single => {
                    let coeffs = BiquadCoeffs::calculate(
                        self.filter_type,
                        self.frequency,
                        self.q,
                        self.gain_db,
                        self.sample_rate,
                    );
                    self.response = calculate_response(&coeffs, self.sample_rate, 512, true);
                }
                AppMode::Geq => {
                    self.geq.sample_rate = self.sample_rate; // Ensure sample rate is synced

                    match self.eq_algorithm {
                        EqAlgorithm::Biquad => {
                            self.response = self.geq.calculate_response(512, true);
                        }
                        EqAlgorithm::SplineIir => {
                            let mut spline = SplineEq::new(self.sample_rate);
                            spline.set_channels(1);
                            let points: Vec<ControlPoint> = self
                                .geq
                                .bands
                                .iter()
                                .filter(|b| b.enabled)
                                .map(|b| ControlPoint::new(b.frequency, b.gain_db))
                                .collect();
                            spline.set_points(points);
                            spline.fit_curve();
                            self.response = spline.get_fitted_response(512);
                        }
                        EqAlgorithm::Fir => {
                            let mut fir = FirEq::new(4096, self.sample_rate);
                            fir.set_channels(1);
                            fir.clear_target_points();
                            for band in &self.geq.bands {
                                if band.enabled {
                                    fir.add_target_point(band.frequency, band.gain_db);
                                }
                            }
                            fir.design_filter();
                            self.response = fir.get_response(512);
                        }
                        EqAlgorithm::Fft => {
                            let mut fft = FftEq::new(4096, self.sample_rate);
                            for band in &self.geq.bands {
                                if band.enabled {
                                    fft.add_target_point(band.frequency, band.gain_db);
                                }
                            }
                            fft.ensure_updated();
                            self.response = fft.get_response(512);
                        }
                    }
                }
            }
            self.needs_update = false;
        }
    }

    fn render_controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Filter Parameters");
        ui.add_space(10.0);

        // Mode Selection
        ui.horizontal(|ui| {
            ui.label("Mode:");
            ui.radio_value(&mut self.mode, AppMode::Single, "Single Filter");
            ui.radio_value(&mut self.mode, AppMode::Geq, "GEQ 1-15Band");
        });

        if ui.button("Force Update").clicked() {
            self.needs_update = true;
        }

        ui.add_space(10.0);
        ui.separator();

        // Audio Player Controls
        ui.add_space(10.0);
        ui.heading("🎵 Audio Player");
        ui.add_space(5.0);

        if let Some(ref error) = self.audio_error {
            ui.colored_label(egui::Color32::RED, error);
        }

        if let Some(ref mut player) = self.audio_player {
            // Playback controls
            ui.horizontal(|ui| {
                if player.is_playing() {
                    if ui.button("⏸ Pause").clicked() {
                        player.pause();
                    }
                } else {
                    if ui.button("▶ Resume").clicked() {
                        player.resume();
                    }
                }
                if ui.button("⏹ Stop").clicked() {
                    player.stop();
                }
            });

            ui.add_space(5.0);

            // File loading
            if ui.button("📂 Load Audio File...").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Audio", &["mp3", "flac", "ogg", "wav", "m4a", "aac"])
                    .pick_file()
                {
                    if let Err(e) = player.play_file(&path) {
                        self.audio_error = Some(e);
                    } else {
                        self.audio_error = None;
                    }
                }
            }

            // Test tones
            ui.horizontal(|ui| {
                ui.label("Test:");
                if ui.button("🔊 Noise").clicked() {
                    player.play_noise();
                }
                if ui.button("📈 Sweep").clicked() {
                    player.play_sweep();
                }
            });

            ui.add_space(5.0);

            // Volume
            ui.horizontal(|ui| {
                ui.label("Volume:");
                let mut volume = player.volume;
                if ui
                    .add(egui::Slider::new(&mut volume, 0.0..=1.0).show_value(false))
                    .changed()
                {
                    player.set_volume(volume);
                }
            });

            // EQ Enable toggle
            ui.horizontal(|ui| {
                if ui.checkbox(&mut self.eq_enabled, "EQ Enabled").changed() {
                    player.set_eq_enabled(self.eq_enabled);
                }
            });

            // Current file display
            if let Some(ref path) = player.current_file {
                if let Some(name) = path.file_name() {
                    ui.label(format!("📄 {}", name.to_string_lossy()));
                }
            }
        } else {
            ui.colored_label(egui::Color32::GRAY, "Audio unavailable");
        }

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(10.0);

        match self.mode {
            AppMode::Single => self.render_single_controls(ui),
            AppMode::Geq => self.render_geq_controls(ui),
        }
    }

    fn render_single_controls(&mut self, ui: &mut egui::Ui) {
        // Filter type selection
        ui.horizontal(|ui| {
            ui.label("Type:");
            egui::ComboBox::from_id_salt("filter_type")
                .selected_text(self.filter_type.name())
                .show_ui(ui, |ui| {
                    for ft in FilterType::ALL {
                        if ui
                            .selectable_label(self.filter_type == ft, ft.name())
                            .clicked()
                        {
                            self.filter_type = ft;
                            self.needs_update = true;
                        }
                    }
                });
        });

        ui.add_space(8.0);

        // Frequency slider (logarithmic)
        ui.horizontal(|ui| {
            ui.label("Frequency:");
            let log_freq = self.frequency.log10();
            let mut new_log_freq = log_freq;
            if ui
                .add(
                    egui::Slider::new(&mut new_log_freq, 1.301..=4.301) // 20Hz to 20kHz
                        .text("Hz")
                        .custom_formatter(|v, _| format!("{:.0}", 10.0_f64.powf(v))),
                )
                .changed()
            {
                self.frequency = 10.0_f64.powf(new_log_freq);
                self.needs_update = true;
            }
        });

        ui.add_space(8.0);

        // Q factor slider
        ui.horizontal(|ui| {
            ui.label("Q Factor:");
            if ui
                .add(
                    egui::Slider::new(&mut self.q, 0.1..=20.0)
                        .logarithmic(true)
                        .text("Q"),
                )
                .changed()
            {
                self.needs_update = true;
            }
        });

        ui.add_space(8.0);

        // Gain slider (only for peaking/shelf filters)
        let needs_gain = matches!(
            self.filter_type,
            FilterType::PeakingEQ | FilterType::LowShelf | FilterType::HighShelf
        );
        ui.add_enabled_ui(needs_gain, |ui| {
            ui.horizontal(|ui| {
                ui.label("Gain:");
                if ui
                    .add(egui::Slider::new(&mut self.gain_db, -24.0..=24.0).text("dB"))
                    .changed()
                {
                    self.needs_update = true;
                }
            });
        });
    }

    fn render_geq_controls(&mut self, ui: &mut egui::Ui) {
        // Algorithm Selection
        ui.horizontal(|ui| {
            ui.label("Algorithm:");
            egui::ComboBox::from_id_salt("eq_algorithm")
                .selected_text(self.eq_algorithm.name())
                .show_ui(ui, |ui| {
                    for alg in EqAlgorithm::ALL {
                        let label = format!("{} ({})", alg.name(), alg.latency_hint());
                        if ui
                            .selectable_label(self.eq_algorithm == alg, label)
                            .clicked()
                        {
                            self.eq_algorithm = alg;
                            self.needs_update = true;
                        }
                    }
                });
        });
        ui.label(format!("⏱ Latency: {}", self.eq_algorithm.latency_hint()));

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(8.0);

        // Number of bands
        ui.horizontal(|ui| {
            ui.label("Number of bands:");
            let mut num_bands = self.geq.bands.len();
            if ui.add(egui::Slider::new(&mut num_bands, 1..=15)).changed() {
                // Resize logic
                if num_bands != self.geq.bands.len() {
                    self.geq = Geq::new(num_bands, self.sample_rate);
                    self.selected_band_index = 0;
                    self.needs_update = true;
                }
            }
        });

        ui.add_space(8.0);

        // Band Selector
        ui.horizontal(|ui| {
            ui.label("Edit Band:");
            for i in 0..self.geq.bands.len() {
                if ui
                    .selectable_label(self.selected_band_index == i, format!("{}", i + 1))
                    .clicked()
                {
                    self.selected_band_index = i;
                }
            }
        });

        ui.separator();

        if let Some(band) = self.geq.bands.get_mut(self.selected_band_index) {
            ui.label(format!("Band {} Parameters", self.selected_band_index + 1));
            ui.add_space(4.0);

            // Enabled Toggle
            if ui.checkbox(&mut band.enabled, "Enabled").changed() {
                self.needs_update = true;
            }

            // Type
            ui.horizontal(|ui| {
                ui.label("Type:");
                egui::ComboBox::from_id_salt("geq_band_type")
                    .selected_text(band.filter_type.name())
                    .show_ui(ui, |ui| {
                        for ft in FilterType::ALL {
                            if ui
                                .selectable_label(band.filter_type == ft, ft.name())
                                .clicked()
                            {
                                band.filter_type = ft;
                                self.needs_update = true;
                            }
                        }
                    });
            });

            // Frequency
            ui.horizontal(|ui| {
                ui.label("Frequency:");
                let log_freq = band.frequency.log10();
                let mut new_log_freq = log_freq;
                if ui
                    .add(
                        egui::Slider::new(&mut new_log_freq, 1.301..=4.301) // 20Hz to 20kHz
                            .text("Hz")
                            .custom_formatter(|v, _| format!("{:.0}", 10.0_f64.powf(v))),
                    )
                    .changed()
                {
                    band.frequency = 10.0_f64.powf(new_log_freq);
                    self.needs_update = true;
                }
            });

            // Q
            ui.horizontal(|ui| {
                ui.label("Q Factor:");
                if ui
                    .add(
                        egui::Slider::new(&mut band.q, 0.1..=20.0)
                            .logarithmic(true)
                            .text("Q"),
                    )
                    .changed()
                {
                    self.needs_update = true;
                }
            });

            // Gain
            ui.horizontal(|ui| {
                ui.label("Gain:");
                if ui
                    .add(egui::Slider::new(&mut band.gain_db, -24.0..=24.0).text("dB"))
                    .changed()
                {
                    self.needs_update = true;
                }
            });
        }
        ui.add_space(8.0);

        // Sample rate selection
        ui.horizontal(|ui| {
            ui.label("Sample Rate:");
            egui::ComboBox::from_id_salt("sample_rate")
                .selected_text(format!("{:.0} Hz", self.sample_rate))
                .show_ui(ui, |ui| {
                    for sr in [44100.0, 48000.0, 96000.0, 192000.0] {
                        if ui
                            .selectable_label(
                                (self.sample_rate - sr).abs() < 1.0,
                                format!("{:.0} Hz", sr),
                            )
                            .clicked()
                        {
                            self.sample_rate = sr;
                            self.needs_update = true;
                        }
                    }
                });
        });

        ui.add_space(8.0);

        // Phase display toggle
        ui.checkbox(&mut self.show_phase, "Show Phase Response");

        ui.add_space(16.0);
        ui.separator();
        ui.add_space(8.0);

        // Current values display
        ui.heading("Current Values");
        match self.mode {
            AppMode::Single => {
                ui.label(format!("Fc: {:.1} Hz", self.frequency));
                ui.label(format!("Q: {:.3}", self.q));
                let needs_gain = matches!(
                    self.filter_type,
                    FilterType::PeakingEQ | FilterType::LowShelf | FilterType::HighShelf
                );
                if needs_gain {
                    ui.label(format!("Gain: {:.1} dB", self.gain_db));
                }
            }
            AppMode::Geq => {
                ui.label(format!("Band: {}", self.selected_band_index + 1));
                if let Some(band) = self.geq.bands.get(self.selected_band_index) {
                    ui.label(format!("Fc: {:.1} Hz", band.frequency));
                    ui.label(format!("Q: {:.3}", band.q));
                    ui.label(format!("Gain: {:.1} dB", band.gain_db));
                }
            }
        }

        ui.add_space(16.0);
        ui.separator();
        ui.add_space(8.0);

        // Usage hint
        ui.label("💡 Drag on plot to adjust Fc/Gain");
    }

    fn format_freq(mark: egui_plot::GridMark) -> String {
        let freq = 10.0_f64.powf(mark.value);
        if freq >= 1000.0 {
            format!("{:.0}k", freq / 1000.0)
        } else {
            format!("{:.0}", freq)
        }
    }

    fn render_plot(&mut self, ui: &mut egui::Ui) {
        // Magnitude only (simplified for dragging)
        let magnitude_points: PlotPoints = self
            .response
            .iter()
            .map(|p| [p.frequency.log10(), p.magnitude_db])
            .collect();

        let magnitude_line = Line::new(magnitude_points)
            .name("Magnitude")
            .color(egui::Color32::from_rgb(100, 200, 255))
            .width(2.0);

        // Control point marker (shows current Fc/Gain position)
        let (current_freq, current_gain) = match self.mode {
            AppMode::Single => (self.frequency, self.gain_db),
            AppMode::Geq => {
                if let Some(band) = self.geq.bands.get(self.selected_band_index) {
                    (band.frequency, band.gain_db)
                } else {
                    (1000.0, 0.0)
                }
            }
        };

        let control_point = Points::new(vec![[current_freq.log10(), current_gain]])
            .name("Control")
            .color(egui::Color32::from_rgb(255, 100, 100))
            .radius(8.0);

        let _plot_response = Plot::new("frequency_response")
            .legend(egui_plot::Legend::default())
            .x_axis_label("Frequency (Hz)")
            .y_axis_label("Magnitude (dB)")
            .x_axis_formatter(|mark, _range| Self::format_freq(mark))
            .y_axis_formatter(|mark, _range| format!("{:.0} dB", mark.value))
            .include_x(1.301) // 20 Hz
            .include_x(4.301) // 20 kHz
            .include_y(-30.0)
            .include_y(30.0)
            .allow_drag(false) // Disable pan so we can use drag for parameter control
            .show(ui, |plot_ui| {
                plot_ui.line(magnitude_line);
                plot_ui.points(control_point);

                // Handle drag interaction
                if plot_ui.response().dragged() {
                    if let Some(pos) = plot_ui.pointer_coordinate() {
                        match self.mode {
                            AppMode::Single => {
                                // Update frequency from x position (log scale)
                                let new_freq = 10.0_f64.powf(pos.x).clamp(20.0, 20000.0);
                                self.frequency = new_freq;

                                let needs_gain = matches!(
                                    self.filter_type,
                                    FilterType::PeakingEQ
                                        | FilterType::LowShelf
                                        | FilterType::HighShelf
                                );
                                // Update gain from y position (only for applicable filters)
                                if needs_gain {
                                    self.gain_db = pos.y.clamp(-24.0, 24.0);
                                }
                                self.needs_update = true;
                                self.is_dragging = true;
                            }
                            AppMode::Geq => {
                                if let Some(band) = self.geq.bands.get_mut(self.selected_band_index)
                                {
                                    let new_freq = 10.0_f64.powf(pos.x).clamp(20.0, 20000.0);
                                    band.frequency = new_freq;
                                    band.gain_db = pos.y.clamp(-24.0, 24.0);
                                    self.needs_update = true;
                                    self.is_dragging = true;
                                }
                            }
                        }
                    }
                } else {
                    self.is_dragging = false;
                }

                // Also handle click to set position
                if plot_ui.response().clicked() {
                    if let Some(pos) = plot_ui.pointer_coordinate() {
                        match self.mode {
                            AppMode::Single => {
                                let new_freq = 10.0_f64.powf(pos.x).clamp(20.0, 20000.0);
                                self.frequency = new_freq;
                                let needs_gain = matches!(
                                    self.filter_type,
                                    FilterType::PeakingEQ
                                        | FilterType::LowShelf
                                        | FilterType::HighShelf
                                );
                                if needs_gain {
                                    self.gain_db = pos.y.clamp(-24.0, 24.0);
                                }
                                self.needs_update = true;
                            }
                            AppMode::Geq => {
                                if let Some(band) = self.geq.bands.get_mut(self.selected_band_index)
                                {
                                    let new_freq = 10.0_f64.powf(pos.x).clamp(20.0, 20000.0);
                                    band.frequency = new_freq;
                                    band.gain_db = pos.y.clamp(-24.0, 24.0);
                                    self.needs_update = true;
                                }
                            }
                        }
                    }
                }
            });

        // Show phase response below if enabled
        if self.show_phase {
            ui.add_space(10.0);

            let phase_points: PlotPoints = self
                .response
                .iter()
                .map(|p| [p.frequency.log10(), p.phase_rad.to_degrees()])
                .collect();

            let phase_line = Line::new(phase_points)
                .name("Phase")
                .color(egui::Color32::from_rgb(255, 150, 100))
                .width(2.0);

            Plot::new("phase_response")
                .legend(egui_plot::Legend::default())
                .x_axis_label("Frequency (Hz)")
                .y_axis_label("Phase (°)")
                .x_axis_formatter(|mark, _range| Self::format_freq(mark))
                .y_axis_formatter(|mark, _range| format!("{:.0}°", mark.value))
                .include_x(1.301)
                .include_x(4.301)
                .include_y(-180.0)
                .include_y(180.0)
                .height(200.0)
                .show(ui, |plot_ui| {
                    plot_ui.line(phase_line);
                });
        }
    }
}

impl eframe::App for FilterApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.update_response();

        // Sync EQ parameters to audio player in real-time
        if let Some(ref player) = self.audio_player {
            if self.eq_enabled {
                match self.mode {
                    AppMode::Single => {
                        player.update_eq_single(
                            self.frequency,
                            self.q,
                            self.gain_db,
                            self.sample_rate,
                            self.eq_algorithm,
                        );
                    }
                    AppMode::Geq => {
                        player.update_eq_from_geq(&self.geq, self.eq_algorithm);
                    }
                }
            }
        }

        // Request continuous repaint while dragging or playing for smooth updates
        if self.is_dragging {
            ctx.request_repaint();
        }
        if let Some(ref player) = self.audio_player {
            if player.is_playing() {
                ctx.request_repaint();
            }
        }

        egui::SidePanel::left("controls")
            .min_width(280.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.render_controls(ui);
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("2nd Order IIR Filter Frequency Response");
            ui.add_space(10.0);
            self.render_plot(ui);
        });
    }
}
