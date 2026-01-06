//! GUI Application for IIR Filter Frequency Response Viewer

use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints, Points};

use crate::biquad::{BiquadCoeffs, FilterType};
use crate::frequency_response::{calculate_response, FrequencyPoint};

/// Main application state
pub struct FilterApp {
    filter_type: FilterType,
    frequency: f64,   // Hz (20-20000)
    q: f64,           // Quality factor (0.1-20)
    gain_db: f64,     // dB (-24 to +24)
    sample_rate: f64, // Hz
    show_phase: bool,
    // Cached response data
    response: Vec<FrequencyPoint>,
    needs_update: bool,
    // Drag state
    is_dragging: bool,
}

impl Default for FilterApp {
    fn default() -> Self {
        let mut app = Self {
            filter_type: FilterType::PeakingEQ, // 默认 Peaking EQ
            frequency: 1000.0,                  // f0 = 1000 Hz
            q: 1.4,                             // Q = 1.4
            gain_db: 6.0,                       // gain_db = 6 dB
            sample_rate: 44100.0,               // fs = 44100 Hz
            show_phase: false,
            response: Vec::new(),
            needs_update: true,
            is_dragging: false,
        };
        app.update_response();
        app
    }
}

impl FilterApp {
    fn update_response(&mut self) {
        if self.needs_update {
            let coeffs = BiquadCoeffs::calculate(
                self.filter_type,
                self.frequency,
                self.q,
                self.gain_db,
                self.sample_rate,
            );
            self.response = calculate_response(&coeffs, self.sample_rate, 512, true);
            self.needs_update = false;
        }
    }

    fn render_controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Filter Parameters");
        ui.add_space(10.0);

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
        ui.label(format!("Fc: {:.1} Hz", self.frequency));
        ui.label(format!("Q: {:.3}", self.q));
        if needs_gain {
            ui.label(format!("Gain: {:.1} dB", self.gain_db));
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
        // Check if gain adjustment is relevant for this filter type
        let needs_gain = matches!(
            self.filter_type,
            FilterType::PeakingEQ | FilterType::LowShelf | FilterType::HighShelf
        );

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
        let control_point = Points::new(vec![[self.frequency.log10(), self.gain_db]])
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
                        // Update frequency from x position (log scale)
                        let new_freq = 10.0_f64.powf(pos.x).clamp(20.0, 20000.0);
                        self.frequency = new_freq;

                        // Update gain from y position (only for applicable filters)
                        if needs_gain {
                            self.gain_db = pos.y.clamp(-24.0, 24.0);
                        }

                        self.needs_update = true;
                        self.is_dragging = true;
                    }
                } else {
                    self.is_dragging = false;
                }

                // Also handle click to set position
                if plot_ui.response().clicked() {
                    if let Some(pos) = plot_ui.pointer_coordinate() {
                        let new_freq = 10.0_f64.powf(pos.x).clamp(20.0, 20000.0);
                        self.frequency = new_freq;

                        if needs_gain {
                            self.gain_db = pos.y.clamp(-24.0, 24.0);
                        }

                        self.needs_update = true;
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

        // Request continuous repaint while dragging for smooth updates
        if self.is_dragging {
            ctx.request_repaint();
        }

        egui::SidePanel::left("controls")
            .min_width(250.0)
            .show(ctx, |ui| {
                self.render_controls(ui);
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("2nd Order IIR Filter Frequency Response");
            ui.add_space(10.0);
            self.render_plot(ui);
        });
    }
}
