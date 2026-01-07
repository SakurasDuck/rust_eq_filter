//! 2nd Order IIR Filter Frequency Response Visualizer
//!
//! A desktop application to visualize the frequency response of biquad filters.

mod app;
mod biquad;
mod frequency_response;
mod geq;

use app::FilterApp;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1024.0, 768.0])
            .with_min_inner_size([800.0, 600.0])
            .with_title("IIR Filter Frequency Response Viewer"),
        ..Default::default()
    };

    eframe::run_native(
        "IIR Filter Viewer",
        options,
        Box::new(|_cc| Ok(Box::new(FilterApp::default()))),
    )
}
