# IIR Filter Frequency Response Viewer

A desktop application to visualize the frequency response of 2nd order IIR (biquad) digital filters. Built with Rust using the `egui` immediate-mode GUI framework.

![Screenshot](docs/screenshot.png)

## Features

- **Real-time Parameter Adjustment**: Modify filter parameters and see instant visual feedback
- **Multiple Filter Types**: Support for various biquad filter types:
  - Lowpass / Highpass
  - Bandpass / Notch
  - Peaking EQ
  - Low Shelf / High Shelf
- **Frequency Response Visualization**: Displays both magnitude (dB) and phase response curves
- **Configurable Parameters**: Adjust sample rate, center frequency, Q factor, and gain

## Installation

### Prerequisites

- Rust 1.70 or later
- Cargo package manager

### Building from Source

```bash
git clone https://github.com/yourusername/iir_filter_viewer.git
cd iir_filter_viewer
cargo build --release
```

## Usage

```bash
cargo run --release
```

The application window will open with default parameters. Use the sliders and controls to adjust:

- **Sample Rate (fs)**: Audio sample rate in Hz
- **Center Frequency (f0)**: Filter center/cutoff frequency
- **Q Factor**: Quality factor / bandwidth control
- **Gain**: Boost or cut in dB (for EQ filters)

## Technical Details

Filter coefficients are calculated using the formulas from Robert Bristow-Johnson's [Audio EQ Cookbook](https://www.w3.org/2011/audio/audio-eq-cookbook.html), which provides standardized equations for various biquad filter types.

### Transfer Function

The biquad transfer function is:

```
        b0 + b1·z⁻¹ + b2·z⁻²
H(z) = ────────────────────────
        1 + a1·z⁻¹ + a2·z⁻²
```

## Dependencies

- [`eframe`](https://github.com/emilk/egui/tree/master/crates/eframe) - Native GUI framework
- [`egui_plot`](https://github.com/emilk/egui/tree/master/crates/egui_plot) - 2D plotting
- [`num-complex`](https://github.com/rust-num/num-complex) - Complex number arithmetic

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
