# 2nd Order IIR Filter Frequency Response Visualizer

## Overview

This application visualizes the frequency response of 2nd order IIR (biquad) digital filters. It allows real-time parameter adjustment and displays both magnitude and phase response curves.

### Fixed Parameters (Default Values)

| Parameter | Symbol | Value | Description |
|-----------|--------|-------|-------------|
| Sample Rate | fs | 44100 Hz | 音频常用采样率 |
| Center Frequency | f0 | 1000 Hz | 中心频率 |
| Quality Factor | Q | 1.4 | 品质因数 |
| Gain | gain_db | 6 dB | 增益 |
| Linear Gain | A | 10^(gain_db/20) | 线性增益 |

### Coefficient Calculation (Peaking EQ)

```python
# 计算数字角频率
w0 = 2 * π * f0 / fs  # 数字角频率 (rad/sample)

# 根据 Audio EQ Cookbook 公式计算滤波器系数
alpha = sin(w0) / (2 * Q)

# 计算分子系数 (b)
b0 = 1 + alpha * A
b1 = -2 * cos(w0)
b2 = 1 - alpha * A

# 计算分母系数 (a)
a0 = 1 + alpha / A
a1 = -2 * cos(w0)
a2 = 1 - alpha / A

# 归一化 (使 a0 = 1)
b0, b1, b2 = b0/a0, b1/a0, b2/a0
a1, a2 = a1/a0, a2/a0
```

### Biquad Transfer Function

The general form of a biquad (second-order) transfer function is:

```
        b0 + b1·z⁻¹ + b2·z⁻²
H(z) = ────────────────────────
        1 + a1·z⁻¹ + a2·z⁻²
```

Where the coefficient `a0` is normalized to 1.

### Frequency Response Calculation

To calculate the frequency response:

1. Substitute `z = e^{jωT}` where `ω = 2πf` and `T = 1/fs`
2. Calculate complex numerator and denominator using Euler's formula
3. Magnitude (dB) = `20·log₁₀(|H(e^{jωT})|)`
4. Phase (rad) = `arg(H(e^{jωT}))`

### Supported Filter Types

| Filter Type | Description |
|------------|-------------|
| Lowpass | Passes frequencies below cutoff |
| Highpass | Passes frequencies above cutoff |
| Bandpass | Passes frequencies around center |
| Notch | Rejects frequencies around center |
| Peaking EQ | Boost/cut at center frequency |
| Low Shelf | Boost/cut below cutoff |
| High Shelf | Boost/cut above cutoff |

### RBJ Audio EQ Cookbook

Filter coefficients are calculated using the formulas from Robert Bristow-Johnson's Audio EQ Cookbook, which provides standardized equations for various filter types.

## Dependencies

- `eframe` / `egui`: Immediate-mode GUI framework
- `egui_plot`: 2D plotting for egui
- `num-complex`: Complex number arithmetic

## Building

```bash
cargo build --release
```

## Running

```bash
cargo run --release
```
