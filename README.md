# room-sweep

A lightweight Linux desktop (PyQt6 + Matplotlib) and CLI tool for measuring **room acoustic resonances** with any speakers and any microphone — using native PipeWire/PulseAudio tools and **zero paid software**.

Play an exponential sine sweep, capture your room's response, see the exact frequencies booming in your desk/corner setup, audition each peak by ear, and export ready-to-use **EasyEffects** (8.x / 7.x), **Equalizer APO**, or **CSV** files.

[![CI](https://github.com/LuisaoBrents/room-sweep/actions/workflows/ci.yml/badge.svg)](https://github.com/LuisaoBrents/room-sweep/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Linux%20(PipeWire%20%2F%20PulseAudio)-FCC624?logo=linux&logoColor=black)](https://pipewire.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Features

- **Automated Farina Exponential Sine Sweep (ESS)** + matched-filter deconvolution
- **Automatic harmonic distortion rejection** via asymmetric impulse windowing
- **Resonance peak & dip detection** with musical note mapping, half-gain `Q` factor, and cut-only gain suggestions
- **Multipoint averaging & visual A/B overlay** to separate real room modes from single-position phase nulls
- **Built-in tone auditioning** (`Play Tone` / `--test-tone`) to confirm suspect frequencies by ear before cutting
- **Speaker-agnostic tuning guide** (generic 10-band EQ + optional **Edifier ConneX** 9-band profile)
- **One-click EasyEffects preset install** (compatible with EasyEffects 8.x and 7.x), plus Equalizer APO text & CSV export
- **Full CLI support** with ASCII frequency-response curves and linearity metrics (`spread`, `σ`)

---

## How It Works

```mermaid
flowchart LR
    ESS["Generate ESS<br/>(25–1000 Hz)"] -->|"pw-play / paplay"| Speakers["Speakers & Room"]
    Speakers --> Mic["Microphone<br/>(parec float32le)"]
    Mic --> Deconv["Farina Deconvolution<br/>& Windowing"]
    Deconv --> Smooth["Fractional-Octave<br/>Smoothing & Baseline"]
    Smooth --> Peaks["Peaks & Dips<br/>(Hz, Note, Q, dB)"]
    Peaks --> Export["EasyEffects JSON /<br/>Equalizer APO / CSV"]
```

1. **Exponential Sine Sweep (`generate_ess`)** — Generates a smooth sine sweep rising exponentially in frequency (default `25–1000 Hz` over `6 s`) with raised-cosine fade-in/out and optional leading silence so Bluetooth/idle audio sinks wake up cleanly.
2. **Matched-Filter Deconvolution (`deconvolve_impulse_response`)** — Convolves the recorded microphone signal with the time-reversed, exponentially decayed Farina inverse filter to recover the room's linear **impulse response (IR)**.
3. **Harmonic Rejection** — In the Farina method, speaker/mic harmonic distortion lands *before* the linear impulse (`-K · ln(n)`). Asymmetric windowing (`-80 ms` to `+350 ms`, clamped safely below the 2nd harmonic) strips distortion cleanly while preserving low-frequency symmetry.
4. **Peaks vs. Phase Nulls** — Compares the fractional-octave smoothed curve (default `1/12` octave) against a wide baseline (`~1.33` octave) inside an edge-guarded ROI so sweep fade edges never cause false peaks. Deep dips/cancellations (SBIR / phase nulls) are reported separately with a warning **never to boost them**.

---

## Ideal Measurement Range for Uncalibrated Microphones

You do **not** need an expensive calibrated measurement mic to fix boomy bass — you just need to know where everyday USB, condenser, or headset mics are reliable:

| Range | Reliability with uncalibrated mics | Recommended action |
| :--- | :--- | :--- |
| **~35–300 Hz** (bass & low-mids) | **High** — wavelengths are long (~1.1–10 m), room modes dominate, and most mic capsules are relatively flat relative to narrow modal peaks. | Safe zone for detecting and cutting narrow resonance peaks (`Bell` cut-only EQ). |
| **> 300 Hz** (mids & highs) | **Low** — capsule frequency tilt, polar pattern (e.g., cardioid proximity/off-axis coloration), and desk/monitor comb filtering can show fake `+6` to `+10 dB` humps that do not match what your ears hear. | **Do not auto-EQ blindly.** Always audition suspect tones by ear (`--test-tone`) before touching anything above `300 Hz`. |

### Practical rules of thumb
- **Default detection cap is `300 Hz`** (`--max-eq-freq 300`) — roughly matching the **Schroeder frequency** of typical home rooms/bedrooms.
- **Place the mic at ear height** (pointing between your speakers) rather than sitting directly on the desk surface.
- **Disable mic DSP** before measuring: noise suppression, echo cancellation (AEC), voice high-pass filters, or AGC.
- **Avoid clipping** — keep the captured mic peak between **`-15 dBFS` and `-3 dBFS`**. Lower `--level` (e.g., `-22`) or mic gain if you see a clipping warning.
- **Never boost narrow dips/nulls** — moving the mic 15–30 cm often turns a `-20 dB` dip into a peak. Only apply **cut-only** EQ to consistent peaks across multiple nearby positions.
- **Measure in your normal listening condition** — doors/windows open vs. closed changes low-frequency pressure buildup.

---

## Requirements

- **Linux** with **PipeWire** or **PulseAudio** CLI tools:
  - `pactl`
  - `parec`
  - `pw-play` *(preferred)* or `paplay`
- **Python 3.10+** with:
  - `numpy`, `scipy`, `matplotlib`, `PyQt6`

### Install system packages

```bash
# Arch / CachyOS
sudo pacman -S python-numpy python-scipy python-matplotlib python-pyqt6 pipewire-pulse

# Ubuntu / Debian
sudo apt install python3-numpy python3-scipy python3-matplotlib python3-pyqt6 pulseaudio-utils pipewire-bin

# Fedora
sudo dnf install python3-numpy python3-scipy python3-matplotlib python3-qt6 pulseaudio-utils pipewire-utils
```

*(Optionally install **EasyEffects** to apply parametric room EQ system-wide on PipeWire.)*

---

## Installation & Quick Start

Clone the repo and run directly with `./run.sh`:

```bash
git clone https://github.com/LuisaoBrents/room-sweep.git
cd room-sweep
./run.sh
```

Or install it as a Python package (`room-sweep` command):

```bash
pip install -e .
room-sweep
```

*(If your Python libraries are installed system-wide on Arch/Debian/Fedora, `./run.sh` works immediately without a virtualenv or `pip install`.)*

---

## Usage

### Graphical Interface (GUI)
```bash
./run.sh
```
Recommended workflow:
1. Check **Output** and **Mic** devices, click **Mic VU** to verify quiet ambient noise, and **440 Hz Test** to confirm playback.
2. Start with speakers set neutral (bass trims at `0 dB`).
3. Measure 3 nearby spots at ear height (e.g., center, ~15 cm left, ~15 cm right) using the optional **Label** field.
4. Check multiple runs in **Saved Measurements** to overlay them visually, then click **Average Selected**.
5. Click **Play Tone** next to each detected peak to confirm it by ear.
6. Check **Speaker Tuning Guide** (*Generic Monitors* or *Edifier ConneX*) or click **Install in EasyEffects** in the **Export EQ** tab.

### Command Line (CLI)
```bash
# List detected output sinks and microphones
./run.sh --devices

# Play a 440 Hz test tone (or audition any frequency, e.g., 118 Hz)
./run.sh --test-tone
./run.sh --test-tone 118 --level -22

# Run a synthetic demo (no audio hardware required)
./run.sh --demo --full-curve

# Live sweep with 1/12-octave ASCII curve, CSV, and EasyEffects export
./run.sh --sweep --level -22 --f-start 25 --f-end 1000 --duration 6 \
  --full-curve --export-csv ~/room-curve.csv --export-easyeffects ~/room-eq.json

# Use the Edifier ConneX 9-band guide profile
./run.sh --sweep --profile edifier-connex --f-start 25 --f-end 400
```

Useful flags:
- `--f-start`, `--f-end` — Sweep frequency bounds in Hz (defaults: `25`–`1000`).
- `--duration` — Sweep duration in seconds (default: `6`).
- `--level` — Output level in dBFS (default: `-18`).
- `--channel {both,left,right}` — Playback channel (default: `both`).
- `--smooth N` — Fractional-octave smoothing denominator (e.g., `24`, `12`, `6`, `3`; default: `12`).
- `--max-eq-freq HZ` — Upper limit for automatic peak/dip detection (default: `300`).
- `--profile {generic,edifier-connex}` — Tuning guide profile (default: `generic`).
- `--full-curve` — Print 1/12-octave ASCII curve in the terminal (default is 1/3-octave).
- `--export-csv PATH` / `--export-easyeffects PATH` — Export full data or EasyEffects JSON preset.

---

## Applying Your EQ

### EasyEffects (Linux / PipeWire)
- **EasyEffects 8.x:** saves to `~/.local/share/easyeffects/output/<name>.json`
- **EasyEffects 7.x:** saves to `~/.config/easyeffects/output/<name>.json`

`room-sweep` auto-detects the right folder and outputs a valid schema (`blocklist`, `plugins_order`, `pitch-left`/`pitch-right`, `Bell` filters in `APO (DR)` mode). Open **EasyEffects → Output → Presets** and load your preset (optionally enable **Autoload** for your speaker output).

### Equalizer APO (Windows) / Other Parametric EQs
Copy the generated `Filter N: ON PK Fc ... Gain ... Q ...` lines from the **Export EQ** tab or CLI output.

> **Avoid double-cutting:** If you apply parametric filters in EasyEffects/APO, keep your speaker's graphic EQ bands flat (`0 dB`). Only re-measure after changing any speaker boundary/tone switch.

---

## Tech Stack

| Component | Technology | Why it is used |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Clean cross-distro packaging (`pyproject.toml`) with standard `unittest` suite |
| **DSP & Acoustics** | NumPy & SciPy | FFT convolution, Farina ESS inverse filtering, fractional-octave smoothing, peak/dip detection |
| **Desktop GUI & Plots** | PyQt6 & Matplotlib | Dark-theme interface with zoom/pan/export toolbars and live curve overlays |
| **Audio I/O (Linux)** | `pactl`, `pw-play`/`paplay`, `parec` | Native PipeWire/PulseAudio routing with zero PortAudio/PyAudio build or C-binding quirks |
| **EQ Export** | EasyEffects (8.x / 7.x), Equalizer APO, CSV | System-wide parametric EQ presets and raw data exports |

---

## Project Layout

```text
room-sweep/
├── .github/workflows/
│   └── ci.yml                   # GitHub Actions lint, install, headless GUI & CLI CI
├── LICENSE
├── pyproject.toml
├── run.sh                       # Convenience launcher (sets writable MPLCONFIGDIR)
├── room_sweep/
│   ├── __init__.py
│   ├── __main__.py              # CLI & GUI entry point
│   ├── dsp.py                   # ESS generation, deconvolution, smoothing, peaks/dips, ASCII curve
│   ├── recommendations.py       # Generic & Edifier ConneX guides + EasyEffects/APO/CSV exporters
│   ├── audio_io.py              # PipeWire/PulseAudio wrapper (pactl, pw-play/paplay, parec)
│   └── gui.py                   # PyQt6 dark-theme GUI with Matplotlib plots
└── tests/
    └── test_dsp_and_export.py   # DSP, export, CLI, and headless GUI layout tests
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
