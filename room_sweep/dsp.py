"""DSP core: Farina Exponential Sine Sweep, deconvolution, and resonance detection."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Literal

import numpy as np
from scipy import signal

ChannelMode = Literal["both", "left", "right"]

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

_ISO_THIRD_OCTAVE = (
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
    200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
    2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0,
    12500.0, 16000.0, 20000.0,
)

# Guard margins keep fade-in / fade-out roll-off at sweep boundaries from triggering false peaks/dips.
_EDGE_LOW_FACTOR = 1.15
_EDGE_HIGH_FACTOR = 0.90


@dataclass
class SweepConfig:
    sample_rate: int = 48000
    f_start: float = 25.0
    f_end: float = 1000.0
    duration_s: float = 6.0
    level_dbfs: float = -18.0
    lead_silence_s: float = 1.0
    trail_silence_s: float = 1.2
    channel: ChannelMode = "both"
    fade_ms: float = 50.0

    def validate(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.f_start <= 0 or self.f_end <= self.f_start:
            raise ValueError("f_end must be greater than f_start (> 0 Hz).")
        if self.f_end >= self.sample_rate * 0.48:
            raise ValueError("f_end must be below 0.48 * sample_rate.")
        if self.duration_s < 0.5:
            raise ValueError("duration_s must be >= 0.5 s.")
        if self.channel not in ("both", "left", "right"):
            raise ValueError(f"Invalid channel: {self.channel}")


@dataclass
class ResonancePeak:
    freq_hz: float
    note: str
    excess_db: float
    raw_db: float
    q_factor: float
    suggested_gain_db: float


@dataclass
class ResonanceDip:
    freq_hz: float
    note: str
    depth_db: float
    raw_db: float
    bandwidth_hz: float


@dataclass
class MeasurementResult:
    label: str
    config: SweepConfig
    freqs_hz: np.ndarray
    mag_raw_db: np.ndarray
    mag_smooth_db: np.ndarray
    baseline_db: np.ndarray
    excess_db: np.ndarray
    peaks: list[ResonancePeak]
    peak_input_dbfs: float
    clipped: bool
    snr_db: float
    latency_ms: float
    impulse_time_ms: np.ndarray | None = None
    impulse_response: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
    dips: list[ResonanceDip] = field(default_factory=list)


def freq_to_note(freq_hz: float) -> str:
    """Convert frequency (Hz) to nearest 12-TET musical note (A4 = 440 Hz)."""
    if freq_hz <= 0 or not math.isfinite(freq_hz):
        return "-"
    midi = int(round(69.0 + 12.0 * math.log2(freq_hz / 440.0)))
    name = _NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"


def _build_fade_window(num_samples: int, sample_rate: int, fade_ms: float) -> np.ndarray:
    win = np.ones(num_samples, dtype=np.float64)
    fade_samples = int(round((fade_ms / 1000.0) * sample_rate))
    fade_samples = max(0, min(fade_samples, num_samples // 4))
    if fade_samples > 0:
        t = np.linspace(0.0, math.pi, fade_samples, endpoint=True)
        win[:fade_samples] = 0.5 * (1.0 - np.cos(t))
        win[-fade_samples:] = 0.5 * (1.0 + np.cos(t))
    return win


def _mono_to_stereo(mono: np.ndarray, channel: ChannelMode) -> np.ndarray:
    """Route a mono float32 array into a stereo [N, 2] float32 buffer."""
    mono_f32 = np.asarray(mono, dtype=np.float32)
    stereo = np.zeros((len(mono_f32), 2), dtype=np.float32)
    if channel == "left":
        stereo[:, 0] = mono_f32
    elif channel == "right":
        stereo[:, 1] = mono_f32
    else:
        stereo[:, 0] = mono_f32
        stereo[:, 1] = mono_f32
    return stereo


def generate_ess(config: SweepConfig) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Farina Exponential Sine Sweep stereo playback buffer and inverse filter.

    Returns: (playback_stereo float32 [N, 2], inv_filter float64 [M]).
    """
    config.validate()
    fs = config.sample_rate
    n_sweep = int(round(config.duration_s * fs))
    t = np.arange(n_sweep, dtype=np.float64) / fs

    k_const = config.duration_s / math.log(config.f_end / config.f_start)
    phase = 2.0 * math.pi * config.f_start * k_const * (np.exp(t / k_const) - 1.0)
    amplitude = 10.0 ** (config.level_dbfs / 20.0)
    fade = _build_fade_window(n_sweep, fs, config.fade_ms)
    sweep_mono = amplitude * fade * np.sin(phase)

    # Farina matched inverse filter: time-reversed sweep with exponential decay (+3 dB/oct compensation)
    inv_raw = sweep_mono[::-1] * np.exp(-t / k_const)

    # Normalize inverse filter so an ideal passband deconvolves to ~0 dB
    check_ir = signal.fftconvolve(sweep_mono, inv_raw, mode="full")
    n_fft_norm = 1 << max(12, int(math.ceil(math.log2(len(check_ir)))))
    spec = np.abs(np.fft.rfft(check_ir, n=n_fft_norm))
    freqs = np.fft.rfftfreq(n_fft_norm, d=1.0 / fs)
    band_lo = config.f_start * 1.25
    band_hi = config.f_end * 0.80
    if band_hi <= band_lo:
        band_lo, band_hi = config.f_start, config.f_end
    mask = (freqs >= band_lo) & (freqs <= band_hi)
    ref_mag = float(np.median(spec[mask])) if np.any(mask) else float(np.max(spec))
    if ref_mag <= 1e-12:
        ref_mag = 1.0
    inv_filter = inv_raw / ref_mag

    lead = np.zeros(int(round(config.lead_silence_s * fs)), dtype=np.float64)
    trail = np.zeros(int(round(config.trail_silence_s * fs)), dtype=np.float64)
    mono_full = np.concatenate([lead, sweep_mono, trail])

    playback = _mono_to_stereo(mono_full, config.channel)
    return playback, inv_filter


def deconvolve_impulse_response(
    recorded_mono: np.ndarray,
    inv_filter: np.ndarray,
    config: SweepConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deconvolve a recorded sweep with the Farina inverse filter and window the linear impulse."""
    fs = config.sample_rate
    rec = np.asarray(recorded_mono, dtype=np.float64)
    rec = rec - np.mean(rec)

    h_full = signal.fftconvolve(rec, inv_filter, mode="full")
    expected = int(round(config.lead_silence_s * fs)) + len(inv_filter) - 1

    win_lo = max(0, expected - int(round(0.15 * fs)))
    win_hi = min(len(h_full), expected + int(round(1.50 * fs)))

    global_peak = int(np.argmax(np.abs(h_full)))
    if win_hi > win_lo:
        local_peak = win_lo + int(np.argmax(np.abs(h_full[win_lo:win_hi])))
        if np.abs(h_full[local_peak]) >= 0.35 * np.abs(h_full[global_peak]):
            peak_idx = local_peak
        else:
            peak_idx = global_peak
    else:
        peak_idx = global_peak

    latency_ms = (peak_idx - expected) * 1000.0 / fs

    # Keep pre_ms long enough for low-frequency symmetry while staying safely right of the 2nd harmonic (-K * ln(2))
    k_const = config.duration_s / math.log(config.f_end / config.f_start)
    max_safe_pre_ms = 0.4 * k_const * math.log(2.0) * 1000.0
    pre_ms = min(80.0, max_safe_pre_ms)
    post_ms = 350.0

    pre_samples = int(round(pre_ms * fs / 1000.0))
    post_samples = int(round(post_ms * fs / 1000.0))

    start = max(0, peak_idx - pre_samples)
    end = min(len(h_full), peak_idx + post_samples)
    ir = h_full[start:end].copy()

    # Asymmetric half-Hann window (up to 25 ms fade-in, 50 ms fade-out)
    fade_in = min(int(round(min(25.0, pre_ms * 0.5) * fs / 1000.0)), max(0, peak_idx - start))
    fade_out = min(int(round(50.0 * fs / 1000.0)), max(0, end - peak_idx))
    if fade_in > 1:
        ir[:fade_in] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in)))
    if fade_out > 1:
        ir[-fade_out:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out)))

    time_ms = (np.arange(len(ir), dtype=np.float64) - (peak_idx - start)) * 1000.0 / fs
    return ir, time_ms, float(latency_ms)


def fractional_octave_smooth(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """Energy-domain fractional-octave smoothing (e.g., fraction=12 for 1/12-octave)."""
    if fraction <= 0:
        return mag_db.copy()

    freqs = np.asarray(freqs, dtype=np.float64)
    power = np.power(10.0, np.asarray(mag_db, dtype=np.float64) / 10.0)
    cumsum = np.concatenate([[0.0], np.cumsum(power)])

    half_factor = 2.0 ** (1.0 / (2.0 * fraction))
    lo_freqs = freqs / half_factor
    hi_freqs = freqs * half_factor

    lo_idx = np.searchsorted(freqs, lo_freqs, side="left")
    hi_idx = np.searchsorted(freqs, hi_freqs, side="right")

    hi_idx = np.maximum(hi_idx, lo_idx + 1)
    hi_idx = np.minimum(hi_idx, len(freqs))
    lo_idx = np.minimum(lo_idx, hi_idx - 1)

    counts = np.maximum(1, hi_idx - lo_idx)
    avg_power = (cumsum[hi_idx] - cumsum[lo_idx]) / counts
    avg_power = np.maximum(avg_power, 1e-18)
    result = 10.0 * np.log10(avg_power)

    zero_mask = freqs <= 0
    if np.any(zero_mask):
        result[zero_mask] = mag_db[zero_mask]
    return result


def _estimate_bandwidth_hz(
    freqs: np.ndarray,
    curve: np.ndarray,
    peak_idx: int,
) -> float:
    """Estimate half-gain (G/2 dB) bandwidth, matching the RBJ Bell filter Q definition."""
    peak_val = float(curve[peak_idx])
    target = peak_val * 0.5
    f0 = float(freqs[peak_idx])

    left_idx = peak_idx
    while left_idx > 0 and curve[left_idx] > target:
        left_idx -= 1
    if left_idx < peak_idx and curve[left_idx] <= target and curve[left_idx + 1] > target:
        frac = (target - curve[left_idx]) / max(1e-9, curve[left_idx + 1] - curve[left_idx])
        f_lo = float(freqs[left_idx] + frac * (freqs[left_idx + 1] - freqs[left_idx]))
    else:
        f_lo = float(freqs[left_idx])

    right_idx = peak_idx
    last = len(curve) - 1
    while right_idx < last and curve[right_idx] > target:
        right_idx += 1
    if right_idx > peak_idx and curve[right_idx] <= target and curve[right_idx - 1] > target:
        denom = curve[right_idx - 1] - curve[right_idx]
        frac = (curve[right_idx - 1] - target) / max(1e-9, denom)
        f_hi = float(freqs[right_idx - 1] + frac * (freqs[right_idx] - freqs[right_idx - 1]))
    else:
        f_hi = float(freqs[right_idx])

    bw = f_hi - f_lo
    if bw <= 0.1:
        bw = f0 / 5.0
    return bw


def _find_roi_extrema(
    freqs_log: np.ndarray,
    curve: np.ndarray,
    f_min: float,
    f_max: float,
    min_height_db: float,
    prominence_ratio: float,
) -> list[tuple[int, float, float, float]]:
    """Find peaks across the edge-guarded sweep band, then filter to [f_min, f_max]."""
    band_lo = float(freqs_log[0]) * _EDGE_LOW_FACTOR
    band_hi = float(freqs_log[-1]) * _EDGE_HIGH_FACTOR
    roi_lo = max(f_min, band_lo)
    roi_hi = min(f_max, band_hi)
    if roi_hi <= roi_lo:
        return []

    search_indices = np.where((freqs_log >= band_lo) & (freqs_log <= band_hi))[0]
    if len(search_indices) < 5:
        return []

    if len(freqs_log) > 1:
        step_oct = math.log2(float(freqs_log[-1]) / float(freqs_log[0])) / (len(freqs_log) - 1)
        min_dist = max(3, int(round((1.0 / 6.0) / max(step_oct, 1e-6))))
    else:
        min_dist = 3

    locs, _ = signal.find_peaks(
        curve[search_indices],
        height=min_height_db,
        prominence=min_height_db * prominence_ratio,
        distance=min_dist,
    )

    extrema: list[tuple[int, float, float, float]] = []
    for loc in locs:
        global_idx = int(search_indices[loc])
        f0 = float(freqs_log[global_idx])
        if not (roi_lo <= f0 <= roi_hi):
            continue
        val = float(curve[global_idx])
        bw = _estimate_bandwidth_hz(freqs_log, curve, global_idx)
        extrema.append((global_idx, f0, val, bw))
    return extrema


def _has_valley_shoulders(
    freqs_log: np.ndarray,
    mag_smooth_db: np.ndarray,
    idx: int,
    min_shoulder_db: float,
    window_oct: float = 0.75,
) -> bool:
    """Return True if the smoothed magnitude rises by min_shoulder_db on both sides of idx."""
    f0 = float(freqs_log[idx])
    val = float(mag_smooth_db[idx])
    factor = 2.0 ** window_oct

    left_mask = (freqs_log >= f0 / factor) & (freqs_log < f0)
    right_mask = (freqs_log > f0) & (freqs_log <= f0 * factor)
    if not np.any(left_mask) or not np.any(right_mask):
        return False

    left_rise = float(np.max(mag_smooth_db[left_mask])) - val
    right_rise = float(np.max(mag_smooth_db[right_mask])) - val
    return left_rise >= min_shoulder_db and right_rise >= min_shoulder_db


def detect_resonances(
    freqs_log: np.ndarray,
    mag_smooth_db: np.ndarray,
    baseline_db: np.ndarray,
    f_min: float = 35.0,
    f_max: float = 300.0,
    min_prominence_db: float = 3.0,
    max_peaks: int = 6,
) -> list[ResonancePeak]:
    """Detect narrow resonance peaks above the wide smoothed baseline."""
    freqs_log = np.asarray(freqs_log, dtype=np.float64)
    mag_smooth_db = np.asarray(mag_smooth_db, dtype=np.float64)
    baseline_db = np.asarray(baseline_db, dtype=np.float64)
    excess_full = mag_smooth_db - baseline_db

    peaks: list[ResonancePeak] = []
    for global_idx, f0, excess_val, bw in _find_roi_extrema(
        freqs_log, excess_full, f_min, f_max, min_prominence_db, prominence_ratio=0.6
    ):
        raw_val = float(mag_smooth_db[global_idx])
        q_factor = float(np.clip(f0 / bw, 1.2, 10.0))
        suggested_gain = -min(round(excess_val, 1), 12.0)

        peaks.append(
            ResonancePeak(
                freq_hz=round(f0, 1),
                note=freq_to_note(f0),
                excess_db=round(excess_val, 2),
                raw_db=round(raw_val, 2),
                q_factor=round(q_factor, 2),
                suggested_gain_db=round(suggested_gain, 1),
            )
        )

    peaks.sort(key=lambda p: p.excess_db, reverse=True)
    return peaks[:max_peaks]


def detect_dips(
    freqs_log: np.ndarray,
    mag_smooth_db: np.ndarray,
    baseline_db: np.ndarray,
    f_min: float = 35.0,
    f_max: float = 300.0,
    min_depth_db: float = 4.0,
    max_dips: int = 6,
) -> list[ResonanceDip]:
    """Detect deep cancellations/valleys below the wide smoothed baseline."""
    freqs_log = np.asarray(freqs_log, dtype=np.float64)
    mag_smooth_db = np.asarray(mag_smooth_db, dtype=np.float64)
    baseline_db = np.asarray(baseline_db, dtype=np.float64)
    neg_excess_full = baseline_db - mag_smooth_db

    dips: list[ResonanceDip] = []
    for global_idx, f0, depth_pos, bw in _find_roi_extrema(
        freqs_log, neg_excess_full, f_min, f_max, min_depth_db, prominence_ratio=0.55
    ):
        if not _has_valley_shoulders(
            freqs_log, mag_smooth_db, global_idx, min_shoulder_db=min_depth_db * 0.5
        ):
            continue
        raw_val = float(mag_smooth_db[global_idx])
        dips.append(
            ResonanceDip(
                freq_hz=round(f0, 1),
                note=freq_to_note(f0),
                depth_db=-round(depth_pos, 2),
                raw_db=round(raw_val, 2),
                bandwidth_hz=round(bw, 1),
            )
        )

    dips.sort(key=lambda d: d.depth_db)
    return dips[:max_dips]


def sample_curve_by_octave(
    result: MeasurementResult,
    bands_per_octave: int = 3,
) -> list[tuple[float, float, float, float]]:
    """Sample (freq_hz, mag_smooth_db, baseline_db, excess_db) at fractional-octave steps."""
    freqs = np.asarray(result.freqs_hz, dtype=np.float64)
    f_lo = float(freqs[0])
    f_hi = float(freqs[-1])

    if bands_per_octave == 3:
        targets = [f for f in _ISO_THIRD_OCTAVE if f_lo <= f <= f_hi]
        if not targets:
            targets = [f_lo, f_hi]
    else:
        ratio = 2.0 ** (1.0 / max(1, bands_per_octave))
        targets = []
        f = f_lo
        while f <= f_hi * 1.0001:
            targets.append(min(f, f_hi))
            if f >= f_hi:
                break
            f *= ratio

    t_arr = np.asarray(targets, dtype=np.float64)
    mag_vals = np.interp(t_arr, freqs, result.mag_smooth_db)
    base_vals = np.interp(t_arr, freqs, result.baseline_db)
    exc_vals = np.interp(t_arr, freqs, result.excess_db)
    return [
        (float(ft), float(mv), float(bv), float(ev))
        for ft, mv, bv, ev in zip(t_arr, mag_vals, base_vals, exc_vals)
    ]


def format_curve_ascii(
    result: MeasurementResult,
    bands_per_octave: int = 3,
    max_db: float = 15.0,
    half_width: int = 16,
) -> str:
    """Format the full frequency response as an aligned table with an ASCII bar chart."""
    freqs = np.asarray(result.freqs_hz, dtype=np.float64)
    f_lo = float(freqs[0])
    f_hi = float(freqs[-1])

    # Linearity metrics across the useful bass / low-mid band
    lin_lo = max(45.0, f_lo)
    lin_hi = min(500.0, f_hi)
    mask = (freqs >= lin_lo) & (freqs <= lin_hi)
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)
    vals = result.mag_smooth_db[mask]
    min_db = float(np.min(vals))
    max_db_val = float(np.max(vals))
    spread_db = max_db_val - min_db
    std_db = float(np.std(vals))

    rows = sample_curve_by_octave(result, bands_per_octave=bands_per_octave)
    res_label = "1/3 octave" if bands_per_octave == 3 else f"1/{bands_per_octave} octave"
    header = (
        f"Full curve ({res_label}) — Linearity {lin_lo:.0f}–{lin_hi:.0f} Hz: "
        f"{min_db:+.1f} to {max_db_val:+.1f} dB (spread {spread_db:.1f} dB, σ={std_db:.1f} dB)"
    )
    sep = "-" * (37 + half_width * 2 + 1)
    lines = [
        header,
        f"{'Freq (Hz)':>9} | {'Note':<4} | {'Resp':>6} | {'ΔBase':>6} | {'-' * (half_width - 3)}{-int(max_db):>3}|{'+' + str(int(max_db)):<3}{'-' * (half_width - 3)}",
        sep,
    ]
    for f, mag, _base, exc in rows:
        note = freq_to_note(f)
        clamped = max(-max_db, min(max_db, mag))
        n_cells = int(round((abs(clamped) / max_db) * half_width))
        if clamped >= 0:
            left = " " * half_width
            right = ("#" * n_cells).ljust(half_width)
        else:
            left = ("-" * n_cells).rjust(half_width)
            right = " " * half_width
        lines.append(f"{f:9.1f} | {note:<4} | {mag:+6.1f} | {exc:+6.1f} | {left}|{right}")
    return "\n".join(lines)


def _normalize_curves(
    freqs_log: np.ndarray,
    mag_raw_log: np.ndarray,
    mag_smooth_log: np.ndarray,
    baseline_log: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift raw, smoothed, and baseline curves by the same passband median offset."""
    f_lo = float(freqs_log[0])
    f_hi = float(freqs_log[-1])
    ref_lo = max(f_lo * 1.5, 150.0)
    ref_hi = min(f_hi * 0.85, 800.0)
    ref_mask = (freqs_log >= ref_lo) & (freqs_log <= ref_hi)
    if not np.any(ref_mask):
        ref_mask = np.ones_like(freqs_log, dtype=bool)
    offset = float(np.median(mag_smooth_log[ref_mask]))

    mag_raw = mag_raw_log - offset
    mag_smooth = mag_smooth_log - offset
    baseline = baseline_log - offset
    return mag_raw, mag_smooth, baseline, mag_smooth - baseline


def _compute_log_response(
    ir: np.ndarray,
    config: SweepConfig,
    smooth_fraction: float,
    n_points: int = 1200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fs = config.sample_rate
    n_fft = 65536
    if len(ir) > n_fft:
        n_fft = 1 << int(math.ceil(math.log2(len(ir))))

    spec = np.abs(np.fft.rfft(ir, n=n_fft))
    freqs_lin = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag_lin_db = 20.0 * np.log10(np.maximum(spec, 1e-12))

    # Restrict smoothing to the swept passband (+1 bracketing bin on each side)
    # so out-of-band noise floor does not drag down the wide baseline near f_start/f_end.
    in_band = np.where((freqs_lin >= config.f_start) & (freqs_lin <= config.f_end))[0]
    if len(in_band) >= 2:
        lo_i = max(0, int(in_band[0]) - 1)
        hi_i = min(len(freqs_lin), int(in_band[-1]) + 2)
        freqs_band = freqs_lin[lo_i:hi_i]
        mag_band_db = mag_lin_db[lo_i:hi_i]
    else:
        freqs_band = freqs_lin
        mag_band_db = mag_lin_db

    smooth_band_db = fractional_octave_smooth(freqs_band, mag_band_db, smooth_fraction)
    baseline_band_db = fractional_octave_smooth(freqs_band, mag_band_db, 0.75)

    freqs_log = np.geomspace(config.f_start, config.f_end, n_points)
    mag_raw_log = np.interp(freqs_log, freqs_band, mag_band_db)
    mag_smooth_log = np.interp(freqs_log, freqs_band, smooth_band_db)
    baseline_log = np.interp(freqs_log, freqs_band, baseline_band_db)

    mag_raw, mag_smooth, baseline, excess = _normalize_curves(
        freqs_log, mag_raw_log, mag_smooth_log, baseline_log
    )
    return freqs_log, mag_raw, mag_smooth, baseline, excess


def reanalyze_measurement(
    result: MeasurementResult,
    smooth_fraction: float = 12.0,
    analysis_f_min: float = 35.0,
    analysis_f_max: float = 300.0,
    min_prominence_db: float = 3.0,
) -> MeasurementResult:
    """Recompute smoothing, baseline, normalization, peaks, and dips cleanly."""
    if result.impulse_response is not None:
        freqs_log, mag_raw, mag_smooth, baseline, excess = _compute_log_response(
            result.impulse_response, result.config, smooth_fraction=smooth_fraction
        )
    else:
        freqs_log = result.freqs_hz
        smooth_log = fractional_octave_smooth(freqs_log, result.mag_raw_db, smooth_fraction)
        baseline_log = fractional_octave_smooth(freqs_log, result.mag_raw_db, 0.75)
        mag_raw, mag_smooth, baseline, excess = _normalize_curves(
            freqs_log, result.mag_raw_db, smooth_log, baseline_log
        )

    peaks = detect_resonances(
        freqs_log,
        mag_smooth,
        baseline,
        f_min=analysis_f_min,
        f_max=analysis_f_max,
        min_prominence_db=min_prominence_db,
    )
    dips = detect_dips(
        freqs_log,
        mag_smooth,
        baseline,
        f_min=analysis_f_min,
        f_max=analysis_f_max,
    )

    return replace(
        result,
        freqs_hz=freqs_log,
        mag_raw_db=mag_raw,
        mag_smooth_db=mag_smooth,
        baseline_db=baseline,
        excess_db=excess,
        peaks=peaks,
        dips=dips,
    )


def analyze_recording(
    recorded_mono: np.ndarray,
    inv_filter: np.ndarray,
    config: SweepConfig,
    label: str = "Measurement",
    smooth_fraction: float = 12.0,
    analysis_f_min: float = 35.0,
    analysis_f_max: float = 300.0,
    min_prominence_db: float = 3.0,
) -> MeasurementResult:
    """Run full analysis on a recorded sweep: SNR, clipping, deconvolution, FR, peaks, and dips."""
    rec = np.asarray(recorded_mono, dtype=np.float64)
    if rec.size == 0:
        raise ValueError("Empty recording received for analysis.")

    peak_abs = float(np.max(np.abs(rec)))
    peak_dbfs = 20.0 * math.log10(max(peak_abs, 1e-12))
    clipped = peak_abs >= 0.98

    fs = config.sample_rate
    lead_end = min(len(rec), max(1, int(round(config.lead_silence_s * fs * 0.85))))
    noise_seg = rec[:lead_end]
    noise_rms = float(np.sqrt(np.mean(noise_seg**2)))

    sig_start = min(len(rec) - 1, int(round(config.lead_silence_s * fs)))
    sig_end = min(len(rec), sig_start + int(round(config.duration_s * fs)))
    sig_seg = rec[sig_start:sig_end] if sig_end > sig_start else rec
    sig_rms = float(np.sqrt(np.mean(sig_seg**2)))
    snr_db = 20.0 * math.log10(max(sig_rms, 1e-12) / max(noise_rms, 1e-12))

    ir, ir_time_ms, latency_ms = deconvolve_impulse_response(rec, inv_filter, config)
    freqs_log, mag_raw_log, mag_smooth_log, baseline_log, excess_log = _compute_log_response(
        ir, config, smooth_fraction=smooth_fraction
    )

    peaks = detect_resonances(
        freqs_log,
        mag_smooth_log,
        baseline_log,
        f_min=analysis_f_min,
        f_max=analysis_f_max,
        min_prominence_db=min_prominence_db,
    )
    dips = detect_dips(
        freqs_log,
        mag_smooth_log,
        baseline_log,
        f_min=analysis_f_min,
        f_max=analysis_f_max,
    )

    warnings: list[str] = []
    if clipped:
        warnings.append(
            "Microphone clipping detected (peak >= 0 dBFS). Lower output volume or mic gain."
        )
    if snr_db < 6.0:
        warnings.append(
            "No sweep signal detected on the microphone (very low SNR). "
            "Verify the right speaker output is active (try --test-tone) and check volume levels."
        )
    elif snr_db < 15.0:
        warnings.append(
            f"Low signal-to-noise ratio ({snr_db:.1f} dB). Increase speaker volume or reduce ambient noise."
        )

    return MeasurementResult(
        label=label,
        config=config,
        freqs_hz=freqs_log,
        mag_raw_db=mag_raw_log,
        mag_smooth_db=mag_smooth_log,
        baseline_db=baseline_log,
        excess_db=excess_log,
        impulse_time_ms=ir_time_ms,
        impulse_response=ir,
        peaks=peaks,
        dips=dips,
        peak_input_dbfs=round(peak_dbfs, 1),
        clipped=clipped,
        snr_db=round(float(snr_db), 1),
        latency_ms=round(latency_ms, 1),
        warnings=warnings,
    )


def average_measurements(
    results: list[MeasurementResult],
    label: str = "Multipoint Average",
    smooth_fraction: float = 12.0,
    analysis_f_min: float = 35.0,
    analysis_f_max: float = 300.0,
    min_prominence_db: float = 3.0,
) -> MeasurementResult:
    """Compute logarithmic (dB) mean across multiple measurements in the frequency domain."""
    if len(results) < 2:
        raise ValueError("Select at least 2 measurements to compute an average.")

    f_lo = max(float(r.freqs_hz[0]) for r in results)
    f_hi = min(float(r.freqs_hz[-1]) for r in results)
    if f_hi <= f_lo:
        raise ValueError("Selected measurements do not share an overlapping frequency range.")

    freqs_common = np.geomspace(f_lo, f_hi, 1200)
    raw_stack = np.vstack([np.interp(freqs_common, r.freqs_hz, r.mag_raw_db) for r in results])
    mag_raw_avg = np.mean(raw_stack, axis=0)
    mag_smooth_log = fractional_octave_smooth(freqs_common, mag_raw_avg, smooth_fraction)
    baseline_log = fractional_octave_smooth(freqs_common, mag_raw_avg, 0.75)

    mag_raw, mag_smooth, baseline, excess = _normalize_curves(
        freqs_common, mag_raw_avg, mag_smooth_log, baseline_log
    )

    peaks = detect_resonances(
        freqs_common,
        mag_smooth,
        baseline,
        f_min=analysis_f_min,
        f_max=analysis_f_max,
        min_prominence_db=min_prominence_db,
    )
    dips = detect_dips(
        freqs_common,
        mag_smooth,
        baseline,
        f_min=analysis_f_min,
        f_max=analysis_f_max,
    )

    base_cfg = results[0].config
    avg_cfg = SweepConfig(
        sample_rate=base_cfg.sample_rate,
        f_start=f_lo,
        f_end=f_hi,
        duration_s=base_cfg.duration_s,
        level_dbfs=base_cfg.level_dbfs,
        lead_silence_s=base_cfg.lead_silence_s,
        trail_silence_s=base_cfg.trail_silence_s,
        channel=base_cfg.channel,
        fade_ms=base_cfg.fade_ms,
    )

    return MeasurementResult(
        label=label,
        config=avg_cfg,
        freqs_hz=freqs_common,
        mag_raw_db=mag_raw,
        mag_smooth_db=mag_smooth,
        baseline_db=baseline,
        excess_db=excess,
        impulse_time_ms=None,
        impulse_response=None,
        peaks=peaks,
        dips=dips,
        peak_input_dbfs=max(r.peak_input_dbfs for r in results),
        clipped=any(r.clipped for r in results),
        snr_db=round(float(np.mean([r.snr_db for r in results])), 1),
        latency_ms=round(float(np.mean([r.latency_ms for r in results])), 1),
        warnings=[],
    )


def generate_test_tone(
    freq_hz: float,
    duration_s: float = 2.0,
    level_dbfs: float = -18.0,
    sample_rate: int = 48000,
    channel: ChannelMode = "both",
) -> np.ndarray:
    """Generate a pure stereo float32 sine wave with 30 ms fade-in/out."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    amp = 10.0 ** (level_dbfs / 20.0)
    fade = _build_fade_window(n, sample_rate, 30.0)
    mono = amp * fade * np.sin(2.0 * math.pi * freq_hz * t)
    return _mono_to_stereo(mono, channel)


def biquad_peaking_sos(freq_hz: float, gain_db: float, q: float, sample_rate: int) -> np.ndarray:
    """RBJ Audio EQ Cookbook peaking/bell filter coefficients as an SOS array [1, 6]."""
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def generate_synthetic_demo(
    config: SweepConfig | None = None,
    smooth_fraction: float = 12.0,
    max_eq_freq: float = 300.0,
) -> MeasurementResult:
    """Synthesize a realistic corner-desk room recording for demos and testing."""
    if config is None:
        config = SweepConfig()

    playback, inv_filter = generate_ess(config)
    fs = config.sample_rate
    rng = np.random.default_rng(42)

    mono_in = (playback[:, 1] if config.channel == "right" else playback[:, 0]).astype(np.float64)
    delay_samples = int(round(0.032 * fs))
    sig = np.concatenate([np.zeros(delay_samples), mono_in])

    # Typical corner-desk resonances at F#2 (92.5 Hz) and D#3 (156.0 Hz)
    sos_1 = biquad_peaking_sos(92.5, 7.0, 5.5, fs)
    sos_2 = biquad_peaking_sos(156.0, 8.5, 5.0, fs)
    sig = signal.sosfilt(np.vstack([sos_1, sos_2]), sig)

    # Mild 2nd-harmonic distortion, weak early reflection, and light noise floor
    sig = sig + 0.03 * (sig**2)
    echo_delay = int(round(0.008 * fs))
    if echo_delay < len(sig):
        sig[echo_delay:] += 0.10 * sig[:-echo_delay]
    sig *= 0.65
    sig += rng.normal(0.0, 0.0005, size=len(sig))

    return analyze_recording(
        recorded_mono=sig,
        inv_filter=inv_filter,
        config=config,
        label="Synthetic Demo (Corner Desk)",
        smooth_fraction=smooth_fraction,
        analysis_f_max=max_eq_freq,
    )
