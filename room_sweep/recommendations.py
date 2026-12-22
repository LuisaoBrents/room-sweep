"""Speaker tuning guides (generic & Edifier ConneX) and EQ exporters (EasyEffects, APO, CSV)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .dsp import MeasurementResult, ResonancePeak

TuningProfile = Literal["generic", "edifier_connex"]

STANDARD_EQ_BANDS = (31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
EDIFIER_CONNEX_BANDS = (62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)


def _max_excess_in_band(
    freqs_hz: np.ndarray,
    excess_db: np.ndarray,
    f_lo: float,
    f_hi: float,
) -> float:
    mask = (freqs_hz >= f_lo) & (freqs_hz <= f_hi)
    if not np.any(mask):
        return 0.0
    return float(np.max(excess_db[mask]))


def _nearest_band(freq_hz: float, bands: tuple[int, ...]) -> int:
    return min(bands, key=lambda b: abs(np.log2(max(freq_hz, 1.0) / b)))


def build_room_tuning_guide(
    peaks: list[ResonancePeak],
    freqs_hz: np.ndarray,
    excess_db: np.ndarray,
    profile: TuningProfile = "generic",
) -> dict[str, Any]:
    """Generate practical speaker/boundary tuning recommendations from measured resonances."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    excess = np.asarray(excess_db, dtype=np.float64)

    bands = EDIFIER_CONNEX_BANDS if profile == "edifier_connex" else STANDARD_EQ_BANDS

    sub_excess = _max_excess_in_band(freqs, excess, 35.0, 65.0)
    corner_excess = _max_excess_in_band(freqs, excess, 65.0, 160.0)
    desk_excess = _max_excess_in_band(freqs, excess, 165.0, 250.0)

    if corner_excess >= 6.0:
        acoustic_space = "-4 dB"
        acoustic_space_db = 4.0
    elif corner_excess >= 3.0:
        acoustic_space = "-2 dB"
        acoustic_space_db = 2.0
    else:
        acoustic_space = "0 dB"
        acoustic_space_db = 0.0

    desktop_control = desk_excess >= 3.0

    low_cutoff_hz: int | None = None
    if sub_excess >= 6.0:
        low_cutoff_hz = 60
    elif sub_excess >= 4.0:
        low_cutoff_hz = 50

    eq_bands: dict[int, float] = {b: 0.0 for b in bands}
    between_bands: list[str] = []

    for peak in peaks:
        band = _nearest_band(peak.freq_hz, bands)
        # Subtract approximate attenuation already provided by boundary/desk controls to avoid double-cutting
        tuning_cut = 0.0
        if peak.freq_hz < 160.0:
            tuning_cut += acoustic_space_db
        if desktop_control and 165.0 <= peak.freq_hz <= 240.0:
            tuning_cut += 4.0
        if low_cutoff_hz is not None and peak.freq_hz <= float(low_cutoff_hz):
            tuning_cut += 4.0

        residual_excess = max(0.0, peak.excess_db - tuning_cut)

        dist_oct = abs(float(np.log2(max(peak.freq_hz, 1.0) / band)))
        if dist_oct > 0.25:
            between_bands.append(
                f"{peak.freq_hz:.1f} Hz ({peak.note}, +{peak.excess_db:.1f} dB) falls between fixed graphic EQ bands"
            )
            target_cut = -min(round(residual_excess * 0.5, 1), 4.0) if residual_excess > 0.0 else 0.0
        else:
            target_cut = -min(round(residual_excess * 0.75, 1), 6.0) if residual_excess > 0.0 else 0.0

        eq_bands[band] = min(eq_bands[band], target_cut)

    eq_bands = {b: round(v, 1) for b, v in eq_bands.items()}

    if profile == "edifier_connex":
        lines = [
            "=== Suggested Tuning Guide — Edifier ConneX ===",
            "• Base mode: Monitor (rear physical LOW knob at 0 dB).",
            f"• Acoustic Space: {acoustic_space}",
            f"• Desktop Control (~200 Hz): {'Enabled (-4 dB)' if desktop_control else 'Disabled'}",
            f"• Low Cutoff: {f'{low_cutoff_hz} Hz' if low_cutoff_hz else 'Off (or 40 Hz)'}",
            "",
            "9-band graphic EQ — residual fine cuts on top of Acoustic Tuning (dB):",
        ]
    else:
        lines = [
            "=== Suggested Tuning Guide — Generic Monitors / Speakers ===",
            "• Start with neutral/flat speaker tone controls (rear bass trim at 0 dB).",
            f"• Boundary / Acoustic Space switch (wall/corner bass trim): {acoustic_space}",
            f"• Desk-bounce / Low-Mid switch (~200 Hz): {'Enabled (-4 dB)' if desktop_control else 'Disabled'}",
            f"• High-pass / Low-cut filter: {f'{low_cutoff_hz} Hz' if low_cutoff_hz else 'Off'}",
            "",
            "10-band graphic EQ — residual cuts if you do not use parametric EQ (dB):",
        ]

    for b in bands:
        label = f"{b} Hz" if b < 1000 else f"{b // 1000} kHz"
        val = eq_bands[b]
        lines.append(f"  - {label:>6}: {val:+.1f} dB" if val != 0.0 else f"  - {label:>6}:  0.0 dB")

    if between_bands:
        lines.append("")
        lines.append("Note — peaks between fixed graphic bands (prefer parametric EQ in EasyEffects / APO):")
        for note in between_bands:
            lines.append(f"  ! {note}")

    lines.append("")
    lines.append("Tip: If you use EasyEffects / parametric EQ below, leave graphic EQ bands at 0 dB to avoid double-cutting.")

    return {
        "profile": profile,
        "acoustic_space": acoustic_space,
        "desktop_control": desktop_control,
        "low_cutoff_hz": low_cutoff_hz,
        "eq_bands": eq_bands,
        "between_bands_note": between_bands,
        "summary": "\n".join(lines),
    }


def default_easyeffects_output_dir() -> Path:
    """Return the default EasyEffects output presets directory (8.x XDG data or 7.x config)."""
    xdg_data = Path.home() / ".local" / "share" / "easyeffects"
    if xdg_data.exists():
        return xdg_data / "output"
    xdg_cfg = Path.home() / ".config" / "easyeffects"
    if xdg_cfg.exists():
        return xdg_cfg / "output"
    return xdg_data / "output"


def export_easyeffects_preset(peaks: list[ResonancePeak]) -> dict[str, Any]:
    """Build an EasyEffects 8.x (and 7.x compatible) output equalizer preset dictionary."""
    sorted_peaks = sorted(peaks, key=lambda p: p.freq_hz)
    bands: dict[str, dict[str, Any]] = {}

    for idx, peak in enumerate(sorted_peaks):
        bands[f"band{idx}"] = {
            "frequency": round(float(peak.freq_hz), 1),
            "gain": round(float(peak.suggested_gain_db), 1),
            "mode": "APO (DR)",
            "mute": False,
            "q": round(float(peak.q_factor), 2),
            "slope": "x1",
            "solo": False,
            "type": "Bell",
            "width": 4.0,
        }

    # Keep a neutral band so the preset remains valid when no peaks exceed the threshold
    if not bands:
        bands["band0"] = {
            "frequency": 125.0,
            "gain": 0.0,
            "mode": "APO (DR)",
            "mute": False,
            "q": 1.0,
            "slope": "x1",
            "solo": False,
            "type": "Bell",
            "width": 4.0,
        }

    return {
        "output": {
            "blocklist": [],
            "plugins_order": ["equalizer#0"],
            "equalizer#0": {
                "balance": 0.0,
                "bypass": False,
                "input-gain": 0.0,
                "output-gain": 0.0,
                "mode": "IIR",
                "num-bands": len(bands),
                "pitch-left": 0.0,
                "pitch-right": 0.0,
                "split-channels": False,
                "left": bands,
                "right": {k: dict(v) for k, v in bands.items()},
            },
        }
    }


def export_equalizer_apo_text(peaks: list[ResonancePeak]) -> str:
    """Export parametric correction filters in Equalizer APO text format."""
    if not peaks:
        return "# No significant resonance peaks detected.\n"

    lines = [
        "# Parametric EQ filters generated by room-sweep",
        "# Preamp: 0.0 dB (cut-only filters)",
    ]
    for idx, peak in enumerate(sorted(peaks, key=lambda p: p.freq_hz), start=1):
        lines.append(
            f"Filter {idx}: ON PK Fc {peak.freq_hz:.1f} Hz "
            f"Gain {peak.suggested_gain_db:.1f} dB Q {peak.q_factor:.2f}"
        )
    return "\n".join(lines) + "\n"


def save_easyeffects_preset(peaks: list[ResonancePeak], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    preset = export_easyeffects_preset(peaks)
    dest.write_text(json.dumps(preset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def save_measurement_csv(result: MeasurementResult, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["freq_hz", "mag_raw_db", "mag_smooth_db", "baseline_db", "excess_db"])
        for f, raw, smooth, base, exc in zip(
            result.freqs_hz,
            result.mag_raw_db,
            result.mag_smooth_db,
            result.baseline_db,
            result.excess_db,
        ):
            writer.writerow([f"{f:.3f}", f"{raw:.3f}", f"{smooth:.3f}", f"{base:.3f}", f"{exc:.3f}"])
    return dest
