"""Speaker-agnostic tuning guide and EQ exporters (EasyEffects, Equalizer APO, CSV)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .dsp import MeasurementResult, ResonancePeak

STANDARD_EQ_BANDS = (31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)


@dataclass
class TuningGuide:
    eq_bands: dict[int, float]
    placement_notes: list[str]
    between_bands_note: list[str]
    summary: str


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
) -> TuningGuide:
    """Generate speaker-agnostic placement notes and a 10-band graphic EQ approximation."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    excess = np.asarray(excess_db, dtype=np.float64)

    sub_excess = _max_excess_in_band(freqs, excess, 35.0, 65.0)
    corner_excess = _max_excess_in_band(freqs, excess, 65.0, 160.0)
    desk_excess = _max_excess_in_band(freqs, excess, 165.0, 250.0)

    placement_notes: list[str] = []
    if sub_excess >= 4.0:
        placement_notes.append(
            f"Sub-bass buildup (35–65 Hz, +{sub_excess:.1f} dB): "
            "typical room mode or boundary loading; pull speakers slightly away from walls/corners if possible."
        )
    if corner_excess >= 3.0:
        placement_notes.append(
            f"Low-bass buildup (65–160 Hz, +{corner_excess:.1f} dB): "
            "likely wall/corner coupling; if your speakers have a rear bass/boundary trim, test a small cut and re-measure."
        )
    if desk_excess >= 3.0:
        placement_notes.append(
            f"Upper-bass/low-mid hump (165–250 Hz, +{desk_excess:.1f} dB): "
            "often desk-bounce / SBIR reflection; try angling monitors up on stands/pads or shifting front/back."
        )
    if not placement_notes:
        placement_notes.append(
            "No severe broad bass buildup detected across 35–250 Hz."
        )

    eq_bands: dict[int, float] = {b: 0.0 for b in STANDARD_EQ_BANDS}
    between_bands: list[str] = []

    for peak in peaks:
        band = _nearest_band(peak.freq_hz, STANDARD_EQ_BANDS)
        dist_oct = abs(float(np.log2(max(peak.freq_hz, 1.0) / band)))
        if dist_oct > 0.25:
            between_bands.append(
                f"{peak.freq_hz:.1f} Hz ({peak.note}, +{peak.excess_db:.1f} dB) falls between fixed graphic EQ bands"
            )
            target_cut = -min(round(peak.excess_db * 0.5, 1), 4.0)
        else:
            target_cut = -min(round(peak.excess_db * 0.75, 1), 6.0)

        eq_bands[band] = min(eq_bands[band], target_cut)

    eq_bands = {b: round(v, 1) for b, v in eq_bands.items()}

    lines = [
        "=== Room Tuning Guide (Speaker-Agnostic) ===",
        "Placement & acoustic observations:",
    ]
    for note in placement_notes:
        lines.append(f"• {note}")

    lines.append("")
    lines.append("10-band graphic EQ — cut-only approximation (if not using parametric EQ):")

    for b in STANDARD_EQ_BANDS:
        label = f"{b} Hz" if b < 1000 else f"{b // 1000} kHz"
        val = eq_bands[b]
        lines.append(f"  - {label:>6}: {val:+.1f} dB" if val != 0.0 else f"  - {label:>6}:  0.0 dB")

    if between_bands:
        lines.append("")
        lines.append("Note — peaks between fixed graphic bands (prefer parametric EQ in EasyEffects / APO):")
        for note in between_bands:
            lines.append(f"  ! {note}")

    lines.append("")
    lines.append(
        "Tip: If you apply parametric filters in EasyEffects / APO below, leave any graphic EQ "
        "or speaker tone controls flat (0 dB) to avoid double-cutting."
    )

    return TuningGuide(
        eq_bands=eq_bands,
        placement_notes=placement_notes,
        between_bands_note=between_bands,
        summary="\n".join(lines),
    )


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
