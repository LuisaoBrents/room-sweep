"""Matplotlib dark-theme plotting widgets and rendering helpers for room-sweep."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile

import numpy as np


def ensure_writable_mplconfigdir() -> None:
    """Ensure Matplotlib has a writable config/cache directory before import."""
    if "MPLCONFIGDIR" in os.environ:
        return
    default_mpl = Path.home() / ".config" / "matplotlib"
    try:
        default_mpl.mkdir(parents=True, exist_ok=True)
        if not os.access(default_mpl, os.W_OK):
            raise PermissionError
    except OSError:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), f"room-sweep-mpl-{uid}")


ensure_writable_mplconfigdir()

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from PyQt6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from .dsp import MeasurementResult

_GUIDE_BAND_MARKERS = (31, 62, 125, 250, 500, 1000, 2000, 4000)
_FREQ_TICKS = [
    20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
    630, 800, 1000, 2000, 4000, 8000, 10000, 20000,
]
_MAJOR_FREQ_TICKS = [25, 50, 100, 200, 500, 1000, 2000, 4000, 10000]
_OVERLAY_COLORS = ("#22c55e", "#f472b6", "#facc15", "#2dd4bf", "#c084fc")


def _format_freq_tick(val: float, _pos: int) -> str:
    if val >= 1000:
        if val % 1000 == 0:
            return f"{int(val // 1000)}k"
        return f"{val / 1000:.1f}k"
    return f"{int(round(val))}"


def _style_legend(ax, loc: str = "best") -> None:
    ax.legend(
        loc=loc,
        facecolor="#1b1f27",
        edgecolor="#323846",
        labelcolor="#e6e9ef",
        fontsize=8,
    )


def _plot_overlays(
    ax,
    overlays: list[MeasurementResult],
    attr_name: str,
    linewidth: float,
) -> list[np.ndarray]:
    plotted: list[np.ndarray] = []
    for idx, other in enumerate(overlays):
        y_vals = getattr(other, attr_name)
        ax.plot(
            other.freqs_hz,
            y_vals,
            color=_OVERLAY_COLORS[idx % len(_OVERLAY_COLORS)],
            linewidth=linewidth,
            alpha=0.85,
            label=f"{other.label} (compare)",
        )
        plotted.append(y_vals)
    return plotted


class DarkPlotCanvas(FigureCanvasQTAgg):
    def __init__(self, width: float = 6.0, height: float = 3.8) -> None:
        self.fig = Figure(figsize=(width, height), dpi=100, facecolor="#16181d")
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.style_axes()

    def style_axes(self, log_freq: bool = False, f_lo: float = 25.0, f_hi: float = 1000.0) -> None:
        self.ax.set_facecolor("#1b1f27")
        self.ax.tick_params(colors="#cbd5e1", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color("#323846")
        self.ax.xaxis.label.set_color("#e6e9ef")
        self.ax.yaxis.label.set_color("#e6e9ef")
        self.ax.title.set_color("#e6e9ef")
        self.ax.grid(True, which="major", color="#323a48", linestyle="-", linewidth=0.6)
        self.ax.grid(True, which="minor", color="#252a35", linestyle=":", linewidth=0.5)
        if log_freq:
            major = [t for t in _MAJOR_FREQ_TICKS if f_lo <= t <= f_hi]
            if not major:
                major = [t for t in _FREQ_TICKS if f_lo <= t <= f_hi]
            if major:
                self.ax.xaxis.set_major_locator(FixedLocator(major))
                self.ax.xaxis.set_major_formatter(FuncFormatter(_format_freq_tick))
                self.ax.xaxis.set_minor_formatter(NullFormatter())


class PlotTabWidget(QWidget):
    """Bundles a DarkPlotCanvas with its Matplotlib zoom/pan/save toolbar."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = DarkPlotCanvas()
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setIconSize(self.toolbar.iconSize() * 0.8)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)


def draw_empty_plots(
    fr_canvas: DarkPlotCanvas,
    excess_canvas: DarkPlotCanvas,
    ir_canvas: DarkPlotCanvas,
) -> None:
    for canvas, title, xlabel, ylabel in (
        (fr_canvas, "Frequency Response", "Frequency (Hz)", "Relative magnitude (dB)"),
        (excess_canvas, "Resonance Excess (Δ dB)", "Frequency (Hz)", "Excess (dB)"),
        (ir_canvas, "Impulse Response", "Time (ms)", "Normalized amplitude"),
    ):
        canvas.ax.clear()
        canvas.style_axes()
        canvas.ax.set_title(title, fontsize=10)
        canvas.ax.set_xlabel(xlabel, fontsize=9)
        canvas.ax.set_ylabel(ylabel, fontsize=9)
        canvas.fig.tight_layout()
        canvas.draw_idle()


def plot_frequency_response(
    canvas: DarkPlotCanvas,
    result: MeasurementResult,
    overlays: list[MeasurementResult],
) -> None:
    f_lo = float(result.freqs_hz[0])
    f_hi = float(result.freqs_hz[-1])
    ax = canvas.ax
    ax.clear()
    ax.set_xscale("log")
    ax.plot(result.freqs_hz, result.mag_raw_db, color="#475569", linewidth=0.7, alpha=0.5, label="Raw")
    ax.plot(result.freqs_hz, result.mag_smooth_db, color="#38bdf8", linewidth=2.0, label=result.label)
    ax.plot(result.freqs_hz, result.baseline_db, color="#a78bfa", linestyle="--", linewidth=1.2, label="Baseline")

    all_smooth = [result.mag_smooth_db, *_plot_overlays(ax, overlays, "mag_smooth_db", linewidth=1.5)]

    lo_val = float(min(np.min(arr) for arr in all_smooth))
    hi_val = float(max(np.max(arr) for arr in all_smooth))
    y_min = max(-35.0, min(-18.0, math.floor(lo_val) - 4.0))
    y_max = min(30.0, max(18.0, math.ceil(hi_val) + 6.0))

    xaxis_tf = ax.get_xaxis_transform()
    for b in _GUIDE_BAND_MARKERS:
        if f_lo <= b <= f_hi:
            ax.axvline(b, color="#334155", linestyle=":", linewidth=0.9)
            ax.text(
                b,
                0.98,
                f"{b}Hz" if b < 1000 else f"{b // 1000}k",
                transform=xaxis_tf,
                color="#94a3b8",
                fontsize=7,
                ha="center",
                va="top",
            )

    for peak in result.peaks:
        ax.scatter([peak.freq_hz], [peak.raw_db], color="#f97316", s=46, zorder=5)
        ax.annotate(
            f"{peak.freq_hz:.0f} Hz ({peak.note})\n+{peak.excess_db:.1f} dB",
            xy=(peak.freq_hz, peak.raw_db),
            xytext=(0, 8),
            textcoords="offset points",
            color="#fdba74",
            fontsize=7.5,
            ha="center",
        )

    for i, dip in enumerate(result.dips):
        ax.scatter(
            [dip.freq_hz],
            [dip.raw_db],
            color="#22d3ee",
            marker="v",
            s=30,
            alpha=0.85,
            zorder=4,
            label="Dip / null" if i == 0 else None,
        )

    ax.set_xlim(f_lo, f_hi)
    ax.set_ylim(y_min, y_max)
    canvas.style_axes(log_freq=True, f_lo=f_lo, f_hi=f_hi)
    ax.set_title(f"Frequency Response — {result.label}", fontsize=10)
    ax.set_xlabel("Frequency (Hz)", fontsize=9)
    ax.set_ylabel("Relative magnitude (dB)", fontsize=9)
    _style_legend(ax, loc="lower left")
    canvas.fig.tight_layout()
    canvas.draw_idle()


def plot_resonance_excess(
    canvas: DarkPlotCanvas,
    result: MeasurementResult,
    overlays: list[MeasurementResult],
) -> None:
    f_lo = float(result.freqs_hz[0])
    f_hi = float(result.freqs_hz[-1])
    ax = canvas.ax
    ax.clear()
    ax.set_xscale("log")
    ax.plot(result.freqs_hz, result.excess_db, color="#fb923c", linewidth=1.8, label=result.label)
    ax.axhline(0.0, color="#64748b", linewidth=0.9)
    ax.axhline(3.0, color="#eab308", linestyle="--", linewidth=0.9, label="+3 dB threshold")
    ax.fill_between(
        result.freqs_hz,
        0.0,
        result.excess_db,
        where=(result.excess_db > 0),
        color="#f97316",
        alpha=0.25,
    )

    overlay_vals = _plot_overlays(ax, overlays, "excess_db", linewidth=1.4)
    all_excess = [result.excess_db, *overlay_vals]
    max_exc = float(max(np.max(arr) for arr in all_excess))
    min_exc = float(min(np.min(arr) for arr in all_excess))

    for peak in result.peaks:
        ax.scatter([peak.freq_hz], [peak.excess_db], color="#ef4444", s=42, zorder=5)
        ax.annotate(
            f"{peak.freq_hz:.1f} Hz",
            xy=(peak.freq_hz, peak.excess_db),
            xytext=(0, 8),
            textcoords="offset points",
            color="#fecaca",
            fontsize=7.5,
            ha="center",
        )

    for i, dip in enumerate(result.dips):
        ax.scatter(
            [dip.freq_hz],
            [dip.depth_db],
            color="#22d3ee",
            marker="v",
            s=30,
            alpha=0.85,
            zorder=4,
            label="Dip / null" if i == 0 else None,
        )

    ax.set_xlim(f_lo, f_hi)
    ax.set_ylim(min(-8.0, math.floor(min_exc) - 2.0), max(10.0, math.ceil(max_exc) + 3.0))
    canvas.style_axes(log_freq=True, f_lo=f_lo, f_hi=f_hi)
    ax.set_title("Resonance Excess (Smoothed − Baseline)", fontsize=10)
    ax.set_xlabel("Frequency (Hz)", fontsize=9)
    ax.set_ylabel("Excess (dB)", fontsize=9)
    _style_legend(ax)
    canvas.fig.tight_layout()
    canvas.draw_idle()


def plot_impulse_response(canvas: DarkPlotCanvas, result: MeasurementResult) -> None:
    ax = canvas.ax
    ax.clear()
    if result.impulse_response is None or result.impulse_time_ms is None:
        canvas.style_axes(log_freq=False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "Impulse response is not available for multipoint averages.\n"
            "Select an individual measurement to inspect its IR.",
            transform=ax.transAxes,
            color="#94a3b8",
            fontsize=10,
            ha="center",
            va="center",
        )
        ax.set_title(f"Impulse Response — {result.label}", fontsize=10)
        canvas.fig.tight_layout()
        canvas.draw_idle()
        return

    peak_amp = float(np.max(np.abs(result.impulse_response))) or 1.0
    ir_norm = result.impulse_response / peak_amp
    ax.plot(result.impulse_time_ms, ir_norm, color="#34d399", linewidth=1.0)
    ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=0.8)
    ax.set_ylim(-1.1, 1.1)
    canvas.style_axes(log_freq=False)
    ax.set_title(f"Impulse Response (latency {result.latency_ms:.1f} ms)", fontsize=10)
    ax.set_xlabel("Time (ms)", fontsize=9)
    ax.set_ylabel("Normalized amplitude", fontsize=9)
    canvas.fig.tight_layout()
    canvas.draw_idle()
