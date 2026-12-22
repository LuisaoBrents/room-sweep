"""PyQt6 + Matplotlib dark-theme GUI for acoustic room resonance measurement."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading

# Ensure matplotlib has a writable config/cache directory before importing it.
_default_mpl = Path.home() / ".config" / "matplotlib"
if "MPLCONFIGDIR" not in os.environ:
    try:
        _default_mpl.mkdir(parents=True, exist_ok=True)
        if not os.access(_default_mpl, os.W_OK):
            raise PermissionError
    except OSError:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), f"room-sweep-mpl-{uid}")

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .audio_io import (
    AudioDevice,
    LiveMicMonitor,
    TonePlayer,
    list_sinks,
    list_sources,
    run_sweep_capture,
)
from .dsp import (
    ChannelMode,
    MeasurementResult,
    SweepConfig,
    analyze_recording,
    average_measurements,
    detect_dips,
    detect_resonances,
    fractional_octave_smooth,
    generate_ess,
    generate_synthetic_demo,
)
from .recommendations import (
    TuningProfile,
    build_room_tuning_guide,
    default_easyeffects_output_dir,
    export_easyeffects_preset,
    export_equalizer_apo_text,
    save_easyeffects_preset,
    save_measurement_csv,
)

_DARK_QSS = """
QMainWindow, QWidget {
    background-color: #16181d;
    color: #e6e9ef;
    font-size: 13px;
}
QGroupBox {
    border: 1px solid #2b303a;
    border-radius: 6px;
    margin-top: 12px;
    padding: 14px 8px 8px 8px;
    font-weight: bold;
    color: #9ec5fe;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
}
QComboBox, QDoubleSpinBox, QLineEdit, QListWidget, QTableWidget, QPlainTextEdit {
    background-color: #1f232b;
    border: 1px solid #323846;
    border-radius: 4px;
    padding: 3px 6px;
    color: #e6e9ef;
}
QComboBox QAbstractItemView {
    background-color: #1f232b;
    color: #e6e9ef;
    selection-background-color: #2563eb;
    border: 1px solid #323846;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background-color: #16181d;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background-color: #3a4252;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background-color: #525d73;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QSplitter::handle {
    background-color: #262b36;
}
QSplitter::handle:hover {
    background-color: #3b82f6;
}
QPushButton {
    background-color: #2b313e;
    border: 1px solid #3d4556;
    border-radius: 4px;
    padding: 5px 9px;
    color: #e6e9ef;
}
QPushButton:hover {
    background-color: #363e4f;
}
QPushButton:disabled {
    background-color: #1e2128;
    color: #6b7280;
}
QPushButton#primaryBtn {
    background-color: #2563eb;
    border: 1px solid #3b82f6;
    font-weight: bold;
}
QPushButton#primaryBtn:hover {
    background-color: #1d4ed8;
}
QPushButton#dangerBtn {
    background-color: #7f1d1d;
    border: 1px solid #b91c1c;
}
QPushButton#tableBtn {
    padding: 3px 8px;
    font-size: 12px;
}
QProgressBar {
    background-color: #1f232b;
    border: 1px solid #323846;
    border-radius: 4px;
    text-align: center;
    color: #e6e9ef;
    min-height: 20px;
}
QProgressBar::chunk {
    background-color: #22c55e;
    border-radius: 3px;
}
QTabWidget::pane {
    border: 1px solid #2b303a;
    background-color: #16181d;
}
QTabBar::tab {
    background-color: #1f232b;
    border: 1px solid #2b303a;
    padding: 6px 12px;
    margin-right: 2px;
    color: #aab2c0;
}
QTabBar::tab:selected {
    background-color: #2b313e;
    color: #ffffff;
    border-bottom: 2px solid #3b82f6;
}
QTableWidget {
    alternate-background-color: #1b1f27;
    gridline-color: #2b303a;
}
QHeaderView::section {
    background-color: #232833;
    color: #cbd5e1;
    border: 1px solid #2b303a;
    padding: 4px;
    font-weight: bold;
}
QToolBar {
    background-color: #1b1f27;
    border: none;
    border-bottom: 1px solid #2b303a;
    spacing: 2px;
    padding: 2px;
}
QToolBar QToolButton {
    background-color: #252a34;
    border: 1px solid #323846;
    border-radius: 3px;
    padding: 2px;
    color: #e6e9ef;
}
QToolBar QToolButton:hover {
    background-color: #323a49;
}
"""

_PRESETS: dict[str, tuple[float, float, float]] = {
    "Bass & Low-Mids (25–1000 Hz)": (25.0, 1000.0, 6.0),
    "Fine Bass Resonance (35–350 Hz)": (35.0, 350.0, 8.0),
    "Wide Sweep (25–4000 Hz)": (25.0, 4000.0, 7.0),
    "Custom": (25.0, 1000.0, 6.0),
}

_GUIDE_BAND_MARKERS = (62, 125, 250, 500, 1000, 2000, 4000)
_FREQ_TICKS = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 2000, 4000, 8000, 10000, 20000]
_MAJOR_FREQ_TICKS = [25, 50, 100, 200, 500, 1000, 2000, 4000, 10000]


def _format_freq_tick(val: float, _pos: int) -> str:
    if val >= 1000:
        if val % 1000 == 0:
            return f"{int(val // 1000)}k"
        return f"{val / 1000:.1f}k"
    return f"{int(round(val))}"


def _configure_combo(combo: QComboBox, min_chars: int = 10) -> None:
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(min_chars)
    combo.setMinimumWidth(0)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    combo.currentTextChanged.connect(combo.setToolTip)


def _configure_form(form: QFormLayout) -> None:
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    form.setHorizontalSpacing(6)
    form.setVerticalSpacing(5)
    form.setContentsMargins(6, 4, 6, 4)


def _make_spinbox(
    min_val: float,
    max_val: float,
    default: float,
    suffix: str,
    step: float = 1.0,
    decimals: int = 1,
) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(min_val, max_val)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    spin.setValue(default)
    spin.setSuffix(suffix)
    spin.setMinimumWidth(0)
    spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return spin


class SweepWorker(QThread):
    progress = pyqtSignal(int)
    mic_level = pyqtSignal(float, float)
    finished_result = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(
        self,
        config: SweepConfig,
        sink: str,
        source: str,
        label: str,
        smooth_fraction: float,
    ) -> None:
        super().__init__()
        self.config = config
        self.sink = sink
        self.source = source
        self.label = label
        self.smooth_fraction = smooth_fraction
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            playback, _, inv_filter = generate_ess(self.config)
            rec = run_sweep_capture(
                playback_stereo=playback,
                sample_rate=self.config.sample_rate,
                sink=self.sink,
                source=self.source,
                progress_cb=lambda frac: self.progress.emit(int(round(frac * 100))),
                level_cb=lambda rms, peak: self.mic_level.emit(rms, peak),
                cancel_event=self._cancel_event,
            )
            result = analyze_recording(
                recorded_mono=rec,
                inv_filter=inv_filter,
                config=self.config,
                label=self.label,
                smooth_fraction=self.smooth_fraction,
            )
            self.finished_result.emit(result)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class DarkPlotCanvas(FigureCanvasQTAgg):
    def __init__(self, width: float = 6.0, height: float = 3.8) -> None:
        self.fig = Figure(figsize=(width, height), dpi=100, facecolor="#16181d")
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._style_axes()

    def _style_axes(self, log_freq: bool = False, f_lo: float = 25.0, f_hi: float = 1000.0) -> None:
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


class MainWindow(QMainWindow):
    mic_level_signal = pyqtSignal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("room-sweep — Acoustic Room Resonance Analyzer")
        self.resize(1280, 840)
        self.setMinimumSize(960, 640)
        self.setStyleSheet(_DARK_QSS)

        self._sinks: list[AudioDevice] = []
        self._sources: list[AudioDevice] = []
        self._measurements: list[MeasurementResult] = []
        self._active_result: MeasurementResult | None = None
        self._worker: SweepWorker | None = None
        self._tone_player = TonePlayer()
        self._mic_monitor = LiveMicMonitor(
            on_level=lambda rms, peak: self.mic_level_signal.emit(rms, peak)
        )
        self._sweep_counter = 0

        self.mic_level_signal.connect(self._update_vu_meter)

        self._build_ui()
        self.refresh_devices()
        self._draw_empty_plots()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(6, 6, 6, 6)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setHandleWidth(5)
        self.main_splitter.setChildrenCollapsible(False)
        main_layout.addWidget(self.main_splitter)

        # ---- Left Panel (compact, scrollable, zero horizontal clipping) ----
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left_scroll.setMinimumWidth(350)
        self.left_scroll.setMaximumWidth(520)

        self.left_panel = QWidget()
        self.left_panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        left_layout = QVBoxLayout(self.left_panel)
        left_layout.setContentsMargins(4, 2, 6, 4)
        left_layout.setSpacing(6)
        self.left_scroll.setWidget(self.left_panel)

        # Audio devices
        dev_box = QGroupBox("Audio Devices")
        dev_form = QFormLayout(dev_box)
        _configure_form(dev_form)

        self.sink_combo = QComboBox()
        _configure_combo(self.sink_combo)
        self.source_combo = QComboBox()
        _configure_combo(self.source_combo)
        dev_form.addRow("Output:", self.sink_combo)
        dev_form.addRow("Mic:", self.source_combo)

        dev_btn_row = QHBoxLayout()
        dev_btn_row.setSpacing(6)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setMinimumWidth(0)
        self.refresh_btn.clicked.connect(self.refresh_devices)
        self.vu_toggle_btn = QPushButton("Mic VU")
        self.vu_toggle_btn.setToolTip("Monitor live microphone level (RMS / peak dBFS).")
        self.vu_toggle_btn.setMinimumWidth(0)
        self.vu_toggle_btn.setCheckable(True)
        self.vu_toggle_btn.toggled.connect(self._toggle_mic_monitor)
        self.test_out_btn = QPushButton("440 Hz Test")
        self.test_out_btn.setMinimumWidth(0)
        self.test_out_btn.setToolTip("Play a 440 Hz sine tone on the selected output device.")
        self.test_out_btn.clicked.connect(self._test_output_tone)
        dev_btn_row.addWidget(self.refresh_btn)
        dev_btn_row.addWidget(self.vu_toggle_btn)
        dev_btn_row.addWidget(self.test_out_btn)
        dev_form.addRow(dev_btn_row)

        self.vu_bar = QProgressBar()
        self.vu_bar.setRange(-90, 0)
        self.vu_bar.setValue(-90)
        self.vu_bar.setFormat("VU: idle")
        self.vu_bar.setMinimumWidth(0)
        self._set_vu_color("#22c55e")
        dev_form.addRow("VU:", self.vu_bar)
        left_layout.addWidget(dev_box)

        # Sweep parameters
        cfg_box = QGroupBox("Sweep Settings (Farina ESS)")
        cfg_form = QFormLayout(cfg_box)
        _configure_form(cfg_form)

        self.preset_combo = QComboBox()
        _configure_combo(self.preset_combo)
        self.preset_combo.addItems(list(_PRESETS.keys()))
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        cfg_form.addRow("Preset:", self.preset_combo)

        freq_row = QHBoxLayout()
        freq_row.setSpacing(4)
        self.f_start_spin = _make_spinbox(15.0, 500.0, 25.0, " Hz", step=5.0, decimals=0)
        self.f_end_spin = _make_spinbox(100.0, 20000.0, 1000.0, " Hz", step=50.0, decimals=0)
        dash_lbl = QLabel("–")
        dash_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        freq_row.addWidget(self.f_start_spin, stretch=1)
        freq_row.addWidget(dash_lbl)
        freq_row.addWidget(self.f_end_spin, stretch=1)
        cfg_form.addRow("Range:", freq_row)

        dur_lvl_row = QHBoxLayout()
        dur_lvl_row.setSpacing(4)
        self.duration_spin = _make_spinbox(1.0, 20.0, 6.0, " s", step=0.5, decimals=1)
        self.level_spin = _make_spinbox(-40.0, -3.0, -18.0, " dBFS", step=1.0, decimals=0)
        dur_lvl_row.addWidget(self.duration_spin, stretch=1)
        dur_lvl_row.addWidget(self.level_spin, stretch=1)
        cfg_form.addRow("Dur./Level:", dur_lvl_row)

        self.f_start_spin.valueChanged.connect(self._mark_preset_custom)
        self.f_end_spin.valueChanged.connect(self._mark_preset_custom)
        self.duration_spin.valueChanged.connect(self._mark_preset_custom)

        self.channel_combo = QComboBox()
        _configure_combo(self.channel_combo, min_chars=8)
        self.channel_combo.addItem("Both (L + R)", "both")
        self.channel_combo.addItem("Left (L)", "left")
        self.channel_combo.addItem("Right (R)", "right")
        cfg_form.addRow("Channel:", self.channel_combo)

        self.smooth_combo = QComboBox()
        _configure_combo(self.smooth_combo, min_chars=8)
        self.smooth_combo.addItem("1/24 octave (detailed)", 24.0)
        self.smooth_combo.addItem("1/12 octave (default)", 12.0)
        self.smooth_combo.addItem("1/6 octave (smooth)", 6.0)
        self.smooth_combo.addItem("1/3 octave (wide)", 3.0)
        self.smooth_combo.setCurrentIndex(1)
        self.smooth_combo.currentIndexChanged.connect(self._on_smoothing_changed)
        cfg_form.addRow("Smooth:", self.smooth_combo)
        left_layout.addWidget(cfg_box)

        # Execution controls
        run_box = QGroupBox("Run")
        run_layout = QVBoxLayout(run_box)
        run_layout.setContentsMargins(6, 4, 6, 6)
        run_layout.setSpacing(6)

        self.label_edit = QLineEdit()
        self.label_edit.setMinimumWidth(0)
        self.label_edit.setPlaceholderText("Optional label (e.g., Baseline / With EQ)")
        run_layout.addWidget(self.label_edit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.start_btn = QPushButton("Start Sweep")
        self.start_btn.setObjectName("primaryBtn")
        self.start_btn.setMinimumWidth(0)
        self.start_btn.clicked.connect(self.start_sweep)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setMinimumWidth(0)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_sweep)
        btn_row.addWidget(self.start_btn, stretch=2)
        btn_row.addWidget(self.cancel_btn, stretch=1)
        run_layout.addLayout(btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setMinimumWidth(0)
        run_layout.addWidget(self.progress_bar)

        self.demo_btn = QPushButton("Load Synthetic Demo")
        self.demo_btn.setMinimumWidth(0)
        self.demo_btn.clicked.connect(self.load_demo)
        run_layout.addWidget(self.demo_btn)
        left_layout.addWidget(run_box)

        # Saved measurements list
        list_box = QGroupBox("Saved Measurements")
        list_layout = QVBoxLayout(list_box)
        list_layout.setContentsMargins(6, 4, 6, 6)
        list_layout.setSpacing(5)
        hint_lbl = QLabel("Check items to overlay or average")
        hint_lbl.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: normal;")
        list_layout.addWidget(hint_lbl)

        self.meas_list = QListWidget()
        self.meas_list.setMinimumHeight(110)
        self.meas_list.setMinimumWidth(0)
        self.meas_list.currentRowChanged.connect(self._on_measurement_selected)
        self.meas_list.itemChanged.connect(self._on_measurement_check_changed)
        list_layout.addWidget(self.meas_list, stretch=1)

        list_btn_row = QHBoxLayout()
        list_btn_row.setSpacing(6)
        self.avg_btn = QPushButton("Average Selected")
        self.avg_btn.setMinimumWidth(0)
        self.avg_btn.clicked.connect(self.compute_average)
        self.del_btn = QPushButton("Remove")
        self.del_btn.setMinimumWidth(0)
        self.del_btn.clicked.connect(self.delete_measurement)
        list_btn_row.addWidget(self.avg_btn)
        list_btn_row.addWidget(self.del_btn)
        list_layout.addLayout(list_btn_row)
        left_layout.addWidget(list_box, stretch=1)

        self.main_splitter.addWidget(self.left_scroll)

        # ---- Right Panel ----
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 2, 4, 4)
        right_layout.setSpacing(6)

        self.banner_label = QLabel(
            "Tip: place the microphone at ear height and disable noise suppression / echo cancellation before measuring."
        )
        self.banner_label.setWordWrap(True)
        self.banner_label.setStyleSheet(
            "background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 6px; color: #cbd5e1;"
        )
        right_layout.addWidget(self.banner_label)

        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.setHandleWidth(5)
        right_splitter.setChildrenCollapsible(False)
        right_layout.addWidget(right_splitter, stretch=1)

        # Plots (top right) with zoom/pan/save PNG toolbar
        self.plot_tabs = QTabWidget()
        self.fr_tab = PlotTabWidget()
        self.excess_tab = PlotTabWidget()
        self.ir_tab = PlotTabWidget()
        self.fr_canvas = self.fr_tab.canvas
        self.excess_canvas = self.excess_tab.canvas
        self.ir_canvas = self.ir_tab.canvas
        self.plot_tabs.addTab(self.fr_tab, "Frequency Response")
        self.plot_tabs.addTab(self.excess_tab, "Resonance Excess (Δ dB)")
        self.plot_tabs.addTab(self.ir_tab, "Impulse Response")
        right_splitter.addWidget(self.plot_tabs)

        # Results tabs (bottom right)
        self.info_tabs = QTabWidget()

        # Tab 1: Detected peaks
        peaks_widget = QWidget()
        peaks_layout = QVBoxLayout(peaks_widget)
        peaks_layout.setContentsMargins(6, 6, 6, 6)
        self.peaks_table = QTableWidget(0, 6)
        self.peaks_table.setHorizontalHeaderLabels(
            ["Hz", "Note", "Excess (+dB)", "Q", "Cut (dB)", "Audition"]
        )
        self.peaks_table.setAlternatingRowColors(True)
        self.peaks_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        v_header = self.peaks_table.verticalHeader()
        if v_header is not None:
            v_header.setVisible(False)
            v_header.setDefaultSectionSize(34)
        h_header = self.peaks_table.horizontalHeader()
        if h_header is not None:
            h_header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        peaks_layout.addWidget(self.peaks_table)

        stop_row = QHBoxLayout()
        stop_row.addStretch()
        self.stop_tone_btn = QPushButton("Stop Tone")
        self.stop_tone_btn.clicked.connect(self._tone_player.stop)
        stop_row.addWidget(self.stop_tone_btn)
        peaks_layout.addLayout(stop_row)
        self.info_tabs.addTab(peaks_widget, "Detected Peaks")

        # Tab 2: Speaker tuning guide (generic & Edifier ConneX)
        guide_widget = QWidget()
        guide_layout = QVBoxLayout(guide_widget)
        guide_layout.setContentsMargins(6, 6, 6, 6)
        guide_layout.setSpacing(6)
        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("Speaker profile:"))
        self.profile_combo = QComboBox()
        self.profile_combo.addItem("Generic Monitors (10-band EQ)", "generic")
        self.profile_combo.addItem("Edifier ConneX (9-band EQ)", "edifier_connex")
        self.profile_combo.currentIndexChanged.connect(self._refresh_guide_text)
        profile_row.addWidget(self.profile_combo, stretch=1)
        guide_layout.addLayout(profile_row)

        self.guide_text = QPlainTextEdit()
        self.guide_text.setReadOnly(True)
        self.guide_text.setStyleSheet("font-family: monospace; font-size: 13px;")
        guide_layout.addWidget(self.guide_text)
        self.info_tabs.addTab(guide_widget, "Speaker Tuning Guide")

        # Tab 3: Export EQ
        export_widget = QWidget()
        export_layout = QVBoxLayout(export_widget)
        export_layout.setContentsMargins(6, 6, 6, 6)
        export_layout.setSpacing(6)

        preset_name_row = QHBoxLayout()
        preset_name_row.addWidget(QLabel("EasyEffects preset name:"))
        self.ee_preset_name_edit = QLineEdit("room-sweep-eq")
        self.ee_preset_name_edit.setPlaceholderText("room-sweep-eq")
        preset_name_row.addWidget(self.ee_preset_name_edit, stretch=1)
        export_layout.addLayout(preset_name_row)

        self.export_preview_tabs = QTabWidget()
        self.apo_preview = QPlainTextEdit()
        self.apo_preview.setReadOnly(True)
        self.apo_preview.setStyleSheet("font-family: monospace; font-size: 12px;")
        self.ee_json_preview = QPlainTextEdit()
        self.ee_json_preview.setReadOnly(True)
        self.ee_json_preview.setStyleSheet("font-family: monospace; font-size: 12px;")
        self.export_preview_tabs.addTab(self.apo_preview, "Equalizer APO")
        self.export_preview_tabs.addTab(self.ee_json_preview, "EasyEffects JSON")
        export_layout.addWidget(self.export_preview_tabs)

        exp_btn_row = QHBoxLayout()
        exp_btn_row.setSpacing(6)
        self.install_ee_btn = QPushButton("Install in EasyEffects")
        self.install_ee_btn.setObjectName("primaryBtn")
        self.install_ee_btn.clicked.connect(self.install_easyeffects_preset)
        self.save_ee_btn = QPushButton("Save (.json)")
        self.save_ee_btn.clicked.connect(self.save_easyeffects_dialog)
        self.copy_apo_btn = QPushButton("Copy APO")
        self.copy_apo_btn.clicked.connect(self.copy_apo_to_clipboard)
        self.copy_json_btn = QPushButton("Copy JSON")
        self.copy_json_btn.clicked.connect(self.copy_json_to_clipboard)
        self.save_csv_btn = QPushButton("Export CSV")
        self.save_csv_btn.clicked.connect(self.save_csv_dialog)
        exp_btn_row.addWidget(self.install_ee_btn)
        exp_btn_row.addWidget(self.save_ee_btn)
        exp_btn_row.addWidget(self.copy_apo_btn)
        exp_btn_row.addWidget(self.copy_json_btn)
        exp_btn_row.addWidget(self.save_csv_btn)
        export_layout.addLayout(exp_btn_row)
        self.info_tabs.addTab(export_widget, "Export EQ")

        right_splitter.addWidget(self.info_tabs)
        right_splitter.setSizes([490, 290])
        self.main_splitter.addWidget(right_panel)
        self.main_splitter.setSizes([380, 900])

    # ---- Devices & VU ----
    def refresh_devices(self) -> None:
        prev_sink = self.sink_combo.currentData()
        prev_source = self.source_combo.currentData()

        self._sinks = list_sinks()
        self._sources = list_sources(include_monitors=False)

        self.sink_combo.clear()
        for idx, dev in enumerate(self._sinks):
            label = dev.display_label()
            self.sink_combo.addItem(label, dev.name)
            self.sink_combo.setItemData(idx, f"{label}\n({dev.name})", Qt.ItemDataRole.ToolTipRole)
        if prev_sink:
            found = self.sink_combo.findData(prev_sink)
            if found >= 0:
                self.sink_combo.setCurrentIndex(found)
        self.sink_combo.setToolTip(self.sink_combo.currentText())

        self.source_combo.clear()
        for idx, dev in enumerate(self._sources):
            label = dev.display_label()
            self.source_combo.addItem(label, dev.name)
            self.source_combo.setItemData(idx, f"{label}\n({dev.name})", Qt.ItemDataRole.ToolTipRole)
        if prev_source:
            found = self.source_combo.findData(prev_source)
            if found >= 0:
                self.source_combo.setCurrentIndex(found)
        self.source_combo.setToolTip(self.source_combo.currentText())

    def _current_sink(self) -> str:
        return str(self.sink_combo.currentData() or "@DEFAULT_SINK@")

    def _current_source(self) -> str:
        return str(self.source_combo.currentData() or "@DEFAULT_SOURCE@")

    def _current_profile(self) -> TuningProfile:
        val = self.profile_combo.currentData()
        return "edifier_connex" if val == "edifier_connex" else "generic"

    def _set_vu_color(self, hex_color: str) -> None:
        self.vu_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {hex_color}; border-radius: 3px; }}"
        )

    def _toggle_mic_monitor(self, checked: bool) -> None:
        if checked:
            try:
                self._mic_monitor.start(source=self._current_source())
                self.vu_toggle_btn.setText("Stop Mic")
            except Exception as exc:
                self.vu_toggle_btn.setChecked(False)
                QMessageBox.warning(self, "Microphone", f"Could not open microphone: {exc}")
        else:
            self._mic_monitor.stop()
            self.vu_toggle_btn.setText("Mic VU")
            self.vu_bar.setValue(-90)
            self.vu_bar.setFormat("VU: idle")
            self._set_vu_color("#22c55e")

    def _update_vu_meter(self, rms_db: float, peak_db: float) -> None:
        val = int(round(max(-90.0, min(0.0, peak_db))))
        self.vu_bar.setValue(val)
        self.vu_bar.setFormat(f"RMS {rms_db:.0f} | Peak {peak_db:.0f} dBFS")
        if peak_db >= -1.0:
            self._set_vu_color("#ef4444")
        elif peak_db >= -6.0:
            self._set_vu_color("#f59e0b")
        else:
            self._set_vu_color("#22c55e")

    # ---- Sweep & Measurements ----
    def _apply_preset(self, text: str) -> None:
        if text == "Custom" or text not in _PRESETS:
            return
        f_start, f_end, dur = _PRESETS[text]
        for spin, val in (
            (self.f_start_spin, f_start),
            (self.f_end_spin, f_end),
            (self.duration_spin, dur),
        ):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)

    def _mark_preset_custom(self) -> None:
        if self.preset_combo.currentText() != "Custom":
            self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentText("Custom")
            self.preset_combo.blockSignals(False)

    def _on_smoothing_changed(self) -> None:
        if self._active_result is None:
            return
        res = self._active_result
        fraction = float(self.smooth_combo.currentData() or 12.0)

        smooth = fractional_octave_smooth(res.freqs_hz, res.mag_raw_db, fraction)
        baseline = fractional_octave_smooth(res.freqs_hz, res.mag_raw_db, 0.75)

        ref_lo = max(float(res.freqs_hz[0]) * 1.5, 150.0)
        ref_hi = min(float(res.freqs_hz[-1]) * 0.85, 800.0)
        ref_mask = (res.freqs_hz >= ref_lo) & (res.freqs_hz <= ref_hi)
        if not np.any(ref_mask):
            ref_mask = np.ones_like(res.freqs_hz, dtype=bool)
        offset = float(np.median(smooth[ref_mask]))

        res.mag_smooth_db = smooth - offset
        res.baseline_db = baseline - offset
        res.excess_db = res.mag_smooth_db - res.baseline_db
        res.peaks = detect_resonances(res.freqs_hz, res.mag_smooth_db, res.baseline_db)
        res.dips = detect_dips(res.freqs_hz, res.mag_smooth_db, res.baseline_db)

        row = self._find_measurement_row(res)
        if row is not None:
            item = self.meas_list.item(row)
            if item is not None:
                self.meas_list.blockSignals(True)
                item.setText(f"{res.label}  [{len(res.peaks)} peaks]")
                self.meas_list.blockSignals(False)

        self._display_result(res)

    def _find_measurement_row(self, target: MeasurementResult) -> int | None:
        for idx, item in enumerate(self._measurements):
            if item is target:
                return idx
        return None

    def _current_config(self) -> SweepConfig:
        channel: ChannelMode = self.channel_combo.currentData() or "both"
        return SweepConfig(
            sample_rate=48000,
            f_start=float(self.f_start_spin.value()),
            f_end=float(self.f_end_spin.value()),
            duration_s=float(self.duration_spin.value()),
            level_dbfs=float(self.level_spin.value()),
            channel=channel,
        )

    def start_sweep(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            cfg = self._current_config()
            cfg.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Settings", str(exc))
            return

        if self.vu_toggle_btn.isChecked():
            self.vu_toggle_btn.setChecked(False)
        self._tone_player.stop()

        self._sweep_counter += 1
        ch_label = {"both": "L+R", "left": "L", "right": "R"}[cfg.channel]
        custom_label = self.label_edit.text().strip()
        label = custom_label if custom_label else f"Sweep #{self._sweep_counter} ({ch_label})"
        smooth = float(self.smooth_combo.currentData() or 12.0)

        self._worker = SweepWorker(
            config=cfg,
            sink=self._current_sink(),
            source=self._current_source(),
            label=label,
            smooth_fraction=smooth,
        )
        self._worker.progress.connect(self.progress_bar.setValue)
        self._worker.mic_level.connect(self._update_vu_meter)
        self._worker.finished_result.connect(self._on_sweep_done)
        self._worker.failed.connect(self._on_sweep_failed)
        self._worker.cancelled.connect(self._on_sweep_cancelled)

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self._set_banner(
            f"Output: {self.sink_combo.currentText()} | Mic: {self.source_combo.currentText()}\n"
            f"Running sweep ({cfg.f_start:.0f}–{cfg.f_end:.0f} Hz, {cfg.duration_s:.1f} s, {cfg.level_dbfs:.1f} dBFS)... please stay quiet.",
            "info",
        )
        self._worker.start()

    def cancel_sweep(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def _on_sweep_done(self, result: MeasurementResult) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.add_measurement(result)

    def _on_sweep_failed(self, err: str) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self._set_banner(f"Measurement error: {err}", "warn")
        QMessageBox.critical(self, "Sweep Error", err)

    def _on_sweep_cancelled(self) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self._set_banner("Measurement cancelled.", "info")

    def load_demo(self) -> None:
        smooth = float(self.smooth_combo.currentData() or 12.0)
        demo = generate_synthetic_demo(self._current_config(), smooth_fraction=smooth)
        self.add_measurement(demo)

    def add_measurement(self, result: MeasurementResult) -> None:
        self._measurements.append(result)
        self.meas_list.blockSignals(True)
        item = QListWidgetItem(f"{result.label}  [{len(result.peaks)} peaks]")
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Unchecked)
        self.meas_list.addItem(item)
        self.meas_list.setCurrentRow(len(self._measurements) - 1)
        self.meas_list.blockSignals(False)
        self._display_result(result)

    def _on_measurement_selected(self, row: int) -> None:
        if 0 <= row < len(self._measurements):
            self._display_result(self._measurements[row])

    def _on_measurement_check_changed(self, _item: QListWidgetItem) -> None:
        if self._active_result is not None:
            self._plot_fr(self._active_result)
            self._plot_excess(self._active_result)

    def _checked_overlays(self, active: MeasurementResult) -> list[MeasurementResult]:
        overlays: list[MeasurementResult] = []
        for idx in range(min(self.meas_list.count(), len(self._measurements))):
            item = self.meas_list.item(idx)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                candidate = self._measurements[idx]
                if candidate is not active:
                    overlays.append(candidate)
        return overlays

    def compute_average(self) -> None:
        selected: list[MeasurementResult] = []
        for idx in range(self.meas_list.count()):
            item = self.meas_list.item(idx)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                selected.append(self._measurements[idx])
        if len(selected) < 2:
            QMessageBox.information(
                self,
                "Multipoint Average",
                "Check at least 2 measurements in the list to compute an average.",
            )
            return
        try:
            avg = average_measurements(selected, label=f"Average ({len(selected)} runs)")
        except ValueError as exc:
            QMessageBox.warning(self, "Multipoint Average", str(exc))
            return
        self.add_measurement(avg)

    def delete_measurement(self) -> None:
        row = self.meas_list.currentRow()
        if not (0 <= row < len(self._measurements)):
            return
        self.meas_list.takeItem(row)
        self._measurements.pop(row)
        if self._measurements:
            new_row = min(row, len(self._measurements) - 1)
            self.meas_list.setCurrentRow(new_row)
            self._display_result(self._measurements[new_row])
        else:
            self._active_result = None
            self._draw_empty_plots()
            self._clear_peaks_table()
            self.guide_text.clear()
            self.apo_preview.clear()
            self.ee_json_preview.clear()

    # ---- Visualization & Export ----
    def _set_banner(self, text: str, kind: str = "info") -> None:
        if kind == "warn":
            self.banner_label.setStyleSheet(
                "background-color: #451a03; border: 1px solid #d97706; border-radius: 4px; padding: 6px; color: #fde68a;"
            )
        else:
            self.banner_label.setStyleSheet(
                "background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 6px; color: #cbd5e1;"
            )
        self.banner_label.setText(text)

    def _refresh_guide_text(self) -> None:
        if self._active_result is None:
            self.guide_text.clear()
            return
        guide = build_room_tuning_guide(
            self._active_result.peaks,
            self._active_result.freqs_hz,
            self._active_result.excess_db,
            profile=self._current_profile(),
        )
        self.guide_text.setPlainText(guide["summary"])

    def _display_result(self, result: MeasurementResult) -> None:
        self._active_result = result

        status = (
            f"{result.label} | Mic peak: {result.peak_input_dbfs:.1f} dBFS | "
            f"SNR: {result.snr_db:.1f} dB | Latency: {result.latency_ms:.1f} ms | "
            f"Peaks: {len(result.peaks)}"
        )
        if result.warnings:
            self._set_banner(f"{status}\n! " + " | ".join(result.warnings), "warn")
        else:
            self._set_banner(status, "info")

        self._plot_fr(result)
        self._plot_excess(result)
        self._plot_ir(result)
        self._fill_peaks_table(result)
        self._refresh_guide_text()

        self.apo_preview.setPlainText(export_equalizer_apo_text(result.peaks))
        self.ee_json_preview.setPlainText(
            json.dumps(export_easyeffects_preset(result.peaks), indent=2, ensure_ascii=False)
        )

    def _draw_empty_plots(self) -> None:
        for canvas, title, xlabel, ylabel in (
            (self.fr_canvas, "Frequency Response", "Frequency (Hz)", "Relative magnitude (dB)"),
            (self.excess_canvas, "Resonance Excess (Δ dB)", "Frequency (Hz)", "Excess (dB)"),
            (self.ir_canvas, "Impulse Response", "Time (ms)", "Normalized amplitude"),
        ):
            canvas.ax.clear()
            canvas._style_axes()
            canvas.ax.set_title(title, fontsize=10)
            canvas.ax.set_xlabel(xlabel, fontsize=9)
            canvas.ax.set_ylabel(ylabel, fontsize=9)
            canvas.fig.tight_layout()
            canvas.draw_idle()

    def _plot_fr(self, result: MeasurementResult) -> None:
        f_lo = float(result.freqs_hz[0])
        f_hi = float(result.freqs_hz[-1])
        ax = self.fr_canvas.ax
        ax.clear()
        ax.set_xscale("log")
        ax.plot(result.freqs_hz, result.mag_raw_db, color="#475569", linewidth=0.7, alpha=0.5, label="Raw")
        ax.plot(result.freqs_hz, result.mag_smooth_db, color="#38bdf8", linewidth=2.0, label=result.label)
        ax.plot(result.freqs_hz, result.baseline_db, color="#a78bfa", linestyle="--", linewidth=1.2, label="Baseline")

        all_smooth = [result.mag_smooth_db]
        overlay_colors = ["#22c55e", "#f472b6", "#facc15", "#2dd4bf", "#c084fc"]
        for i, other in enumerate(self._checked_overlays(result)):
            ax.plot(
                other.freqs_hz,
                other.mag_smooth_db,
                color=overlay_colors[i % len(overlay_colors)],
                linewidth=1.5,
                alpha=0.85,
                label=f"{other.label} (compare)",
            )
            all_smooth.append(other.mag_smooth_db)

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

        ax.set_xlim(f_lo, f_hi)
        ax.set_ylim(y_min, y_max)
        self.fr_canvas._style_axes(log_freq=True, f_lo=f_lo, f_hi=f_hi)
        ax.set_title(f"Frequency Response — {result.label}", fontsize=10)
        ax.set_xlabel("Frequency (Hz)", fontsize=9)
        ax.set_ylabel("Relative magnitude (dB)", fontsize=9)
        ax.legend(
            loc="lower left",
            facecolor="#1b1f27",
            edgecolor="#323846",
            labelcolor="#e6e9ef",
            fontsize=8,
        )
        self.fr_canvas.fig.tight_layout()
        self.fr_canvas.draw_idle()

    def _plot_excess(self, result: MeasurementResult) -> None:
        f_lo = float(result.freqs_hz[0])
        f_hi = float(result.freqs_hz[-1])
        ax = self.excess_canvas.ax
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
        overlay_colors = ["#22c55e", "#f472b6", "#facc15", "#2dd4bf", "#c084fc"]
        max_exc = float(np.max(result.excess_db))
        min_exc = float(np.min(result.excess_db))
        for i, other in enumerate(self._checked_overlays(result)):
            ax.plot(
                other.freqs_hz,
                other.excess_db,
                color=overlay_colors[i % len(overlay_colors)],
                linewidth=1.4,
                alpha=0.85,
                label=f"{other.label} (compare)",
            )
            max_exc = max(max_exc, float(np.max(other.excess_db)))
            min_exc = min(min_exc, float(np.min(other.excess_db)))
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
        ax.set_xlim(f_lo, f_hi)
        ax.set_ylim(min(-8.0, math.floor(min_exc) - 2.0), max(10.0, math.ceil(max_exc) + 3.0))
        self.excess_canvas._style_axes(log_freq=True, f_lo=f_lo, f_hi=f_hi)
        ax.set_title("Resonance Excess (Smoothed − Baseline)", fontsize=10)
        ax.set_xlabel("Frequency (Hz)", fontsize=9)
        ax.set_ylabel("Excess (dB)", fontsize=9)
        ax.legend(facecolor="#1b1f27", edgecolor="#323846", labelcolor="#e6e9ef", fontsize=8)
        self.excess_canvas.fig.tight_layout()
        self.excess_canvas.draw_idle()

    def _plot_ir(self, result: MeasurementResult) -> None:
        ax = self.ir_canvas.ax
        ax.clear()
        peak_amp = float(np.max(np.abs(result.impulse_response))) or 1.0
        ir_norm = result.impulse_response / peak_amp
        ax.plot(result.impulse_time_ms, ir_norm, color="#34d399", linewidth=1.0)
        ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=0.8)
        ax.set_ylim(-1.1, 1.1)
        self.ir_canvas._style_axes(log_freq=False)
        ax.set_title(f"Impulse Response (latency {result.latency_ms:.1f} ms)", fontsize=10)
        ax.set_xlabel("Time (ms)", fontsize=9)
        ax.set_ylabel("Normalized amplitude", fontsize=9)
        self.ir_canvas.fig.tight_layout()
        self.ir_canvas.draw_idle()

    def _clear_peaks_table(self) -> None:
        # Immediately hide and detach cell widgets to prevent ghost overlays at (0, 0).
        for old_row in range(self.peaks_table.rowCount()):
            old_w = self.peaks_table.cellWidget(old_row, 5)
            if old_w is not None:
                self.peaks_table.removeCellWidget(old_row, 5)
                old_w.hide()
                old_w.setParent(None)
                old_w.deleteLater()
        self.peaks_table.clearContents()
        self.peaks_table.setRowCount(0)

    def _fill_peaks_table(self, result: MeasurementResult) -> None:
        self._clear_peaks_table()
        self.peaks_table.setRowCount(len(result.peaks))
        for row, peak in enumerate(result.peaks):
            vals = [
                f"{peak.freq_hz:.1f}",
                peak.note,
                f"+{peak.excess_db:.1f}",
                f"{peak.q_factor:.2f}",
                f"{peak.suggested_gain_db:.1f}",
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.peaks_table.setItem(row, col, item)

            btn = QPushButton("Play Tone")
            btn.setObjectName("tableBtn")
            btn.clicked.connect(lambda _, f=peak.freq_hz: self._play_peak_tone(f))
            self.peaks_table.setCellWidget(row, 5, btn)

    def _test_output_tone(self) -> None:
        ch: ChannelMode = self.channel_combo.currentData() or "both"
        level = float(self.level_spin.value())
        try:
            self._tone_player.play(
                freq_hz=440.0,
                duration_s=2.0,
                level_dbfs=level,
                sink=self._current_sink(),
                channel=ch,
            )
            self._set_banner(
                f"Playing 440 Hz test tone ({level:.1f} dBFS) on output: {self.sink_combo.currentText()}",
                "info",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Output Test", f"Failed to play test tone: {exc}")

    def _play_peak_tone(self, freq_hz: float) -> None:
        ch: ChannelMode = self.channel_combo.currentData() or "both"
        level = float(self.level_spin.value())
        try:
            self._tone_player.play(
                freq_hz=freq_hz,
                duration_s=2.5,
                level_dbfs=level,
                sink=self._current_sink(),
                channel=ch,
            )
            self._set_banner(
                f"Auditioning {freq_hz:.1f} Hz ({level:.1f} dBFS) on output: {self.sink_combo.currentText()}",
                "info",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Tone Audition", f"Failed to play tone: {exc}")

    def _preset_filename(self) -> str:
        raw = self.ee_preset_name_edit.text().strip() or "room-sweep-eq"
        if raw.endswith(".json"):
            return raw
        return f"{raw}.json"

    def install_easyeffects_preset(self) -> None:
        if self._active_result is None:
            QMessageBox.information(self, "Export", "No measurement selected.")
            return
        dest = default_easyeffects_output_dir() / self._preset_filename()
        if dest.exists():
            reply = QMessageBox.question(
                self,
                "Overwrite Preset?",
                f"The preset '{dest.stem}' already exists at:\n{dest}\n\nOverwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        saved = save_easyeffects_preset(self._active_result.peaks, dest)
        self._set_banner(
            f"Installed EasyEffects preset: {saved} — open EasyEffects → Output → Presets → '{saved.stem}'.",
            "info",
        )
        QMessageBox.information(
            self,
            "Preset Installed",
            f"Preset saved to:\n{saved}\n\nIn EasyEffects, open Output → Presets and load:\n{saved.stem}",
        )

    def save_easyeffects_dialog(self) -> None:
        if self._active_result is None:
            QMessageBox.information(self, "Export", "No measurement selected.")
            return
        default_dir = default_easyeffects_output_dir()
        initial = str((default_dir if default_dir.exists() else Path.home()) / self._preset_filename())
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save EasyEffects Preset",
            initial,
            "JSON (*.json)",
        )
        if not path:
            return
        saved = save_easyeffects_preset(self._active_result.peaks, path)
        QMessageBox.information(self, "Preset Saved", f"Preset saved to:\n{saved}")

    def copy_apo_to_clipboard(self) -> None:
        text = self.apo_preview.toPlainText()
        if not text:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
            self._set_banner("Equalizer APO filters copied to clipboard.", "info")

    def copy_json_to_clipboard(self) -> None:
        text = self.ee_json_preview.toPlainText()
        if not text:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
            self._set_banner("EasyEffects JSON preset copied to clipboard.", "info")

    def save_csv_dialog(self) -> None:
        if self._active_result is None:
            QMessageBox.information(self, "Export CSV", "No measurement selected.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Frequency Curve CSV",
            str(Path.home() / "room-sweep-curve.csv"),
            "CSV (*.csv)",
        )
        if not path:
            return
        saved = save_measurement_csv(self._active_result, path)
        QMessageBox.information(self, "CSV Saved", f"Data exported to:\n{saved}")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._mic_monitor.stop()
        self._tone_player.stop()
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)
        super().closeEvent(event)


def launch_gui() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
