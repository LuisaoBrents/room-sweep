"""Unit tests for DSP, recommendations, exporters, CLI, and headless PyQt6 GUI."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from scipy import signal
from scipy.io import wavfile

from room_sweep.audio_io import (
    _build_play_command,
    _read_parec_stream,
    _write_temp_wav,
    check_audio_tools,
)
from room_sweep.dsp import (
    SweepConfig,
    analyze_recording,
    average_measurements,
    biquad_peaking_sos,
    format_curve_ascii,
    freq_to_note,
    generate_ess,
    generate_synthetic_demo,
    reanalyze_measurement,
    sample_curve_by_octave,
)
from room_sweep.recommendations import (
    STANDARD_EQ_BANDS,
    TuningGuide,
    build_room_tuning_guide,
    default_easyeffects_output_dir,
    export_easyeffects_preset,
    export_equalizer_apo_text,
    save_easyeffects_preset,
    save_measurement_csv,
)


class TestDSP(unittest.TestCase):
    def test_freq_to_note(self) -> None:
        self.assertEqual(freq_to_note(440.0), "A4")
        self.assertEqual(freq_to_note(155.6), "D#3")
        self.assertEqual(freq_to_note(92.5), "F#2")

    def test_flat_room_deconvolution(self) -> None:
        cfg = SweepConfig(
            sample_rate=48000,
            f_start=25.0,
            f_end=1000.0,
            duration_s=4.0,
            level_dbfs=-12.0,
        )
        playback, inv_filter = generate_ess(cfg)
        delay_ms_expected = 40.0
        delay_samples = int(round((delay_ms_expected / 1000.0) * cfg.sample_rate))
        rec = np.concatenate([np.zeros(delay_samples), playback[:, 0].astype(np.float64)])

        result = analyze_recording(rec, inv_filter, cfg, label="Flat")

        self.assertAlmostEqual(result.latency_ms, delay_ms_expected, delta=2.0)
        mask = (result.freqs_hz >= 40.0) & (result.freqs_hz <= 800.0)
        ripple = float(np.max(result.mag_smooth_db[mask]) - np.min(result.mag_smooth_db[mask]))
        self.assertLess(ripple, 0.5, f"Excessive passband ripple: {ripple:.3f} dB")
        self.assertEqual(len(result.peaks), 0)
        self.assertFalse(result.clipped)

    def test_edge_margin_prevents_false_boundary_peaks(self) -> None:
        cfg = SweepConfig(
            sample_rate=48000,
            f_start=25.0,
            f_end=400.0,
            duration_s=4.0,
            level_dbfs=-18.0,
        )
        playback, inv_filter = generate_ess(cfg)
        rec = playback[:, 0].astype(np.float64)
        # Search up to 400 Hz on a 25-400 Hz sweep: edge margin must ignore fade roll-off.
        result = analyze_recording(rec, inv_filter, cfg, label="EdgeCheck", analysis_f_max=400.0)
        self.assertEqual(len(result.peaks), 0)
        self.assertEqual(len(result.dips), 0)

    def test_resonant_room_with_harmonics_and_noise(self) -> None:
        cfg = SweepConfig(
            sample_rate=48000,
            f_start=25.0,
            f_end=1000.0,
            duration_s=5.0,
            level_dbfs=-12.0,
        )
        playback, inv_filter = generate_ess(cfg)
        delay_samples = int(round(0.028 * cfg.sample_rate))
        sig = np.concatenate([np.zeros(delay_samples), playback[:, 0].astype(np.float64)])

        sos = np.vstack(
            [
                biquad_peaking_sos(92.5, 8.0, 5.5, cfg.sample_rate),
                biquad_peaking_sos(156.0, 9.0, 5.0, cfg.sample_rate),
            ]
        )
        sig = signal.sosfilt(sos, sig)
        sig = sig + 0.08 * (sig**2)
        rng = np.random.default_rng(123)
        sig = 0.5 * sig + rng.normal(0.0, 0.0005, size=len(sig))

        result = analyze_recording(sig, inv_filter, cfg, label="Resonant")
        self.assertAlmostEqual(result.latency_ms, 28.0, delta=2.0)
        self.assertGreaterEqual(len(result.peaks), 2)

        def _find_near(target_hz: float):
            for p in result.peaks:
                if abs(p.freq_hz - target_hz) / target_hz <= 0.03:
                    return p
            return None

        p1 = _find_near(92.5)
        p2 = _find_near(156.0)
        self.assertIsNotNone(p1, f"92.5 Hz peak not found: {result.peaks}")
        self.assertIsNotNone(p2, f"156.0 Hz peak not found: {result.peaks}")
        assert p1 is not None and p2 is not None
        self.assertEqual(p1.note, "F#2")
        self.assertEqual(p2.note, "D#3")
        self.assertGreater(p1.q_factor, 1.2)
        self.assertLess(p1.suggested_gain_db, 0.0)
        self.assertGreater(p2.q_factor, 1.2)
        self.assertLess(p2.suggested_gain_db, 0.0)

    def test_multipoint_averaging(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=3.5)
        playback, inv_filter = generate_ess(cfg)
        base = playback[:, 0].astype(np.float64)

        s1 = signal.sosfilt(
            np.vstack(
                [
                    biquad_peaking_sos(156.0, 8.0, 5.0, cfg.sample_rate),
                    biquad_peaking_sos(85.0, 7.0, 5.0, cfg.sample_rate),
                ]
            ),
            base,
        )
        s2 = signal.sosfilt(
            np.vstack(
                [
                    biquad_peaking_sos(156.0, 8.0, 5.0, cfg.sample_rate),
                    biquad_peaking_sos(240.0, 7.0, 5.0, cfg.sample_rate),
                ]
            ),
            base,
        )
        r1 = analyze_recording(s1, inv_filter, cfg, label="Pos1")
        r2 = analyze_recording(s2, inv_filter, cfg, label="Pos2")
        avg = average_measurements([r1, r2])

        idx_shared = int(np.argmin(np.abs(avg.freqs_hz - 156.0)))
        idx_local = int(np.argmin(np.abs(avg.freqs_hz - 85.0)))
        self.assertGreater(avg.excess_db[idx_shared], avg.excess_db[idx_local] + 2.0)
        self.assertTrue(any(abs(p.freq_hz - 156.0) / 156.0 <= 0.04 for p in avg.peaks))

    def test_q_factor_distinguishes_wide_and_narrow_peaks(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=5.0)
        playback, inv_filter = generate_ess(cfg)
        sig = playback[:, 0].astype(np.float64)
        sos = np.vstack(
            [
                biquad_peaking_sos(90.0, 8.0, 2.5, cfg.sample_rate),
                biquad_peaking_sos(220.0, 8.0, 7.0, cfg.sample_rate),
            ]
        )
        sig = signal.sosfilt(sos, sig)
        result = analyze_recording(sig, inv_filter, cfg, label="QTest")
        p_wide = next((p for p in result.peaks if abs(p.freq_hz - 90.0) / 90.0 <= 0.05), None)
        p_narrow = next((p for p in result.peaks if abs(p.freq_hz - 220.0) / 220.0 <= 0.05), None)
        self.assertIsNotNone(p_wide)
        self.assertIsNotNone(p_narrow)
        assert p_wide is not None and p_narrow is not None
        self.assertNotEqual(p_wide.q_factor, 5.0)
        self.assertNotEqual(p_narrow.q_factor, 5.0)
        self.assertGreater(p_narrow.q_factor, p_wide.q_factor)

    def test_detect_dips_and_ascii_curve(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=4.0)
        playback, inv_filter = generate_ess(cfg)
        sig = signal.sosfilt(
            biquad_peaking_sos(140.0, -8.0, 4.0, cfg.sample_rate),
            playback[:, 0].astype(np.float64),
        )
        result = analyze_recording(sig, inv_filter, cfg, label="DipTest")
        self.assertGreaterEqual(len(result.dips), 1)
        dip = next((d for d in result.dips if abs(d.freq_hz - 140.0) / 140.0 <= 0.05), None)
        self.assertIsNotNone(dip, f"140 Hz dip not found: {result.dips}")
        assert dip is not None
        self.assertLess(dip.depth_db, -4.0)

        rows_3 = sample_curve_by_octave(result, bands_per_octave=3)
        rows_12 = sample_curve_by_octave(result, bands_per_octave=12)
        self.assertGreater(len(rows_12), len(rows_3))

        ascii_chart = format_curve_ascii(result, bands_per_octave=3)
        self.assertIn("Full curve (1/3 octave)", ascii_chart)
        self.assertIn("Linearity", ascii_chart)

    def test_cli_full_curve_and_export_csv(self) -> None:
        from room_sweep.__main__ import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "curve.csv"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(
                    [
                        "--demo",
                        "--full-curve",
                        "--smooth",
                        "6",
                        "--max-eq-freq",
                        "250",
                        "--export-csv",
                        str(csv_path),
                    ]
                )
            self.assertEqual(code, 0)
            out = buf.getvalue()
            self.assertIn("Full curve (1/12 octave)", out)
            self.assertIn("Detected dips / cancellations", out)
            self.assertIn("Room Tuning Guide (Speaker-Agnostic)", out)
            self.assertTrue(csv_path.exists())
            self.assertIn("freq_hz,mag_raw_db", csv_path.read_text(encoding="utf-8"))

    def test_low_snr_no_signal_warning(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=2.0)
        _, inv_filter = generate_ess(cfg)
        rng = np.random.default_rng(7)
        n_total = int((cfg.lead_silence_s + cfg.duration_s + cfg.trail_silence_s) * cfg.sample_rate)
        noise = rng.normal(0.0, 0.002, size=n_total)
        result = analyze_recording(noise, inv_filter, cfg, label="Silence")
        self.assertLess(result.snr_db, 6.0)
        self.assertTrue(any("No sweep signal detected" in w for w in result.warnings))

    def test_demo_right_channel(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=4.0, channel="right")
        demo = generate_synthetic_demo(cfg)
        self.assertGreater(demo.snr_db, 15.0)
        self.assertGreaterEqual(len(demo.peaks), 2)
        self.assertFalse(any("No sweep signal detected" in w for w in demo.warnings))

    def test_reanalyze_matches_initial_and_keeps_raw_aligned(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=4.0)
        playback, inv_filter = generate_ess(cfg)
        sig = signal.sosfilt(
            biquad_peaking_sos(120.0, 7.5, 5.0, cfg.sample_rate),
            playback[:, 0].astype(np.float64),
        )
        initial_12 = analyze_recording(sig, inv_filter, cfg, smooth_fraction=12.0)
        fresh_6 = analyze_recording(sig, inv_filter, cfg, smooth_fraction=6.0)
        reanalyzed_6 = reanalyze_measurement(initial_12, smooth_fraction=6.0)

        np.testing.assert_allclose(reanalyzed_6.mag_raw_db, fresh_6.mag_raw_db, atol=1e-9)
        np.testing.assert_allclose(reanalyzed_6.mag_smooth_db, fresh_6.mag_smooth_db, atol=1e-9)
        np.testing.assert_allclose(reanalyzed_6.baseline_db, fresh_6.baseline_db, atol=1e-9)
        np.testing.assert_allclose(reanalyzed_6.excess_db, fresh_6.excess_db, atol=1e-9)

        ref_mask = (reanalyzed_6.freqs_hz >= 150.0) & (reanalyzed_6.freqs_hz <= 800.0)
        raw_med = float(np.median(reanalyzed_6.mag_raw_db[ref_mask]))
        smooth_med = float(np.median(reanalyzed_6.mag_smooth_db[ref_mask]))
        self.assertAlmostEqual(smooth_med, 0.0, delta=1e-6)
        self.assertAlmostEqual(raw_med, smooth_med, delta=0.5)

    def test_average_has_no_fake_ir_and_reanalyzes_cleanly(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=3.5)
        d1 = generate_synthetic_demo(cfg, smooth_fraction=12.0)
        d2 = generate_synthetic_demo(cfg, smooth_fraction=12.0)
        avg = average_measurements([d1, d2], smooth_fraction=12.0)

        self.assertIsNone(avg.impulse_response)
        self.assertIsNone(avg.impulse_time_ms)

        reavg = reanalyze_measurement(avg, smooth_fraction=6.0, analysis_f_max=250.0)
        self.assertIsNone(reavg.impulse_response)
        ref_mask = (reavg.freqs_hz >= 150.0) & (reavg.freqs_hz <= 800.0)
        self.assertAlmostEqual(float(np.median(reavg.mag_smooth_db[ref_mask])), 0.0, delta=1e-6)
        self.assertAlmostEqual(float(np.median(reavg.mag_raw_db[ref_mask])), 0.0, delta=0.5)

    def test_baseline_no_out_of_band_droop_near_f_end(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=4.0)
        playback, inv_filter = generate_ess(cfg)
        rec = playback[:, 0].astype(np.float64)
        result = analyze_recording(rec, inv_filter, cfg, label="FlatBandEdge")
        mask = (result.freqs_hz >= 40.0) & (result.freqs_hz <= 950.0)
        self.assertLess(float(np.max(np.abs(result.excess_db[mask]))), 1.0)

    def test_peak_near_max_eq_freq_boundary_is_detected(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=4.0)
        playback, inv_filter = generate_ess(cfg)
        sig = signal.sosfilt(
            biquad_peaking_sos(285.0, 7.5, 3.5, cfg.sample_rate),
            playback[:, 0].astype(np.float64),
        )
        result = analyze_recording(sig, inv_filter, cfg, label="EdgePeak", analysis_f_max=300.0)
        self.assertTrue(
            any(abs(p.freq_hz - 285.0) / 285.0 <= 0.04 for p in result.peaks),
            f"285 Hz peak not detected near 300 Hz boundary: {result.peaks}",
        )

    def test_speaker_rolloff_does_not_trigger_false_dip(self) -> None:
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=4.0)
        playback, inv_filter = generate_ess(cfg)
        fs = cfg.sample_rate
        sos = np.vstack(
            [
                signal.butter(4, 50.0, btype="highpass", fs=fs, output="sos"),
                biquad_peaking_sos(38.0, -1.5, 5.0, fs),
                biquad_peaking_sos(175.0, -8.0, 4.0, fs),
            ]
        )
        sig = signal.sosfilt(sos, playback[:, 0].astype(np.float64))
        result = analyze_recording(sig, inv_filter, cfg, label="RolloffCheck")
        self.assertTrue(
            any(abs(d.freq_hz - 175.0) / 175.0 <= 0.05 for d in result.dips),
            f"Genuine 175 Hz dip not detected: {result.dips}",
        )
        self.assertFalse(
            any(d.freq_hz < 50.0 for d in result.dips),
            f"False roll-off dip detected below 50 Hz: {result.dips}",
        )


class TestAudioIOHelpers(unittest.TestCase):
    def test_check_audio_tools_reports_missing(self) -> None:
        with mock.patch("room_sweep.audio_io.shutil.which", return_value=None):
            missing = check_audio_tools()
            self.assertIn("pactl", missing)
            self.assertIn("parec", missing)
            self.assertIn("pw-play or paplay", missing)

    def test_write_temp_wav_is_int16_stereo(self) -> None:
        audio = np.zeros((4800, 2), dtype=np.float32)
        audio[:, 0] = 0.5
        audio[:, 1] = -0.5
        path = _write_temp_wav(audio, 48000)
        try:
            sr, data = wavfile.read(path)
            self.assertEqual(sr, 48000)
            self.assertEqual(data.dtype, np.int16)
            self.assertEqual(data.shape, (4800, 2))
            self.assertGreater(int(data[0, 0]), 16000)
            self.assertLess(int(data[0, 1]), -16000)
        finally:
            os.remove(path)

    def test_build_play_command_prefers_pw_play(self) -> None:
        with mock.patch("room_sweep.audio_io.shutil.which", return_value="/usr/bin/pw-play"):
            cmd_default = _build_play_command("/tmp/test.wav", "@DEFAULT_SINK@")
            self.assertEqual(cmd_default, ["pw-play", "--media-role", "Music", "/tmp/test.wav"])
            cmd_target = _build_play_command("/tmp/test.wav", "bluez_output.test.1")
            self.assertEqual(
                cmd_target,
                ["pw-play", "--media-role", "Music", "--target", "bluez_output.test.1", "/tmp/test.wav"],
            )
        with mock.patch("room_sweep.audio_io.shutil.which", return_value=None):
            cmd_fb = _build_play_command("/tmp/test.wav", "bluez_output.test.1")
            self.assertEqual(
                cmd_fb,
                ["paplay", "--volume=65536", "--client-name=room-sweep", "-d", "bluez_output.test.1", "/tmp/test.wav"],
            )

    def test_parec_stream_reader_buffers_unaligned_chunks(self) -> None:
        expected = np.array([0.25, -0.5, 0.75, -0.125, 0.0, 1.0], dtype="<f4")
        raw = expected.tobytes()
        # Split into odd, unaligned byte chunks (3, 5, 1, 7, 2, rest)
        cuts = [0, 3, 8, 9, 16, 18, len(raw)]
        parts = [raw[a:b] for a, b in zip(cuts, cuts[1:])]

        class _ChunkedStream:
            def __init__(self, chunks: list[bytes]) -> None:
                self._it = iter(chunks)

            def read(self, _n: int) -> bytes:
                return next(self._it, b"")

        received: list[np.ndarray] = []
        stop = threading.Event()
        _read_parec_stream(_ChunkedStream(parts), stop, received.append)
        got = np.concatenate(received)
        np.testing.assert_array_equal(got, expected)

    def test_run_sh_preserves_caller_cwd(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        run_sh = repo_root / "run.sh"
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [str(run_sh), "--demo", "--export-csv", "out.csv"],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out_csv = Path(tmp) / "out.csv"
            self.assertTrue(out_csv.exists())
            self.assertIn("freq_hz,mag_raw_db", out_csv.read_text(encoding="utf-8"))


class TestRecommendationsAndExport(unittest.TestCase):
    def test_guides_and_exporters(self) -> None:
        demo = generate_synthetic_demo()
        self.assertGreaterEqual(len(demo.peaks), 2)

        guide = build_room_tuning_guide(demo.peaks, demo.freqs_hz, demo.excess_db)
        self.assertIsInstance(guide, TuningGuide)
        self.assertEqual(tuple(guide.eq_bands.keys()), STANDARD_EQ_BANDS)
        self.assertIn("Speaker-Agnostic", guide.summary)
        self.assertTrue(len(guide.placement_notes) >= 1)
        self.assertTrue(all(v <= 0.0 for v in guide.eq_bands.values()))

        preset = export_easyeffects_preset(demo.peaks)
        self.assertIn("output", preset)
        self.assertEqual(preset["output"]["blocklist"], [])
        eq = preset["output"]["equalizer#0"]
        self.assertEqual(preset["output"]["plugins_order"], ["equalizer#0"])
        self.assertEqual(eq["num-bands"], len(demo.peaks))
        self.assertEqual(eq["pitch-left"], 0.0)
        self.assertEqual(eq["pitch-right"], 0.0)
        self.assertEqual(eq["left"]["band0"]["type"], "Bell")
        self.assertFalse(eq["split-channels"])
        self.assertEqual(default_easyeffects_output_dir().name, "output")

        apo = export_equalizer_apo_text(demo.peaks)
        self.assertIn("Filter 1: ON PK Fc", apo)

        with tempfile.TemporaryDirectory() as tmp:
            json_path = save_easyeffects_preset(demo.peaks, Path(tmp) / "preset.json")
            csv_path = save_measurement_csv(demo, Path(tmp) / "curve.csv")
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["output"]["equalizer#0"]["num-bands"], len(demo.peaks))
            self.assertTrue(csv_path.exists())
            self.assertIn("freq_hz,mag_raw_db", csv_path.read_text(encoding="utf-8"))


class TestHeadlessGUI(unittest.TestCase):
    def test_mainwindow_demo_and_widgets(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication
        from room_sweep.gui import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        win.load_demo()
        self.assertEqual(win.meas_list.count(), 1)
        self.assertGreaterEqual(win.peaks_table.rowCount(), 2)
        self.assertIn("Speaker-Agnostic", win.guide_text.toPlainText())

        self.assertIn("Filter 1:", win.apo_preview.toPlainText())
        ee_preview = json.loads(win.ee_json_preview.toPlainText())
        self.assertEqual(ee_preview["output"]["blocklist"], [])
        self.assertEqual(ee_preview["output"]["equalizer#0"]["pitch-left"], 0.0)

        # Verify dips table populates from a synthetic recording with a dip
        cfg = SweepConfig(sample_rate=48000, f_start=25.0, f_end=1000.0, duration_s=3.5)
        playback, inv_filter = generate_ess(cfg)
        dip_sig = signal.sosfilt(
            biquad_peaking_sos(140.0, -8.0, 4.0, cfg.sample_rate),
            playback[:, 0].astype(np.float64),
        )
        dip_res = analyze_recording(dip_sig, inv_filter, cfg, label="DipRun")
        win.add_measurement(dip_res)
        self.assertGreaterEqual(win.dips_table.rowCount(), 1)

        # Overlay two measurements and compute average (IR must be None, not copied)
        win.load_demo()
        win.meas_list.item(0).setCheckState(Qt.CheckState.Checked)
        win.meas_list.item(2).setCheckState(Qt.CheckState.Checked)
        win.compute_average()
        self.assertEqual(win.meas_list.count(), 4)
        self.assertIsNone(win._active_result.impulse_response)

        # Max EQ dynamically filters detected peaks
        win.meas_list.setCurrentRow(0)
        win.max_eq_spin.setValue(120.0)
        app.processEvents()
        self.assertTrue(all(p.freq_hz <= 120.0 for p in win._active_result.peaks))
        win.max_eq_spin.setValue(300.0)
        app.processEvents()

        # Preset change must preserve user-calibrated output level
        win.level_spin.setValue(-22.0)
        win.preset_combo.setCurrentText("Fine Bass Resonance (35–350 Hz)")
        self.assertEqual(win.level_spin.value(), -22.0)
        self.assertEqual(win.f_end_spin.value(), 350.0)

        # Live smoothing change recomputes active display cleanly
        win.smooth_combo.setCurrentIndex(2)  # 1/6 octave
        app.processEvents()
        self.assertEqual(win.peaks_table.rowCount(), len(win._active_result.peaks))

        # Verify zero horizontal clipping in left panel at 1280x840 and 1024x700
        for w, h in ((1280, 840), (1024, 700)):
            win.resize(w, h)
            win.show()
            app.processEvents()
            vp_w = win.left_scroll.viewport().width()
            self.assertLessEqual(
                win.left_panel.minimumSizeHint().width(),
                vp_w,
                f"Left panel exceeds viewport ({win.left_panel.minimumSizeHint().width()} > {vp_w}) at {w}x{h}",
            )
            for ctrl in (
                win.sink_combo,
                win.source_combo,
                win.preset_combo,
                win.f_start_spin,
                win.f_end_spin,
                win.duration_spin,
                win.level_spin,
                win.channel_combo,
                win.smooth_combo,
                win.max_eq_spin,
                win.label_edit,
                win.start_btn,
                win.cancel_btn,
                win.meas_list,
            ):
                right_edge = ctrl.mapTo(win.left_panel, ctrl.rect().bottomRight()).x()
                self.assertLessEqual(
                    right_edge,
                    win.left_panel.width(),
                    f"Control {ctrl} clipped ({right_edge} > {win.left_panel.width()}) at {w}x{h}",
                )

        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
