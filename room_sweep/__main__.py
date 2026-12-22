"""CLI and GUI entry point for room-sweep."""

from __future__ import annotations

import argparse
import sys

from .audio_io import list_sinks, list_sources, play_tone_sync, resolve_device, run_sweep_capture
from .dsp import (
    MeasurementResult,
    SweepConfig,
    analyze_recording,
    format_curve_ascii,
    generate_ess,
    generate_synthetic_demo,
)
from .recommendations import (
    TuningProfile,
    build_room_tuning_guide,
    export_equalizer_apo_text,
    save_easyeffects_preset,
    save_measurement_csv,
)


def _normalize_profile(raw: str) -> TuningProfile:
    return "edifier_connex" if raw == "edifier-connex" else "generic"


def _print_result(
    result: MeasurementResult,
    full_curve: bool = False,
    profile: TuningProfile = "generic",
) -> None:
    print(f"\n=== {result.label} ===")
    print(
        f"Mic peak: {result.peak_input_dbfs:.1f} dBFS | "
        f"SNR: {result.snr_db:.1f} dB | Latency: {result.latency_ms:.1f} ms"
    )
    for w in result.warnings:
        print(f"WARNING: {w}")

    print("\n" + format_curve_ascii(result, bands_per_octave=12 if full_curve else 3))

    print("\nDetected resonance peaks:")
    if not result.peaks:
        print("  (no significant peaks above threshold)")
    else:
        for idx, p in enumerate(result.peaks, start=1):
            print(
                f"  {idx}. {p.freq_hz:6.1f} Hz ({p.note:<3}) | "
                f"+{p.excess_db:4.1f} dB | Q={p.q_factor:4.2f} | "
                f"Suggested cut: {p.suggested_gain_db:+.1f} dB"
            )

    print("\nDetected dips / cancellations (do NOT boost narrow phase/SBIR nulls!):")
    if not result.dips:
        print("  (no deep dips below -4 dB in the analyzed range)")
    else:
        for idx, d in enumerate(result.dips, start=1):
            print(
                f"  {idx}. {d.freq_hz:6.1f} Hz ({d.note:<3}) | "
                f"{d.depth_db:+5.1f} dB | Width: {d.bandwidth_hz:4.1f} Hz"
            )

    guide = build_room_tuning_guide(result.peaks, result.freqs_hz, result.excess_db, profile=profile)
    print("\n" + guide["summary"])
    print("\nEqualizer APO:")
    print(export_equalizer_apo_text(result.peaks).rstrip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="room-sweep",
        description="Automated acoustic room resonance analyzer (Farina ESS) for Linux.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--devices", action="store_true", help="List detected output sinks and microphones.")
    mode.add_argument("--demo", action="store_true", help="Run analysis on a synthetic corner-desk recording.")
    mode.add_argument("--sweep", action="store_true", help="Run a live room sweep from the CLI.")
    mode.add_argument(
        "--test-tone",
        nargs="?",
        const=440.0,
        type=float,
        default=None,
        metavar="HZ",
        help="Play a sine test tone (default: 440 Hz) to verify speaker output or audition a frequency.",
    )

    parser.add_argument("--f-start", type=float, default=25.0, help="Start frequency in Hz (default: 25).")
    parser.add_argument("--f-end", type=float, default=1000.0, help="End frequency in Hz (default: 1000).")
    parser.add_argument("--duration", type=float, default=6.0, help="Sweep duration in seconds (default: 6).")
    parser.add_argument("--level", type=float, default=-18.0, help="Output level in dBFS (default: -18).")
    parser.add_argument(
        "--channel",
        choices=("both", "left", "right"),
        default="both",
        help="Playback channel (default: both).",
    )
    parser.add_argument("--sink", default="@DEFAULT_SINK@", help="Output sink name from pactl.")
    parser.add_argument("--source", default="@DEFAULT_SOURCE@", help="Microphone source name from pactl.")
    parser.add_argument(
        "--smooth",
        type=float,
        default=12.0,
        help="Fractional-octave smoothing denominator (e.g., 24, 12, 6, 3; default: 12).",
    )
    parser.add_argument(
        "--max-eq-freq",
        type=float,
        default=300.0,
        help="Upper frequency bound (Hz) for peak/dip detection (default: 300; <= 300 Hz recommended for uncalibrated mics).",
    )
    parser.add_argument(
        "--profile",
        choices=("generic", "edifier-connex"),
        default="generic",
        help="Speaker tuning guide profile (default: generic).",
    )
    parser.add_argument(
        "--full-curve",
        action="store_true",
        help="Print the full response curve at 1/12-octave resolution in the terminal.",
    )
    parser.add_argument(
        "--export-csv",
        metavar="CSV_PATH",
        help="Export the full 1200-point frequency curve to CSV.",
    )
    parser.add_argument(
        "--export-easyeffects",
        metavar="JSON_PATH",
        help="Export an EasyEffects output equalizer preset (.json).",
    )

    args = parser.parse_args(argv)
    profile = _normalize_profile(args.profile)

    if args.devices:
        print("=== Outputs (sinks) ===")
        for d in list_sinks():
            flag = " [DEFAULT]" if d.is_default else ""
            print(f"  {d.name}{flag}\n    {d.description}")
        print("\n=== Microphones (sources) ===")
        for d in list_sources(include_monitors=False):
            flag = " [DEFAULT]" if d.is_default else ""
            print(f"  {d.name}{flag}\n    {d.description}")
        return 0

    cfg = SweepConfig(
        sample_rate=48000,
        f_start=args.f_start,
        f_end=args.f_end,
        duration_s=args.duration,
        level_dbfs=args.level,
        channel=args.channel,
    )

    if args.demo:
        result = generate_synthetic_demo(
            cfg,
            smooth_fraction=args.smooth,
            max_eq_freq=args.max_eq_freq,
        )
        _print_result(result, full_curve=args.full_curve, profile=profile)
        if args.export_csv:
            saved_csv = save_measurement_csv(result, args.export_csv)
            print(f"\nCSV curve saved to: {saved_csv}")
        if args.export_easyeffects:
            saved = save_easyeffects_preset(result.peaks, args.export_easyeffects)
            print(f"\nEasyEffects preset saved to: {saved}")
        return 0

    if args.test_tone is not None:
        sink_dev = resolve_device("sink", args.sink)
        print(
            f"Playing test tone: {args.test_tone:.1f} Hz (2.0 s, {args.level:.1f} dBFS, channel={args.channel})\n"
            f"Output: {sink_dev.description} ({sink_dev.name})"
        )
        play_tone_sync(
            freq_hz=args.test_tone,
            duration_s=2.0,
            level_dbfs=args.level,
            sink=sink_dev.name,
            sample_rate=cfg.sample_rate,
            channel=cfg.channel,
        )
        print("Done.")
        return 0

    if args.sweep:
        sink_dev = resolve_device("sink", args.sink)
        source_dev = resolve_device("source", args.source)
        playback, _, inv_filter = generate_ess(cfg)
        print(
            f"Output: {sink_dev.description} ({sink_dev.name})\n"
            f"Mic: {source_dev.description} ({source_dev.name})\n"
            f"Starting sweep ({cfg.f_start:.0f}–{cfg.f_end:.0f} Hz, "
            f"{cfg.duration_s:.1f} s, {cfg.level_dbfs:.1f} dBFS, channel={cfg.channel})..."
        )
        rec = run_sweep_capture(
            playback_stereo=playback,
            sample_rate=cfg.sample_rate,
            sink=sink_dev.name,
            source=source_dev.name,
            progress_cb=lambda frac: print(f"\rProgress: {int(round(frac * 100)):3d}%", end="", flush=True),
        )
        print()
        result = analyze_recording(
            rec,
            inv_filter,
            cfg,
            label=f"CLI Sweep ({cfg.channel})",
            smooth_fraction=args.smooth,
            analysis_f_max=args.max_eq_freq,
        )
        _print_result(result, full_curve=args.full_curve, profile=profile)
        if args.export_csv:
            saved_csv = save_measurement_csv(result, args.export_csv)
            print(f"\nCSV curve saved to: {saved_csv}")
        if args.export_easyeffects:
            saved = save_easyeffects_preset(result.peaks, args.export_easyeffects)
            print(f"\nEasyEffects preset saved to: {saved}")
        return 0

    # Default: launch PyQt6 desktop GUI
    from .gui import launch_gui

    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
