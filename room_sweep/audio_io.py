"""Linux audio I/O via native PipeWire/PulseAudio CLI tools (pactl, pw-play/paplay, parec)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, Literal

import numpy as np
from scipy.io import wavfile

from .dsp import ChannelMode, generate_test_tone


@dataclass
class AudioDevice:
    name: str
    description: str
    is_default: bool = False
    is_monitor: bool = False

    def display_label(self) -> str:
        prefix = "★ " if self.is_default else ""
        return f"{prefix}{self.description}"


def check_audio_tools() -> list[str]:
    """Return a list of missing required system audio CLI tools."""
    missing: list[str] = []
    if not shutil.which("pactl"):
        missing.append("pactl")
    if not shutil.which("parec"):
        missing.append("parec")
    if not (shutil.which("pw-play") or shutil.which("paplay")):
        missing.append("pw-play or paplay")
    return missing


def _require_audio_tools() -> None:
    missing = check_audio_tools()
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Missing required audio tools: {joined}. "
            "Install your distro's PipeWire/PulseAudio CLI packages "
            "(e.g., pipewire-pulse / pulseaudio-utils / pipewire-utils)."
        )


def _run_pactl(args: list[str], timeout: float = 3.0) -> str | None:
    try:
        proc = subprocess.run(
            ["pactl", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        pass
    return None


def _get_default_device(kind: str) -> str:
    out = _run_pactl([f"get-default-{kind}"])
    return out.strip() if out else ""


def list_sinks() -> list[AudioDevice]:
    """List output sinks via pactl."""
    default_name = _get_default_device("sink")
    raw_json = _run_pactl(["-f", "json", "list", "sinks"])
    if raw_json:
        try:
            items = json.loads(raw_json)
            devices = [
                AudioDevice(
                    name=item["name"],
                    description=item.get("description") or item["name"],
                    is_default=(item["name"] == default_name),
                    is_monitor=False,
                )
                for item in items
                if "name" in item
            ]
            if devices:
                devices.sort(key=lambda d: (not d.is_default, d.description.lower()))
                return devices
        except (json.JSONDecodeError, TypeError, KeyError):
            pass

    short = _run_pactl(["list", "short", "sinks"])
    if short:
        devices = []
        for line in short.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                name = parts[1].strip()
                devices.append(
                    AudioDevice(
                        name=name,
                        description=name,
                        is_default=(name == default_name),
                        is_monitor=False,
                    )
                )
        if devices:
            return devices

    return [
        AudioDevice(
            name="@DEFAULT_SINK@",
            description="System default output (@DEFAULT_SINK@)",
            is_default=True,
            is_monitor=False,
        )
    ]


def list_sources(include_monitors: bool = False) -> list[AudioDevice]:
    """List microphone input sources via pactl."""
    default_name = _get_default_device("source")
    raw_json = _run_pactl(["-f", "json", "list", "sources"])
    if raw_json:
        try:
            items = json.loads(raw_json)
            devices: list[AudioDevice] = []
            for item in items:
                name = item.get("name", "")
                if not name:
                    continue
                is_mon = bool(item.get("monitor_source")) or name.endswith(".monitor")
                if is_mon and not include_monitors:
                    continue
                devices.append(
                    AudioDevice(
                        name=name,
                        description=item.get("description") or name,
                        is_default=(name == default_name),
                        is_monitor=is_mon,
                    )
                )
            if devices:
                devices.sort(key=lambda d: (not d.is_default, d.description.lower()))
                return devices
        except (json.JSONDecodeError, TypeError, KeyError):
            pass

    short = _run_pactl(["list", "short", "sources"])
    if short:
        devices = []
        for line in short.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                name = parts[1].strip()
                is_mon = name.endswith(".monitor")
                if is_mon and not include_monitors:
                    continue
                devices.append(
                    AudioDevice(
                        name=name,
                        description=name,
                        is_default=(name == default_name),
                        is_monitor=is_mon,
                    )
                )
        if devices:
            return devices

    return [
        AudioDevice(
            name="@DEFAULT_SOURCE@",
            description="System default microphone (@DEFAULT_SOURCE@)",
            is_default=True,
            is_monitor=False,
        )
    ]


def resolve_device(kind: Literal["sink", "source"], name: str) -> AudioDevice:
    """Resolve @DEFAULT_SINK@/@DEFAULT_SOURCE@ or an explicit device name to AudioDevice."""
    devices = list_sinks() if kind == "sink" else list_sources(include_monitors=True)
    default_token = "@DEFAULT_SINK@" if kind == "sink" else "@DEFAULT_SOURCE@"
    if not name or name == default_token:
        for dev in devices:
            if dev.is_default:
                return dev
        if devices:
            return devices[0]
        return AudioDevice(name=default_token, description=default_token, is_default=True)
    for dev in devices:
        if dev.name == name:
            return dev
    return AudioDevice(name=name, description=name, is_default=False)


def _write_temp_wav(audio_stereo_f32: np.ndarray, sample_rate: int) -> str:
    clipped = np.clip(audio_stereo_f32, -1.0, 1.0)
    int16_data = (clipped * 32767.0).astype(np.int16)
    fd, path = tempfile.mkstemp(prefix="room_sweep_", suffix=".wav")
    os.close(fd)
    wavfile.write(path, sample_rate, int16_data)
    return path


def _build_play_command(wav_path: str, sink: str) -> list[str]:
    """Build playback command preferring native pw-play with paplay fallback."""
    if shutil.which("pw-play"):
        cmd = ["pw-play", "--media-role", "Music"]
        if sink and sink != "@DEFAULT_SINK@":
            cmd.extend(["--target", sink])
        cmd.append(wav_path)
        return cmd

    cmd = ["paplay", "--volume=65536", "--client-name=room-sweep"]
    if sink and sink != "@DEFAULT_SINK@":
        cmd.extend(["-d", sink])
    cmd.append(wav_path)
    return cmd


def _safe_terminate(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except (subprocess.TimeoutExpired, OSError):
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except OSError:
                pass


def _calc_levels_dbfs(chunk: np.ndarray) -> tuple[float, float]:
    if chunk.size == 0:
        return -90.0, -90.0
    rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(chunk.astype(np.float64))))
    rms_db = max(-90.0, 20.0 * math.log10(max(rms, 1e-12)))
    peak_db = max(-90.0, 20.0 * math.log10(max(peak, 1e-12)))
    return rms_db, peak_db


def run_sweep_capture(
    playback_stereo: np.ndarray,
    sample_rate: int,
    sink: str,
    source: str,
    progress_cb: Callable[[float], None] | None = None,
    level_cb: Callable[[float, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Play a stereo sweep via pw-play/paplay while recording mono float32le via parec."""
    _require_audio_tools()
    wav_path = _write_temp_wav(playback_stereo, sample_rate)
    parec_proc: subprocess.Popen | None = None
    play_proc: subprocess.Popen | None = None
    chunks: list[np.ndarray] = []
    stop_reading = threading.Event()
    total_duration_s = len(playback_stereo) / float(sample_rate)

    parec_cmd = [
        "parec",
        "--raw",
        "--format=float32le",
        f"--rate={sample_rate}",
        "--channels=1",
        "--latency-msec=20",
        "--client-name=room-sweep",
    ]
    if source and source != "@DEFAULT_SOURCE@":
        parec_cmd.extend(["-d", source])

    play_cmd = _build_play_command(wav_path, sink)
    player_name = play_cmd[0]

    def _reader() -> None:
        assert parec_proc is not None and parec_proc.stdout is not None
        bytes_per_chunk = 2048 * 4  # 2048 float32 samples
        while not stop_reading.is_set():
            data = parec_proc.stdout.read(bytes_per_chunk)
            if not data:
                break
            valid_len = len(data) - (len(data) % 4)
            if valid_len <= 0:
                continue
            arr = np.frombuffer(data[:valid_len], dtype="<f4").copy()
            chunks.append(arr)
            if level_cb is not None:
                rms_db, peak_db = _calc_levels_dbfs(arr)
                level_cb(rms_db, peak_db)

    reader_thread: threading.Thread | None = None
    try:
        parec_proc = subprocess.Popen(
            parec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        # Allow capture stream to stabilize before starting playback
        time.sleep(0.25)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Measurement cancelled by user.")

        play_proc = subprocess.Popen(
            play_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        start_time = time.monotonic()

        while play_proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _safe_terminate(play_proc)
                raise InterruptedError("Measurement cancelled by user.")
            if progress_cb is not None:
                elapsed = time.monotonic() - start_time
                progress_cb(min(0.95, elapsed / max(total_duration_s, 0.1)))
            time.sleep(0.05)

        if play_proc.returncode != 0:
            err = (play_proc.stderr.read() if play_proc.stderr else b"").decode(
                "utf-8", errors="replace"
            ).strip()
            raise RuntimeError(f"Audio playback failed ({player_name}): {err or 'unknown error'}")

        # Capture trailing room decay and Bluetooth/pipeline latency
        time.sleep(0.25)
        if progress_cb is not None:
            progress_cb(1.0)
    finally:
        _safe_terminate(play_proc)
        stop_reading.set()
        _safe_terminate(parec_proc)
        if reader_thread is not None:
            reader_thread.join(timeout=1.5)
        try:
            os.remove(wav_path)
        except OSError:
            pass

    if not chunks:
        err = ""
        if parec_proc is not None and parec_proc.stderr is not None:
            err = parec_proc.stderr.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"No audio captured from microphone (parec): {err or 'no data'}")

    return np.concatenate(chunks).astype(np.float64)


class TonePlayer:
    """Non-blocking sine tone player for auditioning detected peaks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._wav_path: str | None = None

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            wav_path = self._wav_path
            self._proc = None
            self._wav_path = None
        _safe_terminate(proc)
        if wav_path:
            try:
                os.remove(wav_path)
            except OSError:
                pass

    def play(
        self,
        freq_hz: float,
        duration_s: float = 2.5,
        level_dbfs: float = -18.0,
        sink: str = "@DEFAULT_SINK@",
        sample_rate: int = 48000,
        channel: ChannelMode = "both",
    ) -> None:
        _require_audio_tools()
        self.stop()
        tone = generate_test_tone(
            freq_hz=freq_hz,
            duration_s=duration_s,
            level_dbfs=level_dbfs,
            sample_rate=sample_rate,
            channel=channel,
        )
        wav_path = _write_temp_wav(tone, sample_rate)
        cmd = _build_play_command(wav_path, sink)

        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self._lock:
            self._proc = proc
            self._wav_path = wav_path

        def _cleanup() -> None:
            proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    old_wav = self._wav_path
                    self._wav_path = None
                else:
                    old_wav = None
            if old_wav:
                try:
                    os.remove(old_wav)
                except OSError:
                    pass

        threading.Thread(target=_cleanup, daemon=True).start()


class LiveMicMonitor:
    """Real-time microphone level monitor (RMS / peak dBFS) for pre-sweep gain checks."""

    def __init__(self, on_level: Callable[[float, float], None]) -> None:
        self._on_level = on_level
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, source: str = "@DEFAULT_SOURCE@", sample_rate: int = 48000) -> None:
        _require_audio_tools()
        self.stop()
        self._stop_event.clear()
        cmd = [
            "parec",
            "--raw",
            "--format=float32le",
            f"--rate={sample_rate}",
            "--channels=1",
            "--latency-msec=40",
            "--client-name=room-sweep-vu",
        ]
        if source and source != "@DEFAULT_SOURCE@":
            cmd.extend(["-d", source])

        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def _loop() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            chunk_bytes = 2048 * 4
            while not self._stop_event.is_set():
                data = self._proc.stdout.read(chunk_bytes)
                if not data:
                    break
                valid = len(data) - (len(data) % 4)
                if valid <= 0:
                    continue
                arr = np.frombuffer(data[:valid], dtype="<f4")
                rms_db, peak_db = _calc_levels_dbfs(arr)
                self._on_level(rms_db, peak_db)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        thread = self._thread
        self._proc = None
        self._thread = None
        _safe_terminate(proc)
        if thread is not None:
            thread.join(timeout=1.0)


def play_tone_sync(
    freq_hz: float = 440.0,
    duration_s: float = 2.0,
    level_dbfs: float = -18.0,
    sink: str = "@DEFAULT_SINK@",
    sample_rate: int = 48000,
    channel: ChannelMode = "both",
) -> None:
    """Play a test sine tone synchronously (blocking)."""
    _require_audio_tools()
    tone = generate_test_tone(
        freq_hz=freq_hz,
        duration_s=duration_s,
        level_dbfs=level_dbfs,
        sample_rate=sample_rate,
        channel=channel,
    )
    wav_path = _write_temp_wav(tone, sample_rate)
    cmd = _build_play_command(wav_path, sink)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            raise RuntimeError(f"Tone playback failed ({cmd[0]}): {err or 'unknown error'}")
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass
