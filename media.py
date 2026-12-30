"""FFmpeg / ffprobe helpers: availability checks, media probing, audio extraction."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("transcriber.media")

# Whisper always works at 16 kHz mono.
SAMPLE_RATE = 16000

# Keeps console windows from flashing when we shell out on Windows.
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0


class MediaError(Exception):
    """A user-facing media problem (missing ffmpeg, corrupt file, no audio...)."""


@dataclass
class MediaInfo:
    duration: float
    has_audio: bool
    has_video: bool
    audio_codec: str | None
    video_codec: str | None
    size_bytes: int


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def ffprobe_path() -> str | None:
    return shutil.which("ffprobe")


def require_ffmpeg() -> tuple[str, str]:
    ffmpeg = ffmpeg_path()
    ffprobe = ffprobe_path()
    if not ffmpeg or not ffprobe:
        raise MediaError(
            "FFmpeg was not found on this system. Install it with "
            "'winget install Gyan.FFmpeg' (then open a new terminal) and try again."
        )
    return ffmpeg, ffprobe


def _run(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=_NO_WINDOW,
    )


def ffmpeg_version() -> str | None:
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        return None
    try:
        result = _run([ffmpeg, "-version"], timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.splitlines()[0].strip() if result.stdout else None


def probe(path: Path) -> MediaInfo:
    """Inspect a media file with ffprobe."""
    _, ffprobe = require_ffmpeg()

    cmd = [
        ffprobe,
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        result = _run(cmd, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise MediaError("Reading the media file timed out.") from exc
    except OSError as exc:
        raise MediaError(f"Could not run ffprobe: {exc}") from exc

    if result.returncode != 0:
        log.error("ffprobe failed for %s: %s", path, result.stderr.strip())
        raise MediaError(
            "This file could not be read. It may be corrupt or not a supported "
            "audio/video file."
        )

    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError("Unexpected response while inspecting the media file.") from exc

    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]

    duration = 0.0
    for source in (fmt.get("duration"), *(s.get("duration") for s in audio_streams)):
        try:
            value = float(source)
        except (TypeError, ValueError):
            continue
        if value > 0:
            duration = value
            break

    return MediaInfo(
        duration=duration,
        has_audio=bool(audio_streams),
        has_video=bool(video_streams),
        audio_codec=audio_streams[0].get("codec_name") if audio_streams else None,
        video_codec=video_streams[0].get("codec_name") if video_streams else None,
        size_bytes=path.stat().st_size if path.exists() else 0,
    )


def extract_audio(source: Path, destination: Path) -> Path:
    """
    Stream the audio track out of `source` into a raw 16 kHz mono float32 file.

    Raw PCM (rather than WAV) lets the transcriber memory-map the samples, so a
    3-hour lecture never has to sit in RAM as a decoded array. FFmpeg itself
    streams the input, so the video is never fully loaded either.
    """
    ffmpeg, _ = require_ffmpeg()

    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(source),
        "-vn",
        "-map", "0:a:0",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-acodec", "pcm_f32le",
        "-f", "f32le",
        "-y",
        str(destination),
    ]

    try:
        result = _run(cmd)
    except OSError as exc:
        raise MediaError(f"Could not run FFmpeg: {exc}") from exc

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        log.error("ffmpeg audio extraction failed: %s", stderr)
        if "No space left" in stderr:
            raise MediaError("Ran out of disk space while preparing the audio.")
        raise MediaError(
            "FFmpeg could not extract audio from this file. It may be corrupt or "
            "have no usable audio track."
        )

    if not destination.exists() or destination.stat().st_size == 0:
        raise MediaError("No audio could be extracted from this file.")

    return destination
