"""
Whisper engine: GPU detection, model cache inspection, and transcription.

Everything here runs locally. The only network access is the one-time Hugging
Face download of the Whisper weights.
"""

from __future__ import annotations

import gc
import logging
import os
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cuda_env  # noqa: F401  # must run before ctranslate2 is imported

# Windows without Developer Mode can't make symlinks; the cache works fine
# without them, so the warning is just noise in the user's terminal.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from media import SAMPLE_RATE

log = logging.getLogger("transcriber.engine")

MODEL_CHOICES: dict[str, dict] = {
    "large-v3": {
        "label": "Large V3 (best accuracy)",
        "repo": "Systran/faster-whisper-large-v3",
        "approx_bytes": 3_090_000_000,
    },
    "medium": {
        "label": "Medium (faster)",
        "repo": "Systran/faster-whisper-medium",
        "approx_bytes": 1_530_000_000,
    },
    "small": {
        "label": "Small (fast)",
        "repo": "Systran/faster-whisper-small",
        "approx_bytes": 484_000_000,
    },
}

DEFAULT_MODEL = "large-v3"

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0

# One loaded model is kept so a second lecture doesn't pay the load cost again.
# Only one, because large-v3 holds roughly 3 GB of VRAM and a user switching
# models should not end up with all three resident.
_model_cache: dict[tuple[str, str, str], object] = {}
_model_lock = threading.Lock()


def _cache_model(key: tuple[str, str, str], model) -> None:
    for stale in [k for k in _model_cache if k != key]:
        _model_cache.pop(stale, None)
        log.info("Unloaded Whisper model %s to free memory", stale[0])
    _model_cache[key] = model
    gc.collect()


class TranscriptionError(Exception):
    """A user-facing transcription problem."""


class Cancelled(Exception):
    """Raised internally when a job is cancelled."""


@dataclass
class Segment:
    start: float
    end: float
    text: str

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text}


@dataclass
class EngineInfo:
    cuda_available: bool
    device: str
    compute_type: str
    gpu_name: str | None = None
    detail: str | None = None
    error: str | None = None
    dll_dirs: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Hardware detection
# --------------------------------------------------------------------------- #

def nvidia_gpu_name() -> str | None:
    """Ask nvidia-smi for the GPU model name (purely cosmetic)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    names = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    return names[0] if names else None


def detect_engine() -> EngineInfo:
    """
    Work out whether CTranslate2 can actually use the GPU.

    A working `nvidia-smi` is not proof that CUDA works from Python, so we ask
    CTranslate2 directly and degrade to CPU rather than crashing.
    """
    dll_dirs = [str(p) for p in cuda_env.configure()]
    gpu_name = nvidia_gpu_name()

    try:
        import ctranslate2
    except Exception as exc:  # pragma: no cover - import failure is fatal anyway
        log.exception("CTranslate2 could not be imported")
        return EngineInfo(
            cuda_available=False,
            device="cpu",
            compute_type="int8",
            gpu_name=gpu_name,
            error=f"CTranslate2 failed to load: {exc}",
            dll_dirs=dll_dirs,
        )

    try:
        device_count = ctranslate2.get_cuda_device_count()
    except Exception as exc:
        log.warning("ctranslate2.get_cuda_device_count() failed: %s", exc)
        device_count = 0

    if device_count > 0:
        try:
            supported = ctranslate2.get_supported_compute_types("cuda")
        except Exception as exc:
            log.warning("Could not query CUDA compute types: %s", exc)
            supported = {"float16"}
        compute_type = "float16" if "float16" in supported else "float32"
        return EngineInfo(
            cuda_available=True,
            device="cuda",
            compute_type=compute_type,
            gpu_name=gpu_name or "CUDA GPU",
            detail="CUDA",
            dll_dirs=dll_dirs,
        )

    reason = (
        "CUDA was not detected by CTranslate2. Transcription will run on the CPU, "
        "which is much slower."
    )
    if gpu_name:
        reason = (
            f"{gpu_name} was detected by the driver, but CTranslate2 could not "
            "initialise CUDA. Transcription will run on the CPU."
        )
    log.warning(reason)

    return EngineInfo(
        cuda_available=False,
        device="cpu",
        compute_type="int8",
        gpu_name=gpu_name,
        detail="CPU",
        error=reason,
        dll_dirs=dll_dirs,
    )


# --------------------------------------------------------------------------- #
# Model cache
# --------------------------------------------------------------------------- #

def hf_cache_dir() -> Path:
    override = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if override:
        return Path(override)
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def model_repo_dir(model_size: str) -> Path:
    repo = MODEL_CHOICES[model_size]["repo"]
    return hf_cache_dir() / ("models--" + repo.replace("/", "--"))


def model_is_cached(model_size: str) -> bool:
    """True when the weights are already on disk and complete."""
    snapshots = model_repo_dir(model_size) / "snapshots"
    if not snapshots.is_dir():
        return False
    for snapshot in snapshots.iterdir():
        model_bin = snapshot / "model.bin"
        if model_bin.exists() and not str(model_bin).endswith(".incomplete"):
            try:
                if model_bin.stat().st_size > 1_000_000:
                    return True
            except OSError:
                continue
    return False


def model_download_progress(model_size: str) -> tuple[int, int]:
    """(bytes on disk, approximate total bytes) for a download in flight."""
    repo_dir = model_repo_dir(model_size)
    total = MODEL_CHOICES[model_size]["approx_bytes"]
    downloaded = 0
    blobs = repo_dir / "blobs"
    if blobs.is_dir():
        for blob in blobs.iterdir():
            try:
                downloaded += blob.stat().st_size
            except OSError:
                continue
    return downloaded, total


# --------------------------------------------------------------------------- #
# Transcription
# --------------------------------------------------------------------------- #

def load_model(model_size: str, device: str, compute_type: str):
    """Load (or reuse) a WhisperModel, falling back to CPU if CUDA blows up."""
    from faster_whisper import WhisperModel

    key = (model_size, device, compute_type)
    with _model_lock:
        cached = _model_cache.get(key)
        if cached is not None:
            return cached, device, compute_type

        try:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except Exception as exc:
            if device != "cuda":
                log.exception("Failed to load Whisper model on %s", device)
                raise TranscriptionError(
                    f"The Whisper '{model_size}' model could not be loaded: {exc}"
                ) from exc

            log.exception(
                "CUDA model load failed (%s / %s); falling back to CPU",
                model_size,
                compute_type,
            )
            cpu_key = (model_size, "cpu", "int8")
            cached_cpu = _model_cache.get(cpu_key)
            if cached_cpu is not None:
                return cached_cpu, "cpu", "int8"
            try:
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
            except Exception as cpu_exc:
                raise TranscriptionError(
                    f"The Whisper '{model_size}' model could not be loaded on the GPU "
                    f"or the CPU: {cpu_exc}"
                ) from cpu_exc
            _cache_model(cpu_key, model)
            return model, "cpu", "int8"

        _cache_model(key, model)
        return model, device, compute_type


def open_audio(raw_pcm_path: Path) -> np.memmap:
    """
    Memory-map the extracted float32 PCM so long lectures don't sit in RAM.
    """
    size = raw_pcm_path.stat().st_size
    if size < 4:
        raise TranscriptionError("The extracted audio was empty.")
    samples = size // 4
    return np.memmap(raw_pcm_path, dtype=np.float32, mode="r", shape=(samples,))


# faster-whisper builds the mel spectrogram for the whole array it is given, so
# handing it a 3-hour lecture in one piece costs several GB of RAM. Feeding it
# long windows instead keeps peak memory flat regardless of lecture length.
WINDOW_SECONDS = 900          # 15 minutes of audio per pass
BOUNDARY_SEARCH_SECONDS = 90  # how far back to hunt for a quiet split point


def _quietest_split(audio: np.memmap, window_end: int, search_start: int) -> int:
    """
    Find the quietest 0.4 s inside [search_start, window_end) and split there,
    so a window boundary lands in a pause rather than mid-sentence.
    """
    frame = int(0.4 * SAMPLE_RATE)
    if window_end - search_start < frame * 2:
        return window_end

    chunk = np.asarray(audio[search_start:window_end], dtype=np.float32)
    usable = (len(chunk) // frame) * frame
    if usable < frame * 2:
        return window_end

    frames = chunk[:usable].reshape(-1, frame)
    energy = np.abs(frames).mean(axis=1)
    quietest = int(np.argmin(energy))
    return search_start + quietest * frame + frame // 2


def plan_windows(audio: np.memmap) -> list[tuple[int, int]]:
    """Split the audio into sample ranges, preferring silent boundaries."""
    total = len(audio)
    window = WINDOW_SECONDS * SAMPLE_RATE
    if total <= int(window * 1.25):
        return [(0, total)]

    windows: list[tuple[int, int]] = []
    start = 0
    while start < total:
        if total - start <= int(window * 1.25):
            windows.append((start, total))
            break
        target = start + window
        split = _quietest_split(
            audio,
            target,
            max(start + window // 2, target - BOUNDARY_SEARCH_SECONDS * SAMPLE_RATE),
        )
        split = max(split, start + window // 2)
        windows.append((start, split))
        start = split
    return windows


# Decoding options tuned for long-form English lecture audio:
#   * beam search (beam_size/best_of 5) rather than greedy decoding
#   * Whisper's own temperature fallback ladder, used only when a window decodes
#     degenerately (high compression ratio / low average log-prob)
#   * condition_on_previous_text=False, the single biggest reduction in
#     repetition loops and invented text over multi-hour recordings
#   * Silero VAD so long silences are skipped instead of hallucinated over
_DECODE_OPTIONS = dict(
    task="transcribe",
    patience=1.0,
    temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    compression_ratio_threshold=2.4,
    log_prob_threshold=-1.0,
    no_speech_threshold=0.6,
    condition_on_previous_text=False,
    vad_filter=True,
    vad_parameters={
        "threshold": 0.5,
        "min_speech_duration_ms": 250,
        "min_silence_duration_ms": 700,
        "speech_pad_ms": 300,
    },
    word_timestamps=False,
)


def transcribe_stream(
    model,
    audio: np.memmap,
    *,
    language: str | None,
    beam_size: int = 5,
    should_cancel: Callable[[], bool] | None = None,
    on_language: Callable[[str, float | None], None] | None = None,
) -> Iterator[Segment]:
    """
    Yield segments (with absolute timestamps) as Whisper produces them.
    """
    windows = plan_windows(audio)
    log.info(
        "Transcribing %.1f s of audio in %d window(s)",
        len(audio) / SAMPLE_RATE,
        len(windows),
    )

    detected_language = language

    for index, (start_sample, end_sample) in enumerate(windows):
        if should_cancel and should_cancel():
            raise Cancelled()

        offset = start_sample / SAMPLE_RATE
        # Materialise just this window; the rest of the lecture stays on disk.
        window_audio = np.asarray(audio[start_sample:end_sample], dtype=np.float32)

        segments, info = model.transcribe(
            window_audio,
            language=detected_language,
            beam_size=beam_size,
            best_of=beam_size,
            **_DECODE_OPTIONS,
        )

        if detected_language is None:
            detected_language = getattr(info, "language", None)
            if detected_language and on_language:
                on_language(
                    detected_language, getattr(info, "language_probability", None)
                )

        for segment in segments:
            if should_cancel and should_cancel():
                raise Cancelled()
            text = (segment.text or "").strip()
            if not text:
                continue
            yield Segment(
                start=offset + float(segment.start),
                end=offset + float(segment.end),
                text=text,
            )

        del window_audio
        log.info("Finished window %d/%d", index + 1, len(windows))
