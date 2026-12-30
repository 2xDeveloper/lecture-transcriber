"""
Background transcription jobs.

This is a single-user local app, so jobs live in memory and run on worker
threads. The HTTP request that starts a job returns immediately; the browser
polls for progress.
"""

from __future__ import annotations

import gc
import logging
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import engine
import exports
import media
from engine import Segment

log = logging.getLogger("transcriber.jobs")

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"

SUPPORTED_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".flv", ".wmv", ".mpg", ".mpeg",
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
}

STAGE_LABELS = {
    "queued": "Queued",
    "uploading": "Uploading",
    "preparing": "Preparing audio",
    "downloading_model": "Downloading AI model",
    "loading_model": "Loading AI model",
    "transcribing": "Transcribing",
    "finalizing": "Finalizing transcript",
    "complete": "Complete",
    "error": "Error",
    "cancelled": "Cancelled",
}

FINISHED = {"complete", "error", "cancelled"}

_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Finished transcripts stay available until you start a new video; a handful are
# kept so you can still go back to the previous one. Files on disk are untouched.
KEEP_FINISHED_JOBS = 5


def safe_filename(name: str, fallback: str = "lecture") -> str:
    """Strip directories and anything Windows (or a path traversal) would object to."""
    name = (name or "").replace("\\", "/").split("/")[-1]
    name = _UNSAFE_CHARS.sub("_", name).strip(" .")
    name = re.sub(r"_{2,}", "_", name)
    if not name or name in {".", ".."}:
        name = fallback
    if len(name) > 120:
        stem, _, suffix = name.rpartition(".")
        name = (stem[:100] + "." + suffix) if stem else name[:120]
    return name


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            precision = 0 if unit in ("B", "KB") else 1
            return f"{size:.{precision}f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


@dataclass
class Job:
    id: str
    filename: str
    size_bytes: int
    model_size: str
    language: str | None
    paragraphs: bool

    status: str = "queued"
    message: str = "Queued"
    progress: float = 0.0
    processed_seconds: float = 0.0
    duration: float = 0.0
    has_audio: bool = True
    has_video: bool = False
    error: str | None = None
    device: str | None = None
    compute_type: str | None = None
    detected_language: str | None = None
    download_bytes: int = 0
    download_total: int = 0

    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    segments: list[Segment] = field(default_factory=list)
    transcript_dir: Path | None = None
    # Stages can start and finish between two browser polls, so we remember the
    # order they happened in rather than letting the UI infer it.
    stages: list[str] = field(default_factory=list)

    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def work_dir(self) -> Path:
        return TEMP_DIR / self.id

    @property
    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.started_at)

    def set_status(self, status: str, message: str | None = None) -> None:
        with self.lock:
            self.status = status
            self.message = message or STAGE_LABELS.get(status, status)
            if not self.stages or self.stages[-1] != status:
                self.stages.append(status)
        log.info("[%s] %s - %s", self.id[:8], status, self.message)

    def as_dict(self) -> dict:
        with self.lock:
            return {
                "id": self.id,
                "filename": self.filename,
                "size_bytes": self.size_bytes,
                "size_human": human_size(self.size_bytes),
                "status": self.status,
                "stages": list(self.stages),
                "stage_label": STAGE_LABELS.get(self.status, self.status),
                "message": self.message,
                "progress": round(self.progress, 4),
                "processed_seconds": round(self.processed_seconds, 2),
                "processed_human": exports.format_duration(self.processed_seconds),
                "duration": round(self.duration, 2),
                "duration_human": exports.format_duration(self.duration) if self.duration else None,
                "has_audio": self.has_audio,
                "has_video": self.has_video,
                "elapsed": round(self.elapsed, 1),
                "elapsed_human": exports.format_duration(self.elapsed),
                "error": self.error,
                "device": self.device,
                "compute_type": self.compute_type,
                "model_size": self.model_size,
                "language": self.language or "auto",
                "detected_language": self.detected_language,
                "segment_count": len(self.segments),
                "paragraphs": self.paragraphs,
                "download_bytes": self.download_bytes,
                "download_total": self.download_total,
                "finished": self.status in FINISHED,
            }


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    # -- lifecycle -------------------------------------------------------- #

    def create(self, filename: str, model_size: str, language: str | None, paragraphs: bool) -> Job:
        job = Job(
            id=uuid.uuid4().hex,
            filename=safe_filename(filename),
            size_bytes=0,
            model_size=model_size,
            language=language,
            paragraphs=paragraphs,
        )
        job.work_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._jobs[job.id] = job
        self._prune_finished()
        return job

    def _prune_finished(self) -> None:
        """Forget old finished jobs so a long session doesn't grow without bound."""
        with self._lock:
            finished = [job for job in self._jobs.values() if job.status in FINISHED]
            finished.sort(key=lambda existing: existing.finished_at or existing.created_at)
            stale = finished[:-KEEP_FINISHED_JOBS] if len(finished) > KEEP_FINISHED_JOBS else []
            for existing in stale:
                self._jobs.pop(existing.id, None)

        for existing in stale:
            log.info("Forgetting finished job %s", existing.id[:8])
            self._cleanup_temp(existing)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(self, job: Job, source_path: Path) -> None:
        thread = threading.Thread(
            target=self._run, args=(job, source_path), name=f"job-{job.id[:8]}", daemon=True
        )
        thread.start()

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status in FINISHED:
            return False
        job.cancel_event.set()
        job.set_status(job.status, "Cancelling...")
        return True

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if not job:
            return
        job.cancel_event.set()
        with self._lock:
            self._jobs.pop(job_id, None)
        self._cleanup_temp(job)

    def cleanup_stale_temp(self) -> None:
        """Remove leftovers from a previous run (e.g. after a crash)."""
        if not TEMP_DIR.exists():
            return
        for child in TEMP_DIR.iterdir():
            try:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
            except OSError as exc:
                log.warning("Could not remove stale temp item %s: %s", child, exc)

    # -- worker ----------------------------------------------------------- #

    def _cleanup_temp(self, job: Job) -> None:
        """Delete the job's working files, retrying briefly for Windows handles."""
        if not job.work_dir.exists():
            return
        for attempt in range(5):
            try:
                shutil.rmtree(job.work_dir)
                return
            except OSError as exc:
                if attempt == 4:
                    log.warning("Could not clean temp dir for job %s: %s", job.id, exc)
                else:
                    time.sleep(0.3)

    def _fail(self, job: Job, message: str) -> None:
        # Clean up before publishing a finished status, so a client that polls
        # the moment the job ends never sees stale working files.
        self._cleanup_temp(job)
        with job.lock:
            job.error = message
            job.finished_at = time.time()
        job.set_status("error", message)

    def _watch_model_download(self, job: Job, stop: threading.Event) -> None:
        while not stop.wait(1.0):
            try:
                downloaded, total = engine.model_download_progress(job.model_size)
            except OSError:
                continue
            with job.lock:
                job.download_bytes = downloaded
                job.download_total = total
                if total:
                    job.progress = min(0.99, downloaded / total)
                job.message = (
                    f"Downloading Whisper {job.model_size} model - "
                    f"{human_size(downloaded)} of about {human_size(total)}. "
                    "This only needs to happen once."
                )

    def _run(self, job: Job, source_path: Path) -> None:
        audio_path = job.work_dir / "audio.f32"
        with job.lock:
            job.started_at = time.time()

        try:
            # --- probe --------------------------------------------------- #
            job.set_status("preparing", "Inspecting the media file...")
            info = media.probe(source_path)
            with job.lock:
                job.duration = info.duration
                job.has_audio = info.has_audio
                job.has_video = info.has_video
                job.size_bytes = info.size_bytes

            if not info.has_audio:
                self._fail(job, "This file has no audio track, so there is nothing to transcribe.")
                return
            if job.cancel_event.is_set():
                raise engine.Cancelled()

            # --- audio extraction ---------------------------------------- #
            job.set_status("preparing", "Extracting audio with FFmpeg...")
            media.extract_audio(source_path, audio_path)

            # The original upload is no longer needed once audio is extracted.
            try:
                source_path.unlink(missing_ok=True)
            except OSError:
                pass

            if job.cancel_event.is_set():
                raise engine.Cancelled()

            # --- model --------------------------------------------------- #
            engine_info = engine.detect_engine()
            with job.lock:
                job.device = engine_info.device
                job.compute_type = engine_info.compute_type

            stop_watch = threading.Event()
            watcher: threading.Thread | None = None
            if not engine.model_is_cached(job.model_size):
                job.set_status(
                    "downloading_model",
                    f"Downloading Whisper {job.model_size} model. "
                    "This only needs to happen once.",
                )
                watcher = threading.Thread(
                    target=self._watch_model_download, args=(job, stop_watch), daemon=True
                )
                watcher.start()
            else:
                job.set_status("loading_model", "Loading the Whisper model...")

            try:
                model, device, compute_type = engine.load_model(
                    job.model_size, engine_info.device, engine_info.compute_type
                )
            finally:
                stop_watch.set()
                if watcher:
                    watcher.join(timeout=2)

            with job.lock:
                job.device = device
                job.compute_type = compute_type
                job.progress = 0.0

            if job.cancel_event.is_set():
                raise engine.Cancelled()

            # --- transcription ------------------------------------------- #
            job.set_status("transcribing", "Transcribing...")
            total_seconds = self._transcribe(job, model, audio_path)

            if job.cancel_event.is_set():
                raise engine.Cancelled()

            # --- finalize ------------------------------------------------ #
            job.set_status("finalizing", "Finalizing transcript...")
            with job.lock:
                job.processed_seconds = total_seconds
                job.progress = 1.0
                if job.language is None and job.detected_language is None:
                    job.detected_language = "en"
                segment_count = len(job.segments)

            self._write_transcripts(job)
            self._cleanup_temp(job)

            with job.lock:
                job.finished_at = time.time()
            job.set_status(
                "complete",
                f"Transcribed {segment_count} segments in {exports.format_duration(job.elapsed)}.",
            )

        except engine.Cancelled:
            self._cleanup_temp(job)
            with job.lock:
                job.finished_at = time.time()
            job.set_status("cancelled", "Transcription cancelled.")
        except media.MediaError as exc:
            log.exception("Media error in job %s", job.id)
            self._fail(job, str(exc))
        except engine.TranscriptionError as exc:
            log.exception("Transcription error in job %s", job.id)
            self._fail(job, str(exc))
        except MemoryError:
            log.exception("Out of memory in job %s", job.id)
            self._fail(job, "Ran out of memory. Try a smaller model in Advanced Settings.")
        except OSError as exc:
            log.exception("OS error in job %s", job.id)
            hint = (
                "Ran out of disk space while transcribing."
                if getattr(exc, "errno", None) == 28 or "space" in str(exc).lower()
                else f"A file system error occurred: {exc}"
            )
            self._fail(job, hint)
        except Exception as exc:  # noqa: BLE001 - last resort, keeps the UI usable
            log.exception("Unexpected failure in job %s", job.id)
            self._fail(job, f"Transcription failed: {type(exc).__name__}. See the terminal for details.")

    def _transcribe(self, job: Job, model, audio_path: Path) -> float:
        """
        Stream segments into the job, returning the audio duration in seconds.

        The memory map is closed in a `finally` block: on Windows an open map
        keeps a handle on audio.f32, which would block temp-file cleanup when a
        job is cancelled.
        """
        audio = engine.open_audio(audio_path)
        total_seconds = job.duration or (len(audio) / media.SAMPLE_RATE)

        def on_language(code: str, probability: float | None) -> None:
            with job.lock:
                job.detected_language = code
            log.info("Detected language: %s (%.2f)", code, probability or 0.0)

        try:
            collected: list[Segment] = []
            for segment in engine.transcribe_stream(
                model,
                audio,
                language=job.language,
                should_cancel=job.cancel_event.is_set,
                on_language=on_language,
            ):
                collected.append(segment)
                with job.lock:
                    job.segments = collected
                    job.processed_seconds = segment.end
                    if total_seconds > 0:
                        job.progress = min(0.999, segment.end / total_seconds)
        finally:
            mapping = getattr(audio, "_mmap", None)
            # Drop the array before closing the map: while numpy still exports
            # the buffer, mmap.close() raises BufferError and the Windows file
            # handle stays open, which would block temp cleanup.
            del audio
            gc.collect()
            if mapping is not None:
                try:
                    mapping.close()
                except (BufferError, ValueError, OSError):
                    pass

        return total_seconds

    def _write_transcripts(self, job: Job) -> None:
        """Save every export format next to the app so transcripts survive a restart."""
        stem = Path(job.filename).stem or "lecture"
        out_dir = TRANSCRIPTS_DIR / f"{safe_filename(stem)}_{job.id[:8]}"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            for fmt in ("txt", "timestamps", "srt", "vtt"):
                extension, content = exports.render(fmt, job.segments, paragraphs=job.paragraphs)
                suffix = "" if fmt == "txt" else f".{fmt}"
                path = out_dir / f"{stem}{suffix}.{extension}"
                path.write_text(content, encoding="utf-8")
            with job.lock:
                job.transcript_dir = out_dir
            log.info("Transcripts saved to %s", out_dir)
        except OSError as exc:
            log.warning("Could not save transcripts to disk: %s", exc)


manager = JobManager()
