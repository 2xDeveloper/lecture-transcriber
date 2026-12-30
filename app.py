"""
Lecture Transcriber - local FastAPI server.

Everything (upload, audio extraction, speech recognition) happens on this
machine. The only network access is the one-time Whisper model download.
"""

from __future__ import annotations

import argparse
import logging
import socket
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import cuda_env  # noqa: F401  # configures CUDA DLL paths before ctranslate2 loads

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import ClientDisconnect

import engine
import exports
import media
from jobs import SUPPORTED_EXTENSIONS, human_size, manager, safe_filename

BASE_DIR = Path(__file__).resolve().parent

# File names often contain accents and dashes. Without this, logging one can raise an
# error on a console with an old code page.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logging.getLogger("faster_whisper").setLevel(logging.INFO)
log = logging.getLogger("transcriber")

# Cached once at startup so the UI can render the engine badge instantly.
_engine_info: engine.EngineInfo | None = None


def engine_info() -> engine.EngineInfo:
    global _engine_info
    if _engine_info is None:
        _engine_info = engine.detect_engine()
    return _engine_info


@asynccontextmanager
async def lifespan(_: FastAPI):
    manager.cleanup_stale_temp()

    version = media.ffmpeg_version()
    if version:
        log.info("FFmpeg detected: %s", version)
    else:
        log.error(
            "FFmpeg was NOT found on PATH. Install it with 'winget install Gyan.FFmpeg' "
            "and restart this app."
        )

    info = engine_info()
    if info.cuda_available:
        log.info(
            "GPU acceleration enabled: %s (%s, %s)",
            info.gpu_name,
            info.device,
            info.compute_type,
        )
    else:
        log.warning("GPU acceleration unavailable - using CPU. %s", info.error or "")
    if info.dll_dirs:
        log.info("CUDA libraries loaded from: %s", "; ".join(info.dll_dirs))

    yield


app = FastAPI(title="Lecture Transcriber", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """Keep Python tracebacks in the terminal, show something readable in the browser."""
    log.exception("Unhandled server error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Something went wrong on the server. Check the terminal for details."},
    )


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "accepted": ",".join(sorted(SUPPORTED_EXTENSIONS)),
            "models": engine.MODEL_CHOICES,
            "default_model": engine.DEFAULT_MODEL,
        },
    )


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #

@app.get("/api/system")
async def system_info():
    info = engine_info()
    return {
        "cuda_available": info.cuda_available,
        "device": info.device,
        "compute_type": info.compute_type,
        "gpu_name": info.gpu_name,
        "detail": info.detail,
        "error": info.error,
        "ffmpeg": media.ffmpeg_version(),
        "ffmpeg_available": media.ffmpeg_path() is not None,
        "default_model": engine.DEFAULT_MODEL,
        "models": {
            key: {
                "label": value["label"],
                "cached": engine.model_is_cached(key),
                "approx_size": human_size(value["approx_bytes"]),
            }
            for key, value in engine.MODEL_CHOICES.items()
        },
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.post("/api/jobs")
async def create_job(
    request: Request,
    filename: str = Query("lecture.mp4"),
    model: str = Query(engine.DEFAULT_MODEL),
    language: str = Query("en"),
    paragraphs: bool = Query(True),
):
    """
    Accept a raw file body and start a transcription job.

    The body is streamed straight to disk, so a 4 GB lecture never lands in RAM.
    """
    if model not in engine.MODEL_CHOICES:
        raise HTTPException(status_code=400, detail=f"Unknown model '{model}'.")

    clean_name = safe_filename(filename)
    extension = Path(clean_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{extension or clean_name}' is not a supported file type. "
                "Try MP4, MOV, MKV, WEBM, M4V, MP3, WAV or M4A."
            ),
        )

    if not media.ffmpeg_path():
        raise HTTPException(
            status_code=503,
            detail=(
                "FFmpeg is not installed. Run 'winget install Gyan.FFmpeg' in a terminal, "
                "then restart this app."
            ),
        )

    job = manager.create(
        filename=clean_name,
        model_size=model,
        language=None if language == "auto" else language,
        paragraphs=paragraphs,
    )
    job.set_status("uploading", "Receiving the video...")

    source_path = job.work_dir / f"source{extension}"
    written = 0
    try:
        with source_path.open("wb") as handle:
            async for chunk in request.stream():
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                with job.lock:
                    job.size_bytes = written
    except ClientDisconnect as exc:
        # The upload was cancelled in the browser, so the partial file is useless.
        manager.delete(job.id)
        log.info("Upload of %s was cancelled", clean_name)
        raise HTTPException(status_code=400, detail="The upload was cancelled.") from exc
    except OSError as exc:
        manager.delete(job.id)
        log.exception("Failed to write upload to disk")
        detail = (
            "Ran out of disk space while saving the video."
            if getattr(exc, "errno", None) == 28
            else "The video could not be saved to disk."
        )
        raise HTTPException(status_code=507, detail=detail) from exc

    if written == 0:
        manager.delete(job.id)
        raise HTTPException(status_code=400, detail="The uploaded file was empty.")

    log.info("Received %s (%s) as job %s", clean_name, human_size(written), job.id[:8])
    manager.start(job, source_path)
    return {"job_id": job.id, **job.as_dict()}


def _require_job(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That transcription job no longer exists.")
    return job


@app.get("/api/jobs/{job_id}")
async def job_status(job_id: str):
    return _require_job(job_id).as_dict()


@app.get("/api/jobs/{job_id}/transcript")
async def job_transcript(job_id: str, paragraphs: bool = Query(True)):
    job = _require_job(job_id)
    with job.lock:
        segments = list(job.segments)
    return {
        "text": exports.plain_text(segments, paragraphs=paragraphs),
        "segments": [segment.as_dict() for segment in segments],
        "timestamped": exports.timestamped_text(segments),
        "status": job.status,
        "saved_to": str(job.transcript_dir) if job.transcript_dir else None,
    }


@app.get("/api/jobs/{job_id}/download/{fmt}")
async def download(job_id: str, fmt: str, paragraphs: bool = Query(True)):
    job = _require_job(job_id)
    with job.lock:
        segments = list(job.segments)
    if not segments:
        raise HTTPException(status_code=409, detail="There is no transcript to download yet.")

    try:
        extension, content = exports.render(fmt, segments, paragraphs=paragraphs)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Unknown export format '{fmt}'.") from exc

    stem = Path(job.filename).stem or "transcript"
    suffix = "" if fmt == "txt" else f".{fmt}"
    name = f"{stem}{suffix}.{extension}"
    encoded = quote(name)

    return Response(
        # BOM keeps Notepad happy with accented characters and smart quotes.
        content=("\ufeff" + content).encode("utf-8"),
        media_type=f"text/{'plain' if extension == 'txt' else extension}; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=\"{encoded}\"; filename*=UTF-8''{encoded}"},
    )


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = _require_job(job_id)
    cancelled = manager.cancel(job_id)
    return {"cancelled": cancelled, **job.as_dict()}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    manager.delete(job_id)
    return {"deleted": True}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def _announce_when_ready(host: str, port: int, open_browser: bool) -> None:
    """Log the address and open the page as soon as the server accepts connections."""
    reachable_host = "127.0.0.1" if host == "0.0.0.0" else host

    def target() -> None:
        while True:
            try:
                socket.create_connection((reachable_host, port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.2)
        url = f"http://{reachable_host}:{port}"
        log.info("Ready at %s", url)
        if open_browser:
            webbrowser.open(url)

    threading.Thread(target=target, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Lecture Transcriber server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    args = parser.parse_args()

    import uvicorn

    _announce_when_ready(args.host, args.port, open_browser=not args.no_browser)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
