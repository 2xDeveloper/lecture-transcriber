"""
Environment self-check.

Run this any time something looks wrong:

    .venv\\Scripts\\python.exe check_setup.py

It verifies Python, FFmpeg, the NVIDIA driver, and - importantly - that
CTranslate2 can really run a model on the GPU, not just that nvidia-smi works.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cuda_env  # noqa: F401  # must precede ctranslate2

OK = "  [OK]  "
WARN = "  [!!]  "
BAD = "  [XX]  "


def check_python() -> bool:
    version = sys.version_info
    label = f"Python {version.major}.{version.minor}.{version.micro}"
    if version >= (3, 9):
        print(OK + label)
        return True
    print(BAD + f"{label} - Python 3.9 or newer is required (3.11 recommended).")
    return False


def check_ffmpeg() -> bool:
    import media

    version = media.ffmpeg_version()
    if version and media.ffprobe_path():
        print(OK + version)
        return True
    print(BAD + "FFmpeg / ffprobe not found on PATH.")
    print("         Fix: winget install Gyan.FFmpeg   (then open a NEW terminal)")
    return False


def check_gpu() -> tuple[bool, object]:
    import engine

    info = engine.detect_engine()
    name = engine.nvidia_gpu_name()
    if name:
        print(OK + f"NVIDIA driver reports: {name}")
    else:
        print(WARN + "nvidia-smi did not report a GPU.")

    if info.cuda_available:
        print(OK + f"CTranslate2 sees CUDA - device={info.device}, compute_type={info.compute_type}")
    else:
        print(WARN + "CTranslate2 cannot use CUDA; the app will fall back to the CPU.")
        if info.error:
            print("         " + info.error)

    for directory in info.dll_dirs:
        print("         CUDA libraries: " + directory)
    return info.cuda_available, info


def check_models() -> None:
    import engine
    from jobs import human_size

    print("         Whisper model cache: " + str(engine.hf_cache_dir()))
    for key, value in engine.MODEL_CHOICES.items():
        cached = engine.model_is_cached(key)
        mark = OK if cached else "  [--]  "
        status = "downloaded" if cached else f"not downloaded yet (~{human_size(value['approx_bytes'])})"
        print(f"{mark}{key}: {status}")


def check_gpu_inference(info) -> bool:
    """Actually load and run a model - the only real proof that CUDA works."""
    import numpy as np

    import engine

    print("         Running a real transcription test (downloads the 'tiny' model once)...")
    try:
        model, device, compute_type = engine.load_model(
            "tiny", info.device, info.compute_type
        )
    except Exception as exc:  # noqa: BLE001
        print(BAD + f"Could not load a Whisper model at all: {exc}")
        return False

    # 3 seconds of quiet noise is enough to exercise the encoder/decoder path.
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(16000 * 3) * 0.01).astype(np.float32)
    try:
        segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=False)
        list(segments)
    except Exception as exc:  # noqa: BLE001
        print(BAD + f"The model loaded but inference failed: {exc}")
        return False

    if info.cuda_available and device != "cuda":
        print(WARN + f"CUDA was detected but the model fell back to {device}.")
        return False
    print(OK + f"Inference works on {device} ({compute_type}).")
    return True


def check_disk() -> None:
    import shutil

    usage = shutil.disk_usage(Path(__file__).resolve().parent)
    free_gb = usage.free / 1024**3
    line = f"Free disk space: {free_gb:.1f} GB"
    print((OK if free_gb > 12 else WARN) + line)
    if free_gb <= 12:
        print("         The large-v3 model needs about 3 GB, plus room for extracted audio.")


def check_temp_write() -> None:
    try:
        with tempfile.NamedTemporaryFile(dir=Path(__file__).resolve().parent, delete=True):
            pass
        print(OK + "Project folder is writable.")
    except OSError as exc:
        print(BAD + f"Cannot write to the project folder: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the Lecture Transcriber environment.")
    parser.add_argument(
        "--quick", action="store_true", help="Skip the real GPU inference test."
    )
    args = parser.parse_args()

    print()
    ok = check_python()
    ok = check_ffmpeg() and ok
    cuda_ok, info = check_gpu()
    check_disk()
    check_temp_write()
    check_models()

    if not args.quick:
        check_gpu_inference(info)

    print()
    if ok and cuda_ok:
        print("  Everything looks good. GPU transcription is ready.")
    elif ok:
        print("  Ready to transcribe, but on the CPU (much slower). See the notes above.")
    else:
        print("  Something needs fixing before transcription will work. See the [XX] lines.")
    print()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
