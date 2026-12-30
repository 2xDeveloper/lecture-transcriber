"""
CUDA library bootstrap for Windows.

CTranslate2 (the engine behind faster-whisper) loads cuBLAS and cuDNN as plain
Windows DLLs at runtime. When those libraries come from pip wheels instead of a
system-wide CUDA Toolkit install, their `bin` folders are not on the DLL search
path, and CTranslate2 fails with an unhelpful "Library cublas64_12.dll is not
found" error.

This module must be imported *before* `ctranslate2` / `faster_whisper`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CUDA_PACKAGE_BIN_DIRS = (
    ("cublas", "bin"),
    ("cudnn", "bin"),
    ("cuda_runtime", "bin"),
)

_configured: list[Path] = []


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    for site_dir in sys.path:
        nvidia_root = Path(site_dir) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for package, subdir in _CUDA_PACKAGE_BIN_DIRS:
            candidate = nvidia_root / package / subdir
            if candidate.is_dir() and candidate not in dirs:
                dirs.append(candidate)
    return dirs


def configure() -> list[Path]:
    """Make pip-installed CUDA DLLs discoverable. Returns the dirs registered."""
    if _configured:
        return _configured

    if not sys.platform.startswith("win"):
        return _configured

    for directory in _candidate_dirs():
        try:
            os.add_dll_directory(str(directory))
        except OSError:
            continue
        _configured.append(directory)

    if _configured:
        # Some loaders still consult PATH rather than the DLL directory list.
        extra = os.pathsep.join(str(d) for d in _configured)
        os.environ["PATH"] = extra + os.pathsep + os.environ.get("PATH", "")

    return _configured


configure()
