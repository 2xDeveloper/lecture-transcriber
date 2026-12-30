"""
Memory test for large uploads (Windows only).

    .venv\\Scripts\\python.exe tests\\upload_test.py [size_gb]

Streams a multi-gigabyte body at the server and watches its memory. Lectures can
be several GB, and the upload must never be held in RAM. The payload is not real
video, so the job is expected to end in a readable error.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

from common import BASE, ROOT, check, delete_job, summary, wait_for_finish

CHUNK = 8 * 1024 * 1024
MAX_GROWTH_MB = 400


def server_pid() -> int | None:
    port = urllib.parse.urlparse(BASE).port
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue).OwningProcess"],
        capture_output=True, text=True, timeout=60,
    )
    values = [line.strip() for line in result.stdout.splitlines() if line.strip().isdigit()]
    return int(values[0]) if values else None


def working_set_mb(pid: int) -> float:
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue).WorkingSet64"],
        capture_output=True, text=True, timeout=60,
    )
    text = (result.stdout or "").strip()
    return int(text) / 1024 / 1024 if text.isdigit() else 0.0


class Payload:
    """A file-like body of the requested size that is generated as it is read."""

    def __init__(self, total: int) -> None:
        self.remaining = total
        self.block = b"\0" * CHUNK

    def read(self, size: int = CHUNK) -> bytes:
        if self.remaining <= 0:
            return b""
        take = min(size or CHUNK, CHUNK, self.remaining)
        self.remaining -= take
        return self.block[:take]


def main() -> int:
    gigabytes = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
    total = int(gigabytes * 1024**3)

    pid = server_pid()
    if not pid:
        print(f"No server is running at {BASE}.")
        return 2

    baseline = working_set_mb(pid)
    print(f"\n  Server pid {pid}, baseline memory {baseline:.0f} MB")
    print(f"  Uploading {gigabytes:.2f} GB...")

    peak = baseline
    stop = threading.Event()

    def monitor() -> None:
        nonlocal peak
        while not stop.wait(1.0):
            peak = max(peak, working_set_mb(pid))

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()

    started = time.time()
    request = urllib.request.Request(
        BASE + "/api/jobs?filename=huge_lecture.mp4&model=small",
        data=Payload(total),
        method="POST",
    )
    request.add_header("Content-Type", "application/octet-stream")
    request.add_header("Content-Length", str(total))

    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            payload = json.loads(response.read())
    finally:
        stop.set()
        watcher.join(timeout=3)

    elapsed = time.time() - started
    growth = peak - baseline
    print(f"  Uploaded in {elapsed:.0f}s, peak memory {peak:.0f} MB")
    check("Upload streamed to disk without buffering in RAM", growth < MAX_GROWTH_MB,
          f"(memory grew by {growth:.0f} MB)")

    job_id = payload["job_id"]
    job = wait_for_finish(job_id, timeout=300)
    check("Rejected with a readable error",
          job.get("status") == "error" and "Traceback" not in (job.get("error") or ""),
          f"({job.get('status')} / {job.get('error')})")
    delete_job(job_id)
    check("Temporary file cleaned up", not (ROOT / "temp" / job_id).exists())
    return summary()


if __name__ == "__main__":
    sys.exit(main())
