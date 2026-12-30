"""Helpers shared by the test scripts. They talk to a running server over HTTP."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("TRANSCRIBER_URL", "http://127.0.0.1:8000")
ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "tests" / "samples"

passed: list[str] = []
failed: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    (passed if condition else failed).append(name)
    print(f"  PASS  {name}" if condition else f"  FAIL  {name} {detail}")
    return bool(condition)


def summary() -> int:
    """Print the totals and return the exit code."""
    print(f"\n=== {len(passed)} passed, {len(failed)} failed ===")
    for name in failed:
        print(f"  - {name}")
    print()
    return 1 if failed else 0


def request(method: str, path: str, data: bytes | None = None) -> tuple[int, bytes, dict]:
    """Return (status, body, headers) with header names in lower case."""
    message = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        message.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(message, timeout=3600) as response:
            status, body, headers = response.status, response.read(), response.headers
    except urllib.error.HTTPError as exc:
        status, body, headers = exc.code, exc.read(), exc.headers
    return status, body, {key.lower(): value for key, value in headers.items()}


def request_json(method: str, path: str, data: bytes | None = None) -> tuple[int, dict]:
    status, body, _ = request(method, path, data)
    try:
        return status, json.loads(body or b"{}")
    except json.JSONDecodeError:
        return status, {}


def get_json(path: str) -> dict:
    return request_json("GET", path)[1]


def delete_job(job_id: str) -> int:
    return request("DELETE", f"/api/jobs/{job_id}")[0]


def wait_for_finish(job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    job: dict = {}
    while time.time() < deadline:
        job = get_json(f"/api/jobs/{job_id}")
        if job.get("finished") or not job:
            break
        time.sleep(0.3)
    return job
