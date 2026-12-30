"""
End-to-end test against a running Lecture Transcriber server.

    .venv\\Scripts\\python.exe tests\\e2e_test.py [--model small]

Uploads the sample clip, follows progress to completion and validates every
export format and the error paths. Exits non-zero if anything fails.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
import urllib.parse
from pathlib import Path

from common import (
    BASE,
    ROOT,
    SAMPLES,
    check,
    delete_job,
    get_json,
    request,
    request_json,
    summary,
    wait_for_finish,
)

SAMPLE = SAMPLES / "lecture_sample.mp4"
SAMPLE_WORDS = ("water cycle", "clouds", "ocean")


def upload(filename: str, body: bytes, **options: str) -> tuple[int, dict]:
    query = urllib.parse.urlencode({"filename": filename, **options})
    return request_json("POST", f"/api/jobs?{query}", body)


def test_pages() -> None:
    status, body, _ = request("GET", "/")
    check("GET / returns the page", status == 200 and b"Lecture Transcriber" in body, f"(status {status})")
    check("Page has the drop zone", b'id="dropzone"' in body)
    for path in ("/static/style.css", "/static/app.js"):
        status, _, _ = request("GET", path)
        check(f"GET {path}", status == 200, f"(status {status})")


def test_system_info() -> dict:
    status, system = request_json("GET", "/api/system")
    check("GET /api/system", status == 200, f"(status {status})")
    check("FFmpeg reported available", system.get("ffmpeg_available") is True)
    check("Compute type fits the device",
          (system.get("device"), system.get("compute_type"))
          in {("cuda", "float16"), ("cuda", "float32"), ("cpu", "int8")},
          f"(got {system.get('device')}, {system.get('compute_type')})")
    check("Three models offered", len(system.get("models", {})) == 3)
    return system


def test_bad_uploads() -> None:
    status, payload = upload("notes.txt", b"hello")
    check("Rejects unsupported extension", status == 400, f"(status {status})")
    check("Unsupported error is readable",
          "not a supported file type" in (payload.get("detail") or ""), f"(got {payload.get('detail')!r})")

    status, _ = upload("x.mp4", b"data", model="huge")
    check("Rejects unknown model", status == 400, f"(status {status})")

    status, _ = upload("x.mp4", b"")
    check("Rejects an empty file", status == 400, f"(status {status})")

    status, _ = request_json("GET", "/api/jobs/does-not-exist")
    check("Unknown job returns 404", status == 404, f"(status {status})")

    # A name full of accents and reserved characters must survive.
    status, payload = upload("W\u00e9ek 3 \u2013 Water: Cycle <2>|final.mp4", b"x")
    name = payload.get("filename") or ""
    check("Accepts an awkward filename", status == 200, f"(status {status})")
    check("Awkward filename sanitised but readable",
          "Water" in name and not set(name) & set('<>:|'), f"(got {name!r})")
    wait_for_finish(payload["job_id"])
    delete_job(payload["job_id"])

    # The path must be stripped from the name, and a file that is not real media must fail cleanly.
    status, payload = upload("../../evil.mp4", b"not a video")
    check("Accepts traversal filename after sanitising", status == 200, f"(status {status})")
    check("Traversal stripped from filename", payload.get("filename") == "evil.mp4",
          f"(got {payload.get('filename')!r})")
    job = wait_for_finish(payload["job_id"])
    check("Corrupt file ends in an error state", job.get("status") == "error", f"(status {job.get('status')})")
    check("Corrupt file error is friendly", bool(job.get("error")) and "Traceback" not in job["error"],
          f"(error: {job.get('error')!r})")
    delete_job(payload["job_id"])

    status, payload = upload("no_audio.mp4", (SAMPLES / "no_audio.mp4").read_bytes())
    job = wait_for_finish(payload["job_id"]) if status == 200 else {}
    check("Video without audio fails cleanly", job.get("status") == "error", f"(status {job.get('status')})")
    check("No-audio message explains the problem", "no audio track" in (job.get("error") or "").lower(),
          f"(error {job.get('error')!r})")
    check("has_audio reported as false", job.get("has_audio") is False)
    delete_job(payload["job_id"])


def test_cancelled_upload() -> None:
    """Hang up in the middle of an upload. The partial file must not stay on the disk."""
    address = urllib.parse.urlparse(BASE)
    before = set((ROOT / "temp").iterdir())
    with socket.create_connection((address.hostname, address.port)) as connection:
        connection.sendall(
            b"POST /api/jobs?filename=half.mp4 HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/octet-stream\r\nContent-Length: 20000000\r\n\r\n" + b"\0" * 5_000_000
        )
        time.sleep(0.5)
        check("Partial upload is on the disk", len(set((ROOT / "temp").iterdir()) - before) == 1)
    time.sleep(1.5)
    check("Cancelled upload leaves no files", set((ROOT / "temp").iterdir()) == before)


def test_transcription(model: str, device: str) -> None:
    body = SAMPLE.read_bytes()
    print(f"\n  Uploading {SAMPLE.name} ({len(body) / 1024:.0f} KB)...")
    status, payload = upload(SAMPLE.name, body, model=model, language="en", paragraphs="true")
    if not check("Upload accepted", status == 200, f"(status {status}, {payload})"):
        return

    job_id = payload["job_id"]
    job = wait_for_finish(job_id, timeout=3600)
    check("Job completed", job.get("status") == "complete",
          f"(status {job.get('status')}, error {job.get('error')})")
    check(f"Ran on the {device}", job.get("device") == device, f"(device {job.get('device')})")
    check("Duration was detected", (job.get("duration") or 0) > 5, f"(duration {job.get('duration')})")
    check("Progress reached 100%", (job.get("progress") or 0) >= 0.999)
    check("Segments were produced", (job.get("segment_count") or 0) > 0)
    stages = job.get("stages") or [""]
    check("Went from uploading to complete",
          stages[0] == "uploading" and "transcribing" in stages and stages[-1] == "complete", f"({stages})")

    transcript = get_json(f"/api/jobs/{job_id}/transcript?paragraphs=true")
    text = transcript.get("text") or ""
    for words in SAMPLE_WORDS:
        check(f"Transcript contains '{words}'", words in text.lower())

    segments = transcript.get("segments") or []
    check("Timestamps are ordered",
          bool(segments) and all(a["start"] <= b["start"] for a, b in zip(segments, segments[1:])))
    unmerged = get_json(f"/api/jobs/{job_id}/transcript?paragraphs=false").get("text") or ""
    check("Paragraph merging preserves every word", text.split() == unmerged.split(),
          f"({len(text.split())} vs {len(unmerged.split())} words)")

    test_downloads(job_id)

    saved = Path(transcript.get("saved_to") or "missing")
    check("All four files written to disk", saved.is_dir() and len(list(saved.iterdir())) == 4, f"({saved})")
    check("Temporary working files cleaned up", not (ROOT / "temp" / job_id).exists())
    check("DELETE job", delete_job(job_id) == 200)
    status, _ = request_json("GET", f"/api/jobs/{job_id}")
    check("Deleted job is gone", status == 404, f"(status {status})")


def test_downloads(job_id: str) -> None:
    for fmt, expected in (("txt", ""), ("timestamps", "[00:00:"), ("srt", " --> "), ("vtt", "WEBVTT")):
        status, body, headers = request("GET", f"/api/jobs/{job_id}/download/{fmt}")
        content = body.decode("utf-8-sig")
        check(f"Download {fmt}", status == 200 and bool(content.strip()) and expected in content,
              f"(status {status})")
        check(f"Download {fmt} is an attachment", "attachment" in headers.get("content-disposition", ""))

    _, body, _ = request("GET", f"/api/jobs/{job_id}/download/srt")
    index, times = body.decode("utf-8-sig").splitlines()[:2]
    check("SRT starts with index 1", index.strip() == "1", f"({index!r})")
    check("SRT timecodes use commas", "," in times and "-->" in times, f"({times!r})")

    status, _, _ = request("GET", f"/api/jobs/{job_id}/download/bogus")
    check("Unknown format rejected", status == 400, f"(status {status})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small")
    args = parser.parse_args()

    if not SAMPLE.exists():
        print(f"Missing sample: {SAMPLE}. Run tests/make_samples.py first.")
        return 2

    print(f"\n=== End-to-end test ({args.model}) ===\n")
    test_pages()
    system = test_system_info()
    test_bad_uploads()
    test_cancelled_upload()
    test_transcription(args.model, system.get("device", "cpu"))
    return summary()


if __name__ == "__main__":
    sys.exit(main())
