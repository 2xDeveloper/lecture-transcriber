"""
Long-lecture and cancellation test against a running server.

    .venv\\Scripts\\python.exe tests\\long_test.py [model]

Covers what a 30 second clip cannot: transcription in several windows, progress
that follows the real media time, and cancelling a job that is running.
"""

from __future__ import annotations

import sys
import time
import urllib.parse
import wave

from common import ROOT, SAMPLES, check, delete_job, get_json, request_json, summary, wait_for_finish

SAMPLE = SAMPLES / "long_lecture.mp4"
PHRASE = "water cycle"  # spoken once in every repetition of the sample


def start(model: str) -> str:
    query = urllib.parse.urlencode({"filename": SAMPLE.name, "model": model, "language": "en"})
    _, payload = request_json("POST", f"/api/jobs?{query}", SAMPLE.read_bytes())
    return payload["job_id"]


def test_cancel() -> None:
    print("\n--- Cancellation ---")
    job_id = start("small")

    # Wait until it is really transcribing.
    deadline = time.time() + 180
    job: dict = {}
    while time.time() < deadline:
        job = get_json(f"/api/jobs/{job_id}")
        if job["finished"] or (job["status"] == "transcribing" and job["processed_seconds"] > 30):
            break
        time.sleep(0.3)
    check("Reached transcribing before cancel", job["status"] == "transcribing", f"(status {job['status']})")

    request_json("POST", f"/api/jobs/{job_id}/cancel", b"")
    job = wait_for_finish(job_id)
    check("Job reports cancelled", job["status"] == "cancelled", f"(status {job['status']})")
    check("Cancel cleaned up temp files", not (ROOT / "temp" / job_id).exists())
    check("Server still answers after cancel", "device" in get_json("/api/system"))
    delete_job(job_id)


def test_long_transcription(model: str) -> None:
    print(f"\n--- Long lecture with {model} ---")
    job_id = start(model)
    progress: list[float] = []
    processed: list[float] = []
    last_print = 0.0
    job: dict = {}

    deadline = time.time() + 5400
    while time.time() < deadline:
        job = get_json(f"/api/jobs/{job_id}")
        if job["status"] == "transcribing":
            progress.append(job["progress"])
            processed.append(job["processed_seconds"])
        if time.time() - last_print > 10:
            last_print = time.time()
            print(f"    {job['stage_label']}: {job['progress'] * 100:3.0f}% (elapsed {job['elapsed_human']})")
        if job["finished"]:
            break
        time.sleep(0.5)

    check("Long job completed", job["status"] == "complete", f"(status {job['status']}, error {job.get('error')})")
    check("Reported the full duration", job["duration"] > 2000, f"({job['duration']}s)")
    check("Progress never went backwards", all(b >= a for a, b in zip(progress, progress[1:])))
    check("Progress followed the media time", max(processed, default=0) > 1800,
          f"(max processed {max(processed, default=0):.0f}s)")
    check("Progress was not pinned at 0 or 100", any(0.05 < value < 0.95 for value in progress))

    transcript = get_json(f"/api/jobs/{job_id}/transcript?paragraphs=true")
    text = transcript["text"]
    segments = transcript["segments"]
    check("Last segment reaches the end of the lecture", segments[-1]["end"] > job["duration"] - 60,
          f"(last end {segments[-1]['end']:.0f}s of {job['duration']:.0f}s)")
    check("Segments stay in order", all(a["start"] <= b["start"] for a, b in zip(segments, segments[1:])))
    check("Transcript was split into paragraphs", text.count("\n\n") > 3, f"({text.count(chr(10) * 2)} breaks)")

    # Window boundaries must not drop or repeat content.
    repetitions = job["duration"] / wav_seconds(SAMPLES / "speech.wav")
    found = text.lower().count(PHRASE)
    check("Nothing lost or repeated at window boundaries", abs(found - repetitions) <= repetitions * 0.05,
          f"({found} of about {repetitions:.0f})")

    speed = job["duration"] / max(job["elapsed"], 0.001)
    print(f"\n  {job['duration'] / 60:.1f} min of audio in {job['elapsed']:.0f} s "
          f"on {job['device']} ({speed:.0f}x real time)")
    delete_job(job_id)


def wav_seconds(path) -> float:
    with wave.open(str(path)) as clip:
        return clip.getnframes() / clip.getframerate()


def main() -> int:
    if not SAMPLE.exists():
        print(f"Missing sample: {SAMPLE}. Run tests/make_samples.py first.")
        return 2
    test_cancel()
    test_long_transcription(sys.argv[1] if len(sys.argv) > 1 else "large-v3")
    return summary()


if __name__ == "__main__":
    sys.exit(main())
