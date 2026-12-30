"""
Browser test: drives the real UI in headless Chrome via the DevTools Protocol.

    .venv\\Scripts\\python.exe tests\\ui_test.py

Picks a file through the actual file input, clicks Transcribe, watches the
progress UI update, and checks the transcript panel, Copy All button and the
download links. Screenshots land in tests\\out\\.
"""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websockets

from common import BASE as APP_URL
from common import ROOT, SAMPLES, check, get_json, summary

OUT = ROOT / "tests" / "out"
SAMPLE = SAMPLES / "lecture_sample.mp4"
DEBUG_PORT = 9333

# Runs in every new document, before the page's own scripts.
RECORD_ERRORS = """
window.pageErrors = [];
addEventListener('error', (event) => pageErrors.push(event.message));
addEventListener('unhandledrejection', (event) => pageErrors.push(String(event.reason)));
"""

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

def find_chrome() -> Path | None:
    for candidate in CHROME_CANDIDATES:
        if candidate.exists():
            return candidate
    found = shutil.which("chrome") or shutil.which("msedge")
    return Path(found) if found else None


class Chrome:
    """A very small DevTools Protocol client, enough to drive one page."""

    def __init__(self, socket) -> None:
        self.socket = socket
        self.next_id = 0

    async def send(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        message_id = self.next_id
        await self.socket.send(json.dumps({"id": message_id, "method": method, "params": params or {}}))
        while True:
            raw = await asyncio.wait_for(self.socket.recv(), timeout=180)
            message = json.loads(raw)
            if message.get("id") == message_id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})

    async def evaluate(self, expression: str):
        result = await self.send(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if result.get("exceptionDetails"):
            raise RuntimeError(result["exceptionDetails"].get("text", "JS error"))
        return result.get("result", {}).get("value")

    async def screenshot(self, name: str) -> None:
        result = await self.send("Page.captureScreenshot", {"format": "png"})
        (OUT / name).write_bytes(base64.b64decode(result["data"]))
        print(f"        saved tests/out/{name}")


async def wait_for(chrome: Chrome, expression: str, timeout: float = 600.0, interval: float = 0.4):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if await chrome.evaluate(expression):
            return True
        await asyncio.sleep(interval)
    return False


async def run() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    chrome_path = find_chrome()
    if not chrome_path:
        print("Chrome or Edge not found, skipping the browser test.")
        return 0
    if not SAMPLE.exists():
        print(f"Missing sample: {SAMPLE}. Run tests/make_samples.py first.")
        return 2

    profile = OUT / "chrome-profile"
    shutil.rmtree(profile, ignore_errors=True)

    process = subprocess.Popen(
        [
            str(chrome_path),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            "--window-size=1200,1500",
            f"--remote-debugging-port={DEBUG_PORT}",
            f"--user-data-dir={profile}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        websocket_url = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{DEBUG_PORT}/json/list", timeout=2) as response:
                    targets = json.loads(response.read())
                pages = [t for t in targets if t.get("type") == "page"]
                if pages:
                    websocket_url = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                pass
            await asyncio.sleep(0.5)

        if not websocket_url:
            print("Could not attach to Chrome.")
            return 2

        async with websockets.connect(websocket_url, max_size=40 * 1024 * 1024) as socket:
            chrome = Chrome(socket)
            await chrome.send("Page.enable")
            await chrome.send("Runtime.enable")
            await chrome.send("DOM.enable")
            await chrome.send("Page.addScriptToEvaluateOnNewDocument", {"source": RECORD_ERRORS})
            try:
                await chrome.send(
                    "Browser.grantPermissions",
                    {"origin": APP_URL, "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]},
                )
            except RuntimeError:
                pass

            print("\n--- Loading the page ---")
            await chrome.send("Page.navigate", {"url": APP_URL})
            await asyncio.sleep(2.5)

            check("Title renders", await chrome.evaluate("document.querySelector('h1').textContent") == "Lecture Transcriber")
            system = get_json("/api/system")
            gpu_text = await chrome.evaluate("document.getElementById('engine-gpu').textContent")
            check("Hardware name shown", gpu_text in (system["gpu_name"], "CPU"), f"(got {gpu_text!r})")
            mode_text = await chrome.evaluate("document.getElementById('engine-mode').textContent") or ""
            check("Engine mode shown", mode_text.startswith(system["device"].upper()), f"(got {mode_text!r})")
            check(
                "Engine shows the default model",
                "Large V3" in (await chrome.evaluate("document.getElementById('engine-model').textContent") or ""),
            )
            check("File card hidden before choosing a file",
                  await chrome.evaluate("getComputedStyle(document.getElementById('file-meta')).display") == "none")
            check("Progress card hidden before starting",
                  await chrome.evaluate("getComputedStyle(document.getElementById('progress-card')).display") == "none")
            check("Transcript card hidden before starting",
                  await chrome.evaluate("getComputedStyle(document.getElementById('transcript-card')).display") == "none")
            check("Transcribe button starts disabled",
                  await chrome.evaluate("document.getElementById('transcribe-btn').disabled") is True)
            check("No script errors on load", await chrome.evaluate("pageErrors.length") == 0)
            await chrome.screenshot("01-initial.png")

            print("\n--- Choosing a file ---")
            document = await chrome.send("DOM.getDocument")
            node = await chrome.send(
                "DOM.querySelector",
                {"nodeId": document["root"]["nodeId"], "selector": "#file-input"},
            )
            await chrome.send(
                "DOM.setFileInputFiles",
                {"nodeId": node["nodeId"], "files": [str(SAMPLE)]},
            )
            await asyncio.sleep(2.0)

            check("Filename shown",
                  await chrome.evaluate("document.getElementById('file-name').textContent") == SAMPLE.name)
            size_text = await chrome.evaluate("document.getElementById('file-size').textContent")
            check("File size shown", bool(size_text and "KB" in size_text), f"(got {size_text!r})")
            duration_text = await chrome.evaluate("document.getElementById('file-duration').textContent")
            check("Duration read in the browser", bool(duration_text and ":" in duration_text),
                  f"(got {duration_text!r})")
            check("File card now visible",
                  await chrome.evaluate("getComputedStyle(document.getElementById('file-meta')).display") != "none")
            check("Drop zone hidden once a file is chosen",
                  await chrome.evaluate("getComputedStyle(document.getElementById('dropzone')).display") == "none")
            check("Transcribe button enabled",
                  await chrome.evaluate("document.getElementById('transcribe-btn').disabled") is False)
            await chrome.screenshot("02-file-selected.png")

            print("\n--- Transcribing ---")
            await chrome.evaluate("document.getElementById('model-select').value = 'small';"
                                  "document.getElementById('model-select').dispatchEvent(new Event('change'));")
            await chrome.evaluate("document.getElementById('transcribe-btn').click()")

            check("Cancel button appears while busy",
                  await wait_for(chrome, "!document.getElementById('cancel-btn').hidden", timeout=20))
            check("Progress card appears",
                  await wait_for(chrome, "getComputedStyle(document.getElementById('progress-card')).display !== 'none'", timeout=20))
            await chrome.screenshot("03-progress.png")

            done = await wait_for(
                chrome,
                "getComputedStyle(document.getElementById('transcript-card')).display !== 'none'",
                timeout=900,
            )
            check("Transcript panel appears", done)

            transcript = await chrome.evaluate("document.getElementById('transcript').value") or ""
            check("Transcript has text", len(transcript.split()) > 20, f"({len(transcript.split())} words)")
            check("Transcript mentions the lecture topic", "water cycle" in transcript.lower())
            count_text = await chrome.evaluate("document.getElementById('transcript-count').textContent")
            check("Segment/word summary shown", bool(count_text and "words" in count_text), f"(got {count_text!r})")
            check("Steps all marked done",
                  await chrome.evaluate("document.querySelectorAll('#steps li.is-done').length") == 6)
            check("Cancel button hidden again",
                  await chrome.evaluate("document.getElementById('cancel-btn').hidden") is True)
            check("No error banner",
                  await chrome.evaluate("document.getElementById('alert').hidden") is True)
            await chrome.screenshot("04-transcript.png")

            print("\n--- Copy All ---")
            await chrome.evaluate("document.getElementById('copy-btn').click()")
            await asyncio.sleep(0.8)
            check("Button says Copied!",
                  await chrome.evaluate("document.getElementById('copy-btn').textContent") == "Copied!")
            clipboard = None
            try:
                clipboard = await chrome.evaluate("navigator.clipboard.readText()")
            except RuntimeError as exc:
                print(f"        (clipboard read unavailable: {exc})")
            if clipboard is not None:
                check("Clipboard holds the full transcript", clipboard.strip() == transcript.strip(),
                      f"({len(clipboard)} vs {len(transcript)} chars)")
            await chrome.screenshot("05-copied.png")

            print("\n--- Downloads ---")
            job_id = await chrome.evaluate("state.jobId")
            for fmt in ("txt", "timestamps", "srt", "vtt"):
                status = await chrome.evaluate(
                    f"fetch('/api/jobs/{job_id}/download/{fmt}?paragraphs=true').then(r => r.status)"
                )
                check(f"Download link works: {fmt}", status == 200, f"(status {status})")

            errors = await chrome.evaluate("pageErrors.join('; ')")
            check("No script errors while transcribing", not errors, f"({errors})")

            print("\n--- Refresh mid-session ---")
            await chrome.send("Page.reload", {"ignoreCache": False})
            await asyncio.sleep(3.0)
            restored = await wait_for(
                chrome,
                "getComputedStyle(document.getElementById('transcript-card')).display !== 'none'",
                timeout=30,
            )
            check("Transcript survives a page refresh", restored)
            check("Restored transcript matches",
                  (await chrome.evaluate("document.getElementById('transcript').value") or "").strip()
                  == transcript.strip())
            check("Restored file details shown",
                  await chrome.evaluate("document.getElementById('file-name').textContent") == SAMPLE.name)
            check("Restored model selection",
                  await chrome.evaluate("document.getElementById('model-select').value") == "small")
            await chrome.screenshot("06-after-refresh.png")

            print("\n--- Clear / New Video ---")
            await chrome.evaluate("document.getElementById('new-btn').click()")
            await asyncio.sleep(1.5)
            check("Transcript cleared",
                  await chrome.evaluate("getComputedStyle(document.getElementById('transcript-card')).display") == "none")
            check("Drop zone back",
                  await chrome.evaluate("getComputedStyle(document.getElementById('dropzone')).display") != "none")
            check("Transcribe disabled again",
                  await chrome.evaluate("document.getElementById('transcribe-btn').disabled") is True)

            errors = await chrome.evaluate("pageErrors.join('; ')")
            check("No script errors after the refresh", not errors, f"({errors})")

    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()

    return summary()


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
