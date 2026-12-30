# Lecture Transcriber

A small web app that turns a lecture video into text on your own Windows PC. It is for students who want a transcript without uploading the recording to a website.

<img src="docs/progress.png" alt="A 35 minute recording is being transcribed" width="620">

## What it does

- Takes a video or audio file by drag and drop and shows the real progress in minutes of audio.
- Transcribes with Whisper on an NVIDIA graphics card, and falls back to the processor when there is none.
- Shows the finished text in the page, with a copy button.
- Saves plain text, text with timestamps, SRT and VTT subtitles.
- Joins short segments into paragraphs without changing a word.
- Lets you cancel at any time and deletes the working files.
- Needs the internet only once, to download the Whisper model.

<img src="docs/result.png" alt="Finished transcript" width="620">

## How it works

`app.py` is a FastAPI server on `127.0.0.1`. The page sends the file, the server writes it to disk while it arrives, and a worker thread does the rest: FFmpeg extracts the sound, faster-whisper turns it into text, and the page asks for the progress about once a second.

- [`engine.py`](engine.py) works on long recordings in windows of about 15 minutes, so only one window has to be in memory. Each cut is placed in the quietest 0.4 seconds of the last 90 seconds of the window, so it does not land in the middle of a word.
- [`media.py`](media.py) stores the sound as raw samples instead of a WAV file. The engine can then map the file into memory and read only the part it needs.
- [`jobs.py`](jobs.py) runs each job through its stages and cleans up on every way out: success, error or cancel. The memory map has to be closed first, because Windows does not delete a file that is still open.
- [`cuda_env.py`](cuda_env.py) lets Windows find the CUDA libraries that were installed with pip, so no separate CUDA installation is needed.
- [`exports.py`](exports.py) only changes line breaks. A test checks that every word stays the same.

In a test on an RTX 4070 Ti, 35 minutes of speech took 92 seconds with the `large-v3` model. It is slower when another program uses the card.

## Run it

You need Windows and Python 3.11 or 3.12. An NVIDIA card is recommended. Expect about 5 GB of downloads for the libraries and the largest model.

```
setup.bat
start.bat
```

`setup.bat` creates a virtual environment, installs FFmpeg with winget if it is missing, installs the packages and runs a self-check. `start.bat` starts the server and opens <http://127.0.0.1:8000>. The first run with a new model downloads it.

To run the tests, start the app and use a second terminal:

```
.venv\Scripts\python.exe tests\make_samples.py
.venv\Scripts\python.exe tests\e2e_test.py
.venv\Scripts\python.exe tests\ui_test.py
.venv\Scripts\python.exe tests\long_test.py
.venv\Scripts\python.exe tests\upload_test.py
```

`make_samples.py` creates the test clips with the voice that is built into Windows. `ui_test.py` drives the page in headless Chrome or Edge.

## Built with

Python, FastAPI, faster-whisper (CTranslate2), FFmpeg, plain HTML, CSS and JavaScript.

## Status

Working, September 2026. Tested on one Windows 11 PC with an RTX 4070 Ti.
