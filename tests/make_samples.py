"""
Create the sample clips for the tests in tests/samples/ (Windows and FFmpeg only).

    .venv\\Scripts\\python.exe tests\\make_samples.py

The speech comes from the voice that is built into Windows, the picture is one color.
"""

from __future__ import annotations

import subprocess

from common import SAMPLES

LECTURE = (
    "Welcome to the lecture about the water cycle. The sun warms the ocean, and water rises "
    "into the air as vapor. High up the air is cold, so the vapor turns into small drops and "
    "forms clouds. When the drops are heavy enough, they fall as rain or snow. Rivers carry "
    "the water back to the ocean, and the cycle starts again. In the next part we look at "
    "groundwater, and at the reasons why some places stay dry for most of the year."
)
LONG_LECTURE_SECONDS = 35 * 60


def speak(text: str, path) -> None:
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$voice.SetOutputToWaveFile('{path}');"
        f"$voice.Speak('{text}');"
        "$voice.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)


def ffmpeg(*arguments: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *arguments], check=True)


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    speech = SAMPLES / "speech.wav"
    picture = ["-f", "lavfi", "-i", "color=c=0x203040:s=640x360:r=10"]
    codecs = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac"]

    speak(LECTURE, speech)
    ffmpeg(*picture, "-i", str(speech), *codecs, "-shortest", str(SAMPLES / "lecture_sample.mp4"))
    ffmpeg(
        *picture, "-stream_loop", "-1", "-i", str(speech), *codecs,
        "-t", str(LONG_LECTURE_SECONDS), str(SAMPLES / "long_lecture.mp4"),
    )
    ffmpeg(*picture, *codecs[:-2], "-t", "2", str(SAMPLES / "no_audio.mp4"))

    for clip in sorted(SAMPLES.iterdir()):
        print(f"  {clip.name}  {clip.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
