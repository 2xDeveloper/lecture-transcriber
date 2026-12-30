"""
Transcript formatting.

These functions only ever reflow whitespace. The words Whisper produced,
including its punctuation and capitalisation, are never rewritten.
"""

from __future__ import annotations

from engine import Segment

# A paragraph is closed once it is comfortably readable and the speaker has
# reached a natural stopping point.
_PARAGRAPH_TARGET_CHARS = 550
_PARAGRAPH_MAX_CHARS = 1100
_PARAGRAPH_GAP_SECONDS = 2.5
_SENTENCE_ENDINGS = (".", "!", "?", '."', '?"', '!"', ".)", "\u2026")


def format_timestamp(seconds: float, *, milliseconds: bool = False, comma: bool = False) -> str:
    seconds = max(0.0, float(seconds))
    total_ms = int(round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, ms = divmod(remainder, 1000)
    if not milliseconds:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    separator = "," if comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"


def format_duration(seconds: float) -> str:
    """Human-friendly clock, e.g. 4:07 or 1:12:43."""
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith(_SENTENCE_ENDINGS)


def merge_paragraphs(segments: list[Segment]) -> list[str]:
    """Group segments into readable paragraphs without altering any words."""
    paragraphs: list[str] = []
    current: list[str] = []
    current_len = 0
    previous_end: float | None = None

    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue

        gap = None if previous_end is None else segment.start - previous_end
        if current:
            long_pause = gap is not None and gap >= _PARAGRAPH_GAP_SECONDS
            long_enough = current_len >= _PARAGRAPH_TARGET_CHARS
            too_long = current_len >= _PARAGRAPH_MAX_CHARS
            finished = _ends_sentence(current[-1])
            if too_long or (finished and (long_enough or long_pause)):
                paragraphs.append(" ".join(current))
                current = []
                current_len = 0

        current.append(text)
        current_len += len(text) + 1
        previous_end = segment.end

    if current:
        paragraphs.append(" ".join(current))
    return paragraphs


def plain_text(segments: list[Segment], *, paragraphs: bool = True) -> str:
    """Readable transcript only - no timestamps, no metadata."""
    if not segments:
        return ""
    if paragraphs:
        return "\n\n".join(merge_paragraphs(segments)) + "\n"
    return "\n".join(segment.text.strip() for segment in segments if segment.text.strip()) + "\n"


def timestamped_text(segments: list[Segment]) -> str:
    lines = [
        f"[{format_timestamp(segment.start)}] {segment.text.strip()}"
        for segment in segments
        if segment.text.strip()
    ]
    return "\n\n".join(lines) + ("\n" if lines else "")


def srt(segments: list[Segment]) -> str:
    blocks = []
    index = 0
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        index += 1
        start = format_timestamp(segment.start, milliseconds=True, comma=True)
        end = format_timestamp(max(segment.end, segment.start + 0.05), milliseconds=True, comma=True)
        blocks.append(f"{index}\n{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def vtt(segments: list[Segment]) -> str:
    blocks = ["WEBVTT\n"]
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        start = format_timestamp(segment.start, milliseconds=True)
        end = format_timestamp(max(segment.end, segment.start + 0.05), milliseconds=True)
        blocks.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def render(fmt: str, segments: list[Segment], *, paragraphs: bool = True) -> tuple[str, str]:
    """Return (file_extension, content) for one of the export formats."""
    if fmt == "txt":
        return "txt", plain_text(segments, paragraphs=paragraphs)
    if fmt == "timestamps":
        return "txt", timestamped_text(segments)
    if fmt == "srt":
        return "srt", srt(segments)
    if fmt == "vtt":
        return "vtt", vtt(segments)
    raise KeyError(fmt)
