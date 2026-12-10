"""FFmpeg helpers: probe, normalize, silence detection, chunking."""
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

TARGET_SAMPLE_RATE = 16000  # whisper expects 16k


class InvalidAudioError(ValueError):
    """Corrupt file / no audio / can't decode. No point retrying."""


@dataclass(frozen=True)
class AudioInfo:
    duration: float
    codec: str
    sample_rate: int
    channels: int


def _run(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def probe(path: Path) -> AudioInfo:
    """Make sure it's actually audio (not a renamed file) and get basic info."""
    result = _run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        timeout=60,
    )
    if result.returncode != 0:
        raise InvalidAudioError("File could not be read as audio. It may be corrupt or an unsupported format.")

    data = json.loads(result.stdout or "{}")
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise InvalidAudioError("File has no audio stream.")

    # webm etc. put duration on the format, not the stream
    duration = float(audio.get("duration") or data.get("format", {}).get("duration") or 0)
    if duration <= 0:
        raise InvalidAudioError("Audio duration is zero or unknown.")

    return AudioInfo(
        duration=duration,
        codec=audio.get("codec_name", "unknown"),
        sample_rate=int(audio.get("sample_rate") or 0),
        channels=int(audio.get("channels") or 0),
    )


def normalize(src: Path, dst: Path) -> Path:
    """Convert anything (mp3, m4a, ogg, mp4...) to 16 kHz mono 16-bit wav.

    So everything after this only deals with one format.
    """
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error",
        "-i", str(src),
        "-vn",                          # no video
        "-ac", "1",                     # mono
        "-ar", str(TARGET_SAMPLE_RATE), # 16 kHz
        "-c:a", "pcm_s16le",            # 16-bit pcm
        str(dst),
    ]
    result = _run(cmd)
    if result.returncode != 0:
        raise InvalidAudioError(f"FFmpeg could not decode the audio: {result.stderr.strip()[-300:]}")
    return dst


_SILENCE_RE = re.compile(r"silence_(start|end): (-?[\d.]+)")


def find_silences(path: Path, noise_db: int = -35, min_silence: float = 0.4) -> list[tuple[float, float]]:
    """(start, end) of each pause, using ffmpeg silencedetect."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "info", "-i", str(path),
        "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
        "-f", "null", "-",
    ]
    result = _run(cmd)
    silences: list[tuple[float, float]] = []
    start = None
    for kind, value in _SILENCE_RE.findall(result.stderr):
        if kind == "start":
            start = max(0.0, float(value))
        elif start is not None:
            silences.append((start, float(value)))
            start = None
    return silences


def plan_chunks(
    duration: float,
    silences: list[tuple[float, float]],
    target: float,
    min_ratio: float = 0.6,
    max_ratio: float = 1.2,
) -> list[tuple[float, float]]:
    """Split audio into chunks of roughly `target` seconds.

    Cut in the middle of the pause closest to `target`, looking between 0.6x and 1.2x target, so
    words don't get cut. No pause in that range (music etc.) -> hard cut at `target`.
    """
    if duration <= target * max_ratio:
        return [(0.0, round(duration, 3))]

    pauses = sorted((s + e) / 2 for s, e in silences)
    chunks: list[tuple[float, float]] = []
    start = 0.0
    while duration - start > target * max_ratio:
        lo, hi, ideal = start + target * min_ratio, start + target * max_ratio, start + target
        candidates = [p for p in pauses if lo <= p <= hi]
        cut = min(candidates, key=lambda p: abs(p - ideal)) if candidates else ideal
        chunks.append((round(start, 3), round(cut, 3)))
        start = cut
    chunks.append((round(start, 3), round(duration, 3)))
    return chunks


def extract_chunk(src: Path, start: float, end: float, dst: Path) -> Path:
    """Cut [start, end] from the normalized wav.

    Not using -c copy: it cuts on packet boundaries and timestamps drift ~0.1s after merging.
    Re-writing pcm is cheap anyway.
    """
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
        "-i", str(src), "-c:a", "pcm_s16le", str(dst),
    ]
    result = _run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Could not extract chunk {start}-{end}: {result.stderr.strip()[-300:]}")
    return dst
