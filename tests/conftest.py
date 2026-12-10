"""Fixtures. Test audio is generated with ffmpeg, no sample files or model needed."""
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from app.core.config import load_settings


def make_audio(path: Path, seconds: float = 6, tone: float = 4, period: float = 5) -> Path:
    """Stereo 44.1k tone: `tone` s on, then silence, repeats every `period` s.

    The gaps act like pauses so chunking can be tested.
    """
    expr = f"0.5*sin(2*PI*440*t)*lt(mod(t\\,{period})\\,{tone})"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"aevalsrc={expr}:s=44100:d={seconds}", "-ac", "2", str(path)],
        check=True,
    )
    return path


@pytest.fixture
def settings(tmp_path):
    return replace(load_settings(), data_dir=tmp_path / "data", engine="mock",
                   chunk_seconds=300, retry_backoff_seconds=0, workers=1)


@pytest.fixture
def audio_dir(tmp_path):
    d = tmp_path / "audio"
    d.mkdir()
    return d
