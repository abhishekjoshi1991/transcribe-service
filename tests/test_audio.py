import pytest

from app.services.audio import (InvalidAudioError, extract_chunk, find_silences, normalize,
                       plan_chunks, probe)
from tests.conftest import make_audio


@pytest.mark.parametrize("ext", ["wav", "mp3", "m4a", "ogg", "flac", "opus"])
def test_every_format_is_normalized_to_16k_mono_wav(audio_dir, ext):
    src = make_audio(audio_dir / f"in.{ext}", seconds=3)
    info = probe(src)
    assert info.channels == 2 and abs(info.duration - 3) < 0.1

    out = normalize(src, audio_dir / f"out_{ext}.wav")
    norm = probe(out)
    assert norm.sample_rate == 16000
    assert norm.channels == 1
    assert norm.codec == "pcm_s16le"
    assert abs(norm.duration - 3) < 0.1


def test_renamed_text_file_is_rejected(audio_dir):
    fake = audio_dir / "notes.mp3"
    fake.write_text("this is not audio")
    with pytest.raises(InvalidAudioError):
        probe(fake)


def test_silences_are_detected_between_tones(audio_dir):
    wav = normalize(make_audio(audio_dir / "a.mp3", seconds=15), audio_dir / "a.wav")
    silences = find_silences(wav)
    # tone 0-4s, silence 4-5s, tone 5-9s, silence 9-10s ...
    assert any(abs(s - 4) < 0.2 and abs(e - 5) < 0.2 for s, e in silences)
    assert any(abs(s - 9) < 0.2 and abs(e - 10) < 0.2 for s, e in silences)


def test_short_audio_is_one_chunk():
    assert plan_chunks(100, [], target=300) == [(0.0, 100)]


def test_chunks_cut_in_the_middle_of_pauses():
    silences = [(280, 281), (295, 296), (590, 592)]
    chunks = plan_chunks(900, silences, target=300)
    assert chunks[0] == (0.0, 295.5)            # closest pause to 300s
    assert chunks[1] == (295.5, 591.0)
    assert chunks[-1][1] == 900                  # covers the whole audio
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))  # no gaps, no overlaps


def test_hard_cut_when_there_is_no_pause():
    chunks = plan_chunks(1000, [], target=300)
    assert chunks == [(0.0, 300.0), (300.0, 600.0), (600.0, 900.0), (900.0, 1000)]


def test_extract_chunk(audio_dir):
    wav = normalize(make_audio(audio_dir / "a.wav", seconds=10), audio_dir / "n.wav")
    piece = extract_chunk(wav, 2.0, 6.5, audio_dir / "piece.wav")
    assert abs(probe(piece).duration - 4.5) < 0.05
