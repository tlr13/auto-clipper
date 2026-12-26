from __future__ import annotations

from pathlib import Path

from auto_clipper.align import align_transcript_to_audio, align_words_to_reference
from auto_clipper.config import Settings
from auto_clipper.models import RenderOptions, Transcript, TranscriptSegment, WordTimestamp


def test_render_options_enables_word_alignment_by_default() -> None:
    opts = RenderOptions()
    assert opts.enable_word_alignment is True


def test_align_words_to_reference_anchors_and_interpolates() -> None:
    segs = [
        TranscriptSegment(
            start=10.0,
            end=13.0,
            text="Stop, please! I beg you, stop it.",
            words=[],
            translation_en="Berhenti, tolong!",
        )
    ]
    ref_words = [
        WordTimestamp(start=10.20, end=10.45, word="Stop"),
        WordTimestamp(start=10.50, end=10.80, word="please"),
        # Intentionally omit "I" to test middle-gap interpolation
        WordTimestamp(start=11.10, end=11.35, word="beg"),
        WordTimestamp(start=11.38, end=11.55, word="you"),
        WordTimestamp(start=11.80, end=12.10, word="stop"),
        WordTimestamp(start=12.12, end=12.30, word="it"),
    ]
    aligned = align_words_to_reference(segs, ref_words)
    assert len(aligned) == 1
    out = aligned[0]
    assert out.translation_en == "Berhenti, tolong!"
    assert len(out.words) == 7
    assert out.words[0].start == 10.20
    assert out.words[1].end == 10.80
    # Unanchored "I" interpolated cleanly between "please" (10.80) and "beg" (11.10)
    assert 10.80 <= out.words[2].start < out.words[2].end <= 11.10
    assert out.words[3].start == 11.10
    assert out.words[6].end == 12.30


def test_align_words_rejects_distant_duplicate_outside_window() -> None:
    segs = [
        TranscriptSegment(start=1.0, end=2.0, text="the cat"),
        TranscriptSegment(start=10.0, end=11.0, text="the dog"),
    ]
    # Only the second segment has an acoustic reference; its "the" must not pull seg 0
    ref_words = [
        WordTimestamp(start=10.1, end=10.2, word="the"),
        WordTimestamp(start=10.3, end=10.8, word="dog"),
    ]
    aligned = align_words_to_reference(segs, ref_words)
    assert aligned[0].words[0].start >= 1.0
    assert aligned[0].words[1].end <= 2.1
    assert aligned[1].words[0].start == 10.1
    assert aligned[1].words[1].end == 10.8


def test_align_words_preserves_zero_anchor_non_english_segment() -> None:
    segs = [
        TranscriptSegment(
            start=5.0,
            end=7.0,
            text="太厉害了",
            words=[],
            translation_en="So amazing",
        )
    ]
    ref_words = [WordTimestamp(start=1.0, end=1.4, word="hello")]
    aligned = align_words_to_reference(segs, ref_words)
    assert aligned[0].translation_en == "So amazing"
    assert len(aligned[0].words) == 1
    assert aligned[0].words[0].start == 5.0
    assert aligned[0].words[0].end == 7.0


def test_align_transcript_to_audio_fallback_when_empty(
    monkeypatch,
    tmp_path: Path,
) -> None:
    dummy_media = tmp_path / "clip.mp4"
    dummy_media.write_bytes(b"fake")
    tr = Transcript(
        language="en",
        segments=[TranscriptSegment(start=0.0, end=2.0, text="hello world")],
    )
    monkeypatch.setattr(
        "auto_clipper.align.transcribe_clip_slice_stable",
        lambda *args, **kwargs: Transcript(language="en", segments=[]),
    )
    res = align_transcript_to_audio(tr, dummy_media, 0.0, 2.0, Settings.load())
    assert res == tr
