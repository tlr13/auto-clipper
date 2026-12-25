"""Tests for Narrated Breakdown / Multi-Clip Story scripting, ASS, audit, ZIP, & pipeline."""

from __future__ import annotations

import zipfile
from dataclasses import replace
from pathlib import Path

from auto_clipper import pipeline, story
from auto_clipper.config import Settings
from auto_clipper.editorial import evaluate_transformative_readiness
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    RenderOptions,
    StoryBeat,
    StoryScript,
    Transcript,
    TranscriptSegment,
    VideoSource,
    WordTimestamp,
)
from auto_clipper.packaging import create_clips_zip


def _sample_multi_manifest(tmp_path: Path) -> ClipManifest:
    tr_path = tmp_path / "story_src.json"
    tr = Transcript(
        language="en",
        segments=[
            TranscriptSegment(
                start=5.0,
                end=15.0,
                text="First hilarious prank happens right here.",
                words=[
                    WordTimestamp(start=5.2, end=5.7, word="First"),
                    WordTimestamp(start=5.8, end=6.4, word="hilarious"),
                    WordTimestamp(start=6.5, end=7.1, word="prank"),
                ],
            ),
            TranscriptSegment(
                start=25.0,
                end=38.0,
                text="Then the twist completely shocks everyone.",
                words=[
                    WordTimestamp(start=25.2, end=25.6, word="Then"),
                    WordTimestamp(start=25.7, end=26.1, word="the"),
                    WordTimestamp(start=26.2, end=26.8, word="twist"),
                ],
            ),
        ],
    )
    tr_path.write_text(tr.model_dump_json(), encoding="utf-8")
    video = tmp_path / "story_src.mp4"
    video.write_bytes(b"fake-video")
    return ClipManifest(
        source=VideoSource(
            source_type="local",
            original_input=str(video),
            local_path=video,
            title="IShowSpeed Singapore Wild Stream",
            channel_name="IShowSpeed",
            video_id="spd1",
            duration_seconds=90.0,
        ),
        transcript_path=tr_path,
        candidates=[
            ClipCandidate(
                title="Actor Surprise Reveal",
                hook_line="Wait who is that?",
                start_seconds=25.0,
                end_seconds=38.0,
                reason="Huge payoff moment.",
                hook_score=10,
                retention_score=9,
                completeness_score=9,
                selected=True,
            ),
            ClipCandidate(
                title="First Street Setup",
                hook_line="Oh no he noticed.",
                start_seconds=5.0,
                end_seconds=15.0,
                reason="Funny opening setup.",
                hook_score=8,
                retention_score=8,
                completeness_score=8,
                selected=True,
            ),
            ClipCandidate(
                title="Unselected Side Moment",
                start_seconds=50.0,
                end_seconds=62.0,
                reason="Not included.",
                hook_score=6,
                retention_score=6,
                completeness_score=6,
                selected=False,
            ),
        ],
    )


def test_order_story_candidates_styles(tmp_path: Path) -> None:
    manifest = _sample_multi_manifest(tmp_path)
    pairs = [(0, manifest.candidates[0]), (1, manifest.candidates[1])]

    chron = story.order_story_candidates(pairs, "breakdown")
    assert [idx for idx, _ in chron] == [1, 0]

    recap = story.order_story_candidates(pairs, "recap")
    assert [idx for idx, _ in recap] == [1, 0]

    countdown = story.order_story_candidates(pairs, "top_moments")
    # Lower score first -> highest score ends last as #1 climax
    assert [idx for idx, _ in countdown] == [1, 0]

    # Flip scores so chronological != countdown
    swapped = [
        (0, manifest.candidates[0].model_copy(update={"hook_score": 7, "retention_score": 7})),
        (1, manifest.candidates[1].model_copy(update={"hook_score": 10, "retention_score": 10})),
    ]
    countdown2 = story.order_story_candidates(swapped, "top_moments")
    assert [idx for idx, _ in countdown2] == [0, 1]


def test_build_story_script_prompt_includes_creator_and_safety(tmp_path: Path) -> None:
    manifest = _sample_multi_manifest(tmp_path)
    prompt = story.build_story_script_prompt(
        manifest.candidates[:2],
        source_title=manifest.source.title,
        creator_name="IShowSpeed",
        style="top_moments",
        language="en",
        max_evidence_seconds=8.0,
        safe_mode=True,
    )
    assert 'Streamer / Creator: "IShowSpeed"' in prompt
    assert "TOP MOMENTS COUNTDOWN" in prompt
    assert "STRICT PLATFORM SAFETY" in prompt
    assert "Actor Surprise Reveal" in prompt


def test_generate_story_script_sanitizes_and_fills_missing_beat(
    tmp_path: Path, monkeypatch
) -> None:
    manifest = _sample_multi_manifest(tmp_path)
    cfg = Settings.load(env_file=Path("nonexistent.env"))
    fake_payload = story._LLMStoryScriptResponse(
        story_title="IShowSpeed Wildest Unhinged Prank Story",
        context_badge="top moments",
        opening_hook="Watch how IShowSpeed walked into this bomb prank setup.",
        beats=[
            story._LLMStoryBeatItem(
                beat_number=1,
                chapter_label="#2 · The Setup",
                narration_script="First he had no clue what was coming.",
            ),
            # Intentionally omit beat #2 to verify fallback labeling
        ],
        closing_outro="Which twist caught you off guard?",
        outro_cta="Follow for more breakdowns!",
        youtube_title="IShowSpeed Unhinged Breakdown",
        reels_caption="Full breakdown featuring IShowSpeed.",
        hashtags=["IShowSpeed", "#bomb", "StoryBreakdown"],
    )

    monkeypatch.setattr(
        story,
        "generate_structured_json",
        lambda **kwargs: (fake_payload.model_dump_json(), "gemini-4-hydrogen"),
    )
    enriched = story.generate_story_script(
        manifest,
        cfg,
        style="top_moments",
        language="en",
        max_evidence_seconds=8.5,
        safe_mode=True,
    )
    sc = enriched.story_script
    assert sc is not None
    assert len(sc.beats) == 2
    assert sc.context_badge == "TOP MOMENTS"
    assert "unhinged" not in sc.story_title.lower()
    assert "bomb" not in sc.opening_hook.lower()
    assert sc.beats[0].candidate_index == 1
    assert sc.beats[0].chapter_label == "#2 · The Setup"
    assert sc.beats[0].evidence_seconds <= 8.5
    assert sc.beats[1].candidate_index == 0
    assert sc.beats[1].chapter_label.startswith("#1 · ")
    assert sc.social_caption is not None
    assert "#bomb" not in [h.lower() for h in sc.social_caption.hashtags]
    assert "#ishowspeed" in [h.lower() for h in sc.social_caption.hashtags]


def test_build_narrator_segment_ass_chunks_and_cjk_font() -> None:
    en_ass = story.build_narrator_segment_ass(
        "Watch how fast everything turns chaotic right before the final reveal.",
        duration_seconds=4.5,
        play_res_x=1080,
        play_res_y=1920,
        font_name="Montserrat",
        words_per_chunk=4,
    )
    assert en_ass is not None
    assert "PlayResX: 1080" in en_ass
    assert "Dialogue: 1," in en_ass
    assert en_ass.count("Dialogue: 1,") >= 2

    zh_ass = story.build_narrator_segment_ass(
        "他完全没有想到这一刻会发生什么事情。",
        duration_seconds=3.0,
        play_res_x=1080,
        play_res_y=1920,
        font_name="Montserrat",
    )
    assert zh_ass is not None
    assert "Style: Narrator,Montserrat," not in zh_ass

    assert story.build_narrator_segment_ass("   ", duration_seconds=3.0) is None


def test_evaluate_transformative_readiness_narrated_story() -> None:
    opts_tts = RenderOptions(
        render_mode="narrated_story",
        story_enable_tts=True,
        show_opening_hook=True,
        show_progress_bar=True,
        show_editorial_badge=True,
        bgm_enabled=True,
    )
    audit = evaluate_transformative_readiness(opts_tts)
    assert audit.score >= 70
    assert any("Narrated Breakdown" in p for p in audit.passed)
    assert any("Multi-Beat" in p for p in audit.passed)

    opts_no_tts = opts_tts.model_copy(update={"story_enable_tts": False})
    audit_no_tts = evaluate_transformative_readiness(opts_no_tts)
    assert audit_no_tts.score < audit.score


def test_packaging_includes_story_and_caption_sidecar(tmp_path: Path) -> None:
    story_mp4 = tmp_path / "spd1_story_breakdown.mp4"
    story_mp4.write_bytes(b"story-mp4-bytes")
    story_cap = story_mp4.with_suffix(".caption.txt")
    story_cap.write_text("Copy-ready Reels caption", encoding="utf-8")
    zip_out = tmp_path / "bundle.zip"

    create_clips_zip([], zip_out, include_captions=True, story_path=story_mp4)
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
    assert story_mp4.name in names
    assert story_cap.name in names


def test_render_manifest_narrated_story_skips_separate_clips(
    tmp_path: Path, monkeypatch
) -> None:
    manifest = _sample_multi_manifest(tmp_path)
    base = Settings.load(env_file=Path("nonexistent.env"))
    cfg = replace(base, data_dir=tmp_path / "data")
    fake_story = tmp_path / "out_story.mp4"
    fake_story.write_bytes(b"ok")

    calls: list[dict[str, object]] = []

    def _fake_render_story(m, s, **kwargs):
        calls.append({"manifest": m, "kwargs": kwargs})
        updated = m.model_copy(
            update={
                "story_script": StoryScript(
                    story_title="Test Story",
                    opening_hook="Intro",
                    beats=[StoryBeat(candidate_index=0, chapter_label="P1", narration_script="Go")],
                    closing_outro="Outro?",
                )
            }
        )
        return fake_story, 42.5, updated

    def _should_not_run(*args, **kwargs):
        raise AssertionError("Standalone clip rendering must be skipped when keep_separate=False")

    monkeypatch.setattr(pipeline, "render_narrated_story", _fake_render_story)
    monkeypatch.setattr(pipeline, "cut_single_clip", _should_not_run)

    res = pipeline.render_manifest(
        manifest,
        cfg,
        render_options=RenderOptions(
            render_mode="narrated_story",
            story_keep_separate_clips=False,
        ),
    )
    assert len(calls) == 1
    assert res.clips == []
    assert res.story_path == fake_story
    assert res.story_duration_seconds == 42.5
    assert res.manifest is not None and res.manifest.story_script is not None
