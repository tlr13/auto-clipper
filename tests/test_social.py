"""Tests for ready-to-upload social caption generation and sidecar export."""

from pathlib import Path
from types import SimpleNamespace

from auto_clipper.config import Settings
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    Transcript,
    TranscriptSegment,
    VideoSource,
)
from auto_clipper.social import (
    _LLMCaptionBatchResponse,
    _LLMCaptionItem,
    build_social_caption_prompt,
    export_manifest_captions,
    find_moderation_trigger_words,
    generate_social_captions,
    sanitize_platform_safe_text,
    save_caption_sidecar,
    sync_existing_caption_sidecars,
)


def _sample_manifest(tmp_path: Path) -> ClipManifest:
    transcript_path = tmp_path / "demo.json"
    transcript = Transcript(
        language="en",
        segments=[
            TranscriptSegment(start=10.0, end=25.0, text="Bro just gave me a real Rolex in China!"),
            TranscriptSegment(start=50.0, end=70.0, text="Skipped clip text."),
        ],
    )
    transcript_path.write_text(transcript.model_dump_json(), encoding="utf-8")

    return ClipManifest(
        source=VideoSource(
            source_type="youtube",
            original_input="https://youtube.com/watch?v=demo1",
            local_path=tmp_path / "demo_audio.m4a",
            title="IShowSpeed IRL China",
            video_id="demo1",
            is_audio_only=True,
        ),
        transcript_path=transcript_path,
        candidates=[
            ClipCandidate(
                title="Fan Gives Away A Rolex",
                hook_line="No way this fan just handed Speed a Rolex!",
                start_seconds=10.0,
                end_seconds=25.0,
                reason="Wild generous fan reaction.",
                hook_score=10,
                selected=True,
            ),
            ClipCandidate(
                title="Unselected Clip",
                hook_line="Skip me",
                start_seconds=50.0,
                end_seconds=70.0,
                reason="Not selected",
                hook_score=6,
                selected=False,
            ),
        ],
    )


def test_build_social_caption_prompt_includes_credit_and_excerpt(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    raw_json = manifest.transcript_path.read_text(encoding="utf-8")
    transcript = Transcript.model_validate_json(raw_json)
    prompt = build_social_caption_prompt(
        [manifest.candidates[0]],
        source_title=manifest.source.title,
        transcript=transcript,
        language="en",
        creator_credit="@IShowSpeed",
    )
    assert "@IShowSpeed" in prompt
    assert "Fan Gives Away A Rolex" in prompt
    assert "real Rolex in China" in prompt


def test_generate_social_captions_batches_normalizes_and_exports(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    settings = Settings.load(env_file=Path("nonexistent.env"))

    fake_json = _LLMCaptionBatchResponse(
        captions=[
            _LLMCaptionItem(
                clip_index=1,
                youtube_title="Fan Gives IShowSpeed A Real Rolex In China!",
                youtube_description=(
                    "Insane China tour moment! Credit: @IShowSpeed #shorts #ishowspeed"
                ),
                tiktok_caption="Would you ever do this?! Credit: @IShowSpeed #ishowspeed #china",
                reels_caption=(
                    "No way this actually happened in Shanghai! Credit: @IShowSpeed #reels"
                ),
                hashtags=["ishowspeed", "#ChinaTour", "#ishowspeed", "Rolex"],
            )
        ]
    ).model_dump_json()

    called_models: list[str] = []

    class FakeInteractions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            if kwargs["model"] == "gemini-4-hydrogen":
                raise RuntimeError("503 service_unavailable")
            return SimpleNamespace(output_text=fake_json)

    fake_client = SimpleNamespace(interactions=FakeInteractions())

    updated = generate_social_captions(
        manifest,
        settings,
        only_selected=True,
        language="en",
        creator_credit="@IShowSpeed",
        client=fake_client,
        retry_delay_seconds=0.0,
    )

    assert called_models == ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
    assert updated.candidates[0].social_caption is not None
    assert updated.candidates[1].social_caption is None  # unselected skipped
    pack = updated.candidates[0].social_caption
    assert pack.hashtags == ["#ishowspeed", "#ChinaTour", "#Rolex"]

    fake_mp4 = tmp_path / "out" / "demo1_clip01.mp4"
    sidecar = save_caption_sidecar(fake_mp4, updated.candidates[0])
    assert sidecar is not None and sidecar.is_file()
    content = sidecar.read_text(encoding="utf-8")
    assert "[YOUTUBE SHORTS - TITLE]" in content
    assert "[TIKTOK CAPTION]" in content
    assert "[INSTAGRAM & FACEBOOK REELS CAPTION]" in content

    combined = export_manifest_captions(updated, tmp_path / "out")
    assert combined.is_file()
    assert "CLIP #1: Fan Gives Away A Rolex" in combined.read_text(encoding="utf-8")


def test_social_captions_multi_tier_fallback_checkpoint_and_sidecar_sync(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    # Mark both clips selected so we can test skip_existing and sidecar sync
    both_selected = manifest.model_copy(
        update={
            "candidates": [
                manifest.candidates[0],
                manifest.candidates[1].model_copy(update={"selected": True}),
            ]
        }
    )
    settings = Settings.load(env_file=Path("nonexistent.env"))
    called_models: list[str] = []

    fake_json = _LLMCaptionBatchResponse(
        captions=[
            _LLMCaptionItem(
                clip_index=1,
                youtube_title="Clip 1 Title",
                youtube_description="Desc 1 #shorts",
                tiktok_caption="TT 1",
                reels_caption="IG 1",
                hashtags=["#clip1"],
            ),
            _LLMCaptionItem(
                clip_index=2,
                youtube_title="Clip 2 Title",
                youtube_description="Desc 2 #shorts",
                tiktok_caption="TT 2",
                reels_caption="IG 2",
                hashtags=["#clip2"],
            ),
        ]
    ).model_dump_json()

    class DeepFallbackInteractions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            if kwargs["model"] in {"gemini-4-hydrogen", "gemini-3.5-flash-lite"}:
                raise RuntimeError("503 service_unavailable: high demand")
            return SimpleNamespace(output_text=fake_json)

    checkpoints: list[int] = []
    updated = generate_social_captions(
        both_selected,
        settings,
        only_selected=True,
        client=SimpleNamespace(interactions=DeepFallbackInteractions()),
        on_batch_complete=lambda m: checkpoints.append(
            sum(1 for c in m.candidates if c.social_caption is not None)
        ),
        retry_delay_seconds=0.0,
    )

    assert called_models == ["gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.6-flash"]
    assert checkpoints == [2]

    # Calling again with skip_existing=True should perform zero API calls
    before_count = len(called_models)
    skipped = generate_social_captions(
        updated,
        settings,
        only_selected=True,
        skip_existing=True,
        client=SimpleNamespace(interactions=DeepFallbackInteractions()),
        retry_delay_seconds=0.0,
    )
    assert len(called_models) == before_count
    assert skipped.candidates[0].social_caption is not None

    # Syncing sidecars next to pre-rendered mp4 files
    out_dir = tmp_path / "rendered"
    out_dir.mkdir()
    mp4_1 = out_dir / "demo1_clip01_00-00-10_00-00-25.mp4"
    mp4_2 = out_dir / "demo1_clip02_00-00-50_00-01-10.mp4"
    mp4_1.write_bytes(b"fake")
    mp4_2.write_bytes(b"fake")

    synced = sync_existing_caption_sidecars(updated, out_dir)
    assert len(synced) == 2
    assert mp4_1.with_suffix(".caption.txt").is_file()
    assert mp4_2.with_suffix(".caption.txt").is_file()


def test_build_social_caption_prompt_safe_mode_toggle(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    safe_prompt = build_social_caption_prompt(
        [manifest.candidates[0]],
        source_title=manifest.source.title,
        safe_mode=True,
    )
    assert "STRICT PLATFORM SAFETY & MODERATION RULES" in safe_prompt
    assert "unhinged" in safe_prompt
    assert "tank" in safe_prompt

    raw_prompt = build_social_caption_prompt(
        [manifest.candidates[0]],
        source_title=manifest.source.title,
        safe_mode=False,
    )
    assert "STRICT PLATFORM SAFETY & MODERATION RULES" not in raw_prompt


def test_sanitize_platform_safe_text_replaces_triggers_and_preserves_safe_words() -> None:
    # Real moderation-trigger examples (EN + ID + inline hashtags)
    assert (
        sanitize_platform_safe_text(
            "ishowspeed really thought a tank rolled into the village #tank #ishowspeed"
        )
        == "ishowspeed really thought a giant vehicle rolled into the village #ishowspeed"
    )
    assert (
        sanitize_platform_safe_text("Meeting an unhinged guide in Shanghai #UnhingedGuide #China")
        == "Meeting a wild guide in Shanghai #China"
    )
    assert (
        sanitize_platform_safe_text("I killed half the lobby! #killed #gaming")
        == "I eliminated half the lobby! #gaming"
    )
    assert (
        sanitize_platform_safe_text("Aksi bunuh diri di game & ledakan bom! #bom #narkoba #viral")
        == "Aksi krisis di game & dentuman kejutan! #viral"
    )
    assert (
        sanitize_platform_safe_text("Kai's Hype Accusation Explosion")
        == "Kai's Hype Accusation Outburst"
    )

    # Whole-word & safe-word guard: never mangle innocent words
    safe_line = (
        "Thanks for the insane skills and basketball shot! "
        "Anjing lucu di taman #thanks #skills #ChinaTravel"
    )
    assert sanitize_platform_safe_text(safe_line) == safe_line
    assert find_moderation_trigger_words(safe_line) == []


def test_generate_social_captions_sanitizes_leaked_moderation_words(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    settings = Settings.load(env_file=Path("nonexistent.env"))

    risky_json = _LLMCaptionBatchResponse(
        captions=[
            _LLMCaptionItem(
                clip_index=1,
                youtube_title="IShowSpeed Thought A Tank Rolled Into Village!",
                youtube_description=(
                    "Meeting an unhinged guide after a loud bomb! #shorts #tank #ChinaTravel"
                ),
                tiktok_caption="Wait, did a tank really roll in?! #tank #unhinged #ishowspeed",
                reels_caption="Most unhinged moment ever! #UnhingedMoment #Reels",
                hashtags=["#tank", "#unhinged", "#IShowSpeed", "#ChinaTravel", "#bomb"],
            )
        ]
    ).model_dump_json()

    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(output_text=risky_json)
        )
    )

    updated = generate_social_captions(
        manifest,
        settings,
        only_selected=True,
        client=fake_client,
        retry_delay_seconds=0.0,
    )
    pack = updated.candidates[0].social_caption
    assert pack is not None
    assert "tank" not in pack.youtube_title.lower()
    assert "giant vehicle" in pack.youtube_title.lower()
    assert "unhinged" not in pack.youtube_description.lower()
    assert "a wild guide" in pack.youtube_description.lower()
    assert "#tank" not in pack.tiktok_caption.lower()
    assert "#unhinged" not in pack.tiktok_caption.lower()
    assert "#ishowspeed" in pack.tiktok_caption.lower()
    assert pack.hashtags == ["#IShowSpeed", "#ChinaTravel"]
    assert find_moderation_trigger_words(pack.to_copy_text()) == []

    # When safe_mode=False is explicitly passed, raw LLM output is preserved
    raw_updated = generate_social_captions(
        manifest,
        settings,
        only_selected=True,
        safe_mode=False,
        client=fake_client,
        retry_delay_seconds=0.0,
    )
    raw_pack = raw_updated.candidates[0].social_caption
    assert raw_pack is not None
    assert "Tank" in raw_pack.youtube_title
    assert "#tank" in raw_pack.hashtags


def test_build_social_caption_prompt_uses_creator_name_and_respects_override(
    tmp_path: Path,
) -> None:
    manifest = _sample_manifest(tmp_path)

    auto_prompt = build_social_caption_prompt(
        [manifest.candidates[0]],
        source_title=manifest.source.title,
        creator_credit="",
        creator_name="Windah Basudara",
    )
    assert "Streamer / Creator: Windah Basudara" in auto_prompt
    assert 'hashtag derived from "Windah Basudara"' in auto_prompt

    override_prompt = build_social_caption_prompt(
        [manifest.candidates[0]],
        source_title=manifest.source.title,
        creator_credit="@WindahOfficial",
        creator_name="Windah Basudara",
    )
    assert "Streamer / Creator: @WindahOfficial" in override_prompt
    assert "Windah Basudara" not in override_prompt
