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
    generate_social_captions,
    save_caption_sidecar,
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
