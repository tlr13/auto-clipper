"""Tests for Gemini Interactions API clip selection and prompt construction."""

from pathlib import Path
from types import SimpleNamespace

from auto_clipper.analyze import (
    LLMClipItem,
    LLMClipSelectionResponse,
    build_analysis_prompt,
    select_clips,
)
from auto_clipper.config import Settings
from auto_clipper.models import Chapter, HeatmapPoint, Transcript, TranscriptSegment, VideoSource


def test_build_analysis_prompt_injects_chapters_and_heatmap_peaks() -> None:
    source = VideoSource(
        source_type="youtube",
        original_input="https://youtube.com/watch?v=demo",
        local_path=Path("demo.mp4"),
        title="Demo Podcast",
        chapters=[Chapter(start_time=0, end_time=120, title="Opening")],
        heatmap=[HeatmapPoint(start_time=40, end_time=55, value=0.92)],
    )
    transcript = Transcript(
        language="id",
        segments=[TranscriptSegment(start=40.0, end=70.0, text="Ini rahasia terpentingnya.")],
    )
    prompt = build_analysis_prompt(transcript, video_source=source)
    assert "Demo Podcast" in prompt
    assert "Opening" in prompt
    assert "Most Replayed" in prompt
    assert "40.00s-70.00s" in prompt


def test_select_clips_calls_interactions_api_with_structured_schema() -> None:
    captured_calls: list[dict] = []

    fake_payload = LLMClipSelectionResponse(
        clips=[
            LLMClipItem(
                title="Rahasia Hook 3 Detik",
                hook_line="Jangan pernah mulai video dengan salam panjang!",
                start_seconds=10.0,
                end_seconds=42.0,
                reason="Langsung membuka rasa penasaran dengan payoff jelas.",
                hook_score=9,
                retention_score=8,
                completeness_score=9,
            )
        ]
    ).model_dump_json()

    class FakeInteractions:
        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return SimpleNamespace(output_text=f"```json\n{fake_payload}\n```")

    fake_client = SimpleNamespace(interactions=FakeInteractions())
    settings = Settings.load(env_file=Path("nonexistent.env"))
    transcript = Transcript(
        language="id",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=42.0,
                text="Jangan pernah mulai video dengan salam panjang!",
            )
        ],
    )

    candidates = select_clips(transcript, settings, client=fake_client)
    assert len(candidates) == 1
    assert candidates[0].title == "Rahasia Hook 3 Detik"
    assert candidates[0].hook_score == 9

    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["model"] == settings.gemini_model
    assert call["response_format"]["type"] == "text"
    assert call["response_format"]["mime_type"] == "application/json"
    assert "properties" in call["response_format"]["schema"]


def test_select_clips_falls_back_to_secondary_model_on_503() -> None:
    attempted_models: list[str] = []
    fake_payload = LLMClipSelectionResponse(
        clips=[
            LLMClipItem(
                title="Fallback Berhasil",
                hook_line="Tetap jalan meski model utama padat.",
                start_seconds=5.0,
                end_seconds=30.0,
                reason="Fallback otomatis aktif.",
                hook_score=8,
                retention_score=8,
                completeness_score=8,
            )
        ]
    ).model_dump_json()

    class FlakyInteractions:
        def create(self, **kwargs):
            model = kwargs["model"]
            attempted_models.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("Error code: 503 - service_unavailable: high demand")
            return SimpleNamespace(output_text=fake_payload)

    fake_client = SimpleNamespace(interactions=FlakyInteractions())
    settings = Settings.load(env_file=Path("nonexistent.env"))
    transcript = Transcript(
        language="id",
        segments=[TranscriptSegment(start=5.0, end=30.0, text="Tes fallback.")],
    )

    candidates = select_clips(
        transcript,
        settings,
        client=fake_client,
        retry_delay_seconds=0.0,
    )
    assert len(candidates) == 1
    assert candidates[0].title == "Fallback Berhasil"
    assert attempted_models == [
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    ]


def test_select_clips_sticky_fallback_persists_across_chunks() -> None:
    from dataclasses import replace

    attempted_models: list[str] = []
    fake_payload = LLMClipSelectionResponse(
        clips=[
            LLMClipItem(
                title="Sticky OK",
                hook_line="Cepat tanpa ngulang 503.",
                start_seconds=5.0,
                end_seconds=30.0,
                reason="Sticky fallback.",
                hook_score=8,
                retention_score=8,
                completeness_score=8,
            )
        ]
    ).model_dump_json()

    class FlakyInteractions:
        def create(self, **kwargs):
            model = kwargs["model"]
            attempted_models.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("Error code: 503 - service_unavailable")
            return SimpleNamespace(output_text=fake_payload)

    fake_client = SimpleNamespace(interactions=FlakyInteractions())
    base = Settings.load(env_file=Path("nonexistent.env"))
    settings = replace(base, transcript_chunk_minutes=1.0, transcript_chunk_overlap_minutes=0.0)
    transcript = Transcript(
        language="id",
        segments=[
            TranscriptSegment(start=0.0, end=55.0, text="Menit pertama."),
            TranscriptSegment(start=65.0, end=115.0, text="Menit kedua."),
        ],
    )

    select_clips(transcript, settings, client=fake_client, retry_delay_seconds=0.0)
    # Chunk 1 fails primary once -> switches to fallback; Chunk 2 goes directly to fallback!
    assert attempted_models == [
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]


def test_select_clips_raises_immediately_on_non_transient_error() -> None:
    import pytest

    class AuthErrorInteractions:
        def create(self, **kwargs):
            raise RuntimeError("401 UNAUTHORIZED: invalid api key")

    fake_client = SimpleNamespace(interactions=AuthErrorInteractions())
    settings = Settings.load(env_file=Path("nonexistent.env"))
    transcript = Transcript(
        language="id",
        segments=[TranscriptSegment(start=0.0, end=20.0, text="Tes error auth.")],
    )

    with pytest.raises(RuntimeError, match="401 UNAUTHORIZED"):
        select_clips(
            transcript,
            settings,
            client=fake_client,
            retry_delay_seconds=0.0,
        )


def test_select_clips_sanitizes_moderation_trigger_words_in_title_and_hook() -> None:
    fake_payload = LLMClipSelectionResponse(
        clips=[
            LLMClipItem(
                title="Meeting An Unhinged Guide After A Tank Sound",
                hook_line="Bro thought a tank rolled into the village!",
                start_seconds=5.0,
                end_seconds=30.0,
                reason="Funny reaction.",
                hook_score=9,
                retention_score=8,
                completeness_score=8,
            )
        ]
    ).model_dump_json()

    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(output_text=fake_payload)
        )
    )
    settings = Settings.load(env_file=Path("nonexistent.env"))
    transcript = Transcript(
        language="en",
        segments=[TranscriptSegment(start=5.0, end=30.0, text="Whoa what was that noise!")],
    )

    candidates = select_clips(transcript, settings, client=fake_client, retry_delay_seconds=0.0)
    assert len(candidates) == 1
    assert "unhinged" not in candidates[0].title.lower()
    assert "tank" not in candidates[0].title.lower()
    assert "tank" not in candidates[0].hook_line.lower()
    assert "A Wild Guide" in candidates[0].title
    assert "giant vehicle" in candidates[0].hook_line.lower()


def test_build_analysis_prompt_includes_streamer_channel_name(tmp_path: Path) -> None:
    from auto_clipper.analyze import build_analysis_prompt
    from auto_clipper.models import VideoSource

    src = VideoSource(
        source_type="youtube",
        original_input="https://youtube.com/watch?v=demo",
        local_path=tmp_path / "demo.m4a",
        title="GTA 6 Gameplay",
        channel_name="Windah Basudara",
    )
    tr = Transcript(
        language="id",
        segments=[TranscriptSegment(start=0.0, end=20.0, text="Kita coba bintang enam guys!")],
    )
    prompt = build_analysis_prompt(tr, video_source=src)
    assert "Streamer / Creator: Windah Basudara" in prompt
    assert "Windah Basudara" in prompt
    assert "Creator naming rule:" in prompt
