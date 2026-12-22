"""Tests for Transformative Editorial Mode: commentary AI, Gemini 3.8 TTS, FFmpeg plans, & audit."""

from __future__ import annotations

import base64
import io
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from auto_clipper.config import Settings
from auto_clipper.cutter import build_ffmpeg_cut_command
from auto_clipper.editorial import (
    _LLMEditorialBatchResponse,
    _LLMEditorialItem,
    build_editorial_commentary_prompt,
    evaluate_transformative_readiness,
    generate_editorial_commentary,
    probe_audio_duration,
    select_teaser_window,
    synthesize_commentary_audio,
)
from auto_clipper.encoders import CPU_X264
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    EditorialCommentary,
    ExcitementPeak,
    HeatmapPoint,
    RenderedClip,
    RenderOptions,
    Transcript,
    TranscriptSegment,
    VideoSource,
    WordTimestamp,
)
from auto_clipper.pipeline import render_manifest
from auto_clipper.styling import build_render_plan


def _make_fake_wav_bytes(duration_seconds: float = 2.0, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _sample_manifest(tmp_path: Path) -> ClipManifest:
    tr_path = tmp_path / "demo.json"
    tr = Transcript(
        language="en",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=25.0,
                text="Wait no way he actually pulled that off!",
                words=[
                    WordTimestamp(start=10.5, end=11.0, word="Wait"),
                    WordTimestamp(start=11.1, end=11.5, word="no"),
                    WordTimestamp(start=11.6, end=12.0, word="way"),
                ],
            )
        ],
    )
    tr_path.write_text(tr.model_dump_json(), encoding="utf-8")
    src_video = tmp_path / "demo.mp4"
    src_video.write_bytes(b"fake-video")
    return ClipManifest(
        source=VideoSource(
            source_type="local",
            original_input=str(src_video),
            local_path=src_video,
            title="Live Stream Highlight",
            video_id="demo1",
            duration_seconds=60.0,
            excitement_peaks=[
                ExcitementPeak(start_time=19.0, end_time=21.0, score=0.95),
            ],
        ),
        transcript_path=tr_path,
        candidates=[
            ClipCandidate(
                title="Unbelievable Stream Twist",
                hook_line="Wait no way!",
                start_seconds=10.0,
                end_seconds=25.0,
                reason="Huge unexpected comeback moment.",
                hook_score=9,
                selected=True,
            )
        ],
    )


def test_generate_editorial_commentary_sanitizes_and_skips_existing(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    settings = Settings.load(env_file=Path("nonexistent.env"))

    prompt = build_editorial_commentary_prompt(
        manifest.candidates,
        source_title=manifest.source.title,
        creator_name="xQc",
        language="en",
        safe_mode=True,
    )
    assert "Invisible Host" in prompt
    assert "STRICT PLATFORM SAFETY" in prompt
    assert 'Streamer / Creator: "xQc"' in prompt

    fake_json = _LLMEditorialBatchResponse(
        commentaries=[
            _LLMEditorialItem(
                clip_index=1,
                intro_script="Watch how this unhinged twist sounds like a tank rolling in.",
                outro_script="Would you have stayed calm?",
                context_badge="stream breakdown",
                delivery_style="curious and upbeat narrator",
            )
        ]
    ).model_dump_json()

    call_count = [0]

    class FakeInteractions:
        def create(self, **kwargs):
            call_count[0] += 1
            return SimpleNamespace(output_text=fake_json)

    client = SimpleNamespace(interactions=FakeInteractions())
    updated = generate_editorial_commentary(
        manifest,
        settings,
        language="en",
        safe_mode=True,
        client=client,
        retry_delay_seconds=0.0,
    )
    ed = updated.candidates[0].editorial_commentary
    assert ed is not None
    assert "unhinged" not in ed.intro_script.lower()
    assert "tank" not in ed.intro_script.lower()
    assert "wild" in ed.intro_script.lower()
    assert "giant vehicle" in ed.intro_script.lower()
    assert ed.context_badge == "STREAM BREAKDOWN"
    assert call_count[0] == 1

    # Re-running with skip_existing=True should not invoke LLM again
    generate_editorial_commentary(
        updated,
        settings,
        skip_existing=True,
        client=client,
        retry_delay_seconds=0.0,
    )
    assert call_count[0] == 1


def test_synthesize_commentary_audio_uses_gemini_38_tts_fallback_and_cache(tmp_path: Path) -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    wav_b64 = base64.b64encode(_make_fake_wav_bytes(2.4)).decode("ascii")
    captured_calls: list[dict] = []

    class FakeTTSInteractions:
        def create(self, **kwargs):
            captured_calls.append(kwargs)
            if kwargs["model"] == "gemini-3.8-flash-tts":
                raise RuntimeError("503 service_unavailable")
            return SimpleNamespace(
                output_audio=SimpleNamespace(data=wav_b64, mime_type="audio/wav")
            )

    fake_client = SimpleNamespace(interactions=FakeTTSInteractions())
    wav_path, dur = synthesize_commentary_audio(
        "Watch closely what happens in the next three seconds.",
        tmp_path,
        settings,
        voice="Kore",
        style="energetic host",
        client=fake_client,
        retry_delay_seconds=0.0,
    )
    assert wav_path.is_file()
    assert abs(dur - 2.4) < 0.05
    assert abs(probe_audio_duration(wav_path) - 2.4) < 0.05
    assert [c["model"] for c in captured_calls] == [
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
    ]
    # Verify official Gemini 3.8 TTS Interactions payload structure
    first = captured_calls[0]
    assert first["response_format"] == {"type": "audio"}
    assert first["generation_config"]["speech_config"] == [{"voice": "Kore"}]
    content_item = first["input"][0]["content"][0]
    assert content_item["annotations"][0]["type"] == "speech_metadata"
    assert content_item["annotations"][0]["style"] == "energetic host"

    # Second call with identical inputs hits local hash cache (zero extra API calls)
    before = len(captured_calls)
    wav_path_2, dur_2 = synthesize_commentary_audio(
        "Watch closely what happens in the next three seconds.",
        tmp_path,
        settings,
        voice="Kore",
        style="energetic host",
        client=fake_client,
        retry_delay_seconds=0.0,
    )
    assert wav_path_2 == wav_path
    assert dur_2 == dur
    assert len(captured_calls) == before


def test_select_teaser_window_prefers_peaks_and_clamps_short_clips() -> None:
    # Picks peak at 22s inside [10s, 30s] (center=12s rel -> start ~10.65s)
    rel_start, dur = select_teaser_window(
        clip_start=10.0,
        clip_end=30.0,
        desired_duration=3.0,
        excitement_peaks=[ExcitementPeak(start_time=21.5, end_time=22.5, score=0.92)],
    )
    assert dur == 3.0
    assert 9.0 <= rel_start <= 12.0

    # Falls back to heatmap when no excitement peaks
    rel_hm, dur_hm = select_teaser_window(
        clip_start=0.0,
        clip_end=20.0,
        desired_duration=3.0,
        heatmap=[HeatmapPoint(start_time=14.0, end_time=16.0, value=0.88)],
    )
    assert dur_hm == 3.0
    assert 12.0 <= rel_hm <= 15.0

    # Very short clip clamps cleanly
    rel_short, dur_short = select_teaser_window(
        clip_start=0.0, clip_end=2.0, desired_duration=4.0
    )
    assert rel_short == 0.0
    assert dur_short == 2.0


def test_evaluate_transformative_readiness_scores_bare_vs_full(tmp_path: Path) -> None:
    bare_audit = evaluate_transformative_readiness(
        RenderOptions(layout="vertical_blur", caption_style="hormozi")
    )
    assert bare_audit.score < 40
    assert bare_audit.missing

    full_audit = evaluate_transformative_readiness(
        RenderOptions(
            layout="vertical_crop",
            enable_face_tracking=True,
            show_opening_hook=True,
            transformative_mode=True,
            editorial_intro_mode="cold_open",
            voiceover_source="ai_tts",
            enable_dynamic_zoom=True,
            show_progress_bar=True,
            show_editorial_badge=True,
        ),
        candidate=ClipCandidate(
            title="Demo",
            start_seconds=0.0,
            end_seconds=20.0,
            reason="Test",
            hook_score=9,
            editorial_commentary=EditorialCommentary(intro_script="Watch this breakdown."),
        ),
    )
    assert full_audit.score == 100
    assert not full_audit.missing


def test_build_render_plan_cold_open_and_overlay_duck_graphs(tmp_path: Path) -> None:
    vo_file = tmp_path / "vo.wav"
    vo_file.write_bytes(_make_fake_wav_bytes(2.5))
    tr = Transcript(
        language="en",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=13.0,
                text="Wait what happened",
                words=[
                    WordTimestamp(start=10.2, end=10.8, word="Wait"),
                    WordTimestamp(start=10.9, end=11.4, word="what"),
                    WordTimestamp(start=11.5, end=12.2, word="happened"),
                ],
            )
        ],
    )
    cand = ClipCandidate(
        title="Wild Comeback",
        start_seconds=10.0,
        end_seconds=25.0,
        reason="Test",
        hook_score=9,
        editorial_commentary=EditorialCommentary(
            intro_script="Watch closely how fast this turns around.",
            context_badge="STREAM BREAKDOWN",
        ),
    )

    # 1. Cold-Open mode extends output duration, shifts karaoke, adds concat + zoom + pbar + badge
    cold_opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        show_opening_hook=True,
        hook_banner_style="white_pill",
        transformative_mode=True,
        editorial_intro_mode="cold_open",
        voiceover_source="custom_file",
        voiceover_custom_path=vo_file,
        enable_dynamic_zoom=True,
        show_progress_bar=True,
        show_editorial_badge=True,
    )
    cold_plan = build_render_plan(
        candidate=cand,
        options=cold_opts,
        transcript=tr,
        temp_dir=tmp_path,
        clip_index=1,
        intro_vo_path=vo_file,
        intro_vo_duration=2.5,
        intro_commentary_text=cand.editorial_commentary.intro_script,
        teaser_start_rel=6.0,
        editorial_badge_text="STREAM BREAKDOWN",
    )
    assert cold_plan.filter_complex is not None
    assert cold_plan.output_duration_seconds is not None
    assert abs(cold_plan.output_duration_seconds - (15.0 + 2.68)) < 0.05
    assert "concat=n=2:v=1:a=0" in cold_plan.filter_complex
    assert "concat=n=2:v=0:a=1" in cold_plan.filter_complex
    assert "color=c=0xF22914" in cold_plan.filter_complex
    assert "eval=frame" in cold_plan.filter_complex
    assert cold_plan.ass_path is not None
    ass_text = cold_plan.ass_path.read_text(encoding="utf-8")
    assert "NarratorIntro" in ass_text
    assert "EditorialBadge,,0,0,0,,STREAM BREAKDOWN" in ass_text
    # First karaoke word at rel=0.20s shifted by +2.68s -> 0:00:02.88
    assert "0:00:02.88" in ass_text

    # Verify cutter respects output_duration_override on `-t`
    settings = Settings.load(env_file=Path("nonexistent.env"))
    cmd = build_ffmpeg_cut_command(
        tmp_path / "src.mp4",
        tmp_path / "out.mp4",
        10.0,
        25.0,
        settings,
        filter_complex=cold_plan.filter_complex,
        extra_inputs=cold_plan.extra_inputs,
        map_audio_label=cold_plan.map_audio_label,
        output_duration_override=cold_plan.output_duration_seconds,
    )
    t_idx = cmd.index("-t")
    assert cmd[t_idx + 1] == f"{cold_plan.output_duration_seconds:.3f}"

    # 2. Overlay-Duck mode keeps clip duration unchanged and ducks original audio with eval=frame
    duck_opts = cold_opts.model_copy(update={"editorial_intro_mode": "overlay_duck"})
    duck_plan = build_render_plan(
        candidate=cand,
        options=duck_opts,
        transcript=tr,
        temp_dir=tmp_path,
        clip_index=2,
        intro_vo_path=vo_file,
        intro_vo_duration=2.5,
        intro_commentary_text=cand.editorial_commentary.intro_script,
    )
    assert duck_plan.output_duration_seconds is None
    assert duck_plan.filter_complex is not None
    assert "volume='if(lt(t,2.500),0.160,1.000)':eval=frame" in duck_plan.filter_complex


def test_render_manifest_orchestrates_ai_voiceover_and_graceful_tts_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    base = Settings.load(env_file=Path("nonexistent.env"))
    settings = replace(
        base,
        data_dir=tmp_path / "data",
        inputs_dir=tmp_path / "data" / "inputs",
        transcripts_dir=tmp_path / "data" / "transcripts",
        manifests_dir=tmp_path / "data" / "manifests",
        outputs_dir=tmp_path / "data" / "outputs",
        temp_dir=tmp_path / "data" / "temp",
        uploads_dir=tmp_path / "data" / "uploads",
    )
    settings.ensure_directories()
    manifest = _sample_manifest(tmp_path)
    vo_wav = settings.temp_dir / "fake_vo.wav"
    vo_wav.write_bytes(_make_fake_wav_bytes(2.2))

    monkeypatch.setattr("auto_clipper.pipeline.ensure_ffmpeg_available", lambda _s: "ffmpeg")
    monkeypatch.setattr(
        "auto_clipper.pipeline.resolve_video_encoder", lambda *_a, **_kw: CPU_X264
    )

    def fake_gen_ed(m, *_a, **_kw):
        c0 = m.candidates[0].model_copy(
            update={
                "editorial_commentary": EditorialCommentary(
                    intro_script="Notice what happens next.",
                    context_badge="BREAKDOWN",
                )
            }
        )
        return m.model_copy(update={"candidates": [c0]})

    monkeypatch.setattr("auto_clipper.pipeline.generate_editorial_commentary", fake_gen_ed)
    monkeypatch.setattr(
        "auto_clipper.pipeline.synthesize_commentary_audio",
        lambda *_a, **_kw: (vo_wav, 2.2),
    )

    captured_cut: list[dict] = []

    def fake_cut_single(
        _video_path, candidate, output_path, _cfg, candidate_index=None, **kw
    ):
        captured_cut.append(kw)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4")
        return RenderedClip(
            candidate=candidate,
            output_path=output_path,
            duration_seconds=kw.get("output_duration_override") or candidate.duration_seconds,
            candidate_index=candidate_index,
        )

    monkeypatch.setattr("auto_clipper.pipeline.cut_single_clip", fake_cut_single)

    opts = RenderOptions(
        layout="vertical_crop",
        transformative_mode=True,
        editorial_intro_mode="cold_open",
        voiceover_source="ai_tts",
        enable_dynamic_zoom=True,
        show_progress_bar=True,
        show_editorial_badge=True,
    )
    res = render_manifest(manifest, settings, render_options=opts)
    assert len(res.clips) == 1
    assert captured_cut[0]["output_duration_override"] is not None
    assert captured_cut[0]["output_duration_override"] > 17.0
    assert res.manifest is not None
    assert res.manifest.candidates[0].editorial_commentary is not None

    # Graceful fallback: if TTS fails, clip still renders with visual transformative layers
    monkeypatch.setattr(
        "auto_clipper.pipeline.synthesize_commentary_audio",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("TTS quota exceeded")),
    )
    captured_cut.clear()
    res_fb = render_manifest(manifest, settings, render_options=opts)
    assert len(res_fb.clips) == 1
    assert not res_fb.failed_clips
    assert captured_cut[0]["output_duration_override"] is None
    assert "color=c=0xF22914" in (captured_cut[0]["filter_complex"] or "")
