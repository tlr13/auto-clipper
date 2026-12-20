"""Unit tests for production-craft features adopted from `browser-use/video-use`."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.editorial import evaluate_transformative_readiness
from auto_clipper.grade import (
    HDR_TO_SDR_TONEMAP_FILTER,
    compute_auto_grade_filter,
    is_hdr_source,
    resolve_video_pre_filter,
)
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    RenderedClip,
    RenderOptions,
    Transcript,
    TranscriptSegment,
    VideoSource,
    WordTimestamp,
)
from auto_clipper.pacing import (
    KeepSegment,
    build_audio_edge_fade_clause,
    build_tight_cut_filter_parts,
    compute_tight_keep_segments,
    is_filler_word,
    remap_transcript_for_keep_segments,
)
from auto_clipper.pipeline import _options_require_studio_engine, render_manifest
from auto_clipper.qc import (
    LoudnessMetrics,
    apply_two_pass_loudnorm,
    measure_audio_loudness,
    pack_transcript_phrases,
)
from auto_clipper.styling import _group_karaoke_words, build_render_plan


def _sample_candidate(start: float = 10.0, end: float = 20.0) -> ClipCandidate:
    return ClipCandidate(
        title="Tight Pacing Test",
        hook_line="Wait until you hear this part",
        start_seconds=start,
        end_seconds=end,
        reason="Strong moment",
        hook_score=9,
        retention_score=8,
        completeness_score=9,
        selected=True,
    )


def _sample_transcript_with_dead_air() -> Transcript:
    # Clip [10.0, 20.0] with a 2.5s silence gap (12.0 -> 14.5) and an isolated "umm" at 16.0
    words = [
        WordTimestamp(start=10.2, end=10.8, word="Hello"),
        WordTimestamp(start=10.85, end=11.4, word="everyone"),
        WordTimestamp(start=11.45, end=12.0, word="today"),
        # 2.5s dead air silence gap
        WordTimestamp(start=14.5, end=15.0, word="we"),
        WordTimestamp(start=15.05, end=15.5, word="build"),
        # Isolated filler surrounded by pause
        WordTimestamp(start=16.5, end=16.8, word="umm"),
        WordTimestamp(start=17.8, end=18.4, word="magic"),
        WordTimestamp(start=18.45, end=19.2, word="now."),
    ]
    return Transcript(
        language="en",
        segments=[
            TranscriptSegment(
                start=10.2,
                end=19.2,
                text=" ".join(w.word for w in words),
                words=words,
            )
        ],
    )


# ---------------------------------------------------------------------------
# 1. Color grading & HDR->SDR tone mapping (`grade.py`)
# ---------------------------------------------------------------------------


def test_is_hdr_source_detects_pq_and_hlg(monkeypatch, tmp_path: Path) -> None:
    vid = tmp_path / "hdr.mp4"
    vid.write_bytes(b"fake")

    monkeypatch.setattr(
        "auto_clipper.grade.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="smpte2084\n", stderr=""),
    )
    assert is_hdr_source(vid) is True

    monkeypatch.setattr(
        "auto_clipper.grade.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="arib-std-b67\n", stderr=""),
    )
    assert is_hdr_source(vid) is True

    monkeypatch.setattr(
        "auto_clipper.grade.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="bt709\n", stderr=""),
    )
    assert is_hdr_source(vid) is False


def test_compute_auto_grade_filter_is_bounded_for_dark_and_bright() -> None:
    dark_flt = compute_auto_grade_filter({"y_mean": 0.25, "y_range": 0.45, "sat_mean": 0.10})
    assert dark_flt.startswith("eq=")
    assert "contrast=1.080" in dark_flt
    assert "gamma=1.100" in dark_flt
    assert "saturation=1.040" in dark_flt

    bright_flt = compute_auto_grade_filter({"y_mean": 0.72, "y_range": 0.85, "sat_mean": 0.45})
    assert "contrast=1.030" in bright_flt
    assert "gamma=0.970" in bright_flt
    assert "saturation=0.960" in bright_flt


def test_resolve_video_pre_filter_chains_hdr_and_preset(monkeypatch, tmp_path: Path) -> None:
    vid = tmp_path / "iphone_hlg.mov"
    vid.write_bytes(b"fake")
    monkeypatch.setattr("auto_clipper.grade.is_hdr_source", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        "auto_clipper.grade.analyze_clip_color_stats",
        lambda *_a, **_kw: {"y_mean": 0.35, "y_range": 0.55, "sat_mean": 0.15},
    )

    flt = resolve_video_pre_filter(vid, 0.0, 10.0, color_grade="auto", auto_hdr_tonemap=True)
    assert HDR_TO_SDR_TONEMAP_FILTER in flt
    assert "eq=" in flt

    preset_flt = resolve_video_pre_filter(
        vid, 0.0, 10.0, color_grade="warm_cinematic", auto_hdr_tonemap=False
    )
    assert HDR_TO_SDR_TONEMAP_FILTER not in preset_flt
    assert "colorbalance=" in preset_flt


# ---------------------------------------------------------------------------
# 2. Tight micro-pacing & output-timeline subtitle remapping (`pacing.py`)
# ---------------------------------------------------------------------------


def test_is_filler_word_matches_en_and_id_only() -> None:
    assert is_filler_word("umm,") is True
    assert is_filler_word("UH...") is True
    assert is_filler_word("eee") is True
    assert is_filler_word("anu") is True
    assert is_filler_word("umbrella") is False
    assert is_filler_word("human") is False
    assert is_filler_word("magic") is False


def test_compute_tight_keep_segments_cuts_silence_and_fillers() -> None:
    tr = _sample_transcript_with_dead_air()
    segs, removed = compute_tight_keep_segments(
        tr,
        10.0,
        20.0,
        min_silence_gap=0.70,
        remove_fillers=True,
    )
    assert len(segs) == 3
    assert removed > 3.5
    # Verify gaps are strictly ordered and within [0, 10]
    for prev, nxt in zip(segs, segs[1:], strict=False):
        assert prev.end < nxt.start


def test_compute_tight_keep_segments_preserves_loud_gameplay_gaps() -> None:
    tr = _sample_transcript_with_dead_air()
    # 10s clip at 0.02s/frame = 500 frames:
    # - Speech [0..2s] and [4.5..5.5s] and [7.8..9.2s]: RMS ~ 6000
    # - Gap 1 [2.0..4.5s]: LOUD gameplay explosions (RMS ~ 9000) -> MUST BE KEPT!
    # - Gap 2 [5.5..7.8s]: Truly silent pause (RMS ~ 200) -> MUST BE CUT!
    rms = [6000.0] * 500
    for idx in range(100, 225):  # 2.0s .. 4.5s -> loud action
        rms[idx] = 9000.0
    for idx in range(280, 385):  # 5.6s .. 7.7s -> genuine dead air
        rms[idx] = 200.0

    segs, removed = compute_tight_keep_segments(
        tr,
        10.0,
        20.0,
        min_silence_gap=0.70,
        remove_fillers=True,
        rms_frames=rms,
    )
    # Loud Gap 1 is merged/preserved, while silent Gap 2 is still cleanly cut!
    assert len(segs) == 2
    assert segs[0].start == 0.0
    assert segs[0].end >= 5.5
    assert 1.5 <= removed <= 2.8

    # If ALL gaps have loud gameplay audio, zero seconds are cut (full duration preserved)
    all_loud = [7000.0] * 500
    segs_full, removed_full = compute_tight_keep_segments(
        tr,
        10.0,
        20.0,
        min_silence_gap=0.70,
        remove_fillers=True,
        rms_frames=all_loud,
    )
    assert len(segs_full) == 1
    assert segs_full[0].start == 0.0
    assert segs_full[0].end == 10.0
    assert removed_full == 0.0


def test_remap_transcript_shifts_words_onto_shortened_timeline() -> None:
    tr = _sample_transcript_with_dead_air()
    segs, removed = compute_tight_keep_segments(
        tr, 10.0, 20.0, min_silence_gap=0.70, remove_fillers=True
    )
    assert removed > 0.0

    remapped = remap_transcript_for_keep_segments(tr, 10.0, segs)
    assert remapped is not None
    all_words = [w for seg in remapped.segments for w in seg.words]
    word_texts = [w.word for w in all_words]
    assert "umm" not in word_texts
    assert "Hello" in word_texts
    assert "magic" in word_texts

    # Final word must now land within the tightened clip duration!
    tight_dur = sum(s.duration for s in segs)
    assert all_words[-1].end <= 10.0 + tight_dur + 0.05
    # Words must stay monotonically ordered in time
    for prev_w, nxt_w in zip(all_words, all_words[1:], strict=False):
        assert prev_w.start <= nxt_w.start


def test_audio_edge_fade_and_tight_cut_filter_parts() -> None:
    fade = build_audio_edge_fade_clause(5.0, fade_seconds=0.03)
    assert "afade=t=in:st=0:d=0.030" in fade
    assert "afade=t=out:st=4.970:d=0.030" in fade
    assert build_audio_edge_fade_clause(0.05, fade_seconds=0.03) == ""

    parts = build_tight_cut_filter_parts(
        [KeepSegment(0.0, 2.0), KeepSegment(4.5, 7.0)],
        in_v_label="[vbase]",
        in_a_label="[0:a]",
        fade_seconds=0.03,
    )
    joined = ";".join(parts)
    assert "split=2" in joined
    assert "asplit=2" in joined
    assert "afade=t=in:st=0:d=0.030" in joined
    assert "concat=n=2:v=1:a=0[v_tight]" in joined
    assert "concat=n=2:v=0:a=1[a_tight]" in joined


# ---------------------------------------------------------------------------
# 3. Anti-flash karaoke grouping & unified `build_render_plan` (`styling.py`)
# ---------------------------------------------------------------------------


def test_anti_flash_karaoke_grouping_absorbs_rapid_short_cue() -> None:
    # 3 super-fast words totaling 0.24s (< 0.35s) followed immediately by 4th word (gap 0.02s)
    words = [
        WordTimestamp(start=0.00, end=0.08, word="I"),
        WordTimestamp(start=0.09, end=0.16, word="just"),
        WordTimestamp(start=0.17, end=0.24, word="did"),
        WordTimestamp(start=0.26, end=0.60, word="that"),
    ]
    groups = _group_karaoke_words(words, max_words=3, min_chunk_seconds=0.35)
    assert len(groups) == 1
    assert [w.word for w in groups[0]] == ["I", "just", "did", "that"]


def test_build_render_plan_combines_grade_tight_cuts_and_edge_fades(tmp_path: Path) -> None:
    cand = _sample_candidate(10.0, 20.0)
    tr = _sample_transcript_with_dead_air()
    segs, _ = compute_tight_keep_segments(tr, 10.0, 20.0, min_silence_gap=0.70, remove_fillers=True)
    remapped = remap_transcript_for_keep_segments(tr, 10.0, segs)

    opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        color_grade="subtle",
        enable_dead_air_cut=True,
        enable_audio_edge_fades=True,
    )
    plan = build_render_plan(
        candidate=cand,
        options=opts,
        transcript=remapped,
        temp_dir=tmp_path,
        clip_index=1,
        video_pre_filter="eq=contrast=1.03:saturation=0.98",
        keep_segments=segs,
        audio_loudnorm=False,
    )
    assert plan.filter_complex is not None
    assert "eq=contrast=1.03:saturation=0.98" in plan.filter_complex
    assert "concat=n=3:v=1:a=0[v_tight]" in plan.filter_complex
    assert "concat=n=3:v=0:a=1[a_tight]" in plan.filter_complex
    assert "afade=t=in:st=0:d=0.030" in plan.filter_complex
    assert plan.output_duration_seconds == round(sum(s.duration for s in segs), 3)
    assert plan.map_audio_label == "[aout]"


# ---------------------------------------------------------------------------
# 4. QC tools: 2-pass loudnorm & phrase transcript packer (`qc.py`)
# ---------------------------------------------------------------------------


def test_pack_transcript_phrases_breaks_on_silence() -> None:
    tr = _sample_transcript_with_dead_air()
    packed = pack_transcript_phrases(tr, silence_threshold=0.5)
    lines = packed.splitlines()
    assert len(lines) == 4
    assert "Hello everyone today" in lines[0]
    assert "we build" in lines[1]
    assert "magic now." in lines[3]


def test_measure_and_apply_two_pass_loudnorm(monkeypatch, tmp_path: Path) -> None:
    clip_file = tmp_path / "sample.mp4"
    clip_file.write_bytes(b"original-mp4-bytes")

    loudnorm_json = json.dumps(
        {
            "input_i": "-21.40",
            "input_tp": "-4.20",
            "input_lra": "6.50",
            "input_thresh": "-31.80",
            "target_offset": "0.35",
        }
    )
    calls: list[list[str]] = []

    def fake_run(cmd, **_kw):
        calls.append(list(cmd))
        if "-c:v" in cmd and "copy" in cmd:
            out_path = Path(cmd[-1])
            out_path.write_bytes(b"normalized-mp4-bytes-" * 10)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=f"log\n{loudnorm_json}\n")

    monkeypatch.setattr("auto_clipper.qc.subprocess.run", fake_run)

    m = measure_audio_loudness(clip_file)
    assert m is not None
    assert m.input_i == -21.4

    final = apply_two_pass_loudnorm(clip_file)
    assert final is not None
    assert final.input_i == -14.0
    assert any("linear=true" in arg for cmd in calls for arg in cmd)
    assert clip_file.read_bytes().startswith(b"normalized-mp4-bytes-")


# ---------------------------------------------------------------------------
# 5. Pipeline & Editorial Audit wiring
# ---------------------------------------------------------------------------


def test_studio_engine_flag_and_editorial_audit_include_new_options() -> None:
    assert _options_require_studio_engine(RenderOptions()) is False
    assert _options_require_studio_engine(RenderOptions(color_grade="auto")) is True
    assert _options_require_studio_engine(RenderOptions(enable_dead_air_cut=True)) is True
    assert _options_require_studio_engine(RenderOptions(two_pass_loudnorm=True)) is True

    audit = evaluate_transformative_readiness(RenderOptions(enable_dead_air_cut=True))
    assert any("Jump-Cut" in p for p in audit.passed)


def test_render_manifest_wires_grade_dead_air_and_two_pass_loudnorm(
    monkeypatch, tmp_path: Path
) -> None:
    base = Settings.load(env_file=Path("nonexistent.env"))
    cfg = replace(
        base,
        data_dir=tmp_path / "data",
        inputs_dir=tmp_path / "data" / "inputs",
        transcripts_dir=tmp_path / "data" / "transcripts",
        manifests_dir=tmp_path / "data" / "manifests",
        outputs_dir=tmp_path / "data" / "outputs",
        temp_dir=tmp_path / "data" / "temp",
        audio_loudnorm=True,
    )
    cfg.ensure_directories()

    src_vid = tmp_path / "src.mp4"
    src_vid.write_bytes(b"video")
    tr_path = cfg.transcripts_dir / "src.json"
    tr_path.write_text(_sample_transcript_with_dead_air().model_dump_json(), encoding="utf-8")

    manifest = ClipManifest(
        source=VideoSource(
            source_type="local",
            original_input=str(src_vid),
            local_path=src_vid,
            title="Test Video",
            duration_seconds=30.0,
        ),
        transcript_path=tr_path,
        candidates=[_sample_candidate(10.0, 20.0)],
    )

    monkeypatch.setattr("auto_clipper.pipeline.ensure_ffmpeg_available", lambda _c: "ffmpeg")
    monkeypatch.setattr(
        "auto_clipper.pipeline.resolve_video_pre_filter",
        lambda *_a, **_kw: "eq=contrast=1.05:gamma=1.04",
    )

    captured: dict[str, object] = {}

    def fake_cut_single(
        _video, cand, out_path, cut_cfg, **kwargs
    ) -> RenderedClip:
        captured["audio_loudnorm_in_pass1"] = cut_cfg.audio_loudnorm
        captured["filter_complex"] = kwargs.get("filter_complex")
        captured["output_duration_override"] = kwargs.get("output_duration_override")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"rendered-clip")
        return RenderedClip(
            candidate=cand,
            output_path=out_path,
            duration_seconds=float(kwargs.get("output_duration_override") or cand.duration_seconds),
        )

    monkeypatch.setattr("auto_clipper.pipeline.cut_single_clip", fake_cut_single)
    monkeypatch.setattr(
        "auto_clipper.pipeline.apply_two_pass_loudnorm",
        lambda *_a, **_kw: LoudnessMetrics(-14.0, -1.1, 7.2, -24.5, 0.0),
    )

    opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        subtitle_source="captions",
        subtitle_translation="none",
        color_grade="auto",
        enable_dead_air_cut=True,
        two_pass_loudnorm=True,
    )
    result = render_manifest(manifest, cfg, render_options=opts, continue_on_error=False)
    assert len(result.clips) == 1
    rc = result.clips[0]
    assert captured["audio_loudnorm_in_pass1"] is False
    assert "eq=contrast=1.05:gamma=1.04" in str(captured["filter_complex"])
    assert "concat=n=3:v=1:a=0[v_tight]" in str(captured["filter_complex"])
    assert rc.loudness_lufs == -14.0
    assert rc.true_peak_dbtp == -1.1
    assert rc.dead_air_removed_seconds > 3.5
