"""End-to-end unit tests for the 2-stage manifest-first pipeline."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from auto_clipper.analyze import LLMClipItem, LLMClipSelectionResponse
from auto_clipper.config import Settings
from auto_clipper.models import RenderedClip, Transcript, TranscriptSegment, WordTimestamp
from auto_clipper.pipeline import discover_clips, load_manifest, render_manifest


def test_discover_and_render_manifest_end_to_end(monkeypatch, tmp_path: Path) -> None:
    base = Settings.load(env_file=Path("nonexistent.env"))
    settings = replace(
        base,
        data_dir=tmp_path / "data",
        inputs_dir=tmp_path / "data" / "inputs",
        transcripts_dir=tmp_path / "data" / "transcripts",
        manifests_dir=tmp_path / "data" / "manifests",
        outputs_dir=tmp_path / "data" / "outputs",
        temp_dir=tmp_path / "data" / "temp",
    )

    local_video = tmp_path / "talk.mp4"
    local_video.write_bytes(b"raw-video")

    transcribe_calls = 0

    def fake_transcribe(_path, _cfg, progress_callback=None):
        nonlocal transcribe_calls
        transcribe_calls += 1
        return Transcript(
            language="id",
            segments=[
                TranscriptSegment(
                    start=10.0,
                    end=40.0,
                    text="Hook kuat sampai penutup yang lengkap.",
                    words=[
                        WordTimestamp(start=10.2, end=10.6, word="Hook"),
                        WordTimestamp(start=39.2, end=39.8, word="lengkap."),
                    ],
                )
            ],
        )

    monkeypatch.setattr("auto_clipper.pipeline.transcribe_video", fake_transcribe)

    llm_json = LLMClipSelectionResponse(
        clips=[
            LLMClipItem(
                title="Hook Terbaik",
                hook_line="Hook kuat sampai penutup",
                start_seconds=10.4,
                end_seconds=39.5,
                reason="Pacing padat dan jelas.",
                hook_score=9,
                retention_score=8,
                completeness_score=9,
            )
        ]
    ).model_dump_json()

    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(output_text=llm_json)
        )
    )

    # First run transcribes and saves cache + manifest
    manifest, manifest_path = discover_clips(
        str(local_video),
        "local",
        settings,
        gemini_client=fake_client,
    )
    assert transcribe_calls == 1
    assert manifest_path.is_file()
    assert len(manifest.candidates) == 1
    # Snapped to word start 10.2 - 0.35 = 9.85, end 39.8 + 0.45 = 40.25
    assert manifest.candidates[0].start_seconds == 9.85
    assert manifest.candidates[0].end_seconds == 40.25

    # Second run reuses transcript cache
    discover_clips(str(local_video), "local", settings, gemini_client=fake_client)
    assert transcribe_calls == 1

    # Reload manifest and run Stage 2 render
    reloaded = load_manifest(manifest_path)

    def fake_cut_clips(_video_path, candidates, output_dir, _cfg, progress_callback=None):
        return [
            RenderedClip(
                candidate=c,
                output_path=output_dir / "clip01.mp4",
                duration_seconds=c.duration_seconds,
            )
            for c in candidates
            if c.selected
        ]

    monkeypatch.setattr("auto_clipper.pipeline.cut_clips", fake_cut_clips)
    result = render_manifest(reloaded, settings, manifest_path=manifest_path)
    assert len(result.clips) == 1
    assert result.manifest_path == manifest_path
