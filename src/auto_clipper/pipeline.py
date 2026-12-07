"""End-to-end Auto Clipper pipeline with manifest-first two-stage execution."""

from __future__ import annotations

from pathlib import Path

from auto_clipper.analyze import select_clips
from auto_clipper.config import Settings
from auto_clipper.cutter import cut_clips
from auto_clipper.ingest import ingest_local_file, ingest_youtube
from auto_clipper.models import ClipManifest, PipelineResult, SourceType, Transcript
from auto_clipper.postprocess import deduplicate_and_rank_clips, snap_and_pad_clip
from auto_clipper.transcribe import transcribe_video


def discover_clips(
    source_input: str,
    source_type: SourceType,
    settings: Settings | None = None,
) -> tuple[ClipManifest, Path]:
    """Stage 1 (Discover): ingest -> transcribe (cached) -> analyze -> postprocess -> manifest."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()

    if source_type == "youtube":
        source = ingest_youtube(source_input, cfg.inputs_dir)
    else:
        source = ingest_local_file(Path(source_input), cfg.inputs_dir)

    transcript_path = cfg.transcripts_dir / f"{source.local_path.stem}.json"
    if transcript_path.is_file():
        transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    else:
        transcript = transcribe_video(source.local_path, cfg)
        transcript_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

    raw_candidates = select_clips(transcript, cfg, video_source=source)
    snapped = [
        snap_and_pad_clip(
            candidate,
            transcript,
            pad_start=cfg.clip_pad_start_seconds,
            pad_end=cfg.clip_pad_end_seconds,
            video_duration=source.duration_seconds,
        )
        for candidate in raw_candidates
    ]
    final_candidates = deduplicate_and_rank_clips(
        snapped,
        min_duration=cfg.default_min_clip_seconds,
        max_duration=cfg.default_max_clip_seconds,
        max_clips=cfg.default_max_clips,
        heatmap=source.heatmap,
    )

    manifest = ClipManifest(
        source=source,
        transcript_path=transcript_path,
        candidates=final_candidates,
    )
    manifest_path = cfg.manifests_dir / f"{source.local_path.stem}.manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest, manifest_path


def render_manifest(
    manifest: ClipManifest,
    settings: Settings | None = None,
    *,
    manifest_path: Path | None = None,
) -> PipelineResult:
    """Stage 2 (Render): cut only approved/selected clips from a `ClipManifest`."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()

    selected_candidates = [clip for clip in manifest.candidates if clip.selected]
    rendered_clips = cut_clips(
        manifest.source.local_path,
        selected_candidates,
        cfg.outputs_dir,
        cfg,
    )
    return PipelineResult(
        source=manifest.source,
        transcript_path=manifest.transcript_path,
        manifest_path=manifest_path,
        clips=rendered_clips,
    )


def run_pipeline(
    source_input: str,
    source_type: SourceType,
    settings: Settings | None = None,
) -> PipelineResult:
    """Convenience wrapper running Stage 1 (Discover) + Stage 2 (Render)."""
    cfg = settings or Settings.load()
    manifest, manifest_path = discover_clips(source_input, source_type, cfg)
    return render_manifest(manifest, cfg, manifest_path=manifest_path)
