"""Batch ZIP packaging for rendered clips, social caption sidecars, and compilations."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from auto_clipper.models import RenderedClip


def _populate_zip(
    zf: zipfile.ZipFile,
    clips: list[RenderedClip],
    *,
    include_captions: bool = True,
    compilation_path: Path | None = None,
    story_path: Path | None = None,
) -> int:
    """Write rendered MP4s, optional compilation/story, and `.caption.txt` files into `zf`."""
    added = 0
    seen_names: set[str] = set()

    def _add_file(path: Path, *, compress: int) -> None:
        nonlocal added
        if not path.is_file():
            return
        arcname = path.name
        if arcname in seen_names:
            return
        seen_names.add(arcname)
        zf.write(path, arcname=arcname, compress_type=compress)
        added += 1

    for rendered in clips:
        _add_file(rendered.output_path, compress=zipfile.ZIP_STORED)
        if include_captions:
            srt_sidecar = rendered.output_path.with_suffix(".srt")
            if srt_sidecar.is_file():
                _add_file(srt_sidecar, compress=zipfile.ZIP_DEFLATED)
            sidecar = rendered.output_path.with_suffix(".caption.txt")
            if sidecar.is_file():
                _add_file(sidecar, compress=zipfile.ZIP_DEFLATED)
            elif rendered.candidate.social_caption is not None:
                cap_name = rendered.output_path.with_suffix(".caption.txt").name
                if cap_name not in seen_names:
                    seen_names.add(cap_name)
                    zf.writestr(
                        cap_name,
                        rendered.candidate.social_caption.to_copy_text(
                            clip_title=rendered.candidate.title
                        ).encode("utf-8"),
                        compress_type=zipfile.ZIP_DEFLATED,
                    )
                    added += 1

    if compilation_path is not None:
        _add_file(compilation_path, compress=zipfile.ZIP_STORED)

    if story_path is not None:
        _add_file(story_path, compress=zipfile.ZIP_STORED)
        if include_captions:
            story_sidecar = story_path.with_suffix(".caption.txt")
            if story_sidecar.is_file():
                _add_file(story_sidecar, compress=zipfile.ZIP_DEFLATED)

    return added


def create_clips_zip(
    clips: list[RenderedClip],
    output_zip_path: Path,
    *,
    include_captions: bool = True,
    compilation_path: Path | None = None,
    story_path: Path | None = None,
) -> Path:
    """Package rendered clips (+ captions) into a `.zip` file on disk."""
    output_zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip_path, mode="w") as zf:
        added = _populate_zip(
            zf,
            clips,
            include_captions=include_captions,
            compilation_path=compilation_path,
            story_path=story_path,
        )
    if added == 0:
        raise FileNotFoundError("No rendered clip files found to package into ZIP.")
    return output_zip_path


def build_clips_zip_bytes(
    clips: list[RenderedClip],
    *,
    include_captions: bool = True,
    compilation_path: Path | None = None,
    story_path: Path | None = None,
) -> bytes:
    """Package rendered clips (+ captions) into an in-memory `.zip` byte buffer."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        _populate_zip(
            zf,
            clips,
            include_captions=include_captions,
            compilation_path=compilation_path,
            story_path=story_path,
        )
    return buf.getvalue()
