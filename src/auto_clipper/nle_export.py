"""Multi-format NLE timeline export: Adobe Premiere Pro XML, DaVinci FCPXML v1.10, & `.srt`."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from auto_clipper.cutter import sanitize_filename
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    SubtitleTranslationMode,
    Transcript,
    TranscriptSegment,
)
from auto_clipper.subtitles import extract_clip_segments, segments_to_srt


def probe_media_nle_info(
    media_path: Path,
    *,
    ffprobe_bin: str | None = None,
) -> tuple[float, int, int, float]:
    """Return `(fps, width, height, duration_seconds)` via ffprobe with safe fallbacks."""
    if not media_path.is_file() or not ffprobe_bin:
        return 30.0, 1920, 1080, 60.0
    try:
        raw = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,r_frame_rate:format=duration",
                "-of",
                "json",
                str(media_path),
            ],
            text=True,
            timeout=15,
            stderr=subprocess.DEVNULL,
        )
        data = json.loads(raw)
        fps = 30.0
        width, height = 1920, 1080
        for stream in data.get("streams") or []:
            if stream.get("codec_type") == "video":
                width = int(stream.get("width") or 1920)
                height = int(stream.get("height") or 1080)
                rate = str(stream.get("r_frame_rate") or "30/1")
                if "/" in rate:
                    num_s, den_s = rate.split("/", 1)
                    num, den = float(num_s), float(den_s)
                    if den > 0 and num > 0:
                        fps = num / den
                else:
                    fps = float(rate) or 30.0
                break
        duration = float((data.get("format") or {}).get("duration") or 60.0)
        return max(1.0, min(120.0, fps)), width, height, max(1.0, duration)
    except Exception:
        return 30.0, 1920, 1080, 60.0


def _path_to_file_uri(path: Path, *, premiere_localhost: bool = False) -> str:
    """Encode a local path as a valid `file://` URI safe for Windows Premiere & Resolve."""
    resolved = path.resolve().as_posix()
    if premiere_localhost:
        if len(resolved) >= 2 and resolved[1] == ":":
            drive = resolved[0]
            rest = urllib.parse.quote(resolved[2:], safe="/")
            return f"file://localhost/{drive}%3a{rest}"
        encoded = urllib.parse.quote(resolved, safe="/")
        return f"file://localhost{encoded if encoded.startswith('/') else '/' + encoded}"
    if len(resolved) >= 2 and resolved[1] == ":":
        encoded = urllib.parse.quote(resolved, safe="/:")
        return f"file:///{encoded}"
    encoded = urllib.parse.quote(resolved, safe="/")
    return f"file://{encoded if encoded.startswith('/') else '/' + encoded}"


def _pick_clips(
    manifest: ClipManifest,
    clip_indices: list[int] | None = None,
) -> list[tuple[int, ClipCandidate]]:
    if clip_indices is not None:
        idx_set = set(clip_indices)
        return [(i, c) for i, c in enumerate(manifest.candidates) if i in idx_set]
    selected = [(i, c) for i, c in enumerate(manifest.candidates) if c.selected]
    return selected if selected else list(enumerate(manifest.candidates))


def _resolve_fps_rational(fps: float) -> tuple[int, bool, str]:
    """Return `(timebase_int, is_ntsc, fcpxml_frame_dur)` for standard broadcast/web rates."""
    if abs(fps - 23.976) < 0.05:
        return 24, True, "1001/24000s"
    if abs(fps - 29.97) < 0.05:
        return 30, True, "1001/30000s"
    if abs(fps - 59.94) < 0.05:
        return 60, True, "1001/60000s"
    tb = max(1, int(round(fps)))
    return tb, False, f"1/{tb}s"


def _fmt_fcpxml_time(seconds: float, tb: int) -> str:
    frames = max(0, int(round(seconds * tb)))
    return f"{frames}/{tb}s"


def _pretty_xml(root: ET.Element, *, doctype: str = "") -> str:
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    prefix = '<?xml version="1.0" encoding="UTF-8"?>\n'
    if doctype:
        prefix += f"{doctype}\n"
    return prefix + body + "\n"


def build_fcpxml_v1_10(
    manifest: ClipManifest,
    *,
    media_path: Path | None = None,
    fps: float = 30.0,
    width: int = 1920,
    height: int = 1080,
    clip_indices: list[int] | None = None,
) -> str:
    """Build Final Cut Pro XML v1.10 (`fcpxml`) compatible with DaVinci Resolve & FCP."""
    src_path = media_path or manifest.source.local_path
    clips = _pick_clips(manifest, clip_indices)
    tb, _ntsc, frame_dur = _resolve_fps_rational(fps)
    src_dur = float(manifest.source.duration_seconds or 0.0)
    if clips:
        src_dur = max(src_dur, max(c.end_seconds for _, c in clips))
    src_dur = max(1.0, src_dur)

    total_seq_dur = sum(max(0.1, c.duration_seconds) for _, c in clips)
    root = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{height}p{tb}",
        frameDuration=frame_dur,
        width=str(width),
        height=str(height),
    )
    asset = ET.SubElement(
        resources,
        "asset",
        id="r2",
        name=manifest.source.title,
        src=_path_to_file_uri(src_path, premiere_localhost=False),
        start="0s",
        duration=_fmt_fcpxml_time(src_dur, tb),
        hasVideo="1",
        format="r1",
        hasAudio="1",
    )
    ET.SubElement(
        asset,
        "media-rep",
        kind="original-media",
        src=_path_to_file_uri(src_path, premiere_localhost=False),
    )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="Auto Clipper Highlights")
    project = ET.SubElement(event, "project", name=manifest.source.title)
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=_fmt_fcpxml_time(total_seq_dur, tb),
        tcStart="0s",
        tcFormat="NDF",
    )
    spine = ET.SubElement(sequence, "spine")

    offset_s = 0.0
    for idx, (_cand_idx, clip) in enumerate(clips, start=1):
        dur_s = max(0.1, clip.duration_seconds)
        aclip = ET.SubElement(
            spine,
            "asset-clip",
            name=f"#{idx:02d} {clip.title}",
            ref="r2",
            offset=_fmt_fcpxml_time(offset_s, tb),
            start=_fmt_fcpxml_time(clip.start_seconds, tb),
            duration=_fmt_fcpxml_time(dur_s, tb),
            format="r1",
        )
        ET.SubElement(
            aclip,
            "marker",
            start=_fmt_fcpxml_time(clip.start_seconds, tb),
            duration=frame_dur,
            value=f"{clip.title} | Score {clip.overall_score}/10",
            note=clip.reason,
        )
        offset_s += dur_s

    return _pretty_xml(root, doctype="<!DOCTYPE fcpxml>")


def build_premiere_xml(
    manifest: ClipManifest,
    *,
    media_path: Path | None = None,
    fps: float = 30.0,
    width: int = 1920,
    height: int = 1080,
    clip_indices: list[int] | None = None,
) -> str:
    """Build native Adobe Premiere Pro `xmeml` v4 XML with linked V1 + stereo A1/A2 & markers."""
    src_path = media_path or manifest.source.local_path
    clips = _pick_clips(manifest, clip_indices)
    tb, is_ntsc, _ = _resolve_fps_rational(fps)
    ntsc_str = "TRUE" if is_ntsc else "FALSE"
    src_dur = float(manifest.source.duration_seconds or 0.0)
    if clips:
        src_dur = max(src_dur, max(c.end_seconds for _, c in clips))
    src_frames = max(1, int(round(max(1.0, src_dur) * tb)))
    total_frames = sum(max(1, int(round(c.duration_seconds * tb))) for _, c in clips)
    file_url = _path_to_file_uri(src_path, premiere_localhost=True)

    root = ET.Element("xmeml", version="4")
    seq = ET.SubElement(root, "sequence", id="sequence-1")
    ET.SubElement(seq, "name").text = manifest.source.title
    ET.SubElement(seq, "duration").text = str(total_frames)
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(tb)
    ET.SubElement(rate, "ntsc").text = ntsc_str

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    v_fmt = ET.SubElement(video, "format")
    sc = ET.SubElement(v_fmt, "samplecharacteristics")
    sc_rate = ET.SubElement(sc, "rate")
    ET.SubElement(sc_rate, "timebase").text = str(tb)
    ET.SubElement(sc_rate, "ntsc").text = ntsc_str
    ET.SubElement(sc, "width").text = str(width)
    ET.SubElement(sc, "height").text = str(height)
    ET.SubElement(sc, "pixelaspectratio").text = "square"
    v_track = ET.SubElement(video, "track")

    audio = ET.SubElement(media, "audio")
    a_track_1 = ET.SubElement(audio, "track")
    a_track_2 = ET.SubElement(audio, "track")

    cursor_f = 0
    for idx, (_cand_idx, clip) in enumerate(clips, start=1):
        in_f = max(0, int(round(clip.start_seconds * tb)))
        out_f = max(in_f + 1, int(round(clip.end_seconds * tb)))
        dur_f = out_f - in_f
        start_f = cursor_f
        end_f = start_f + dur_f
        clip_name = f"#{idx:02d} {clip.title}"
        v_id = f"clipitem-v-{idx}"
        a1_id = f"clipitem-a1-{idx}"
        a2_id = f"clipitem-a2-{idx}"
        file_id = "file-source-1"

        # Video clipitem (V1)
        vi = ET.SubElement(v_track, "clipitem", id=v_id)
        ET.SubElement(vi, "name").text = clip_name
        ET.SubElement(vi, "duration").text = str(src_frames)
        vr = ET.SubElement(vi, "rate")
        ET.SubElement(vr, "timebase").text = str(tb)
        ET.SubElement(vr, "ntsc").text = ntsc_str
        ET.SubElement(vi, "start").text = str(start_f)
        ET.SubElement(vi, "end").text = str(end_f)
        ET.SubElement(vi, "in").text = str(in_f)
        ET.SubElement(vi, "out").text = str(out_f)

        if idx == 1:
            f_el = ET.SubElement(vi, "file", id=file_id)
            ET.SubElement(f_el, "name").text = src_path.name
            ET.SubElement(f_el, "pathurl").text = file_url
            fr = ET.SubElement(f_el, "rate")
            ET.SubElement(fr, "timebase").text = str(tb)
            ET.SubElement(fr, "ntsc").text = ntsc_str
            ET.SubElement(f_el, "duration").text = str(src_frames)
            fm = ET.SubElement(f_el, "media")
            fv = ET.SubElement(fm, "video")
            fsc = ET.SubElement(fv, "samplecharacteristics")
            ET.SubElement(fsc, "width").text = str(width)
            ET.SubElement(fsc, "height").text = str(height)
            fa = ET.SubElement(fm, "audio")
            ET.SubElement(fa, "channelcount").text = "2"
        else:
            ET.SubElement(vi, "file", id=file_id)

        mk = ET.SubElement(vi, "marker")
        ET.SubElement(mk, "name").text = f"{clip.title} | Score {clip.overall_score}/10"
        ET.SubElement(mk, "comment").text = clip.reason
        ET.SubElement(mk, "in").text = str(in_f)
        ET.SubElement(mk, "out").text = "-1"

        links_spec = ((v_id, "video", 1), (a1_id, "audio", 1), (a2_id, "audio", 2))
        for link_ref, mtype, t_idx in links_spec:
            lnk = ET.SubElement(vi, "link")
            ET.SubElement(lnk, "linkclipref").text = link_ref
            ET.SubElement(lnk, "mediatype").text = mtype
            ET.SubElement(lnk, "trackindex").text = str(t_idx)

        # Stereo linked Audio clipitems (A1 left, A2 right)
        for ch_idx, (a_track, a_id) in enumerate(((a_track_1, a1_id), (a_track_2, a2_id)), start=1):
            ai = ET.SubElement(a_track, "clipitem", id=a_id)
            ET.SubElement(ai, "name").text = clip_name
            ET.SubElement(ai, "duration").text = str(src_frames)
            ar = ET.SubElement(ai, "rate")
            ET.SubElement(ar, "timebase").text = str(tb)
            ET.SubElement(ar, "ntsc").text = ntsc_str
            ET.SubElement(ai, "start").text = str(start_f)
            ET.SubElement(ai, "end").text = str(end_f)
            ET.SubElement(ai, "in").text = str(in_f)
            ET.SubElement(ai, "out").text = str(out_f)
            ET.SubElement(ai, "file", id=file_id)
            st_el = ET.SubElement(ai, "sourcetrack")
            ET.SubElement(st_el, "mediatype").text = "audio"
            ET.SubElement(st_el, "trackindex").text = str(ch_idx)
            for lref, mtype, t_idx in links_spec:
                lnk = ET.SubElement(ai, "link")
                ET.SubElement(lnk, "linkclipref").text = lref
                ET.SubElement(lnk, "mediatype").text = mtype
                ET.SubElement(lnk, "trackindex").text = str(t_idx)

        cursor_f = end_f

    return _pretty_xml(root, doctype="<!DOCTYPE xmeml>")


def _resolve_clip_segs_for_nle(
    clip: ClipCandidate,
    transcript: Transcript | None,
) -> list[TranscriptSegment]:
    if clip.subtitle_override:
        return clip.subtitle_override
    return extract_clip_segments(transcript, clip.start_seconds, clip.end_seconds)


def export_nle_package(
    manifest: ClipManifest,
    output_dir: Path,
    *,
    transcript: Transcript | None = None,
    clip_indices: list[int] | None = None,
    ffprobe_bin: str | None = None,
    translation_mode: SubtitleTranslationMode = "none",
) -> dict[str, Path | list[Path]]:
    """Write `.fcpxml`, `_Premiere.xml`, combined timeline `.srt`, and per-clip `.srt` files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(manifest.source.video_id or manifest.source.title, max_length=40)
    fps, width, height, _dur = probe_media_nle_info(
        manifest.source.local_path, ffprobe_bin=ffprobe_bin
    )

    fcpxml_path = output_dir / f"{stem}.fcpxml"
    fcpxml_path.write_text(
        build_fcpxml_v1_10(
            manifest, fps=fps, width=width, height=height, clip_indices=clip_indices
        ),
        encoding="utf-8",
    )

    premiere_path = output_dir / f"{stem}_Premiere.xml"
    premiere_path.write_text(
        build_premiere_xml(
            manifest, fps=fps, width=width, height=height, clip_indices=clip_indices
        ),
        encoding="utf-8",
    )

    loaded_tr = transcript
    if loaded_tr is None and manifest.transcript_path.is_file():
        try:
            loaded_tr = Transcript.model_validate_json(
                manifest.transcript_path.read_text(encoding="utf-8")
            )
        except Exception:
            loaded_tr = None

    clips = _pick_clips(manifest, clip_indices)
    combined_segs: list[TranscriptSegment] = []
    per_clip_srts: list[Path] = []
    timeline_cursor = 0.0

    for idx, (_cand_idx, clip) in enumerate(clips, start=1):
        segs = _resolve_clip_segs_for_nle(clip, loaded_tr)
        if segs:
            clip_slug = sanitize_filename(clip.title, max_length=32)
            clip_srt_path = output_dir / f"#{idx:02d}_{clip_slug}.srt"
            clip_srt = segments_to_srt(
                segs,
                clip_start=clip.start_seconds,
                translation_mode=translation_mode,
            )
            if clip_srt:
                clip_srt_path.write_text(clip_srt, encoding="utf-8")
                per_clip_srts.append(clip_srt_path)

            for seg in segs:
                rel_s = max(0.0, seg.start - clip.start_seconds)
                rel_e = max(rel_s + 0.05, seg.end - clip.start_seconds)
                combined_segs.append(
                    seg.model_copy(
                        update={
                            "start": round(timeline_cursor + rel_s, 3),
                            "end": round(timeline_cursor + rel_e, 3),
                            "words": [],
                        }
                    )
                )
        timeline_cursor += max(0.1, clip.duration_seconds)

    combined_srt_path = output_dir / f"{stem}.srt"
    combined_srt_text = segments_to_srt(
        combined_segs,
        clip_start=0.0,
        translation_mode=translation_mode,
    )
    combined_srt_path.write_text(combined_srt_text, encoding="utf-8")

    return {
        "fcpxml": fcpxml_path,
        "premiere_xml": premiere_path,
        "combined_srt": combined_srt_path,
        "per_clip_srts": per_clip_srts,
    }


def build_nle_zip_bytes(
    manifest: ClipManifest,
    temp_dir: Path,
    *,
    transcript: Transcript | None = None,
    clip_indices: list[int] | None = None,
    ffprobe_bin: str | None = None,
    translation_mode: SubtitleTranslationMode = "none",
) -> bytes:
    """Package `.fcpxml`, `_Premiere.xml`, combined `.srt`, and per-clip `.srt` into ZIP bytes."""
    work_dir = temp_dir / "_nle_export_tmp"
    files = export_nle_package(
        manifest,
        work_dir,
        transcript=transcript,
        clip_indices=clip_indices,
        ffprobe_bin=ffprobe_bin,
        translation_mode=translation_mode,
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key in ("fcpxml", "premiere_xml", "combined_srt"):
            path = files.get(key)
            if isinstance(path, Path) and path.is_file():
                zf.write(path, arcname=path.name)
        for srt_p in files.get("per_clip_srts", []):  # type: ignore[union-attr]
            if isinstance(srt_p, Path) and srt_p.is_file():
                zf.write(srt_p, arcname=f"clips_srt/{srt_p.name}")
    # Clean temporary export folder
    for item in work_dir.glob("*"):
        try:
            item.unlink()
        except OSError:
            pass
    try:
        work_dir.rmdir()
    except OSError:
        pass
    return buf.getvalue()
