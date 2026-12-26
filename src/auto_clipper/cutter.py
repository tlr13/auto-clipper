"""Video cutting, hardware-accelerated encoding, compilation merging, and audio extraction."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.encoders import CPU_X264, detect_video_encoder
from auto_clipper.models import ClipCandidate, OutroSfxMode, RenderedClip

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def sanitize_filename(name: str, *, max_length: int = 60) -> str:
    """Convert a clip title into a cross-platform safe filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s_-]+", "", name).strip()
    cleaned = re.sub(r"[\s_-]+", "_", cleaned)
    return (cleaned[:max_length].strip("_") or "clip").lower()


def ensure_ffmpeg_available(settings: Settings) -> str:
    """Resolve the FFmpeg executable or raise an actionable error if missing."""
    resolved = settings.resolve_ffmpeg_bin()
    if not resolved:
        raise RuntimeError(
            "FFmpeg was not found in PATH. Install FFmpeg (Windows: `winget install Gyan.FFmpeg`, "
            "macOS: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg`) and restart your "
            "terminal, or set `FFMPEG_BIN` in `.env`."
        )
    return resolved


def build_audio_extract_command(
    video_path: Path,
    audio_output_path: Path,
    settings: Settings,
    *,
    ffmpeg_bin_override: str | None = None,
) -> list[str]:
    """Build an FFmpeg command to extract 16 kHz mono WAV for fast Whisper ASR."""
    return [
        ffmpeg_bin_override or settings.ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_output_path),
    ]


def build_ffmpeg_cut_command(
    video_path: Path,
    output_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    lead_in_seconds: float | None = None,
    ffmpeg_bin_override: str | None = None,
    video_encoder_args: tuple[str, ...] | list[str] | None = None,
    video_filter: str | None = None,
    filter_complex: str | None = None,
    audio_filter: str | None = None,
    extra_inputs: list[tuple[list[str], Path]] | None = None,
    map_video_label: str = "[vout]",
    map_audio_label: str | None = None,
    output_duration_override: float | None = None,
) -> list[str]:
    """Build a fast, frame-accurate FFmpeg clip command with exact subtitle PTS alignment.

    When burning `.ass` overlays or mixing extra inputs (`filter_complex`/`video_filter`),
    uses input `-ss` directly (`lead_in_seconds=0`) during transcode so FFmpeg resets PTS
    to `0.000` before `libass` evaluates timestamps—keeping karaoke & hook banners 100% in sync.
    """
    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be strictly greater than start_seconds.")

    has_video_filters = bool(filter_complex or video_filter or extra_inputs)
    effective_lead_in = (
        (0.0 if has_video_filters else 3.0) if lead_in_seconds is None else lead_in_seconds
    )

    duration = end_seconds - start_seconds
    output_duration = (
        output_duration_override
        if (output_duration_override is not None and output_duration_override > 0.0)
        else duration
    )
    fast_seek = max(0.0, start_seconds - max(0.0, effective_lead_in))
    fine_seek = start_seconds - fast_seek
    encoder_args = list(video_encoder_args) if video_encoder_args else list(CPU_X264.ffmpeg_args)

    cmd = [
        ffmpeg_bin_override or settings.ffmpeg_bin,
        "-y",
        "-ss",
        f"{fast_seek:.3f}",
        "-i",
        str(video_path),
    ]
    if extra_inputs:
        for pre_args, extra_path in extra_inputs:
            cmd.extend(pre_args)
            cmd.extend(["-i", str(extra_path)])

    if fine_seek > 0.0:
        cmd.extend(["-ss", f"{fine_seek:.3f}"])
    cmd.extend(["-t", f"{output_duration:.3f}"])

    audio_mapped_from_complex = bool(
        filter_complex and map_audio_label and map_audio_label.startswith("[")
    )
    if filter_complex:
        resolved_audio_map = map_audio_label or "0:a?"
        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                map_video_label,
                "-map",
                resolved_audio_map,
            ]
        )
    elif video_filter:
        cmd.extend(["-vf", video_filter])

    cmd.extend(encoder_args)
    cmd.extend(["-pix_fmt", "yuv420p"])

    if not audio_mapped_from_complex:
        if audio_filter:
            cmd.extend(["-af", audio_filter])
        elif settings.audio_loudnorm:
            cmd.extend(["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"])

    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def cut_single_clip(
    video_path: Path,
    candidate: ClipCandidate,
    output_path: Path,
    settings: Settings,
    *,
    start_override: float | None = None,
    end_override: float | None = None,
    video_filter: str | None = None,
    filter_complex: str | None = None,
    audio_filter: str | None = None,
    extra_inputs: list[tuple[list[str], Path]] | None = None,
    map_video_label: str = "[vout]",
    map_audio_label: str | None = None,
    output_duration_override: float | None = None,
    ffmpeg_exe: str | None = None,
    encoder_args: tuple[str, ...] | None = None,
    candidate_index: int | None = None,
) -> RenderedClip:
    """Render a single clip via FFmpeg, validating exit code and output file existence."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found for cutting: {video_path}")

    resolved_ffmpeg = ffmpeg_exe or ensure_ffmpeg_available(settings)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    active_encoder_args = encoder_args
    if active_encoder_args is None:
        spec = detect_video_encoder(
            resolved_ffmpeg,
            prefer_hardware=settings.use_hardware_encoder,
        )
        active_encoder_args = spec.ffmpeg_args

    start_s = candidate.start_seconds if start_override is None else start_override
    end_s = candidate.end_seconds if end_override is None else end_override

    cmd = build_ffmpeg_cut_command(
        video_path,
        output_path,
        start_s,
        end_s,
        settings,
        ffmpeg_bin_override=resolved_ffmpeg,
        video_encoder_args=active_encoder_args,
        video_filter=video_filter,
        filter_complex=filter_complex,
        audio_filter=audio_filter,
        extra_inputs=extra_inputs,
        map_video_label=map_video_label,
        map_audio_label=map_audio_label,
        output_duration_override=output_duration_override,
    )

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise RuntimeError(
            f"FFmpeg failed while rendering clip '{candidate.title}' "
            f"(exit code {result.returncode}):\n{stderr_tail}"
        )
    if not output_path.is_file():
        raise RuntimeError(f"FFmpeg completed but output clip is missing: {output_path}")

    final_dur = (
        output_duration_override
        if (output_duration_override is not None and output_duration_override > 0.0)
        else max(0.1, end_s - start_s)
    )
    return RenderedClip(
        candidate=candidate,
        output_path=output_path,
        duration_seconds=round(final_dur, 3),
        candidate_index=candidate_index,
    )


def cut_clips(
    video_path: Path,
    candidates: list[ClipCandidate],
    output_dir: Path,
    settings: Settings,
    *,
    progress_callback: ProgressCallback | None = None,
) -> list[RenderedClip]:
    """Cut each selected `ClipCandidate` from `video_path` into `output_dir` via FFmpeg."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found for cutting: {video_path}")

    ffmpeg_exe = ensure_ffmpeg_available(settings)
    encoder_spec = detect_video_encoder(
        ffmpeg_exe,
        prefer_hardware=settings.use_hardware_encoder,
    )
    _notify(
        progress_callback,
        f"Encoder FFmpeg aktif: `{encoder_spec.name}` "
        f"({'GPU hardware' if encoder_spec.is_hardware else 'CPU'})",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = [(i, clip) for i, clip in enumerate(candidates) if clip.selected]
    rendered: list[RenderedClip] = []

    for idx, (orig_idx, candidate) in enumerate(selected, start=1):
        slug = sanitize_filename(candidate.title)
        output_path = output_dir / f"{video_path.stem}_clip{idx:02d}_{slug}.mp4"
        _notify(
            progress_callback,
            f"Merender klip {idx}/{len(selected)}: {candidate.title} "
            f"({candidate.start_seconds:.1f}s - {candidate.end_seconds:.1f}s)...",
        )
        rendered.append(
            cut_single_clip(
                video_path,
                candidate,
                output_path,
                settings,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
                candidate_index=orig_idx,
            )
        )

    _notify(progress_callback, f"Selesai merender {len(rendered)} klip ke `{output_dir.name}/`.")
    return rendered


def concat_clips_to_compilation(
    clip_paths: list[Path],
    output_path: Path,
    settings: Settings,
    *,
    temp_dir: Path | None = None,
    ffmpeg_exe: str | None = None,
    encoder_args: tuple[str, ...] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Merge multiple rendered MP4 clips sequentially into a single compilation highlight video."""
    existing = [p for p in clip_paths if p.is_file()]
    if not existing:
        raise FileNotFoundError("No rendered clip files available to merge.")

    resolved_ffmpeg = ffmpeg_exe or ensure_ffmpeg_available(settings)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = temp_dir or settings.temp_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    concat_list = work_dir / f"{output_path.stem}_concat.txt"

    lines: list[str] = []
    for p in existing:
        escaped = p.resolve().as_posix().replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _notify(
        progress_callback,
        f"Menggabungkan {len(existing)} klip menjadi 1 video kompilasi (`{output_path.name}`)...",
    )
    try:
        # Fast lossless stream-copy concat first (clips share uniform encoding parameters)
        copy_cmd = [
            resolved_ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        res = subprocess.run(copy_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not output_path.is_file():
            # Safe re-encode fallback when clips have mismatched parameters
            active_enc = (
                list(encoder_args)
                if encoder_args
                else list(
                    detect_video_encoder(
                        resolved_ffmpeg, prefer_hardware=settings.use_hardware_encoder
                    ).ffmpeg_args
                )
            )
            reencode_cmd = [
                resolved_ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                *active_enc,
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            res2 = subprocess.run(reencode_cmd, capture_output=True, text=True, check=False)
            if res2.returncode != 0 or not output_path.is_file():
                tail = "\n".join(res2.stderr.strip().splitlines()[-8:])
                raise RuntimeError(f"FFmpeg failed while merging compilation:\n{tail}")
        return output_path
    finally:
        try:
            concat_list.unlink()
        except OSError:
            pass


def _probe_media_duration(media_path: Path, ffprobe_exe: str | None) -> float:
    """Return media duration in seconds using `ffprobe`, or `0.0` if unavailable."""
    if not ffprobe_exe or not media_path.is_file():
        return 0.0
    try:
        out = subprocess.check_output(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            text=True,
            timeout=15,
        ).strip()
        return max(0.0, float(out))
    except Exception:
        return 0.0


def apply_outro_sfx_to_video(
    video_path: Path,
    outro_sfx_path: Path,
    settings: Settings,
    *,
    volume: float = 0.90,
    mode: OutroSfxMode = "overlay",
    audio_loudnorm: bool = True,
    ffmpeg_exe: str | None = None,
    ffprobe_exe: str | None = None,
    encoder_args: tuple[str, ...] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Mix an outro/meme SFX at the end of a rendered MP4 (`overlay` or `append_freeze`)."""
    if not video_path.is_file() or not outro_sfx_path.is_file() or volume <= 0.0:
        return video_path

    resolved_ffmpeg = ffmpeg_exe or ensure_ffmpeg_available(settings)
    resolved_ffprobe = ffprobe_exe or settings.resolve_ffprobe_bin()
    video_dur = _probe_media_duration(video_path, resolved_ffprobe)
    raw_sfx_dur = _probe_media_duration(outro_sfx_path, resolved_ffprobe)
    sfx_dur = round(max(0.2, min(raw_sfx_dur if raw_sfx_dur > 0.0 else 1.5, 8.0)), 3)
    if video_dur <= 0.0:
        return video_path

    temp_out = video_path.with_name(f"{video_path.stem}_with_outro.mp4")
    loudnorm_tail = ",loudnorm=I=-14:TP=-1.5:LRA=11" if audio_loudnorm else ""

    _notify(
        progress_callback,
        f"Memasang Outro / Meme SFX (`{outro_sfx_path.name}`, mode `{mode}`) "
        f"di akhir `{video_path.name}`...",
    )
    try:
        if mode == "append_freeze":
            delay_ms = int(round(video_dur * 1000))
            total_dur = round(video_dur + sfx_dur, 3)
            active_enc = (
                list(encoder_args)
                if encoder_args
                else list(
                    detect_video_encoder(
                        resolved_ffmpeg, prefer_hardware=settings.use_hardware_encoder
                    ).ffmpeg_args
                )
            )
            fc = (
                f"[0:v]tpad=stop_mode=clone:stop_duration={sfx_dur:.3f}[vout];"
                "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[a0];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=duration={sfx_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={volume:.3f},adelay={delay_ms}|{delay_ms}:all=1[a1];"
                "[a0][a1]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
                f"atrim=duration={total_dur:.3f},asetpts=PTS-STARTPTS{loudnorm_tail}[aout]"
            )
            cmd = [
                resolved_ffmpeg,
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(outro_sfx_path),
                "-filter_complex",
                fc,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                *active_enc,
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-t",
                f"{total_dur:.3f}",
                "-movflags",
                "+faststart",
                str(temp_out),
            ]
        else:
            delay_ms = int(round(max(0.0, video_dur - sfx_dur) * 1000))
            fc = (
                "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[a0];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=duration={sfx_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={volume:.3f},adelay={delay_ms}|{delay_ms}:all=1[a1];"
                f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=2:normalize=0"
                f"{loudnorm_tail}[aout]"
            )
            cmd = [
                resolved_ffmpeg,
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(outro_sfx_path),
                "-filter_complex",
                fc,
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(temp_out),
            ]

        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not temp_out.is_file():
            tail = "\n".join(res.stderr.strip().splitlines()[-8:])
            raise RuntimeError(f"FFmpeg failed while applying outro SFX:\n{tail}")
        os.replace(temp_out, video_path)
        return video_path
    finally:
        if temp_out.exists():
            try:
                temp_out.unlink()
            except OSError:
                pass
