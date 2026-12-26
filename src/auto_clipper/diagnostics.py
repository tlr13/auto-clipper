"""Hardware telemetry diagnostics, 1-click `yt-dlp` updater, & render subfolder isolation."""

from __future__ import annotations

import datetime as dt
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from auto_clipper.align import is_stable_ts_available
from auto_clipper.config import Settings
from auto_clipper.cutter import sanitize_filename
from auto_clipper.encoders import detect_video_encoder


def _get_ytdlp_version() -> str:
    try:
        import yt_dlp.version

        return str(yt_dlp.version.__version__)
    except Exception:
        return "unknown"


def _get_ffmpeg_version(ffmpeg_bin: str | None) -> str:
    if not ffmpeg_bin:
        return "not found"
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        first = (res.stdout or "").splitlines()[0].strip() if res.stdout else ""
        return first or "installed"
    except Exception:
        return "installed"


def collect_hardware_diagnostics(settings: Settings) -> dict[str, Any]:
    """Collect safe, secret-free system, FFmpeg, encoder, and asset diagnostics."""
    ffmpeg_exe = settings.resolve_ffmpeg_bin()
    encoder_name = "unavailable"
    encoder_hw = False
    if ffmpeg_exe:
        spec = detect_video_encoder(ffmpeg_exe, prefer_hardware=settings.use_hardware_encoder)
        encoder_name = spec.name
        encoder_hw = spec.is_hardware
    env_status = settings.check_environment()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_threads": os.cpu_count() or 1,
        "ffmpeg": _get_ffmpeg_version(ffmpeg_exe),
        "encoder": encoder_name,
        "encoder_is_hardware": encoder_hw,
        "yt_dlp": _get_ytdlp_version(),
        "yunet_available": env_status["yunet_available"],
        "fonts_available": env_status["fonts_available"],
        "cookies_configured": env_status["cookies_configured"],
        "llm_provider": settings.llm_provider,
        "groq_whisper_ready": bool(settings.groq_api_key.strip()),
        "stable_ts_ready": is_stable_ts_available(),
    }


def format_diagnostics_report(info: dict[str, Any]) -> str:
    """Format diagnostics dictionary into a clean copy-pasteable report (zero secrets)."""
    enc_mode = "GPU Hardware" if info.get("encoder_is_hardware") else "CPU Software"
    lines = [
        "=== Auto Clipper Studio Diagnostics ===",
        f"OS          : {info.get('os', '-')}",
        f"Python      : {info.get('python', '-')}",
        f"CPU Threads : {info.get('cpu_threads', '-')}",
        f"FFmpeg      : {info.get('ffmpeg', '-')}",
        f"Encoder     : {info.get('encoder', '-')} ({enc_mode})",
        f"yt-dlp      : {info.get('yt_dlp', '-')}",
        f"YuNet ONNX  : {'OK' if info.get('yunet_available') else 'Missing'}",
        f"Studio Fonts: {'OK' if info.get('fonts_available') else 'Missing'}",
        f"YT Cookies  : {'Configured' if info.get('cookies_configured') else 'Not set'}",
        f"LLM Provider: {info.get('llm_provider', '-')}",
        f"Groq Whisper: {'Ready' if info.get('groq_whisper_ready') else 'Not set'}",
        f"stable-ts   : {'Ready' if info.get('stable_ts_ready') else 'Not installed'}",
    ]
    return "\n".join(lines)


def upgrade_ytdlp(python_exe: str | None = None) -> tuple[bool, str]:
    """Upgrade `yt-dlp` via `pip install -U yt-dlp` (helpful when YouTube returns HTTP 403)."""
    exe = python_exe or sys.executable
    try:
        res = subprocess.run(
            [exe, "-m", "pip", "install", "-U", "yt-dlp"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if res.returncode != 0:
            tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-4:])
            return False, f"Gagal update yt-dlp: {tail}"
        ver_res = subprocess.run(
            [exe, "-c", "import yt_dlp.version; print(yt_dlp.version.__version__)"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        new_ver = ver_res.stdout.strip() or _get_ytdlp_version()
        return True, f"yt-dlp berhasil diperbarui ke versi {new_ver}."
    except Exception as exc:
        return False, f"Gagal update yt-dlp: {exc}"


def resolve_render_output_dir(
    base_outputs_dir: Path,
    source_title: str,
    *,
    isolate_subfolders: bool = False,
    today: dt.date | None = None,
) -> Path:
    """Resolve output directory, optionally isolating re-renders into `Render 2/`, `Render 3/`."""
    if not isolate_subfolders:
        base_outputs_dir.mkdir(parents=True, exist_ok=True)
        return base_outputs_dir

    stamp = (today or dt.date.today()).strftime("%y%m%d")
    slug = sanitize_filename(source_title, max_length=36).replace("_", " ").strip() or "Project"
    project_dir = base_outputs_dir / f"{stamp} - {slug}"
    if not project_dir.exists() or not any(project_dir.glob("*.mp4")):
        project_dir.mkdir(parents=True, exist_ok=True)
        return project_dir

    take = 2
    while True:
        cand_dir = project_dir / f"Render {take}"
        if not cand_dir.exists() or not any(cand_dir.glob("*.mp4")):
            cand_dir.mkdir(parents=True, exist_ok=True)
            return cand_dir
        take += 1
