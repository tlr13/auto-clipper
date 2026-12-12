"""Google Drive video link detection and download ingestion."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from auto_clipper.config import ensure_binary_dir_in_path
from auto_clipper.ingest import probe_video_duration
from auto_clipper.models import VideoSource

ProgressCallback = Callable[[str], None]

_GDRIVE_DOMAIN_RE = re.compile(
    r"(?:drive\.google\.com|docs\.google\.com|drive\.usercontent\.google\.com)",
    re.IGNORECASE,
)
_GDRIVE_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/file/d/([a-zA-Z0-9_-]{20,})"),
    re.compile(r"[?&]id=([a-zA-Z0-9_-]{20,})"),
    re.compile(r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]{20,})"),
    re.compile(r"drive\.google\.com/uc\?.*id=([a-zA-Z0-9_-]{20,})"),
)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def is_google_drive_url(url: str) -> bool:
    """Return True if `url` points to a Google Drive file/share link."""
    return bool(url and _GDRIVE_DOMAIN_RE.search(url.strip()))


def extract_google_drive_file_id(url: str) -> str | None:
    """Extract the Google Drive file ID from common share/download URL formats."""
    cleaned = url.strip()
    if not cleaned:
        return None
    for pattern in _GDRIVE_ID_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            return match.group(1)
    return None


def _find_cached_gdrive(output_dir: Path, file_id: str) -> Path | None:
    for ext in ("mp4", "mkv", "webm", "mov"):
        cand = output_dir / f"gdrive_{file_id}.{ext}"
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _extract_filename_from_disposition(header: str) -> str | None:
    if not header:
        return None
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', header, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _download_via_http(file_id: str, output_dir: Path) -> tuple[Path, str]:
    """Direct streaming fallback via Google Drive's usercontent endpoint."""
    download_url = (
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    )
    session = requests.Session()
    resp = session.get(download_url, stream=True, timeout=60)
    resp.raise_for_status()

    content_type = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in content_type:
        resp.close()
        raise RuntimeError(
            "Google Drive mengembalikan halaman HTML (bukan video). "
            "Pastikan izin berbagi file disetel ke 'Anyone with the link / Siapa saja yang "
            "memiliki link'."
        )

    disposition_name = _extract_filename_from_disposition(
        resp.headers.get("Content-Disposition", "")
    )
    ext = Path(disposition_name).suffix.lower() if disposition_name else ".mp4"
    if ext not in {".mp4", ".mkv", ".webm", ".mov"}:
        ext = ".mp4"

    target = output_dir / f"gdrive_{file_id}{ext}"
    with target.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 512):
            if chunk:
                fh.write(chunk)

    if not target.is_file() or target.stat().st_size < 1024:
        raise RuntimeError(f"Unduhan Google Drive kosong atau terlalu kecil: {target}")

    title = Path(disposition_name).stem if disposition_name else f"gdrive_{file_id}"
    return target, title


def ingest_google_drive(
    url: str,
    output_dir: Path,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoSource:
    """Download a public Google Drive video into `output_dir` and return a `VideoSource`."""
    cleaned_url = url.strip()
    file_id = extract_google_drive_file_id(cleaned_url)
    if not file_id:
        raise ValueError(f"Invalid Google Drive URL (could not extract file ID): {cleaned_url}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cached = _find_cached_gdrive(output_dir, file_id)
    if cached is not None:
        _notify(progress_callback, f"Video Google Drive sudah ada di cache lokal: {cached.name}")
        duration = probe_video_duration(cached, ffprobe_bin=ffprobe_bin)
        return VideoSource(
            source_type="gdrive",
            original_input=cleaned_url,
            local_path=cached,
            title=cached.stem,
            video_id=f"gdrive_{file_id}",
            duration_seconds=duration,
            is_audio_only=False,
        )

    title = f"gdrive_{file_id}"
    local_path: Path | None = None

    # Primary strategy: yt-dlp (supports Google Drive player metadata & titles)
    try:
        import yt_dlp

        resolved_ffmpeg = ensure_binary_dir_in_path(ffmpeg_bin or "ffmpeg")
        opts: dict[str, Any] = {
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "outtmpl": str(output_dir / f"gdrive_{file_id}.%(ext)s"),
        }
        if resolved_ffmpeg:
            opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)

        _notify(progress_callback, f"Mengunduh video Google Drive ({file_id[:10]}...)...")
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned_url, download=True)
            if isinstance(info, dict):
                title = str(info.get("title") or title).strip()
                prepared = Path(ydl.prepare_filename(info))
                local_path = _find_cached_gdrive(output_dir, file_id) or (
                    prepared if prepared.is_file() else None
                )
    except Exception:
        local_path = None

    # Fallback strategy: direct streaming HTTP download
    if local_path is None:
        _notify(progress_callback, "Beralih ke unduhan langsung Google Drive...")
        local_path, http_title = _download_via_http(file_id, output_dir)
        if title == f"gdrive_{file_id}" and http_title:
            title = http_title

    duration = probe_video_duration(local_path, ffprobe_bin=ffprobe_bin)
    return VideoSource(
        source_type="gdrive",
        original_input=cleaned_url,
        local_path=local_path,
        title=title,
        video_id=f"gdrive_{file_id}",
        duration_seconds=duration,
        is_audio_only=False,
    )
