"""Viral video auto-discovery using yt-dlp search & channel feeds (no YouTube API key needed)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from auto_clipper.models import DiscoveredVideo

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class DiscoveryPreset:
    """Built-in niche search preset for discovering high-potential clip sources."""

    key: str
    label: str
    description: str
    queries: tuple[str, ...]
    default_moment_mix: str = "action"


DISCOVERY_PRESETS: dict[str, DiscoveryPreset] = {
    "streamer_global": DiscoveryPreset(
        key="streamer_global",
        label="Streamer Viral Global (IShowSpeed, Kai Cenat, CaseOh)",
        description="VOD & momen terbaru dari streamer IRL/gaming global berenergi tinggi.",
        queries=(
            "IShowSpeed stream",
            "Kai Cenat stream",
            "CaseOh stream",
        ),
        default_moment_mix="action",
    ),
    "streamer_id": DiscoveryPreset(
        key="streamer_id",
        label="Streamer & Gaming Indonesia (Windah, MiawAug, DeanKT)",
        description="Video panjang & VOD terbaru dari streamer/gamer populer Indonesia.",
        queries=(
            "Windah Basudara",
            "MiawAug",
            "DeanKT",
        ),
        default_moment_mix="action",
    ),
    "podcast_id": DiscoveryPreset(
        key="podcast_id",
        label="Podcast Viral Indonesia (Deddy Corbuzier, Denny Sumargo, PWK)",
        description="Obrolan & wawancara panjang Indonesia yang kaya quote/hook kontroversial.",
        queries=(
            "Close The Door Deddy Corbuzier",
            "CURHAT BANG Denny Sumargo",
            "PWK Podcast Warung Kopi",
        ),
        default_moment_mix="dialogue",
    ),
    "podcast_global": DiscoveryPreset(
        key="podcast_global",
        label="Podcast & Bisnis Global (Diary of a CEO, Joe Rogan, Alex Hormozi)",
        description="Wawancara mendalam & insight bisnis/self-improvement berbahasa Inggris.",
        queries=(
            "The Diary Of A CEO full episode",
            "Joe Rogan Experience",
            "Alex Hormozi",
        ),
        default_moment_mix="dialogue",
    ),
}


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _parse_age_hours(
    *,
    timestamp: float | int | None = None,
    upload_date: str | None = None,
    now_utc: datetime | None = None,
) -> float | None:
    """Compute approximate video age in hours from Unix timestamp or YYYYMMDD upload_date."""
    now = now_utc or datetime.now(UTC)
    if timestamp is not None:
        try:
            dt = datetime.fromtimestamp(float(timestamp), tz=UTC)
            return max(1.0, (now - dt).total_seconds() / 3600.0)
        except (OSError, OverflowError, ValueError):
            pass

    if upload_date and len(upload_date) == 8 and upload_date.isdigit():
        try:
            dt = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=UTC)
            return max(1.0, (now - dt).total_seconds() / 3600.0)
        except ValueError:
            pass
    return None


def compute_viral_metrics(
    *,
    view_count: int | None,
    duration_seconds: float | None,
    age_hours: float | None,
    has_heatmap: bool | None = None,
) -> tuple[float, float]:
    """Return `(views_per_hour, viral_score_0_to_100)` favoring fast-rising clip-friendly videos."""
    views = max(0, int(view_count or 0))
    if age_hours is not None and age_hours > 0:
        vph = views / max(1.0, age_hours)
        # 10 views/hr -> ~25, 1k views/hr -> ~60, 100k views/hr -> ~88
        velocity_score = min(70.0, math.log10(vph + 1.0) * 14.0)
        if age_hours <= 48:
            recency_bonus = 18.0
        elif age_hours <= 168:  # 7 days
            recency_bonus = 12.0
        elif age_hours <= 720:  # 30 days
            recency_bonus = 6.0
        else:
            recency_bonus = 0.0
    else:
        vph = 0.0
        velocity_score = min(65.0, math.log10(views + 1.0) * 10.0)
        recency_bonus = 4.0

    # Ideal clipping length: 8 min to 120 min (lots of moments, manageable length)
    dur = float(duration_seconds or 0.0)
    if 480 <= dur <= 7200:
        duration_bonus = 8.0
    elif 180 <= dur < 480 or 7200 < dur <= 14400:
        duration_bonus = 4.0
    else:
        duration_bonus = 0.0

    heatmap_bonus = 4.0 if has_heatmap else 0.0
    total = round(min(100.0, velocity_score + recency_bonus + duration_bonus + heatmap_bonus), 1)
    return round(vph, 1), total


def _entry_to_discovered_video(
    entry: dict[str, Any],
    *,
    now_utc: datetime | None = None,
) -> DiscoveredVideo | None:
    """Convert a raw yt-dlp playlist/search entry dict into a scored `DiscoveredVideo`."""
    if not isinstance(entry, dict):
        return None
    if entry.get("live_status") in {"is_live", "is_upcoming"}:
        return None

    vid = str(entry.get("id") or "").strip()
    title = str(entry.get("title") or "").strip()
    if not vid or not title:
        return None

    raw_url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
    if not raw_url or not raw_url.startswith("http"):
        raw_url = f"https://www.youtube.com/watch?v={vid}"

    channel = str(entry.get("channel") or entry.get("uploader") or "Unknown").strip()
    duration = float(entry["duration"]) if entry.get("duration") is not None else None
    view_count = int(entry["view_count"]) if entry.get("view_count") is not None else None
    upload_date = str(entry.get("upload_date") or "").strip() or None
    timestamp = entry.get("timestamp") or entry.get("release_timestamp")
    age_hours = _parse_age_hours(timestamp=timestamp, upload_date=upload_date, now_utc=now_utc)

    thumb = entry.get("thumbnail")
    if not thumb and isinstance(entry.get("thumbnails"), list) and entry["thumbnails"]:
        last_thumb = entry["thumbnails"][-1]
        if isinstance(last_thumb, dict):
            thumb = last_thumb.get("url")
    if not thumb and "youtube.com" in raw_url:
        thumb = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"

    has_heatmap = bool(entry.get("heatmap")) if "heatmap" in entry else None
    vph, score = compute_viral_metrics(
        view_count=view_count,
        duration_seconds=duration,
        age_hours=age_hours,
        has_heatmap=has_heatmap,
    )

    return DiscoveredVideo(
        video_id=vid,
        title=title,
        url=raw_url,
        channel=channel,
        thumbnail_url=str(thumb) if thumb else None,
        duration_seconds=duration,
        view_count=view_count,
        upload_date=upload_date,
        age_hours=round(age_hours, 1) if age_hours is not None else None,
        views_per_hour=vph,
        viral_score=score,
        has_heatmap=has_heatmap,
    )


def discover_viral_videos(
    queries_or_urls: list[str],
    *,
    per_query_limit: int = 8,
    max_results: int = 12,
    min_duration_seconds: int = 180,
    max_duration_seconds: int = 14400,
    probe_heatmap_top_k: int = 0,
    cookies_file: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[DiscoveredVideo]:
    """Search YouTube keywords or channel URLs and rank clip-worthy viral candidates."""
    cleaned_targets = [q.strip() for q in queries_or_urls if q and q.strip()]
    if not cleaned_targets:
        return []

    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "yt-dlp is not installed. Run `pip install -e .[dev]` in your virtual environment."
        ) from exc

    flat_opts: dict[str, Any] = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "playlistend": max(1, per_query_limit),
    }
    if cookies_file is not None and cookies_file.is_file():
        flat_opts["cookiefile"] = str(cookies_file)

    seen_ids: set[str] = set()
    candidates: list[DiscoveredVideo] = []

    with yt_dlp.YoutubeDL(flat_opts) as ydl:
        for idx, target in enumerate(cleaned_targets, start=1):
            is_url = target.startswith(("http://", "https://"))
            query_expr = target if is_url else f"ytsearch{per_query_limit}:{target}"
            _notify(
                progress_callback,
                f"Mencari kandidat video ({idx}/{len(cleaned_targets)}): {target}...",
            )
            info = ydl.extract_info(query_expr, download=False)
            if not isinstance(info, dict):
                continue

            entries = info.get("entries") or []
            for entry in entries:
                video = _entry_to_discovered_video(entry)
                if video is None or video.video_id in seen_ids:
                    continue
                if video.duration_seconds is not None and (
                    video.duration_seconds < min_duration_seconds
                    or video.duration_seconds > max_duration_seconds
                ):
                    continue
                seen_ids.add(video.video_id)
                candidates.append(video)

    candidates.sort(key=lambda v: (v.viral_score, v.view_count or 0), reverse=True)
    top_candidates = candidates[:max_results]

    # Optional deep probe on top-K to confirm YouTube Most Replayed heatmap & exact upload age
    if probe_heatmap_top_k > 0 and top_candidates:
        probe_opts: dict[str, Any] = {
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": True,
        }
        if cookies_file is not None and cookies_file.is_file():
            probe_opts["cookiefile"] = str(cookies_file)
        enriched: list[DiscoveredVideo] = []
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            for idx, vid in enumerate(top_candidates):
                if idx < probe_heatmap_top_k:
                    _notify(
                        progress_callback,
                        f"Mengecek sinyal heatmap & umur video ({idx + 1}/{probe_heatmap_top_k}): "
                        f"{vid.title[:45]}...",
                    )
                    detail = ydl.extract_info(vid.url, download=False)
                    if isinstance(detail, dict):
                        has_hm = bool(detail.get("heatmap"))
                        upload_date = str(detail.get("upload_date") or "") or vid.upload_date
                        age_h = _parse_age_hours(
                            timestamp=detail.get("timestamp"),
                            upload_date=upload_date,
                        )
                        views = (
                            int(detail["view_count"])
                            if detail.get("view_count") is not None
                            else vid.view_count
                        )
                        vph, score = compute_viral_metrics(
                            view_count=views,
                            duration_seconds=vid.duration_seconds,
                            age_hours=age_h,
                            has_heatmap=has_hm,
                        )
                        resolved_age = round(age_h, 1) if age_h is not None else vid.age_hours
                        vid = vid.model_copy(
                            update={
                                "view_count": views,
                                "upload_date": upload_date,
                                "age_hours": resolved_age,
                                "views_per_hour": vph,
                                "viral_score": score,
                                "has_heatmap": has_hm,
                            }
                        )
                enriched.append(vid)
        enriched.sort(key=lambda v: (v.viral_score, v.view_count or 0), reverse=True)
        return enriched

    return top_candidates
