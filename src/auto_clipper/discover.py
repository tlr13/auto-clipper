"""Viral video auto-discovery for YouTube & Twitch using yt-dlp (no API key required)."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from auto_clipper.config import resolve_ytdlp_js_opts
from auto_clipper.models import DiscoveredVideo, DiscoveryPlatform

ProgressCallback = Callable[[str], None]

_TWITCH_HANDLE_RE = re.compile(r"^[a-z0-9_]{3,25}$")
_TWITCH_CHANNEL_URL_RE = re.compile(
    r"^https?://(?:(?:www|m)\.)?twitch\.tv/([a-zA-Z0-9_]{3,25})/?(?:\?.*)?$",
    re.IGNORECASE,
)
_TWITCH_PATH_CHANNEL_RE = re.compile(
    r"https?://(?:(?:www|m)\.)?twitch\.tv/([a-zA-Z0-9_]{3,25})/",
    re.IGNORECASE,
)

# Common streamer display names -> exact Twitch channel login handle
_TWITCH_HANDLE_ALIASES: dict[str, str] = {
    "caseoh": "caseoh_",
    "kaicenat": "kaicenat",
    "kai": "kaicenat",
    "ishowspeed": "ishowspeed",
    "speed": "ishowspeed",
    "xqc": "xqc",
    "jynxzi": "jynxzi",
    "jasontheween": "jasontheween",
    "jason": "jasontheween",
    "stableronaldo": "stableronaldo",
    "ronaldo": "stableronaldo",
    "plaqueboymax": "plaqueboymax",
    "hasanabi": "hasanabi",
    "hasan": "hasanabi",
    "pokimane": "pokimane",
    "tarik": "tarik",
    "shroud": "shroud",
    "ludwig": "ludwig",
    "caedrel": "caedrel",
    "clix": "clix",
    "extraemily": "extraemily",
    "cinna": "cinna",
    "agent00": "agent00",
    "fanum": "fanum",
    "lacy": "lacy",
    "sketch": "thesketchreal",
}


@dataclass(frozen=True)
class DiscoveryPreset:
    """Built-in niche search preset for discovering high-potential clip sources."""

    key: str
    label: str
    description: str
    queries: tuple[str, ...]
    twitch_channels: tuple[str, ...] = ()
    default_moment_mix: str = "action"
    default_platform: DiscoveryPlatform = "youtube"


DISCOVERY_PRESETS: dict[str, DiscoveryPreset] = {
    "streamer_global": DiscoveryPreset(
        key="streamer_global",
        label="Streamer Viral Global — YouTube & Twitch (IShowSpeed, Kai Cenat, CaseOh)",
        description="VOD & momen terbaru dari streamer IRL/gaming global berenergi tinggi.",
        queries=(
            "IShowSpeed stream",
            "Kai Cenat stream",
            "CaseOh stream",
        ),
        twitch_channels=("caseoh_", "kaicenat", "jynxzi"),
        default_moment_mix="action",
        default_platform="both",
    ),
    "twitch_global": DiscoveryPreset(
        key="twitch_global",
        label="🟣 Twitch Streamer Viral (CaseOh, Kai Cenat, xQc, Jynxzi, JasonTheWeen)",
        description="VOD arsip terbaru dari top streamer Twitch global (tanpa API key).",
        queries=(),
        twitch_channels=("caseoh_", "kaicenat", "xqc", "jynxzi", "jasontheween"),
        default_moment_mix="action",
        default_platform="twitch",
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
        default_platform="youtube",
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
        default_platform="youtube",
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
        default_platform="youtube",
    ),
}


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def detect_video_platform(url: str) -> Literal["youtube", "twitch", "other"]:
    """Classify a discovered media URL as `youtube`, `twitch`, or `other`."""
    lower = (url or "").lower()
    if "twitch.tv" in lower:
        return "twitch"
    if "youtube.com" in lower or "youtu.be" in lower:
        return "youtube"
    return "other"


def normalize_twitch_target(raw: str) -> str | None:
    """Convert a Twitch URL, handle, or streamer keyword into a Twitch VOD archive URL."""
    text = raw.strip()
    if not text:
        return None

    # Direct Twitch URL
    if text.startswith(("http://", "https://")):
        if "twitch.tv" not in text.lower():
            return None
        root_match = _TWITCH_CHANNEL_URL_RE.match(text)
        if root_match:
            handle = root_match.group(1).lower()
            return f"https://www.twitch.tv/{handle}/videos?filter=archives"
        return text

    # Keyword / streamer name / @handle -> resolve known alias or clean username
    stripped = text.lstrip("@").strip().lower()
    compact = re.sub(r"[\s-]+", "", stripped)
    # Remove trailing generic words like "stream", "vod", "twitch", "clips"
    cleaned_base = re.sub(r"(?:stream|streams|vod|vods|twitch|clips?)$", "", compact).strip("_")

    for candidate_key in (compact, cleaned_base, stripped.replace(" ", "_")):
        if candidate_key in _TWITCH_HANDLE_ALIASES:
            handle = _TWITCH_HANDLE_ALIASES[candidate_key]
            return f"https://www.twitch.tv/{handle}/videos?filter=archives"

    # Only treat single-handle-like queries (<= 2 words) as direct Twitch channel usernames
    word_count = len(stripped.split())
    if word_count <= 2 and _TWITCH_HANDLE_RE.match(compact):
        return f"https://www.twitch.tv/{compact}/videos?filter=archives"
    return None


def _extract_twitch_channel_from_url(url: str) -> str | None:
    match = _TWITCH_PATH_CHANNEL_RE.search(url)
    if match:
        chan = match.group(1)
        if chan.lower() not in {"videos", "clips", "directory", "collections"}:
            return chan
    return None


def _normalize_thumbnail_url(raw_thumb: Any) -> str | None:
    """Normalize protocol-relative (`//...`) & Twitch template thumbnail URLs for Streamlit."""
    if not raw_thumb:
        return None
    text = str(raw_thumb).strip()
    if not text:
        return None
    if text.startswith("//"):
        text = f"https:{text}"
    text = text.replace("%{width}", "640").replace("%{height}", "360")
    if not text.startswith(("http://", "https://")):
        return None
    return text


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
    elif 180 <= dur < 480 or 7200 < dur <= 28800:
        duration_bonus = 4.0
    else:
        duration_bonus = 0.0

    heatmap_bonus = 4.0 if has_heatmap else 0.0
    total = round(min(100.0, velocity_score + recency_bonus + duration_bonus + heatmap_bonus), 1)
    return round(vph, 1), total


def _entry_to_discovered_video(
    entry: dict[str, Any],
    *,
    fallback_channel: str | None = None,
    default_platform: Literal["youtube", "twitch", "other"] = "youtube",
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
        if default_platform == "twitch":
            clean_id = vid.lstrip("v")
            raw_url = f"https://www.twitch.tv/videos/{clean_id}"
        else:
            raw_url = f"https://www.youtube.com/watch?v={vid}"

    platform = detect_video_platform(raw_url)
    if platform == "other" and default_platform != "other":
        platform = default_platform

    channel = str(
        entry.get("channel")
        or entry.get("uploader")
        or entry.get("creator")
        or fallback_channel
        or _extract_twitch_channel_from_url(raw_url)
        or "Unknown"
    ).strip()
    duration = float(entry["duration"]) if entry.get("duration") is not None else None
    view_count = int(entry["view_count"]) if entry.get("view_count") is not None else None
    upload_date = str(entry.get("upload_date") or "").strip() or None
    timestamp = entry.get("timestamp") or entry.get("release_timestamp")
    age_hours = _parse_age_hours(timestamp=timestamp, upload_date=upload_date, now_utc=now_utc)

    thumb = _normalize_thumbnail_url(entry.get("thumbnail"))
    if not thumb and isinstance(entry.get("thumbnails"), list) and entry["thumbnails"]:
        for cand_thumb in reversed(entry["thumbnails"]):
            if isinstance(cand_thumb, dict):
                thumb = _normalize_thumbnail_url(cand_thumb.get("url"))
                if thumb:
                    break
    if not thumb and platform == "youtube":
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
        platform=platform,
        thumbnail_url=str(thumb) if thumb else None,
        duration_seconds=duration,
        view_count=view_count,
        upload_date=upload_date,
        age_hours=round(age_hours, 1) if age_hours is not None else None,
        views_per_hour=vph,
        viral_score=score,
        has_heatmap=has_heatmap,
    )


def _build_search_jobs(
    queries_or_urls: list[str],
    *,
    platform: DiscoveryPlatform,
    twitch_channels: list[str] | None,
    per_query_limit: int,
) -> list[tuple[str, str, Literal["youtube", "twitch", "other"], str | None]]:
    """Expand user targets into `(query_expr, display_label, platform, fallback_channel)` jobs."""
    jobs: list[tuple[str, str, Literal["youtube", "twitch", "other"], str | None]] = []
    seen_exprs: set[str] = set()

    def _add(
        expr: str,
        label: str,
        plat: Literal["youtube", "twitch", "other"],
        fb_chan: str | None = None,
    ) -> None:
        if expr not in seen_exprs:
            seen_exprs.add(expr)
            jobs.append((expr, label, plat, fb_chan))

    # Explicit Twitch channels (e.g. from presets)
    if platform in {"twitch", "both"} and twitch_channels:
        for ch in twitch_channels:
            tw_url = normalize_twitch_target(ch)
            if tw_url:
                fb_chan = _extract_twitch_channel_from_url(tw_url) or ch.lstrip("@")
                _add(tw_url, f"Twitch @{fb_chan}", "twitch", fb_chan)

    for raw_target in queries_or_urls:
        target = raw_target.strip()
        if not target:
            continue
        is_url = target.startswith(("http://", "https://"))
        if is_url:
            plat = detect_video_platform(target)
            if plat == "twitch":
                if platform in {"twitch", "both"}:
                    tw_url = normalize_twitch_target(target) or target
                    fb_chan = _extract_twitch_channel_from_url(tw_url)
                    _add(tw_url, f"Twitch {fb_chan or target}", "twitch", fb_chan)
            elif platform in {"youtube", "both"} or plat == "other":
                _add(target, target, plat, None)
            continue

        # Free-text keyword / streamer name
        if platform in {"youtube", "both"}:
            _add(f"ytsearch{per_query_limit}:{target}", f"YouTube: {target}", "youtube", None)
        if platform in {"twitch", "both"}:
            tw_url = normalize_twitch_target(target)
            if tw_url:
                fb_chan = _extract_twitch_channel_from_url(tw_url) or target.lstrip("@")
                _add(tw_url, f"Twitch @{fb_chan}", "twitch", fb_chan)

    return jobs


def _select_balanced_top(
    candidates: list[DiscoveredVideo],
    *,
    max_results: int,
    platform: DiscoveryPlatform,
) -> list[DiscoveredVideo]:
    """Keep top candidates while ensuring both YouTube & Twitch show up when `platform='both'`."""
    if platform != "both" or len(candidates) <= max_results:
        return candidates[:max_results]

    yt_items = [c for c in candidates if c.platform == "youtube"]
    tw_items = [c for c in candidates if c.platform == "twitch"]
    if not yt_items or not tw_items:
        return candidates[:max_results]

    # Reserve at least 35% of slots for the secondary platform if enough candidates exist
    min_each = max(1, min(len(yt_items), len(tw_items), int(max_results * 0.4)))
    selected: list[DiscoveredVideo] = []
    seen_ids: set[str] = set()

    for bucket in (yt_items[:min_each], tw_items[:min_each]):
        for item in bucket:
            if item.video_id not in seen_ids:
                seen_ids.add(item.video_id)
                selected.append(item)

    for item in candidates:
        if len(selected) >= max_results:
            break
        if item.video_id not in seen_ids:
            seen_ids.add(item.video_id)
            selected.append(item)

    selected.sort(key=lambda v: (v.viral_score, v.view_count or 0), reverse=True)
    return selected[:max_results]


def discover_viral_videos(
    queries_or_urls: list[str],
    *,
    platform: DiscoveryPlatform = "youtube",
    twitch_channels: list[str] | None = None,
    per_query_limit: int = 8,
    max_results: int = 12,
    min_duration_seconds: int = 180,
    max_duration_seconds: int = 28800,
    probe_heatmap_top_k: int = 0,
    cookies_file: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[DiscoveredVideo]:
    """Search YouTube keywords/channels and/or Twitch VOD archives and rank viral candidates."""
    cleaned_targets = [q.strip() for q in queries_or_urls if q and q.strip()]
    cleaned_twitch = [c.strip() for c in (twitch_channels or []) if c and c.strip()]
    jobs = _build_search_jobs(
        cleaned_targets,
        platform=platform,
        twitch_channels=cleaned_twitch,
        per_query_limit=per_query_limit,
    )
    if not jobs:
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
        **resolve_ytdlp_js_opts(),
    }
    if cookies_file is not None and cookies_file.is_file():
        flat_opts["cookiefile"] = str(cookies_file)

    seen_ids: set[str] = set()
    candidates: list[DiscoveredVideo] = []

    with yt_dlp.YoutubeDL(flat_opts) as ydl:
        for idx, (query_expr, display_label, job_platform, fb_chan) in enumerate(jobs, start=1):
            _notify(
                progress_callback,
                f"Mencari kandidat video ({idx}/{len(jobs)}): {display_label}...",
            )
            try:
                info = ydl.extract_info(query_expr, download=False)
            except Exception:
                continue
            if not isinstance(info, dict):
                continue

            playlist_channel = (
                str(info.get("uploader") or info.get("channel") or "").strip() or fb_chan
            )
            is_single_video = "entries" not in info
            entries = [info] if is_single_video else (info.get("entries") or [])
            for entry in entries:
                video = _entry_to_discovered_video(
                    entry,
                    fallback_channel=playlist_channel,
                    default_platform=job_platform,
                )
                if video is None or video.video_id in seen_ids:
                    continue
                if (
                    not is_single_video
                    and video.duration_seconds is not None
                    and (
                        video.duration_seconds < min_duration_seconds
                        or video.duration_seconds > max_duration_seconds
                    )
                ):
                    continue
                seen_ids.add(video.video_id)
                candidates.append(video)

    candidates.sort(key=lambda v: (v.viral_score, v.view_count or 0), reverse=True)
    top_candidates = _select_balanced_top(
        candidates, max_results=max_results, platform=platform
    )

    # Optional deep probe on top-K YouTube videos to confirm heatmap & exact upload age
    if probe_heatmap_top_k > 0 and top_candidates:
        probe_opts: dict[str, Any] = {
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": True,
            **resolve_ytdlp_js_opts(),
        }
        if cookies_file is not None and cookies_file.is_file():
            probe_opts["cookiefile"] = str(cookies_file)
        enriched: list[DiscoveredVideo] = []
        probed_count = 0
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            for vid in top_candidates:
                if vid.platform == "youtube" and probed_count < probe_heatmap_top_k:
                    probed_count += 1
                    _notify(
                        progress_callback,
                        f"Mengecek sinyal heatmap & umur video ({probed_count}/"
                        f"{probe_heatmap_top_k}): {vid.title[:45]}...",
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
