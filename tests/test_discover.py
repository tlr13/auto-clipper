"""Tests for viral video auto-discovery and velocity scoring."""

import sys
import types
from datetime import UTC, datetime

from auto_clipper.discover import (
    DISCOVERY_PRESETS,
    compute_viral_metrics,
    detect_video_platform,
    discover_viral_videos,
    normalize_twitch_target,
)


def test_compute_viral_metrics_prefers_fresh_high_velocity_videos() -> None:
    fresh_vph, fresh_score = compute_viral_metrics(
        view_count=300_000,
        duration_seconds=1800,
        age_hours=10.0,
        has_heatmap=True,
    )
    old_vph, old_score = compute_viral_metrics(
        view_count=300_000,
        duration_seconds=1800,
        age_hours=8000.0,
        has_heatmap=False,
    )
    assert fresh_vph == 30_000.0
    assert fresh_score > old_score
    assert old_vph < fresh_vph


def test_discover_viral_videos_filters_shorts_and_ranks_results(monkeypatch) -> None:
    now_ts = int(datetime.now(UTC).timestamp())

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, query, download=False):
            return {
                "entries": [
                    {
                        "id": "short1",
                        "title": "Already a Short",
                        "duration": 45,  # filtered out (< 180s)
                        "view_count": 9_000_000,
                        "timestamp": now_ts - 3600,
                    },
                    {
                        "id": "live1",
                        "title": "Live Right Now",
                        "live_status": "is_live",
                        "duration": 3600,
                        "view_count": 50_000,
                    },
                    {
                        "id": "vod_old",
                        "title": "Older Stream VOD",
                        "channel": "StreamerA",
                        "duration": 3600,
                        "view_count": 100_000,
                        "timestamp": now_ts - 3600 * 500,
                    },
                    {
                        "id": "vod_hot",
                        "title": "IShowSpeed Crazy Stream",
                        "channel": "IShowSpeed",
                        "duration": 2400,
                        "view_count": 500_000,
                        "timestamp": now_ts - 3600 * 6,
                    },
                ]
            }

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYoutubeDL))

    results = discover_viral_videos(
        ["IShowSpeed stream"],
        min_duration_seconds=180,
        max_results=5,
    )
    assert len(results) == 2
    assert results[0].video_id == "vod_hot"
    assert results[0].url == "https://www.youtube.com/watch?v=vod_hot"
    assert results[0].viral_score > results[1].viral_score
    assert "streamer_global" in DISCOVERY_PRESETS
    assert "twitch_global" in DISCOVERY_PRESETS


def test_normalize_twitch_target_handles_aliases_handles_and_urls() -> None:
    assert (
        normalize_twitch_target("caseoh")
        == "https://www.twitch.tv/caseoh_/videos?filter=archives"
    )
    assert (
        normalize_twitch_target("Kai Cenat stream")
        == "https://www.twitch.tv/kaicenat/videos?filter=archives"
    )
    assert (
        normalize_twitch_target("https://www.twitch.tv/xqc")
        == "https://www.twitch.tv/xqc/videos?filter=archives"
    )
    assert (
        normalize_twitch_target("https://www.twitch.tv/xqc/clips?range=7d")
        == "https://www.twitch.tv/xqc/clips?range=7d"
    )
    assert normalize_twitch_target("podcast bisnis indonesia hari ini") is None
    assert detect_video_platform("https://www.twitch.tv/videos/12345") == "twitch"
    assert detect_video_platform("https://www.youtube.com/watch?v=abc") == "youtube"


def test_discover_viral_videos_supports_combined_youtube_and_twitch(monkeypatch) -> None:
    now_ts = int(datetime.now(UTC).timestamp())
    queried: list[str] = []

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, query, download=False):
            queried.append(query)
            if "twitch.tv/caseoh_" in query:
                return {
                    "entries": [
                        {
                            "id": "v2960051141",
                            "title": "LOSING MY MIND",
                            "url": "https://www.twitch.tv/videos/2960051141",
                            "duration": 14403.0,
                            "view_count": 593385,
                            "uploader": None,  # Tests fallback channel extraction from URL
                            "thumbnail": "https://static-cdn.jtvnw.net/thumb.jpg",
                        }
                    ]
                }
            return {
                "entries": [
                    {
                        "id": "yt_case1",
                        "title": "CaseOh Horor Stream",
                        "channel": "CaseOh",
                        "duration": 3200,
                        "view_count": 400_000,
                        "timestamp": now_ts - 3600 * 5,
                    }
                ]
            }

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYoutubeDL))

    results = discover_viral_videos(
        ["caseoh"],
        platform="both",
        min_duration_seconds=180,
        max_results=6,
    )
    assert any(q.startswith("ytsearch") for q in queried)
    assert any("twitch.tv/caseoh_/videos?filter=archives" in q for q in queried)

    platforms = {r.platform for r in results}
    assert platforms == {"youtube", "twitch"}
    twitch_vid = next(r for r in results if r.platform == "twitch")
    assert twitch_vid.channel == "caseoh_"
    assert twitch_vid.url == "https://www.twitch.tv/videos/2960051141"


def test_discover_handles_single_video_url_and_protocol_relative_thumbnail(monkeypatch) -> None:
    class SingleVideoYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, query, download=False):
            # Single video dict (no `entries` key) + protocol-relative thumbnail
            return {
                "id": "short7m",
                "title": "7 Minute Short Gameplay",
                "webpage_url": "https://www.youtube.com/watch?v=short7m",
                "channel": "CreatorShort",
                "duration": 420.0,
                "view_count": 50_000,
                "thumbnail": "//static-cdn.jtvnw.net/thumb-%{width}x%{height}.jpg",
            }

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=SingleVideoYDL))

    results = discover_viral_videos(
        ["https://www.youtube.com/watch?v=short7m"],
        platform="both",
        min_duration_seconds=600,  # Direct single-video URL must NOT be filtered out!
    )
    assert len(results) == 1
    assert results[0].video_id == "short7m"
    assert results[0].thumbnail_url == "https://static-cdn.jtvnw.net/thumb-640x360.jpg"
