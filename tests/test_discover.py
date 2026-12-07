"""Tests for viral video auto-discovery and velocity scoring."""

import sys
import types
from datetime import UTC, datetime

from auto_clipper.discover import (
    DISCOVERY_PRESETS,
    compute_viral_metrics,
    discover_viral_videos,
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
