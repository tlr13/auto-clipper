"""Tests for YouTube metadata/heatmap parsing and local file ingestion."""

from pathlib import Path

from auto_clipper.ingest import (
    ingest_local_file,
    ingest_youtube,
    parse_chapters,
    parse_heatmap,
    save_uploaded_bytes,
)


def test_parse_chapters_and_heatmap_handle_valid_and_clamped_values() -> None:
    chapters = parse_chapters(
        [
            {"start_time": 0, "end_time": 60, "title": "Intro"},
            {"start_time": 60, "end_time": 180, "title": ""},  # skipped
        ]
    )
    assert len(chapters) == 1
    assert chapters[0].title == "Intro"

    heatmap = parse_heatmap(
        [
            {"start_time": 10, "end_time": 20, "value": 1.4},
            {"start_time": 20, "end_time": 30, "value": -0.2},
        ]
    )
    assert len(heatmap) == 2
    assert heatmap[0].value == 1.0
    assert heatmap[1].value == 0.0


def test_ingest_local_file_and_save_uploaded_bytes(tmp_path: Path) -> None:
    src_file = tmp_path / "sample.mp4"
    src_file.write_bytes(b"fake-video-bytes")
    out_dir = tmp_path / "inputs"

    source = ingest_local_file(src_file, out_dir, ffprobe_bin="nonexistent_ffprobe")
    assert source.source_type == "local"
    assert source.local_path == out_dir / "sample.mp4"
    assert source.local_path.read_bytes() == b"fake-video-bytes"

    uploaded = save_uploaded_bytes(
        "upload_demo.mp4",
        b"uploaded-bytes",
        out_dir,
        ffprobe_bin="nonexistent_ffprobe",
    )
    assert uploaded.local_path == out_dir / "upload_demo.mp4"
    assert uploaded.title == "upload_demo"


def test_ingest_youtube_uses_cache_and_parses_heatmap(monkeypatch, tmp_path: Path) -> None:
    out_dir = tmp_path / "inputs"
    out_dir.mkdir()
    cached = out_dir / "abc123.mp4"
    cached.write_bytes(b"cached-mp4")

    extract_calls: list[bool] = []

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            extract_calls.append(download)
            return {
                "id": "abc123",
                "title": "Podcast Episode 1",
                "duration": 600,
                "chapters": [{"start_time": 0, "end_time": 300, "title": "Main Topic"}],
                "heatmap": [{"start_time": 120, "end_time": 135, "value": 0.95}],
            }

    import sys
    import types

    fake_mod = types.SimpleNamespace(YoutubeDL=FakeYoutubeDL)
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_mod)

    source = ingest_youtube("https://youtube.com/watch?v=abc123", out_dir)
    assert extract_calls == [False]  # Skipped download because cached file exists
    assert source.local_path == cached
    assert source.title == "Podcast Episode 1"
    assert len(source.chapters) == 1
    assert len(source.heatmap) == 1
    assert source.heatmap[0].value == 0.95
    assert source.is_audio_only is False


def test_ingest_youtube_audio_only_uses_audio_cache(monkeypatch, tmp_path: Path) -> None:
    out_dir = tmp_path / "inputs"
    out_dir.mkdir()
    cached_audio = out_dir / "stream99_audio.m4a"
    cached_audio.write_bytes(b"cached-m4a")

    extract_calls: list[bool] = []

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            extract_calls.append(download)
            return {
                "id": "stream99",
                "title": "IShowSpeed Live Stream",
                "duration": 5400,
            }

    import sys
    import types

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYoutubeDL))

    source = ingest_youtube(
        "https://youtube.com/watch?v=stream99",
        out_dir,
        audio_only=True,
    )
    assert extract_calls == [False]
    assert source.local_path == cached_audio
    assert source.is_audio_only is True


def test_resolve_ytdlp_js_opts_detects_installed_runtime(monkeypatch) -> None:
    from auto_clipper.config import resolve_ytdlp_js_opts

    monkeypatch.setattr(
        "auto_clipper.config.resolve_binary",
        lambda name: "/usr/bin/node" if name == "node" else None,
    )
    opts = resolve_ytdlp_js_opts()
    assert opts["js_runtimes"] == {"node": {"path": "/usr/bin/node"}}
    assert "ejs:github" in opts["remote_components"]


def test_ingest_youtube_audio_only_retries_on_403_and_falls_back_to_hls(
    monkeypatch,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "inputs"
    out_dir.mkdir()
    download_attempts: list[dict] = []

    class FlakyAudioYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            if not download:
                return {"id": "vid403", "title": "Anti-403 Stream", "duration": 900}
            download_attempts.append(self.opts)
            if len(download_attempts) == 1:
                (out_dir / "vid403_audio.m4a.part").write_bytes(b"partial")
                raise RuntimeError(
                    "ERROR: unable to download video data: HTTP Error 403: Forbidden"
                )
            # Strategy 2 succeeds with HLS audio saved as `.mp4`
            out_file = out_dir / "vid403_audio.mp4"
            out_file.write_bytes(b"hls-audio-bytes")
            return {"id": "vid403", "ext": "mp4"}

        def prepare_filename(self, _info):
            return str(out_dir / "vid403_audio.mp4")

    import sys
    import types

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FlakyAudioYDL))

    src = ingest_youtube(
        "https://www.youtube.com/watch?v=vid403",
        out_dir,
        audio_only=True,
    )
    assert len(download_attempts) == 2
    assert src.local_path == out_dir / "vid403_audio.mp4"
    assert src.is_audio_only is True
    assert not (out_dir / "vid403_audio.m4a.part").exists()


def test_ingest_youtube_extracts_channel_name_and_uploader_id_fallback(
    monkeypatch,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "inputs"
    out_dir.mkdir()
    (out_dir / "ch1.mp4").write_bytes(b"cached")
    (out_dir / "ch2.mp4").write_bytes(b"cached")

    payloads = {
        "ch1": {"id": "ch1", "title": "GTA 6 Live", "channel": "Windah Basudara", "duration": 600},
        "ch2": {"id": "ch2", "title": "Roblox AI", "uploader_id": "@xQcOW", "duration": 400},
    }

    class MetaYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            key = "ch1" if "ch1" in url else "ch2"
            return payloads[key]

    import sys
    import types

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=MetaYDL))

    src1 = ingest_youtube("https://youtube.com/watch?v=ch1", out_dir)
    assert src1.channel_name == "Windah Basudara"

    src2 = ingest_youtube("https://youtube.com/watch?v=ch2", out_dir)
    assert src2.channel_name == "xQcOW"

