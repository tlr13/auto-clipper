"""Unit tests for YouTube cookies normalization and Google Drive ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from auto_clipper.cookies import (
    clear_cookies,
    inspect_cookies_file,
    normalize_cookies_to_netscape,
    save_cookies,
)
from auto_clipper.gdrive import (
    extract_google_drive_file_id,
    ingest_google_drive,
    is_google_drive_url,
)


def test_cookies_normalize_netscape_and_json_roundtrip(tmp_path: Path) -> None:
    json_cookies = json.dumps(
        [
            {
                "domain": ".youtube.com",
                "name": "SID",
                "value": "abc123",
                "path": "/",
                "secure": True,
                "httpOnly": True,
                "expirationDate": 1893456000.5,
            },
            {
                "domain": ".youtube.com",
                "name": "PREF",
                "value": "f4=4000000",
                "path": "/",
                "secure": False,
            },
        ]
    )

    normalized, count = normalize_cookies_to_netscape(json_cookies)
    assert count == 2
    assert normalized.startswith("# Netscape HTTP Cookie File\n")
    assert "#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t1893456000\tSID\tabc123" in normalized

    cookie_file = tmp_path / "cookies.txt"
    saved_path, saved_count = save_cookies(normalized, cookie_file)
    assert saved_path == cookie_file
    assert saved_count == 2

    info = inspect_cookies_file(cookie_file)
    assert info["exists"] is True
    assert info["count"] == 2
    assert info["has_youtube_auth"] is True
    assert "youtube.com" in info["domains"]

    assert clear_cookies(cookie_file) is True
    assert inspect_cookies_file(cookie_file)["exists"] is False


def test_cookies_rejects_empty_or_invalid() -> None:
    with pytest.raises(ValueError):
        normalize_cookies_to_netscape("   ")
    with pytest.raises(ValueError):
        normalize_cookies_to_netscape("not a valid cookie line")


def test_gdrive_url_detection_and_id_extraction() -> None:
    fid = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    assert is_google_drive_url(f"https://drive.google.com/file/d/{fid}/view?usp=sharing")
    assert extract_google_drive_file_id(f"https://drive.google.com/file/d/{fid}/view") == fid
    assert extract_google_drive_file_id(f"https://drive.google.com/open?id={fid}") == fid
    assert (
        extract_google_drive_file_id(f"https://drive.google.com/uc?export=download&id={fid}")
        == fid
    )
    assert not is_google_drive_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")


def test_ingest_google_drive_reuses_cache_and_rejects_html_fallback(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fid = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    cached = tmp_path / f"gdrive_{fid}.mp4"
    cached.write_bytes(b"fake-mp4-video")

    monkeypatch.setattr("auto_clipper.gdrive.probe_video_duration", lambda *_a, **_kw: 45.0)
    src = ingest_google_drive(f"https://drive.google.com/file/d/{fid}/view", tmp_path)
    assert src.source_type == "gdrive"
    assert src.local_path == cached
    assert src.duration_seconds == 45.0

    # When not cached and HTTP fallback receives HTML login page, raise clear error
    fid2 = "2ZyXwVuTsRqPoNmLkJiHgFeDcBa987654"

    class FakeResp:
        headers = {"Content-Type": "text/html; charset=utf-8"}

        def raise_for_status(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "auto_clipper.gdrive.requests.Session",
        lambda: SimpleNamespace(get=lambda *_a, **_kw: FakeResp()),
    )
    import yt_dlp

    monkeypatch.setattr(
        yt_dlp,
        "YoutubeDL",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("yt-dlp failed")),
    )
    with pytest.raises(RuntimeError, match="HTML"):
        ingest_google_drive(f"https://drive.google.com/file/d/{fid2}/view", tmp_path)
