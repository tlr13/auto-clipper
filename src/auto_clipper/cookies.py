"""YouTube / yt-dlp cookies normalization (Netscape & JSON), persistence, and inspection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NETSCAPE_HEADER = "# Netscape HTTP Cookie File"
YOUTUBE_AUTH_COOKIE_NAMES = frozenset(
    {
        "SID",
        "HSID",
        "SSID",
        "APISID",
        "SAPISID",
        "__Secure-1PSID",
        "__Secure-3PSID",
        "LOGIN_INFO",
    }
)


def _format_netscape_line(
    *,
    domain: str,
    include_subdomains: bool,
    path: str,
    secure: bool,
    expires: int,
    name: str,
    value: str,
    http_only: bool = False,
) -> str:
    prefix = "#HttpOnly_" if http_only and not domain.startswith("#HttpOnly_") else ""
    dom = f"{prefix}{domain}"
    flag = "TRUE" if include_subdomains else "FALSE"
    sec = "TRUE" if secure else "FALSE"
    safe_val = value.replace("\r", "").replace("\n", "")
    return f"{dom}\t{flag}\t{path or '/'}\t{sec}\t{max(0, expires)}\t{name}\t{safe_val}"


def _convert_json_cookies(data: Any) -> list[str]:
    """Convert browser-extension JSON cookies list/object into Netscape lines."""
    items: Any = data
    if isinstance(data, dict):
        items = data.get("cookies") if isinstance(data.get("cookies"), list) else [data]
    if not isinstance(items, list):
        return []

    lines: list[str] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        domain = str(entry.get("domain") or "").strip()
        name = str(entry.get("name") or "").strip()
        if not domain or not name:
            continue
        value = str(entry.get("value") or "")
        path = str(entry.get("path") or "/").strip() or "/"
        secure = bool(entry.get("secure", False))
        http_only = bool(entry.get("httpOnly", False))
        raw_exp = entry.get("expirationDate", entry.get("expires", entry.get("expiry", 0)))
        try:
            expires = int(float(raw_exp)) if raw_exp not in (None, "", False) else 0
        except (TypeError, ValueError):
            expires = 0
        include_subdomains = domain.startswith(".")
        lines.append(
            _format_netscape_line(
                domain=domain,
                include_subdomains=include_subdomains,
                path=path,
                secure=secure,
                expires=expires,
                name=name,
                value=value,
                http_only=http_only,
            )
        )
    return lines


def normalize_cookies_to_netscape(raw_content: str) -> tuple[str, int]:
    """Normalize Netscape `.txt` or JSON browser cookies into valid Netscape format.

    Returns `(normalized_text, cookie_count)`. Raises `ValueError` if no valid rows exist.
    """
    text = raw_content.strip()
    if not text:
        raise ValueError("Cookies content is empty.")

    # Attempt JSON parsing first when input starts with `[` or `{`
    if text[0] in {"[", "{"}:
        try:
            parsed = json.loads(text)
            json_lines = _convert_json_cookies(parsed)
            if json_lines:
                return f"{NETSCAPE_HEADER}\n" + "\n".join(json_lines) + "\n", len(json_lines)
        except json.JSONDecodeError:
            pass

    valid_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        is_httponly = line.startswith("#HttpOnly_")
        if line.startswith("#") and not is_httponly:
            continue

        parts = line.split("\t")
        if len(parts) < 7:
            # Allow whitespace-separated rows when tabs were converted to spaces
            parts = line.split(None, 6)
        if len(parts) != 7:
            continue

        domain, flag, path, secure, expires, name, value = parts
        if not domain or not name:
            continue
        clean_flag = "TRUE" if flag.upper() == "TRUE" else "FALSE"
        clean_sec = "TRUE" if secure.upper() == "TRUE" else "FALSE"
        try:
            clean_exp = str(max(0, int(float(expires))))
        except ValueError:
            clean_exp = "0"
        valid_lines.append(
            f"{domain}\t{clean_flag}\t{path or '/'}\t{clean_sec}\t{clean_exp}\t{name}\t{value}"
        )

    if not valid_lines:
        raise ValueError(
            "No valid cookies found. Paste Netscape cookies.txt or JSON exported from "
            "a browser extension (e.g., Get cookies.txt LOCALLY or Cookie-Editor)."
        )

    normalized = f"{NETSCAPE_HEADER}\n" + "\n".join(valid_lines) + "\n"
    return normalized, len(valid_lines)


def save_cookies(raw_content: str, target_path: Path) -> tuple[Path, int]:
    """Validate, normalize, and save cookies to `target_path`."""
    normalized, count = normalize_cookies_to_netscape(raw_content)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(normalized, encoding="utf-8")
    return target_path, count


def clear_cookies(target_path: Path) -> bool:
    """Remove saved cookies file if present. Returns True if a file was deleted."""
    if target_path.is_file():
        target_path.unlink()
        return True
    return False


def inspect_cookies_file(target_path: Path) -> dict[str, Any]:
    """Inspect a saved Netscape cookies file without exposing cookie values."""
    if not target_path.is_file():
        return {"exists": False, "count": 0, "has_youtube_auth": False, "domains": []}

    count = 0
    has_yt_auth = False
    domains: set[str] = set()
    try:
        content = target_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {"exists": False, "count": 0, "has_youtube_auth": False, "domains": []}

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or (line.startswith("#") and not line.startswith("#HttpOnly_")):
            continue
        parts = line.split("\t")
        if len(parts) != 7:
            continue
        count += 1
        domain = parts[0].removeprefix("#HttpOnly_").lstrip(".").lower()
        name = parts[5]
        if domain:
            domains.add(domain)
        if (
            ("youtube.com" in domain or "google.com" in domain)
            and name in YOUTUBE_AUTH_COOKIE_NAMES
        ):
            has_yt_auth = True

    return {
        "exists": count > 0,
        "count": count,
        "has_youtube_auth": has_yt_auth,
        "domains": sorted(domains)[:8],
    }
