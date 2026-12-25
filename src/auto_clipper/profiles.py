"""Named Studio Settings Profiles with JSON persistence and import/export."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from auto_clipper.cutter import sanitize_filename
from auto_clipper.models import RenderOptions


class StudioProfile(BaseModel):
    """Saved reusable preset of `RenderOptions` for a specific channel or video format."""

    name: str
    options: RenderOptions


def _profile_path(name: str, profiles_dir: Path) -> Path:
    slug = sanitize_filename(name, max_length=40) or "profile"
    return profiles_dir / f"{slug}.profile.json"


def list_profiles(profiles_dir: Path) -> list[tuple[str, Path]]:
    """Return `[(display_name, path), ...]` sorted alphabetically."""
    if not profiles_dir.is_dir():
        return []
    items: list[tuple[str, Path]] = []
    for path in sorted(profiles_dir.glob("*.profile.json")):
        try:
            prof = load_profile(path)
            items.append((prof.name, path))
        except Exception:
            continue
    return sorted(items, key=lambda pair: pair[0].lower())


def save_profile(name: str, options: RenderOptions, profiles_dir: Path) -> Path:
    """Persist a named `StudioProfile` JSON inside `profiles_dir`."""
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ValueError("Nama profil tidak boleh kosong.")
    profiles_dir.mkdir(parents=True, exist_ok=True)
    # Clear transient missing upload paths so profiles stay portable
    portable_opts = options.model_copy(
        update={
            "watermark_image_path": (
                options.watermark_image_path
                if (options.watermark_image_path and options.watermark_image_path.is_file())
                else None
            ),
            "voiceover_custom_path": (
                options.voiceover_custom_path
                if (options.voiceover_custom_path and options.voiceover_custom_path.is_file())
                else None
            ),
        }
    )
    profile = StudioProfile(name=cleaned_name, options=portable_opts)
    target = _profile_path(cleaned_name, profiles_dir)
    target.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return target


def load_profile(profile_path: Path) -> StudioProfile:
    """Load a `StudioProfile` from disk."""
    return StudioProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))


def delete_profile(profile_path: Path) -> bool:
    """Delete a saved profile file if it exists."""
    if profile_path.is_file():
        profile_path.unlink()
        return True
    return False


def export_profile_json(profile: StudioProfile) -> str:
    """Serialize a `StudioProfile` to formatted JSON for sharing or backup."""
    return profile.model_dump_json(indent=2)


def import_profile_json(raw_json: str, profiles_dir: Path) -> tuple[StudioProfile, Path]:
    """Validate and save an imported `StudioProfile` JSON string."""
    profile = StudioProfile.model_validate_json(raw_json)
    saved_path = save_profile(profile.name, profile.options, profiles_dir)
    return profile, saved_path
