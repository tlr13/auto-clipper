"""Portable application configuration resolved relative to the project root."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - allows running config checks before deps install
    load_dotenv = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_binary(binary_name: str) -> str | None:
    """Resolve an executable in PATH, as a direct path, or via live Windows registry PATH."""
    found = shutil.which(binary_name)
    if found:
        return found

    candidate = Path(binary_name)
    if candidate.is_file():
        return str(candidate)

    # On Windows, freshly winget-installed tools update User/Machine PATH in the
    # registry before already-running terminals inherit the new PATH.
    if os.name == "nt":
        import winreg

        registry_paths: list[str] = []
        for root, subkey in (
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
        ):
            try:
                with winreg.OpenKey(root, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "Path")
                    if isinstance(val, str) and val:
                        registry_paths.append(val)
            except OSError:
                continue

        if registry_paths:
            merged_path = os.pathsep.join(registry_paths)
            resolved = shutil.which(binary_name, path=merged_path)
            if resolved:
                return resolved

    return None


def ensure_binary_dir_in_path(binary_name: str) -> str | None:
    """Resolve binary and prepend its directory to `os.environ['PATH']` for child tools (yt-dlp)."""
    resolved = resolve_binary(binary_name)
    if not resolved:
        return None
    bin_dir = str(Path(resolved).parent)
    current_path = os.environ.get("PATH", "")
    path_parts = [p.lower() for p in current_path.split(os.pathsep) if p]
    if bin_dir.lower() not in path_parts:
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current_path}" if current_path else bin_dir
    return resolved


def resolve_ytdlp_js_opts() -> dict[str, Any]:
    """Return `yt-dlp` JS runtime opts (deno/node/bun/quickjs) for YouTube EJS challenges."""
    runtimes: dict[str, dict[str, str]] = {}
    for runtime in ("deno", "node", "bun", "quickjs"):
        binary = resolve_binary(runtime)
        if binary:
            runtimes[runtime] = {"path": binary}
    if not runtimes:
        return {}
    return {
        "js_runtimes": runtimes,
        "remote_components": ["ejs:github"],
    }


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables and `.env`."""

    project_root: Path
    data_dir: Path
    inputs_dir: Path
    transcripts_dir: Path
    manifests_dir: Path
    outputs_dir: Path
    temp_dir: Path
    gemini_api_key: str
    gemini_model: str
    gemini_fallback_model: str
    audio_first_youtube: bool
    prefer_youtube_captions: bool
    enable_audio_excitement: bool
    default_moment_mix: str
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    whisper_vad_filter: bool
    whisper_word_timestamps: bool
    ffmpeg_bin: str
    use_hardware_encoder: bool
    audio_loudnorm: bool
    default_min_clip_seconds: int
    default_max_clip_seconds: int
    default_max_clips: int
    clip_pad_start_seconds: float
    clip_pad_end_seconds: float
    transcript_chunk_minutes: float
    transcript_chunk_overlap_minutes: float
    # Phase 3: Multi-provider AI, refinement, face-tracking, cookies, and bundled assets
    assets_dir: Path = PROJECT_ROOT / "assets"
    fonts_dir: Path = PROJECT_ROOT / "assets" / "fonts"
    models_dir: Path = PROJECT_ROOT / "assets" / "models"
    audio_dir: Path = PROJECT_ROOT / "assets" / "audio"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    profiles_dir: Path = PROJECT_ROOT / "data" / "profiles"
    cookies_path: Path = PROJECT_ROOT / "data" / "cookies.txt"
    studio_defaults_path: Path = PROJECT_ROOT / "data" / "studio_defaults.json"
    llm_provider: str = "gemini"
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = ""
    groq_api_key: str = ""
    groq_whisper_model: str = "whisper-large-v3-turbo"
    enable_multi_pass_refinement: bool = True
    enable_audio_pause_snap: bool = True
    enable_face_tracking: bool = True
    safe_social_captions: bool = True
    gemini_tts_model: str = "gemini-3.8-flash-tts"
    gemini_tts_fallback_model: str = "gemini-3.8-flash-lite-tts"

    @classmethod
    def load(cls, env_file: Path | None = None) -> Settings:
        """Load settings from `.env` (if present) and environment variables."""
        target_env = env_file or (PROJECT_ROOT / ".env")
        if load_dotenv is not None and target_env.exists():
            load_dotenv(target_env, override=False)

        data_dir = PROJECT_ROOT / "data"
        assets_dir = PROJECT_ROOT / "assets"

        raw_cookies = os.getenv("YOUTUBE_COOKIES_FILE", "").strip()
        if raw_cookies:
            cand_cookies = Path(raw_cookies)
            cookies_path = (
                cand_cookies if cand_cookies.is_absolute() else (PROJECT_ROOT / cand_cookies)
            )
        else:
            cookies_path = data_dir / "cookies.txt"

        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        if provider not in {"gemini", "openrouter", "openai_compatible", "ollama"}:
            provider = "gemini"

        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not openai_key and provider == "openrouter":
            openai_key = os.getenv("OPENROUTER_API_KEY", "").strip()

        default_base_url = ""
        if provider == "openrouter":
            default_base_url = "https://openrouter.ai/api/v1"
        elif provider == "ollama":
            default_base_url = "http://localhost:11434/v1"
        elif provider == "openai_compatible":
            default_base_url = "https://api.openai.com/v1"

        return cls(
            project_root=PROJECT_ROOT,
            data_dir=data_dir,
            inputs_dir=data_dir / "inputs",
            transcripts_dir=data_dir / "transcripts",
            manifests_dir=data_dir / "manifests",
            outputs_dir=data_dir / "outputs",
            temp_dir=data_dir / "temp",
            assets_dir=assets_dir,
            fonts_dir=assets_dir / "fonts",
            models_dir=assets_dir / "models",
            audio_dir=assets_dir / "audio",
            uploads_dir=data_dir / "uploads",
            profiles_dir=data_dir / "profiles",
            cookies_path=cookies_path,
            studio_defaults_path=data_dir / "studio_defaults.json",
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip(),
            gemini_fallback_model=os.getenv(
                "GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"
            ).strip(),
            gemini_tts_model=os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip(),
            gemini_tts_fallback_model=os.getenv(
                "GEMINI_TTS_FALLBACK_MODEL", "gemini-3.8-flash-lite-tts"
            ).strip(),
            llm_provider=provider,
            openai_api_key=openai_key,
            openai_base_url=os.getenv("OPENAI_BASE_URL", default_base_url).strip(),
            openai_model=os.getenv("OPENAI_MODEL", "").strip(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_whisper_model=os.getenv(
                "GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"
            ).strip()
            or "whisper-large-v3-turbo",
            enable_multi_pass_refinement=_env_bool("ENABLE_MULTI_PASS_REFINEMENT", True),
            enable_audio_pause_snap=_env_bool("ENABLE_AUDIO_PAUSE_SNAP", True),
            enable_face_tracking=_env_bool("ENABLE_FACE_TRACKING", True),
            safe_social_captions=_env_bool("SAFE_SOCIAL_CAPTIONS", True),
            audio_first_youtube=_env_bool("AUDIO_FIRST_YOUTUBE", True),
            prefer_youtube_captions=_env_bool("PREFER_YOUTUBE_CAPTIONS", True),
            enable_audio_excitement=_env_bool("ENABLE_AUDIO_EXCITEMENT", True),
            default_moment_mix=os.getenv("DEFAULT_MOMENT_MIX", "balanced").strip().lower(),
            whisper_model=os.getenv("WHISPER_MODEL", "small").strip(),
            whisper_device=os.getenv("WHISPER_DEVICE", "auto").strip(),
            whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip(),
            whisper_vad_filter=_env_bool("WHISPER_VAD_FILTER", True),
            whisper_word_timestamps=_env_bool("WHISPER_WORD_TIMESTAMPS", True),
            ffmpeg_bin=os.getenv("FFMPEG_BIN", "ffmpeg").strip(),
            use_hardware_encoder=_env_bool("USE_HARDWARE_ENCODER", True),
            audio_loudnorm=_env_bool("AUDIO_LOUDNORM", True),
            default_min_clip_seconds=int(os.getenv("DEFAULT_MIN_CLIP_SECONDS", "15")),
            default_max_clip_seconds=int(os.getenv("DEFAULT_MAX_CLIP_SECONDS", "60")),
            default_max_clips=int(os.getenv("DEFAULT_MAX_CLIPS", "5")),
            clip_pad_start_seconds=float(os.getenv("CLIP_PAD_START_SECONDS", "0.35")),
            clip_pad_end_seconds=float(os.getenv("CLIP_PAD_END_SECONDS", "0.45")),
            transcript_chunk_minutes=float(os.getenv("TRANSCRIPT_CHUNK_MINUTES", "45.0")),
            transcript_chunk_overlap_minutes=float(
                os.getenv("TRANSCRIPT_CHUNK_OVERLAP_MINUTES", "3.0")
            ),
        )

    def resolve_ffmpeg_bin(self) -> str | None:
        """Return resolved FFmpeg executable path (and ensure its dir is in PATH), else None."""
        return ensure_binary_dir_in_path(self.ffmpeg_bin)

    def resolve_ffprobe_bin(self) -> str | None:
        """Return resolved FFprobe executable path if installed, else None."""
        resolved_ffmpeg = self.resolve_ffmpeg_bin()
        if resolved_ffmpeg:
            ffmpeg_path = Path(resolved_ffmpeg)
            probe_name = "ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe"
            sibling = ffmpeg_path.with_name(probe_name)
            if sibling.is_file():
                return str(sibling)
        return resolve_binary("ffprobe")

    def resolve_cookies_file(self) -> Path | None:
        """Return active Netscape cookies file path if present and non-empty."""
        if self.cookies_path.is_file() and self.cookies_path.stat().st_size > 0:
            return self.cookies_path
        return None

    def resolve_yunet_model(self) -> Path | None:
        """Return bundled YuNet ONNX face detection model path if present."""
        candidate = self.models_dir / "face_detection_yunet.onnx"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        return None

    def resolve_fonts_dir(self) -> Path | None:
        """Return bundled studio fonts directory if it contains at least one TTF/OTF font."""
        if self.fonts_dir.is_dir() and any(
            p.suffix.lower() in {".ttf", ".otf"} for p in self.fonts_dir.iterdir()
        ):
            return self.fonts_dir
        return None

    def is_llm_configured(self) -> bool:
        """Return True when the active LLM provider has sufficient credentials/config to run."""
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key and self.gemini_api_key != "your_gemini_api_key_here")
        if self.llm_provider == "ollama":
            return True
        return bool(
            self.openai_api_key
            and self.openai_api_key not in {"your_api_key_here", "your_openrouter_key_here"}
        )

    def ensure_directories(self) -> None:
        """Create required working data directories if they do not exist."""
        for directory in (
            self.inputs_dir,
            self.transcripts_dir,
            self.manifests_dir,
            self.outputs_dir,
            self.temp_dir,
            self.uploads_dir,
            self.profiles_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def check_environment(self) -> dict[str, bool]:
        """Return readiness status for external tools, models, cookies, and credentials."""
        ffmpeg_found = self.resolve_ffmpeg_bin() is not None
        has_gemini_key = bool(
            self.gemini_api_key and self.gemini_api_key != "your_gemini_api_key_here"
        )
        return {
            "ffmpeg_available": ffmpeg_found,
            "gemini_api_key_configured": has_gemini_key,
            "llm_ready": self.is_llm_configured(),
            "cookies_configured": self.resolve_cookies_file() is not None,
            "yunet_available": self.resolve_yunet_model() is not None,
            "fonts_available": self.resolve_fonts_dir() is not None,
            "data_dirs_exist": all(
                d.exists()
                for d in (
                    self.inputs_dir,
                    self.transcripts_dir,
                    self.manifests_dir,
                    self.outputs_dir,
                    self.temp_dir,
                )
            ),
        }
