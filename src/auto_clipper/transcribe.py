"""Local speech-to-text transcription using `faster-whisper`."""

from __future__ import annotations

from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.models import Transcript


def transcribe_video(video_path: Path, settings: Settings) -> Transcript:
    """Transcribe a video/audio file locally into timestamped segments.

    Planned for Phase 1 implementation using `faster-whisper`.
    """
    raise NotImplementedError("Local Whisper transcription is planned for Phase 1.")
