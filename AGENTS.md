# Auto Clipper — Antigravity Project Context & Rules

This file is automatically read by Antigravity whenever this workspace is opened on any device.

## 1. Project Overview
**Auto Clipper** is a local-first, hybrid AI video clipping application built around a **manifest-first two-stage pipeline**:
- **Inputs:** YouTube URLs (`yt-dlp` including native `heatmap` Most Replayed & `chapters`) and local video files.
- **Transcription (Local):** `faster-whisper` with Silero VAD (`vad_filter=True`) and `word_timestamps=True`, cached to JSON.
- **Highlight / Clip Selection (Cloud AI):** Google Gemini API analyzing chunked timestamped transcripts + YouTube heatmap/chapters using a multi-criteria viral scoring rubric (`hook`, `retention`, `completeness`).
- **Deterministic Post-Processing:** Word/segment boundary snapping, start/end breath padding, and temporal IoU overlap deduplication (`src/auto_clipper/postprocess.py`).
- **Video Cutting (Local):** `FFmpeg` using hybrid two-pass fast + frame-accurate seeking, `-14 LUFS` EBU R128 loudness normalization, and `+faststart` (`src/auto_clipper/cutter.py`).
- **UI:** Local Python web UI using `Streamlit` (`app/ui.py`), keeping all core business logic decoupled inside `src/auto_clipper/`.

## 2. Workspace Skills & Session Handoff
When resuming work in a new conversation or on a new machine:
1. Read `docs/PROGRESS.md` first to see the current phase, completed milestones, and next tasks.
2. Read `docs/ARCHITECTURE.md` for module boundaries before making structural changes.
3. Activate and follow the workspace skill `.agents/skills/auto-clipping-playbook/SKILL.md` whenever working on ingestion, transcription, highlight prompting, post-processing, or FFmpeg rendering.
4. Update `docs/PROGRESS.md` whenever a milestone is completed or a major design decision changes.

## 3. Coding & Portability Rules
- **No hardcoded paths:** Never hardcode drive letters, user directories, or absolute paths (e.g., `D:\...`, `C:\Users\...`). Always resolve paths relative to `PROJECT_ROOT` via `auto_clipper.config.Settings`.
- **Cross-platform safe:** Use `pathlib.Path` and `subprocess.run([...])` with argument lists (never shell string interpolation) so code runs cleanly on Windows, macOS, and Linux.
- **Keep core decoupled from UI:** Put all video, AI, and file logic in `src/auto_clipper/`. Keep `app/ui.py` strictly as a thin presentation layer.
- **Manifest-first rule:** Never couple editorial AI selection directly to irreversible rendering without saving a reviewable `ClipManifest` JSON in `data/manifests/`.
- **Secrets & large files:** Never commit `.env`, API keys, virtual environments, model weights, or media files (`.mp4`, `.wav`, etc.). Always keep `.env.example` synchronized when adding new environment variables.
- **Testing & linting:** Add unit tests under `tests/` for core logic, and keep code compliant with `ruff` and `pytest`.

## 4. Gemini API Rules
- Always use the official Python SDK **`google-genai` (>= 3.5.0)** (`from google import genai`). Never use the deprecated `google-generativeai` package.
- Always use the **Interactions API** (`client.interactions.create(...)`).
- Default model is **`gemini-4-hydrogen`** (configured via `GEMINI_MODEL` in `.env`). Never use deprecated `gemini-1.5-*`, `gemini-2.0-*`, or `gemini-2.5-*` models.
- Use structured JSON output via `response_format` aligned with Pydantic schemas in `src/auto_clipper/models.py`.
