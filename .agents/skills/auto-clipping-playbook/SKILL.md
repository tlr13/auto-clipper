---
name: auto-clipping-playbook
description: >-
  Use this skill when implementing, optimizing, or debugging any stage of the
  Auto Clipper pipeline—including YouTube metadata/heatmap ingestion, Whisper
  VAD transcription, Gemini viral highlight selection, boundary snapping,
  manifest-first workflows, or frame-accurate FFmpeg clip rendering.
---

# Auto-Clipping Engineering Playbook

This skill encodes high-leverage practices proven across open-source and
production AI auto-clippers (*ClipsAI*, *AutoClip*, *WhisperX*, and
*yt-heatmap-clipper*), adapted specifically to Auto Clipper's hybrid Python +
local Whisper + Gemini API + FFmpeg stack.

## Core Principles

1. **Multi-Signal Highlight Discovery (Do Not Rely on Blind Text Alone)**
   - For YouTube inputs, always extract `heatmap` ("Most Replayed") and
     `chapters` via `yt-dlp`'s `info_dict`—no browser scraping needed.
   - Surface top heatmap peaks and chapter titles alongside the transcript when
     calling Gemini so editorial judgement combines real audience retention with
     semantic story quality.

2. **VAD-Filtered Word-Level Transcription (`faster-whisper`)**
   - Always enable `vad_filter=True` (Silero VAD) to skip dead air/music,
     speed up CPU/GPU inference, and prevent Whisper silent hallucinations.
   - Always enable `word_timestamps=True` and persist word timings in the
     cached transcript JSON (`data/transcripts/`). This enables exact word
     boundary snapping today and karaoke `.ass` captions later without
     re-transcribing.
   - Cache downloaded videos and transcripts by source ID/hash so prompt
     iterations never re-run slow stages.

3. **Manifest-First Two-Stage Pipeline**
   - Strictly separate **Stage 1: Discover** (`ingest -> transcribe -> analyze -> postprocess -> save ClipManifest JSON`) from **Stage 2: Render** (`cut_clips` on approved clips).
   - Never burn CPU rendering all clips blindly before persisting a reviewable
     manifest in `data/manifests/`.

4. **Long-Video Chunking + Multi-Criteria Scoring**
   - For videos longer than ~20 minutes, split the transcript into overlapping
     sliding windows (`15m` window, `2m` overlap) to prevent LLM context
     degradation ("lost in the middle").
   - Score candidates across multiple axes (`hook_score`, `retention_score`,
     `completeness_score`) rather than a single vague score. See
     [references/highlight-prompting.md](./references/highlight-prompting.md).

5. **Deterministic Post-Processing Before Cutting**
   - Never trust raw LLM timestamps blindly. Always run:
     1. **Boundary Snapping:** Snap `start_seconds` / `end_seconds` to the
        nearest transcript word or sentence boundary (`postprocess.snap_and_pad_clip`).
     2. **Padding:** Apply a `0.3s–0.5s` start/end breath buffer clamped to
        `[0, video_duration]` so speech is never clipped mid-syllable.
     3. **Overlap Deduplication & Duration Filtering:** Drop heavily overlapping
        duplicates (keeping the higher-scored clip) and enforce target duration
        bounds.

6. **Frame-Accurate Fast FFmpeg Cutting & Audio Normalization**
   - Never use raw `-c copy` for short-form hooks (keyframe snapping causes
     frozen opening frames and broken hook timing).
   - Use **hybrid two-pass seeking** (coarse `-ss` before `-i`, exact `-ss`
     after `-i`), EBU R128 `-14 LUFS` loudness normalization (`loudnorm`), and
     `-movflags +faststart`. See
     [references/ffmpeg-recipes.md](./references/ffmpeg-recipes.md).

7. **Transformative Editorial Mode (Instagram Reels Originality)**
   - Superficial tweaks (mirroring, slight speed shifts, static borders, or
     auto-captions alone) fail Instagram's *Unoriginal content* checks.
   - Apply **Meaningful Enhancement** via `src/auto_clipper/editorial.py`:
     manifest-first "Invisible Host" commentary + Gemini 3.8 TTS (`v1beta`) or
     custom voiceover, non-linear **Cold-Open Climax Teaser** with auto-ducked
     source audio (~16%), dynamic punch-in zoom (`setsar=1`), animated progress
     bar, and editorial context badge. See
     [references/transformative-editing.md](./references/transformative-editing.md).

8. **Production Craft, Micro-Pacing, Color & Audio QC (`video-use` Hard Rules)**
   - **30ms Audio Micro-Fades (`afade`):** Always apply 30ms fade-in/out on every
     cut and jump-cut segment so audio boundaries never click or pop.
   - **Auto HDR → SDR Tone Mapping & Bounded Color Grade (`grade.py`):** Probe
     `color_transfer` (`smpte2084` / `arib-std-b67`) and convert HDR clips via
     `zscale + tonemap=hable` before Rec.709 grading; clamp data-driven
     `signalstats` corrections to ±8% contrast / ±10% gamma / ±6% saturation so
     skin tones stay natural. Always escape Windows paths in `metadata=print`.
   - **Tight Dead-Air Jump-Cuts + Output-Timeline Remapping (`pacing.py`):**
     Cut internal pauses (≥ threshold) and isolated hesitation fillers only at
     word boundaries (with 30–200ms padding), and **always** remap surviving
     `WordTimestamp` coordinates onto the shortened output timeline before
     generating `.ass` karaoke subtitles.
   - **Anti-Flash Subtitle Chunking (`styling.py`):** Avoid `< 0.35s` subliminal
     subtitle flashes by absorbing +1 tightly spoken word when within pixel width.
   - **Two-Pass Linear Loudnorm & Visual Filmstrip QC (`qc.py`):** Offer
     2-pass `linear=true` `-14 LUFS` / `-1.0 dBTP` mastering (`-c:v copy`) plus
     on-demand Filmstrip + 16 kHz RMS Waveform + silence-gap QC PNG inspection.

## Verification Checklist After Pipeline Changes

1. Run `python -m compileall -q src app tests` to catch syntax errors.
2. Run `pytest` (especially `tests/test_postprocess.py` and `tests/test_cutter.py`)
   to verify snapping, deduplication, chunking, and FFmpeg command generation.
3. For real video tests, inspect the first 1 second of rendered clips to confirm
   no frozen frames, no clipped starting syllable, and clean audio volume.
