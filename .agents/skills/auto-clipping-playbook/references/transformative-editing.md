# Transformative Editorial Editing & Platform Originality Playbook

Use this reference when implementing, tuning, or debugging **Transformative Editorial Mode**
(`src/auto_clipper/editorial.py`, `src/auto_clipper/styling.py`, `src/auto_clipper/pipeline.py`)
for Instagram Reels, TikTok, and YouTube Shorts originality compliance.

## 1. Platform Originality Rules (Instagram / Meta)

Instagram evaluates recommendation eligibility across a **rolling 30-day window**. When a
majority of posts are classified as *Unoriginal content*, the entire account loses non-follower
recommendation reach (Explore, Reels tab, Feed recommendations).

### What Fails the Originality Test (Never Rely on These)
- Direct reposts or single-take chronological cuts of popular streams/podcasts (even with caption credit).
- Superficial visual tweaks alone: mirroring/flipping, slight speed changes (1.02x), static solid borders,
  blurred pillarbox bars (`vertical_blur`), watermarks alone, or auto-generated subtitles alone.
- Third-party platform watermarks (e.g., TikTok/CapCut logos).

### What Qualifies as "Meaningful Enhancement"
Apply Instagram's **Substantive Test**: *If someone removed your edits, voiceover, and editorial
layers, would the video still look almost identical to the source?* If yes, add deeper editorial value:

1. **Original Voiceover / "Invisible Host" Commentary (`editorial.py`):**
   - Add a 2.5–4.5s spoken framing intro (and optional closing question) that gives context, tension,
     or an analytical angle — **never** merely read the first spoken sentence of the clip verbatim.
   - Supported via **Gemini 3.8 TTS** (`gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts` on
     `v1beta` Interactions API with `speech_metadata` vocal style) or user-recorded custom audio.
2. **Non-Linear Sequencing (`editorial_intro_mode="cold_open"`):**
   - Automatically select a high-tension climax teaser window (`select_teaser_window` anchored to
     `excitement_peaks` or `heatmap` peaks after the first 25% of the clip), duck source audio to
     ~16%, play narrator commentary + commentary captions over `[0, teaser_dur]`, then cut cleanly
     into the main clip (`Karaoke` + `TranslationEn` shifted by `+teaser_dur`).
3. **Dynamic Visual Pacing (`enable_dynamic_zoom` + YuNet Face-Tracking):**
   - Avoid static 45-second crops. Combine YuNet active-speaker crop tracking with periodic punch-in
     zoom framing pulses (`1.00x <-> 1.08x` every `3.5–5s`, always followed by `setsar=1`).
4. **Editorial Context Graphics (`show_editorial_badge` + `show_progress_bar` + Pill Hook):**
   - Layer a crisp top-left editorial label (e.g., `STREAM BREAKDOWN`, `ANALISIS KLIP`), rounded
     Reels/TikTok pill hook banner, and animated retention progress bar (`color` + `overlay` sliding
     left-to-right).
5. **Clean Dual-Layer Audio Production & Platform-Safe Copy:**
   - Always normalize sample rates/channels (`aformat=sample_rates=48000:channel_layouts=stereo`)
     before mixing 24 kHz mono TTS WAV with 44.1/48 kHz stereo source audio, then master at `-14 LUFS`.
   - Keep narrator scripts, titles, hooks, and captions 100% platform-safe via
     `sanitize_platform_safe_text` (`SAFE_SOCIAL_CAPTIONS=true`).

## 2. Technical Invariants (FFmpeg & Manifest-First)

- **Manifest-First Commentary:** Always store generated `EditorialCommentary` on
  `ClipCandidate.editorial_commentary` so users can review and customize narration text before render.
- **Always normalize SAR (`setsar=1`) before `concat`:** Zooming with `scale` can change sample aspect
  ratio by fractional amounts and cause `concat` to fail if `setsar=1` is omitted.
- **Pass `output_duration_override` for Cold-Open:** `cutter.py` places `-t` on output; when
  `cold_open` prepends `teaser_dur`, pass `plan.output_duration_seconds = teaser_dur + clip_dur` so
  the end of the main clip is never truncated.
- **Burn ASS AFTER `concat` & `dynamic_zoom`:** Never burn subtitles before zoom/cold-open; keep
  subtitles razor-sharp, un-zoomed, and shifted cleanly by `+teaser_dur`.
