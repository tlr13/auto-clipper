# FFmpeg Recipes for Auto Clipper

## 1. Audio Extraction for Whisper (16 kHz Mono WAV)

Extract lightweight mono PCM audio before running `faster-whisper`:

```bash
ffmpeg -y -i input.mp4 -vn -acodec pcm_s16le -ar 16000 -ac 1 audio_16k.wav
```

## 2. Hybrid Two-Pass Fast + Frame-Accurate Cut

Pure input seeking (`-ss` before `-i`) is fast but snaps to keyframes (causing
1–3s drift or frozen opening frames). Pure output seeking (`-ss` after `-i`) is
frame-accurate but slow on 2-hour VODs.

**Best practice — Combined Two-Pass Seeking:**
- Coarse seek `lead_in = 3.0s` before `start_seconds` (`fast_seek = max(0, start - 3.0)`).
- Precise seek `fine_seek = start - fast_seek` *after* `-i`.
- Use `-t duration` after `-i` so clip length is exact.

```bash
ffmpeg -y \
  -ss <fast_seek> \
  -i input.mp4 \
  -ss <fine_seek> \
  -t <duration> \
  -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p \
  -af "loudnorm=I=-14:TP=-1.5:LRA=11" \
  -c:a aac -b:a 192k \
  -movflags +faststart \
  output_clip.mp4
```

### Why These Flags Matter
- `-pix_fmt yuv420p`: Guarantees compatibility across TikTok, Reels, YouTube Shorts, iOS, and Android.
- `loudnorm=I=-14:TP=-1.5:LRA=11`: Normalizes volume to `-14 LUFS`, the loudness standard used by YouTube Shorts, TikTok, and Instagram Reels.
- `-movflags +faststart`: Moves the MP4 `moov` atom to the beginning of the file for instant web preview and upload streaming.

## 3. Future Phase 2 — Vertical 9:16 Safe Zones

When adding 9:16 re-framing (`1080x1920`) and burned-in `.ass` subtitles:
- **Center fallback filter:** `scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920`
- **Safe zones for platform UI overlays:**
  - Keep **top 15%** clear (status bar / search / headers).
  - Keep **bottom 25%** clear (captions, audio badge, creator handle).
  - Keep **right 15%** clear in the lower half (like/comment/share buttons).
- Place kinetic karaoke captions in the lower-middle safe band (~60%–72% from top).
