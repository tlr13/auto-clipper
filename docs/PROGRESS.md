# Progress & Roadmap — Auto Clipper

Dokumen ini menjadi *source of truth* status project agar perpindahan sesi atau device bersama Antigravity selalu mulus.

## Status Saat Ini
- **Fase Aktif:** Phase 2 (NeonClipping-Inspired Speed, Viral Discovery, & 9:16 Studio) — **Selesai & Terverifikasi**
- **Langkah Berikutnya:** Uji coba memotong video nyata dari tab **Cari Video Viral** / **URL Video** di Streamlit (`http://localhost:8501`), atau tambah fitur lanjutan (local preference learning `feedback.jsonl`, auto-facecam YuNet ONNX, atau batch scheduler).

---

## Roadmap

### Phase 0 — Fondasi, Portabilitas, & Praktik Terbaik Auto-Clipping
- [x] Arsitektur Hybrid AI (Python + Streamlit + Whisper lokal + Gemini API + FFmpeg)
- [x] Struktur folder modular (`src/auto_clipper/`, `app/`, `tests/`, `docs/`, `data/`)
- [x] `pyproject.toml`, `.env.example`, `.gitignore`, `AGENTS.md`, `README.md`
- [x] Repositori Git & backup private GitHub (`tlr13/auto-clipper`)
- [x] Workspace skill `.agents/skills/auto-clipping-playbook/`

### Phase 1 — MVP End-to-End Pipeline
- [x] Install FFmpeg (`v9.1`), `.venv`, dan `pip install -e ".[dev]"`
- [x] `ingest.py` (`yt-dlp` YouTube + `heatmap` & `chapters` + local file & `ffprobe`)
- [x] `transcribe.py` (`faster-whisper` Silero VAD + `word_timestamps` + cache JSON)
- [x] `analyze.py` (Gemini Interactions API `gemini-4-hydrogen` + auto-retry & fallback `gemini-3.5-flash-lite` + structured JSON + sliding-window chunking)
- [x] `cutter.py` (hybrid two-pass accurate FFmpeg seeking + `-14 LUFS` loudnorm + `+faststart`)
- [x] `pipeline.py` & `app/ui.py` (manifest-first 2 tahap)

### Phase 2 — Speed Engine, Viral Discovery, & 9:16 Studio (Paket 1–3)
- [x] **Paket 1 — Speed & Smart Signals:**
  - Mode **Audio-First** (`ingest_youtube(..., audio_only=True)`) + **Partial HD Section Download** (`download_video_section` via `yt-dlp` `download_ranges`) saat render
  - Pengambil **YouTube Word-Timed Captions (`json3`) instan** (`captions_yt.py`) sebelum fallback ke `faster-whisper`
  - **Audio Excitement Detector** (`excitement.py`: loudness jump vs 2-minute baseline + 2–4 kHz raised-voice energy via `numpy`)
  - **Moment Mix Presets** (`Action / Streamer`, `Dialogue / Podcast`, `Balanced`) di `analyze.py` & UI
  - **Hardware FFmpeg Encoder Auto-Detect** (`encoders.py`: probe `h264_nvenc` / `h264_qsv` / `h264_amf` + safe fallback `libx264`)
- [x] **Paket 2 — Viral Video Auto-Discovery:**
  - Modul `discover.py` + tab **Cari Video Viral** di `app/ui.py` (preset Streamer Global seperti IShowSpeed/Kai Cenat/CaseOh, Streamer ID, Podcast ID/Global, dan custom query/channel URL dengan skor *Viral Velocity* `views/jam` + opsional cek heatmap)
- [x] **Paket 3 — Shorts / TikTok / Reels 9:16 Studio:**
  - Modul `styling.py` dengan layout `1080x1920` (**Blurred Fill** bebas artefak hijau via `gblur`, **Full Center Crop**, **Split Facecam + Gameplay** 6 posisi termasuk `mid_left`/`mid_right`)
  - **Opening Hook Banner** tersinkron `PTS=0` + **Word-by-Word Karaoke Subtitles (`.ass`)** dengan pemecahan tanda baca alami dan 4 tema (`Hormozi`, `MrBeast`, `Neon`, `Clean`)
  - **Generator Caption Siap Upload** (`social.py`): generate judul & deskripsi **YouTube Shorts**, **TikTok**, dan **IG/FB Reels** lengkap dengan tombol Copy 1-klik di UI, rantai auto-fallback 8 lapis model modern (`gemini-4-hydrogen` → `gemini-3.5-flash-lite` → `gemini-3.6-flash` → `gemini-3.5-flash` → `gemini-3.7-flash` → `gemini-3.8-flash` → `gemini-3.1-flash-lite` → `gemma-4-31b-it`), simpan parsial otomatis per batch, serta sinkronisasi `.caption.txt` di samping `.mp4`

### Phase 3 — Eksplorasi Masa Depan (Opsional)
- [ ] Local preference learning (`data/feedback.jsonl` rating 1–5 bintang untuk adaptasi bobot skor)
- [ ] Auto-detect kotak facecam dinamis (YuNet ONNX CPU ringan)
- [ ] Dukungan LLM lokal alternatif (Ollama) sebagai opsi tambahan selain Gemini

---

## Log Keputusan Teknis
- **2026-12-07:** Memilih Python 3.11+ dengan `src/` layout dan `Streamlit` sebagai Web UI lokal yang modular dan portabel.
- **2026-12-07:** Menggunakan `google-genai` (>= 3.5.0) Interactions API dengan `gemini-4-hydrogen` + retry otomatis & fallback `gemini-3.5-flash-lite` untuk mengatasi lonjakan trafik 503/429.
- **2026-12-07:** Mengadopsi ide terkuat dari `iamajmeena/neonclipping` ke arsitektur modular kita: Audio-First + partial video download, YouTube `json3` word-timed captions sebelum Whisper, Audio Excitement (loudness jump + 2–4 kHz), Moment Mix, GPU encoder auto-detect, serta render 9:16 + opening hook banner + word-by-word karaoke `.ass` (semuanya via `libass` agar bebas bug font path lintas OS).
