# Progress & Roadmap — Auto Clipper

Dokumen ini menjadi *source of truth* status project agar perpindahan sesi atau device bersama Antigravity selalu mulus.

## Status Saat Ini
- **Fase Aktif:** Phase 3 (Studio Pro — Adopsi Seluruh Kelebihan `cheat-clip-pro` dalam Stack 100% Python) — **Selesai & Terverifikasi**
- **Langkah Berikutnya:** Jalankan Web UI (`.\.venv\Scripts\streamlit.exe run app/ui.py`) untuk uji coba render nyata dengan Dynamic Face-Tracking (YuNet ONNX), 2-Pass AI Refinement, Watermark, BGM/SFX, dan Batch `.ZIP`, atau lanjut ke eksplorasi *local preference learning* (`data/feedback.jsonl`).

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
- [x] **Paket 1 — Speed & Smart Signals:** Audio-First + Partial HD Download, YouTube `json3` word-timed captions instan, Audio Excitement Detector (`excitement.py`), Moment Mix Presets, Hardware FFmpeg Encoder Auto-Detect (`encoders.py`).
- [x] **Paket 2 — Viral Video Auto-Discovery:** `discover.py` + tab **Cari Video Viral** dengan skor *Viral Velocity* (`views/jam`) & cek heatmap.
- [x] **Paket 3 — Shorts / TikTok / Reels 9:16 Studio:** `styling.py` (`vertical_blur`, `vertical_crop`, `vertical_split`), Opening Hook Banner, Karaoke `.ass`, dan Generator Caption Siap Upload (`social.py`) dengan fallback 8 lapis.

### Phase 3 — Studio Pro Upgrades (Adopsi Kelebihan `cheat-clip-pro`)
- [x] **Dynamic Auto Face-Tracking & Auto Facecam (`face_track.py` + YuNet ONNX):**
  - Bundled model `assets/models/face_detection_yunet.onnx` + `opencv-python-headless` (CPU ringan tanpa PyTorch)
  - Smooth piecewise-linear FFmpeg crop pan mengikuti pembicara aktif di layout `vertical_crop` / `square_crop`, plus mode `facecam_position="auto"` untuk deteksi webcam streamer otomatis di `vertical_split`
- [x] **Multi-Provider AI & 2-Pass AI Refinement (`llm.py`, `analyze.py`, `social.py`):**
  - Tetap memakai **Gemini 4 Interactions API** sebagai default, ditambah dukungan **OpenRouter**, **OpenAI-Compatible** (OpenAI/Groq/DeepSeek), dan **Ollama lokal**
  - **Pass 2A (Global Rank)** membandingkan semua kandidat lintas segmen untuk diversitas topik + **Pass 2B (Boundary Polish)** memoles baris `[BEFORE]`/`[AFTER]` agar tidak mulai di kata sambung atau berhenti sebelum *punchline*
- [x] **Acoustic Audio Pause Snapping (`audio_snap.py`):** Deteksi jeda hening RMS 8 kHz (~60 ms) di 350 ms tepi klip agar potongan suara rapi tanpa sisa suku kata
- [x] **YouTube Cookies Manager & Google Drive Input (`cookies.py`, `gdrive.py`):**
  - Normalisasi otomatis cookies format Netscape `.txt` maupun JSON browser extension, terintegrasi ke `ingest.py`, `captions_yt.py`, dan `discover.py`
  - Auto-deteksi & unduh langsung link share Google Drive (`yt-dlp` + fallback streaming HTTP)
- [x] **Studio Editing Lengkap, Batch `.ZIP`, Kompilasi `merged`, & Selective Retry (`styling.py`, `cutter.py`, `packaging.py`, `encoders.py`):**
  - 6 bundled studio fonts di `assets/fonts/` (`Montserrat`, `Anton`, `Poppins`, `Outfit`, `Inter`, `Bebas Neue`) via `libass` `fontsdir`
  - Layout tambahan `square_crop` & `square_blur` (1:1), kontrol ukuran font `px`, *text case*, posisi vertikal Y% judul/subtitle, offset sinkronisasi subtitle, durasi hook (`timed`/`entire`), prefix/suffix judul & nama file
  - Watermark (**teks** atau **logo PNG** dengan posisi/opacity/ukuran), kontrol volume suara asli (0–200%), **Background Music (BGM)** + offset/volume, **Hook SFX** di 0.0 dtk
  - Override Hardware Encoder manual (`auto`/`qsv`/`nvenc`/`amf`/`cpu`), mode render **Merged Compilation** (`concat_clips_to_compilation`), **Batch Download `.ZIP`** (MP4 + `.caption.txt`), serta **Retry Selektif** klip yang gagal
- [x] **UI/UX Studio Upgrade & Docker (`app/ui.py`, `i18n.py`, `Dockerfile`):**
  - Grafik interaktif **Heatmap + Audio Excitement + Rentang Klip** berbasis Altair
  - Trimmer slider sinkron dua arah di tiap kartu klip, 4-tab Studio Panel, toggle bahasa **ID / EN**, dan `Dockerfile` + `.dockerignore`

### Phase 4 — Eksplorasi Masa Depan (Opsional)
- [ ] Local preference learning (`data/feedback.jsonl` rating 1–5 bintang untuk adaptasi bobot skor)
- [ ] Batch scheduler / auto-monitoring channel harian

---

## Log Keputusan Teknis
- **2026-12-07:** Memilih Python 3.11+ dengan `src/` layout dan `Streamlit` sebagai Web UI lokal yang modular dan portabel.
- **2026-12-07:** Menggunakan `google-genai` (>= 3.5.0) Interactions API dengan `gemini-4-hydrogen` + retry otomatis & fallback 8 lapis untuk mengatasi lonjakan trafik 503/429.
- **2026-12-12:** Mengadopsi seluruh fitur unggulan `galihjuansaputra/cheat-clip-pro` (YuNet ONNX dynamic face-tracking, 2-pass LLM refinement, RMS audio pause snapping, YouTube cookies + Google Drive, multi-provider LLM, bundled fonts, watermark, BGM/Hook SFX, 1:1 square layout, merged compilation, batch `.ZIP`, selective retry, Altair heatmap timeline, bilingual ID/EN, Docker) sambil mempertahankan arsitektur 100% Python + `faster-whisper` yang ringan tanpa membutuhkan Node.js maupun PyTorch.
