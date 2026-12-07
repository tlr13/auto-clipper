# Progress & Roadmap — Auto Clipper

Dokumen ini menjadi *source of truth* status project agar perpindahan sesi atau device bersama Antigravity selalu mulus.

## Status Saat Ini
- **Fase Aktif:** Phase 1 (MVP End-to-End Pipeline) — **Selesai & Terverifikasi**
- **Langkah Berikutnya:** Isi `GEMINI_API_KEY` di `.env`, uji coba end-to-end dengan video YouTube/lokal lewat Streamlit (`streamlit run app/ui.py`), lalu lanjut ke Phase 2 (9:16 smart crop / subtitle karaoke `.ass`) jika diperlukan.

---

## Roadmap

### Phase 0 — Fondasi, Portabilitas, & Praktik Terbaik Auto-Clipping
- [x] Tentukan arsitektur Hybrid AI (Python + Streamlit + Whisper lokal + Gemini API + FFmpeg)
- [x] Siapkan struktur folder modular (`src/auto_clipper/`, `app/`, `tests/`, `docs/`, `data/`)
- [x] Siapkan `pyproject.toml`, `.env.example`, dan `.gitignore`
- [x] Siapkan `AGENTS.md`, `README.md`, `docs/ARCHITECTURE.md`, dan `docs/PROGRESS.md`
- [x] Inisialisasi repositori Git lokal (`branch main`) & backup ke private repo GitHub (`tlr13/auto-clipper`)
- [x] Buat workspace skill `.agents/skills/auto-clipping-playbook/` (playbook, resep FFmpeg, rubrik prompt)
- [x] Terapkan optimasi inti ke arsitektur & modul deterministik:
  - Model multi-sinyal (`Chapter`, `HeatmapPoint`, `WordTimestamp`, `ClipManifest`, multi-skor `hook/retention/completeness`)
  - Modul `postprocess.py` (heatmap peaks, sliding-window chunking, word-boundary snapping + padding, IoU deduplication)
  - Builder FFmpeg `cutter.py` (two-pass fast + frame-accurate seeking, `-14 LUFS` loudnorm, `+faststart`)
  - Alur 2-tahap manifest-first di `pipeline.py` (`discover_clips` -> `render_manifest`)

### Phase 1 — MVP End-to-End Pipeline
- [x] Install FFmpeg (`v9.1`) di device & buat virtual environment `.venv` (`pip install -e ".[dev]"`)
- [x] Implementasi `ingest.py` (`yt-dlp` untuk download YouTube + ekstrak `heatmap` & `chapters` + cache video + dukungan file lokal & `ffprobe`)
- [x] Implementasi `transcribe.py` (`faster-whisper` dengan ekstraksi audio 16 kHz mono WAV, `vad_filter=True`, `word_timestamps=True`, dan caching JSON)
- [x] Implementasi `analyze.py` (Gemini Interactions API `google-genai >= 3.5.0`, `gemini-4-hydrogen`, structured JSON output, sliding-window chunking + filter chapter/heatmap per jendela)
- [x] Implementasi eksekusi `cutter.py` menjalankan `build_ffmpeg_cut_command()` via `subprocess.run` (lulus smoke test FFmpeg asli)
- [x] Hubungkan alur 2-tahap ke `app/ui.py` (Tahap 1 manifest -> review/edit timestamp & checkbox + muat riwayat manifest -> Tahap 2 render, preview `st.video`, & tombol unduh)
- [x] Jalankan seluruh unit test (`pytest`: 20 passed) & linter (`ruff`: 0 errors)

### Phase 2 — Peningkatan Kualitas & Fitur Lanjutan (Opsional)
- [ ] Auto-crop vertikal 9:16 (MediaPipe face/speaker tracking + steady center fallback)
- [ ] Auto-subtitle karaoke `.ass` berbasis `word_timestamps` dengan UI safe zones
- [ ] Preset prompt kustom (podcast, gaming, edukasi, review)
- [ ] Batch processing & riwayat job lokal

---

## Log Keputusan Teknis
- **2026-12-07:** Memilih Python 3.11+ dengan `src/` layout dan `Streamlit` sebagai Web UI lokal awal agar cepat dikembangkan, ringan tanpa butuh Node.js, dan mudah diganti/ditambah API nanti.
- **2026-12-07:** Memilih arsitektur Hybrid AI: `faster-whisper` lokal untuk transkripsi hemat biaya + `google-genai` (`gemini-4-hydrogen`, Interactions API) untuk penalaran & pemilihan momen terbaik.
- **2026-12-07:** Seluruh path diselesaikan secara relatif terhadap root project (`PROJECT_ROOT`) agar project 100% portabel antar-folder dan antar-device; di Windows `config.resolve_binary()` juga membaca live User/Machine PATH registry agar tool baru dari `winget` (seperti FFmpeg) langsung terdeteksi tanpa restart terminal.
- **2026-12-07:** Mengadopsi praktik terbaik auto-clipper open-source ke dalam `.agents/skills/auto-clipping-playbook/` dan kode inti: YouTube native `heatmap` + `chapters` dari `yt-dlp`, Silero VAD + `word_timestamps`, arsitektur manifest-first 2-tahap, sliding-window chunking, boundary snapping + padding, serta two-pass accurate FFmpeg seeking + `-14 LUFS` loudnorm.
- **2026-12-07:** Menggunakan skema terpisah `LLMClipSelectionResponse` di `analyze.py` agar Gemini hanya menghasilkan field editorial (tanpa field state lokal/UI seperti `selected` atau `heatmap_score`), divalidasi langsung terhadap `google-genai 3.7.0`.
- **2026-12-07:** Menambahkan retry otomatis & fallback model (`GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite`) di `analyze.py` agar lonjakan trafik sementara (`503/429`) pada `gemini-4-hydrogen` tidak memutus pipeline.
