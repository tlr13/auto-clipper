# Progress & Roadmap — Auto Clipper

Dokumen ini menjadi *source of truth* status project agar perpindahan sesi atau device bersama Antigravity selalu mulus.

## Status Saat Ini
- **Fase Aktif:** Phase 3.5 (Craft, Pacing & Mastering Pro — Adopsi Kelebihan `browser-use/video-use` + Mode Editorial Transformatif IG Reels) — **Selesai & Terverifikasi**
- **Langkah Berikutnya:** Restart server Streamlit (`.\.venv\Scripts\streamlit.exe run app/ui.py`) untuk mencoba langsung fitur Auto HDR→SDR & Color Grading per-klip, Auto Jump-Cut Jeda Hening & Filler, Mastering 2-Pass Linear Loudnorm (`-14 LUFS`), dan tombol Inspeksi Filmstrip + Waveform QC.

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
- [x] **Multimodal Audio Subtitles, Auto Bilingual, & Resilient Partial Download (`audio_ai.py`, `translate.py`, `captions_yt.py`, `ingest.py`, `pipeline.py`):**
  - Mode **`Gemini Audio Multimodal`** (`audio_ai.py`) via `google-genai` Interactions API untuk transkripsi + terjemahan bilingual akurat pada klip campur bahasa (*code-switching* Inggris ↔ Mandarin/Indonesia) tanpa halusinasi fonetik Whisper
  - **Auto Bilingual Subtitle** (`translate.py` + `Style: TranslationEn` anti-overlap + auto-switch font **CJK-safe** `Microsoft YaHei` / `PingFang SC` / `Noto Sans CJK SC`) serta perbaikan YouTube rollup `json3` word-merging & 3-line Hook Banner
  - **Resilient 3-Strategy Partial Download** (`H.264 avc1` → alt YouTube client → progressive MP4) + live throttled `%` progress hook + blokir fallback unduh video penuh otomatis untuk VOD > 20 menit
- [x] **YouTube + Twitch Viral Discovery & Single-Video Support (`discover.py`, `app/ui.py`):**
  - Dukungan pencarian VOD Twitch tanpa API key (`twitch_global`, channel Twitch di preset streamer, normalisasi URL thumbnail `//...` & template dimensi Twitch), plus dukungan menempel URL 1 video langsung di mode *Custom* tanpa terfilter batas durasi minimal
- [x] **Klip Manual Berdasarkan Timestamp + Auto-Judul dari Potongan Klip (`manual.py`, `audio_ai.py`, `ingest.py`, `pipeline.py`, `app/ui.py`):**
  - Tab **`✂️ Klip Manual (Timestamp)`** untuk replay livestream **Twitch / YouTube / Kick / Google Drive / Lokal** dengan mode *Form Baris* dan *Quick Paste* multi-baris (`HH:MM:SS`, `MM:SS`, `1h2m3s`, detik) tanpa unduh VOD penuh (`fetch_video_metadata`)
  - Opsi **kosongkan judul → buat judul & hook otomatis dari potongan klip** (baik langsung saat muat lewat `download_audio_section` tipis maupun hemat 1x proses saat Render via Gemini Audio Multimodal / transkrip LLM / fallback Whisper offline), plus tombol **`➕ Tambah Klip Manual`** & editor **Judul/Hook** langsung di Tahap 2
- [x] **Narrated Breakdown / Multi-Clip Story (`story.py`, `models.py`, `pipeline.py`, `packaging.py`, `editorial.py`, `app/ui.py`):**
  - Mengubah 2–5 klip pendek menjadi satu video storytelling utuh (`breakdown`, `top_moments` countdown `#3→#2→#1`, `recap`) dengan struktur Intro Host + per-beat `[Bridge Teaser + Chapter Pill + VO]` → `[Evidence Clip + Karaoke]` + Outro CTA + single master pass (BGM fade-out, Hook SFX, progress bar, editorial badge, watermark, `-14 LUFS`)
  - Manifest-first (`ClipManifest.story_script`) lengkap dengan editor naskah di Tahap 2, fallback durasi baca otomatis bila TTS nonaktif/error, sidecar `.caption.txt`, dan dukungan bundel `.ZIP`
- [x] **Adopsi Keunggulan PodclipX Studio (`subtitles.py`, `nle_export.py`, `profiles.py`, `diagnostics.py`, `face_track.py`, `styling.py`, `transcribe.py`, `translate.py`, `analyze.py`, `pipeline.py`, `app/ui.py`):**
  - **Inline Manual Subtitle Editor + `Simpan & Re-Burn Klip` (0 Token) + `.srt` per klip** di Tahap 2 & kartu Output (dengan pencarian kata & resync timestamp karaoke otomatis)
  - **Creator Attribution (`YouTube Source Badge`)**, **10 Preset Subtitle Karaoke ASS** (`youtube_yellow`, `box_red`, `box_yellow`, `minimal_white`, `editorial_warm`, `arcade_retro`), dan **5 Preset Hook Banner** (`red_gradient` Classic Red Pro)
  - **Multi-Aspect Ratio `4:5` (`portrait_crop`/`portrait_blur`, `1080×1350`)** + **`AUTO AI` Smart Reframe** (`single_face` / `vertical_dual_split` / `blur_fill` via YuNet ONNX)
  - **Export NLE Multi-Format** (`_Premiere.xml` xmeml v4 + `.fcpxml` v1.10 + `.srt` gabungan & per klip) dalam 1 klik `.ZIP`
  - **Groq Cloud Whisper (`whisper-large-v3-turbo`)**, **Terjemahan 8 Bahasa (`EN/ID/JA/KO/ZH/ES/FR/AR`)**, **AI Focus Prompt (`Fokus Momen AI`)**, **Mode Auto-Highlight Lokal (0 Token / Tanpa API Key)**, **Settings Profiles (JSON Import/Export)**, **1-Klik Update `yt-dlp`**, **Copy Diagnostics**, dan **Isolasi Subfolder Render Ulang (`Render 2`)**

### Phase 4 — Eksplorasi Masa Depan (Opsional)
- [ ] Local preference learning (`data/feedback.jsonl` rating 1–5 bintang untuk adaptasi bobot skor)
- [ ] Batch scheduler / auto-monitoring channel harian

---

## Log Keputusan Teknis
- **2026-12-07:** Memilih Python 3.11+ dengan `src/` layout dan `Streamlit` sebagai Web UI lokal yang modular dan portabel.
- **2026-12-07:** Menggunakan `google-genai` (>= 3.5.0) Interactions API dengan `gemini-4-hydrogen` + retry otomatis & fallback 8 lapis untuk mengatasi lonjakan trafik 503/429.
- **2026-12-12:** Mengadopsi seluruh fitur unggulan `galihjuansaputra/cheat-clip-pro` (YuNet ONNX dynamic face-tracking, 2-pass LLM refinement, RMS audio pause snapping, YouTube cookies + Google Drive, multi-provider LLM, bundled fonts, watermark, BGM/Hook SFX, 1:1 square layout, merged compilation, batch `.ZIP`, selective retry, Altair heatmap timeline, bilingual ID/EN, Docker) sambil mempertahankan arsitektur 100% Python + `faster-whisper` yang ringan tanpa membutuhkan Node.js maupun PyTorch.
- **2026-12-15:** Menambahkan proteksi **Mode Aman Moderasi (`SAFE_SOCIAL_CAPTIONS=true`)** dua lapis (aturan prompt AI + sanitizer deterministik & filter hashtag EN/ID) di `social.py`, `analyze.py`, dan `app/ui.py` agar judul, hook, caption, dan hashtag terhindar dari kata pemicu filter moderasi/keamanan otomatis TikTok, YouTube Shorts, dan Reels.
- **2026-12-15:** Memperbarui default visual Reels/TikTok/Shorts di `styling.py`, `models.py`, dan `app/ui.py`: *Opening Hook Banner* kini default memakai judul singkat besar (`74px`, maks. 2 baris UPPERCASE, `hook_text_source="title"`), posisi subtitle dinaikkan ke *safe zone* Reels/TikTok (`31%` single-line / `34%` bilingual dari bawah + margin kiri/kanan `110px`), serta default UI memprioritaskan `vertical_crop` dan `translate_en` (dengan opsi mudah `none` untuk akun Indonesia).
- **2026-12-17:** Menambahkan sistem anti-overflow subtitle & hook banner di `styling.py`: mengganti `WrapStyle: 2` → `WrapStyle: 0` (*smart auto-wrap*), grouping karaoke berbasis lebar piksel kalibrasi `libass` (`_estimate_line_width_px` + `_group_karaoke_words`), serta auto-shrink font per baris (`_fit_font_size_to_width` / `{\fs...}`) untuk kata tunggal super panjang, terjemahan bilingual, dan judul hook banner agar teks tidak pernah terpotong tepi frame.
- **2026-12-19:** Menambahkan **Mode Editorial Transformatif (IG Reels Originality Engine)** berdasarkan panduan *Meaningful Enhancement* Instagram/Meta: modul baru `editorial.py` (naskah komentar *Invisible Host* manifest-first + sintesis suara **Gemini 3.8 TTS** `gemini-3.8-flash-tts`/`gemini-3.8-flash-lite-tts` di `v1beta` + upload rekaman suara sendiri + pemilih *Cold-Open Teaser* klimaks berbasis `excitement_peaks`/`heatmap` + audit kesiapan transformatif `0–100`), FFmpeg single-pass `cold_open` & `overlay_duck` + auto-ducking audio + Dynamic Punch-In Zoom + Animated Progress Bar + Editorial Badge di `styling.py` & `cutter.py`, integrasi `pipeline.py`, tab Studio ke-5 `✨ IG Transformatif` di `app/ui.py`, serta dokumentasi skill di `.agents/skills/auto-clipping-playbook/references/transformative-editing.md`.
- **2026-12-17:** Menambahkan fitur **Klip Manual (Timestamp)** di `manual.py` + `ingest.fetch_video_metadata()` / `download_audio_section()` + auto-judul/hook dari potongan klip (`audio_ai.py`, `pipeline.py`, `app/ui.py`) sehingga pengguna dapat memotong momen tertentu dari replay livestream Twitch/YouTube yang sudah diketahui timestamp-nya tanpa mengunduh atau menganalisis VOD penuh, sekaligus tetap bisa membuat judul & hook otomatis secara platform-safe ketika judul dibiarkan kosong.
- **2026-12-18:** Menambahkan gaya **Rounded Pill Hook Banner** (`white_pill` Putih Bulat · Teks Hitam gaya Reels/TikTok, `yellow_pill`, `black_pill`, plus `dark_box` klasik) berbasis renderer PNG Pillow 2x-supersampled dengan kurva sambungan antar-baris (*concave inner fillets*) dan posisi otomatis tepat di garis tengah split-screen (`vertical_split`) di `styling.py`, `models.py`, `pipeline.py`, dan `app/ui.py`.
- **2026-12-19:** Menambahkan paket **Auto-Originality Default (Hook Besar 68px + BGM + Hook SFX Otomatis)** lewat `audio_assets.py`: 3 trek BGM prosedural bebas copyright (`Chill Lo-Fi Rhodes`, `Hype Streamer Beat`, `Cinematic Tension`) + 2 Hook SFX (`Studio Whoosh + Pop`, `Crisp Pop Chime`) yang otomatis dibuat & di-cache ke `assets/audio/`, aktif otomatis di Studio bersama penyimpanan preset permanen di `data/studio_defaults.json`.
- **2026-12-19:** Memperbaiki bug pemotongan durasi klip gaming/aksi pada `pacing.compute_tight_keep_segments()` dengan verifikasi RMS akustik 8 kHz (mencegah momen tembakan/ledakan/tawa tanpa dialog ikut terpotong sebagai "jeda hening"), menjadikan `Auto Potong Jeda Hening` opt-in pada toggle Transformatif, dan memperbaiki sinkronisasi Trimmer Slider ↔ `Mulai`/`Selesai` di `app/ui.py`.
- **2026-12-22:** Menambahkan ekstraksi otomatis nama streamer/kreator (`VideoSource.channel_name` dari metadata `yt-dlp` di `ingest.py` + `models.py`) dan meneruskannya ke prompt judul/hook (`analyze.py`, `audio_ai.py`, `manual.py`, `pipeline.py`), caption & hashtag sosial (`social.py`), naskah host editorial (`editorial.py`), serta pre-fill kolom `Credit Kreator` di `app/ui.py`.
- **2026-12-25:** Menambahkan mode **`render_mode="narrated_story"`** (*Narrated Breakdown / Multi-Clip Story*) di `story.py` untuk mengatasi kelemahan struktural klip mentah panjang terhadap kebijakan *Unoriginal content* Instagram Reels: menyusun 2–5 cuplikan pendek dengan narasi host menyeluruh, urutan non-linear (`top_moments` / `breakdown` / `recap`), single master pass BGM/SFX/overlay, serta fallback TTS aman tanpa menggagalkan render.
- **2026-12-25 (Phase 3.6 — Adopsi PodclipX Studio + Inline Subtitle Editor):** Mengadopsi seluruh fitur unggulan `Arcie94/PodClip-Releases` (*PodclipX Studio v0.4.2*) beserta ide editor subtitle manual pengguna ke dalam arsitektur Python modular: `subtitles.py` (editor manual + word resync + re-burn 0 token + `.srt`), `nle_export.py` (Premiere Pro XML + DaVinci FCPXML v1.10 + `.srt`), `profiles.py` (Settings Profiles JSON), `diagnostics.py` (diagnostik bebas-rahasia, updater `yt-dlp`, isolasi `Render 2/`), `auto_ai` & `vertical_dual_split` + `4:5` di `face_track.py`/`styling.py`, 10 preset subtitle + banner `red_gradient` + Creator Source Badge, Groq Cloud Whisper, terjemahan 8 bahasa, `Fokus Momen AI`, dan mode Auto-Highlight Lokal 0 token.
- **2026-12-19 (Craft & Mastering `video-use`):** Mengadopsi 8 keunggulan rekayasa produksi dari repositori `browser-use/video-use` ke dalam stack 100% Python + FFmpeg: (1) **Auto HDR→SDR Tone Mapping (`zscale + tonemap=hable`)** & **Per-Clip Auto Color Grading (`signalstats` 8/10-bit terukur ±8% + preset kreatif)** di `grade.py`, (2) **Tight Jump-Cut Pacing** (potong jeda hening & filler EN/ID level kata + pemetaan ulang timestamp transkrip ke timeline output agar karaoke 100% sinkron) di `pacing.py`, (3) **30ms Audio Micro-Fades (`afade`)** di setiap tepi klip/jump-cut untuk mencegah klik/pop, (4) **Anti-Flash Subtitle Chunking** (`min_chunk_seconds=0.35s`) di `styling.py`, (5) **Mastering 2-Pass Linear EBU R128 Loudnorm (`-14 LUFS`, `-1.0 dBTP`, `-c:v copy`) + telemetri QC**, (6) **Inspeksi Filmstrip Visual + Waveform RMS + Deteksi Jeda Hening PNG** di `qc.py` & `app/ui.py`, dan (7) **Phrase-Level Transcript Packer** (`pack_transcript_phrases`).
