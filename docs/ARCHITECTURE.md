# Arsitektur Auto Clipper

## Alur Pipeline (Audio-First + Multi-Signal + 2-Pass AI + YuNet 9:16/1:1 Studio)

```mermaid
flowchart LR
    subgraph Sources["Sumber Input & Radar"]
        V["discover.py (Preset Streamer/Podcast)"] --> B
        K["cookies.py (Netscape / JSON)"] -.-> B
        G["gdrive.py (Google Drive Share Link)"] --> C2
    end

    subgraph Stage1["Tahap 1: Audio-First Discovery & 2-Pass AI"]
        A["URL YouTube/Twitch/Kick atau Lokal"] --> B["ingest.py (Metadata, Heatmap, Chapters, Audio-Only)"]
        B --> C1["captions_yt.py (YouTube json3 word-timed ~2 dtk)"]
        C1 -->|"Fallback jika tidak ada"| C2["transcribe.py (faster-whisper + Silero VAD)"]
        B --> E1["excitement.py (Loudness Jump + 2-4 kHz Raised Voice)"]
        C1 --> D["analyze.py + llm.py (Pass 1 Windowed -> Pass 2A Global Rank -> Pass 2B Boundary Polish)"]
        C2 --> D
        E1 --> D
        D --> P["postprocess.py (Word Boundary Snap + Padding + IoU Dedup)"]
        P --> M["data/manifests/*.manifest.json"]
    end

    subgraph Stage2["Tahap 2: Heatmap Review & 9:16 / 1:1 Studio Render"]
        M --> U["app/ui.py + i18n.py (Altair Heatmap, Trimmer, 5-Tab Studio, ID/EN)"]
        U -->|"Jika Audio-First"| S["ingest.download_video_section() (Unduh Potongan HD)"]
        S --> AS["audio_snap.py + face_track.py + grade.py + pacing.py"]
        U -->|"Jika Full Video / GDrive"| AS
        AS --> ST["styling.py + editorial.py (9:16/1:1, Grade/HDR, Jump-Cut, Cold-Open, ASS, BGM/SFX)"]
        ST --> F["cutter.py + encoders.py + qc.py (FFmpeg Accurate, 2-Pass -14 LUFS, Filmstrip QC)"]
        ST --> SR["story.py (Narrated Breakdown Multi-Beat Assembly)"]
        SR --> O
        F --> O["data/outputs/*.mp4 + packaging.py (.ZIP) + social.py (.caption.txt) + .srt"]
        M --> NLE["nle_export.py (Premiere Pro XML + DaVinci FCPXML v1.10 + .srt)"]
    end
```

## Tanggung Jawab Modul

| Modul | Peran |
| :--- | :--- |
| `src/auto_clipper/config.py` | Konfigurasi `.env`, resolusi path relatif `PROJECT_ROOT`, `assets/` (fonts/YuNet), cookies, multi-provider LLM, dan pencarian binary FFmpeg lintas-OS. |
| `src/auto_clipper/models.py` | Skema data Pydantic (`VideoSource`, `Transcript`, `ClipCandidate`, `ClipManifest`, `RenderOptions`, `FailedClipRender`, `PipelineResult`, `DiscoveredVideo`). |
| `src/auto_clipper/cookies.py` | Normalisasi cookies YouTube (Netscape `.txt` & browser JSON), penyimpanan aman di `data/cookies.txt`, dan inspeksi status auth. |
| `src/auto_clipper/gdrive.py` | Deteksi & unduh video Google Drive (`yt-dlp` + fallback streaming HTTP dengan proteksi deteksi halaman HTML privat). |
| `src/auto_clipper/discover.py` | Radar pencarian video viral via `yt-dlp` dengan skor *Viral Velocity* (`views/jam`) dan dukungan `cookies_file`. |
| `src/auto_clipper/ingest.py` | Ingest YouTube/Twitch/Kick mode **Audio-First**, `fetch_video_metadata()` ringan tanpa unduh, ekstraksi `heatmap` + `chapters`, serta `download_video_section()` HD & `download_audio_section()` parsial. |
| `src/auto_clipper/manual.py` | Parser timestamp fleksibel (`HH:MM:SS`, `MM:SS`, `1h2m3s`, multi-baris), pembuatan & penambahan `ClipManifest` manual tanpa scan VOD penuh, serta auto-judul/hook dari potongan klip. |
| `src/auto_clipper/captions_yt.py` | Pengambil caption bawaan YouTube berformat `json3` (*word-timed*) dalam ~2 detik sebelum fallback ke Whisper lokal. |
| `src/auto_clipper/transcribe.py` | Transkripsi lokal menggunakan `faster-whisper` (`vad_filter=True`, `word_timestamps=True`, chunking anti-OOM) & `transcribe_clip_slice()` per klip. |
| `src/auto_clipper/audio_ai.py` | Transkripsi & terjemahan bilingual audio multimodal serta auto-judul/hook per klip via Gemini Interactions API (`gemini-4-hydrogen`) + fallback teks/offline. |
| `src/auto_clipper/translate.py` | Deteksi bahasa non-Inggris/aksara non-Latin & terjemahan bilingual otomatis (Hybrid LLM + fallback lokal Whisper `task="translate"`). |
| `src/auto_clipper/excitement.py` | Detektor sinyal audio hype (*loudness jump* terhadap baseline 2 menit + energi suara 2–4 kHz) berbasis `numpy`. |
| `src/auto_clipper/llm.py` | Klien JSON terstruktur multi-provider: **Gemini Interactions API** (default + 8-tier fallback), **OpenRouter**, **OpenAI-Compatible**, dan **Ollama**. |
| `src/auto_clipper/analyze.py` | Seleksi klip multi-sinyal Pass 1 + **Pass 2A Global Rank** + **Pass 2B Boundary Polish** (`[BEFORE]`/`[AFTER]` refinement). |
| `src/auto_clipper/postprocess.py` | Snapping batas kata/kalimat, padding napas, sliding-window chunking, overlap skor heatmap/excitement, dan deduplikasi IoU. |
| `src/auto_clipper/audio_snap.py` | Pemangkasan tepi klip akustik ke jeda hening RMS (8 kHz mono ~60 ms) untuk menghilangkan sisa suku kata di awal/akhir. |
| `src/auto_clipper/face_track.py` | Dynamic face tracking & active-speaker FFmpeg crop panning serta auto-deteksi kotak facecam berbasis **YuNet ONNX** (`assets/models/`). |
| `src/auto_clipper/encoders.py` | Auto-detect & manual override hardware H.264 encoder (`h264_nvenc`, `h264_qsv`, `h264_amf`, `libx264`). |
| `src/auto_clipper/grade.py` | Deteksi HDR (`smpte2084`/`arib-std-b67`) + auto tone-mapping `HDR -> SDR` (`zscale + tonemap=hable`), analisis `signalstats` (8/10-bit), auto color grade per-klip (±8%), dan preset warna kreatif. |
| `src/auto_clipper/pacing.py` | Tight jump-cut pacing: deteksi jeda hening & kata filler EN/ID level kata, micro-fade 30ms `afade` anti-pop, serta pemetaan ulang timestamp transkrip ke timeline output agar subtitle karaoke 100% sinkron. |
| `src/auto_clipper/qc.py` | Post-render QC: mastering 2-pass linear EBU R128 loudnorm (`-14 LUFS`, `-1.0 dBTP`, `-c:v copy`), generator PNG *Filmstrip + Waveform RMS + Silence Gaps*, dan *phrase-level transcript packer*. |
| `src/auto_clipper/styling.py` | Generator filter layout 9:16 & 1:1, bundled studio fonts (`assets/fonts/`), ASS Hook Banner & Karaoke (anti-overflow + anti-flash ≥0.35 dtk), rounded PIL pill banner, color grade/HDR, tight jump-cuts, dynamic punch-in zoom, cold-open concat, progress bar, watermark teks/logo, serta audio mixing (Voice/Voiceover Ducking/BGM/SFX + 30ms fades). |
| `src/auto_clipper/editorial.py` | Mode Editorial Transformatif (IG Reels Originality): generator naskah komentar *Invisible Host* (manifest-first), sintesis suara **Gemini 3.8 TTS (`v1beta`)**, pemilih jendela *Cold-Open Teaser* klimaks, dan audit skor kesiapan transformatif (`0–100`). |
| `src/auto_clipper/story.py` | Mode **Narrated Breakdown / Multi-Clip Story**: menyusun 2–5 klip terpilih menjadi satu video storytelling utuh (`breakdown`, `top_moments`, `recap`) dengan intro host, jembatan narasi ber-pill banner + ducking, cuplikan bukti ber-karaoke, outro CTA, dan single master pass (BGM, SFX, progress bar, badge, watermark, `-14 LUFS`). |
| `src/auto_clipper/subtitles.py` | Editor subtitle manual per klip (`extract_clip_segments`, `resync_segment_words` proporsional untuk karaoke, `apply_edited_rows_to_segments`), loader otomatis (`prepare_clip_subtitles`), dan exporter `.srt`. |
| `src/auto_clipper/nle_export.py` | Exporter timeline NLE multi-format: **Adobe Premiere Pro (`_Premiere.xml` xmeml v4 linked V1+A1/A2)**, **DaVinci Resolve / FCPX (`.fcpxml` v1.10)**, `.srt` gabungan timeline, dan `.srt` per klip (`00:00:00,000`). |
| `src/auto_clipper/profiles.py` | Manajemen **Settings Profiles** (`StudioProfile`) dengan simpan/muat/hapus serta Import/Export JSON di `data/profiles/`. |
| `src/auto_clipper/diagnostics.py` | Telemetri hardware bebas-rahasia, updater 1-klik `yt-dlp` (fix HTTP 403), dan isolasi subfolder render ulang (`YYMMDD - Judul / Render 2`). |
| `src/auto_clipper/social.py` | Generator caption siap upload (YouTube Shorts, TikTok, IG & FB Reels) + Mode Aman Moderasi + sidecar `.caption.txt`. |
| `src/auto_clipper/cutter.py` | Eksekutor FFmpeg *accurate seeking*, multi-input audio/video mixing, `-14 LUFS`, dan `concat_clips_to_compilation()` untuk mode `merged`. |
| `src/auto_clipper/packaging.py` | Pembungkus batch download `.ZIP` (seluruh MP4 + `.caption.txt` + video kompilasi). |
| `src/auto_clipper/i18n.py` | Kamus terjemahan UI bilingual Bahasa Indonesia (`id`) & English (`en`). |
| `src/auto_clipper/pipeline.py` | Orkestrator 2-tahap `discover_clips()` -> `render_manifest()` lengkap dengan *per-clip error resilience* & *selective retry*. |
| `app/ui.py` | Web UI Streamlit (Altair Heatmap Timeline, Trimmer Slider, 5-Tab Studio termasuk IG Transformatif + Color Grading + Jump-Cut Pacing + Filmstrip/Waveform QC, Cookies Manager, Multi-Provider AI, Download `.ZIP`, Retry Klip Gagal, ID/EN). |
