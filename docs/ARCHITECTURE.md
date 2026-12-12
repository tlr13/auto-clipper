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
        M --> U["app/ui.py + i18n.py (Altair Heatmap, Trimmer, 4-Tab Studio, ID/EN)"]
        U -->|"Jika Audio-First"| S["ingest.download_video_section() (Unduh Potongan HD)"]
        S --> AS["audio_snap.py (8 kHz RMS Pause Trim) + face_track.py (YuNet ONNX)"]
        U -->|"Jika Full Video / GDrive"| AS
        AS --> ST["styling.py (9:16/1:1 + Bundled Fonts + ASS + Watermark + BGM/SFX)"]
        ST --> F["cutter.py + encoders.py (FFmpeg Accurate + GPU/CPU + -14 LUFS + Merge)"]
        F --> O["data/outputs/*.mp4 + packaging.py (.ZIP) + social.py (.caption.txt)"]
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
| `src/auto_clipper/ingest.py` | Ingest YouTube/Twitch/Kick mode **Audio-First**, ekstraksi `heatmap` + `chapters`, serta `download_video_section()` HD parsial. |
| `src/auto_clipper/captions_yt.py` | Pengambil caption bawaan YouTube berformat `json3` (*word-timed*) dalam ~2 detik sebelum fallback ke Whisper lokal. |
| `src/auto_clipper/transcribe.py` | Transkripsi lokal menggunakan `faster-whisper` (`vad_filter=True`, `word_timestamps=True`, chunking anti-OOM) dan cache JSON. |
| `src/auto_clipper/excitement.py` | Detektor sinyal audio hype (*loudness jump* terhadap baseline 2 menit + energi suara 2–4 kHz) berbasis `numpy`. |
| `src/auto_clipper/llm.py` | Klien JSON terstruktur multi-provider: **Gemini Interactions API** (default + 8-tier fallback), **OpenRouter**, **OpenAI-Compatible**, dan **Ollama**. |
| `src/auto_clipper/analyze.py` | Seleksi klip multi-sinyal Pass 1 + **Pass 2A Global Rank** + **Pass 2B Boundary Polish** (`[BEFORE]`/`[AFTER]` refinement). |
| `src/auto_clipper/postprocess.py` | Snapping batas kata/kalimat, padding napas, sliding-window chunking, overlap skor heatmap/excitement, dan deduplikasi IoU. |
| `src/auto_clipper/audio_snap.py` | Pemangkasan tepi klip akustik ke jeda hening RMS (8 kHz mono ~60 ms) untuk menghilangkan sisa suku kata di awal/akhir. |
| `src/auto_clipper/face_track.py` | Dynamic face tracking & active-speaker FFmpeg crop panning serta auto-deteksi kotak facecam berbasis **YuNet ONNX** (`assets/models/`). |
| `src/auto_clipper/encoders.py` | Auto-detect & manual override hardware H.264 encoder (`h264_nvenc`, `h264_qsv`, `h264_amf`, `libx264`). |
| `src/auto_clipper/styling.py` | Generator filter layout 9:16 & 1:1, bundled studio fonts (`assets/fonts/`), ASS Hook Banner & Karaoke, watermark teks/logo, serta audio mixing (Voice/BGM/SFX). |
| `src/auto_clipper/social.py` | Generator caption siap upload (YouTube Shorts, TikTok, IG & FB Reels) + sidecar `.caption.txt`. |
| `src/auto_clipper/cutter.py` | Eksekutor FFmpeg *accurate seeking*, multi-input audio/video mixing, `-14 LUFS`, dan `concat_clips_to_compilation()` untuk mode `merged`. |
| `src/auto_clipper/packaging.py` | Pembungkus batch download `.ZIP` (seluruh MP4 + `.caption.txt` + video kompilasi). |
| `src/auto_clipper/i18n.py` | Kamus terjemahan UI bilingual Bahasa Indonesia (`id`) & English (`en`). |
| `src/auto_clipper/pipeline.py` | Orkestrator 2-tahap `discover_clips()` -> `render_manifest()` lengkap dengan *per-clip error resilience* & *selective retry*. |
| `app/ui.py` | Web UI Streamlit (Altair Heatmap Timeline, Trimmer Slider, 4-Tab Studio, Cookies Manager, Multi-Provider AI, Download `.ZIP`, Retry Klip Gagal, ID/EN). |
