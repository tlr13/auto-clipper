# Arsitektur Auto Clipper

## Alur Pipeline (Audio-First + Multi-Signal + 9:16 Studio)

```mermaid
flowchart LR
    subgraph DiscoverSource["Opsional: Auto Discovery (Paket 2)"]
        V["discover.py (Preset Streamer/Podcast / Custom URL)"] -->|"1-Klik Pilih"| B
    end

    subgraph Stage1["Tahap 1: Audio-First Discovery (Cepat & Hemat Kuota)"]
        A["Input: URL YouTube/Twitch/Kick atau Video Lokal"] --> B["ingest.py (Metadata, Heatmap, Chapters, Audio-Only)"]
        B --> C1["captions_yt.py (YouTube json3 word-timed ~2 dtk)"]
        C1 -->|"Fallback jika tidak ada"| C2["transcribe.py (faster-whisper + Silero VAD)"]
        B --> E1["excitement.py (Loudness Jump + 2-4 kHz Raised Voice)"]
        C1 --> D["analyze.py (Moment Mix + Sliding Window + Gemini 4 + Fallback)"]
        C2 --> D
        E1 --> D
        D --> P["postprocess.py (Word Boundary Snap + Padding + IoU Dedup)"]
        P --> M["data/manifests/*.manifest.json"]
    end

    subgraph Stage2["Tahap 2: Review & 9:16 Studio Render"]
        M --> U["app/ui.py (Review Timestamp + Pilih Layout 9:16, Hook Banner, Karaoke)"]
        U -->|"Jika Audio-First"| S["ingest.download_video_section() (Unduh Potongan HD Saja)"]
        S --> K["styling.py (9:16 Blur/Crop/Split + ASS Hook & Karaoke)"]
        U -->|"Jika Full Video"| K
        K --> F["cutter.py + encoders.py (FFmpeg 2-Pass Accurate + GPU/CPU + -14 LUFS)"]
        F --> O["data/outputs/*.mp4"]
    end
```

## Tanggung Jawab Modul

| Modul | Peran |
| :--- | :--- |
| `src/auto_clipper/config.py` | Konfigurasi `.env`, resolusi path relatif `PROJECT_ROOT`, dan pencarian binary lintas-OS (`ffmpeg`/`ffprobe` termasuk Windows Registry PATH). |
| `src/auto_clipper/models.py` | Skema data Pydantic (`VideoSource`, `Chapter`, `HeatmapPoint`, `ExcitementPeak`, `Transcript`, `WordTimestamp`, `ClipCandidate`, `ClipManifest`, `RenderOptions`, `DiscoveredVideo`). |
| `src/auto_clipper/discover.py` | Radar pencarian video berpotensi viral via `yt-dlp` (preset Streamer Global/ID, Podcast, atau custom query/channel) dengan skor *Viral Velocity* (`views/jam`). |
| `src/auto_clipper/ingest.py` | Ingest URL YouTube/Twitch/Kick mode **Audio-First** (`audio_only=True`), ekstraksi `heatmap` + `chapters`, serta `download_video_section()` untuk mengunduh potongan klip HD saja. |
| `src/auto_clipper/captions_yt.py` | Pengambil caption bawaan YouTube berformat `json3` (*word-timed*) dalam ~2 detik sebelum fallback ke Whisper lokal. |
| `src/auto_clipper/transcribe.py` | Transkripsi lokal menggunakan `faster-whisper` (`vad_filter=True`, `word_timestamps=True`) dengan ekstraksi WAV 16 kHz mono dan cache JSON. |
| `src/auto_clipper/excitement.py` | Detektor sinyal audio hype (*loudness jump* terhadap baseline 2 menit + energi suara teriakan/tawa 2–4 kHz) berbasis `numpy`. |
| `src/auto_clipper/analyze.py` | Pemilihan klip multi-sinyal (Moment Mix `balanced`/`action`/`dialogue`) via Gemini Interactions API (`gemini-4-hydrogen`) dengan auto-retry & fallback (`gemini-3.5-flash-lite`). |
| `src/auto_clipper/postprocess.py` | Snapping batas kata/kalimat, padding napas, sliding-window chunking, overlap skor heatmap/excitement, dan deduplikasi IoU. |
| `src/auto_clipper/encoders.py` | Auto-detect hardware H.264 encoder (`h264_nvenc`, `h264_qsv`, `h264_amf`) via micro-probe + fallback aman `libx264`. |
| `src/auto_clipper/styling.py` | Generator filter layout vertikal `1080x1920` (`vertical_blur`, `vertical_crop`, `vertical_split` facecam+gameplay) serta script `.ass` untuk Opening Hook Banner & Karaoke word-by-word (`Hormozi`, `MrBeast`, `Neon`, `Clean`). |
| `src/auto_clipper/social.py` | Generator caption siap upload (YouTube Shorts, TikTok, IG & FB Reels) + hashtag terarah via Gemini Interactions API beserta ekspor file `.caption.txt`. |
| `src/auto_clipper/cutter.py` | Eksekutor pemotongan video FFmpeg *two-pass accurate seeking* + `-14 LUFS` loudnorm + `+faststart`. |
| `src/auto_clipper/pipeline.py` | Orkestrator 2-tahap `discover_clips()` -> `render_manifest()`. |
| `app/ui.py` | Web UI Streamlit (Tab Cari Video Viral, URL Video, Video Lokal, Panel Review Manifest, Studio 9:16, Preview & Download). |
