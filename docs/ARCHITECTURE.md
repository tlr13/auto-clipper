# Arsitektur Auto Clipper

## Alur Pipeline 2-Tahap (Manifest-First Hybrid AI)

```mermaid
flowchart LR
    subgraph Stage1["Tahap 1: Discover (Ringan & Dapat Diulang)"]
        A["Input: YouTube URL / Video Lokal"] --> B["ingest.py (yt-dlp + heatmap & chapters)"]
        B --> C["transcribe.py (faster-whisper + Silero VAD + Word Timestamps + Cache)"]
        C --> D["analyze.py (Sliding Window + Gemini gemini-4-hydrogen + Multi-Criteria Rubric)"]
        D --> E["postprocess.py (Word Boundary Snap + Padding + IoU Deduplication)"]
        E --> F["data/manifests/*.manifest.json"]
    end

    subgraph Stage2["Tahap 2: Review & Render"]
        F --> G["app/ui.py (Review / Edit Timestamp / Pilih Klip)"]
        G --> H["cutter.py (FFmpeg 2-Pass Accurate Seek + -14 LUFS Loudnorm + faststart)"]
        H --> I["data/outputs/*.mp4"]
    end
```

## Tanggung Jawab Modul

| Modul | Peran |
| :--- | :--- |
| `src/auto_clipper/config.py` | Memuat konfigurasi `.env` (termasuk opsi VAD, word timestamps, padding, chunking, loudnorm), menyelesaikan path relatif terhadap root project, dan mengecek kesiapan environment. |
| `src/auto_clipper/models.py` | Mendefinisikan skema data Pydantic (`VideoSource` + `Chapter` + `HeatmapPoint`, `Transcript` + `WordTimestamp`, `ClipCandidate` multi-skor, `ClipManifest`, `RenderedClip`, `PipelineResult`). |
| `src/auto_clipper/ingest.py` | Mengunduh video YouTube sekaligus mengekstrak `heatmap` (*Most Replayed*) dan `chapters` lewat `yt-dlp`, atau menyalin video lokal ke `data/inputs/`. |
| `src/auto_clipper/transcribe.py` | Transkripsi lokal dengan `faster-whisper` (`vad_filter=True`, `word_timestamps=True`) dan caching hasil ke `data/transcripts/`. |
| `src/auto_clipper/analyze.py` | Menyusun prompt multi-sinyal (judul, chapter, puncak heatmap, rubrik hook/retention/completeness) dan memanggil Gemini Interactions API (`google-genai`). |
| `src/auto_clipper/postprocess.py` | Algoritma deterministik: ekstraksi puncak heatmap, sliding-window chunking untuk video panjang, snapping timestamp ke batas kata/kalimat + padding, serta deduplikasi overlap (IoU) & ranking. |
| `src/auto_clipper/cutter.py` | Pemotongan klip presisi frame dengan **hybrid two-pass FFmpeg seeking**, normalisasi audio `-14 LUFS` (`loudnorm`), dan `-movflags +faststart`. |
| `src/auto_clipper/pipeline.py` | Mengorkestrasi `discover_clips()` (Tahap 1) dan `render_manifest()` (Tahap 2) secara terpisah maupun gabungan (`run_pipeline()`). |
| `app/ui.py` | Web UI lokal berbasis `Streamlit` untuk alur 2-tahap (analisis manifest -> review & pilih klip -> render). |
| `.agents/skills/auto-clipping-playbook/` | Workspace skill Antigravity berisi SOP, resep FFmpeg, dan panduan prompting yang ikut terbawa lewat Git ke device mana pun. |

## Desain Ekstensibel (Rencana Fase Berikutnya)
Karena transkrip sudah menyimpan `word_timestamps` sejak hari pertama dan pipeline bersifat modular:
- `subtitles.py`: Pembuatan subtitle karaoke `.ass` word-by-word dengan *safe zone* UI Shorts/Reels/TikTok.
- `cropper.py`: Auto-crop vertikal `9:16` (`1080x1920`) dengan deteksi wajah / speaker tracking (MediaPipe) + fallback center crop.
- `api.py`: Optional FastAPI REST layer jika suatu saat UI dipindah ke Next.js/React.
