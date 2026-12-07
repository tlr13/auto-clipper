# Auto Clipper

Aplikasi **Auto Clipper** berbasis Python dengan arsitektur **Hybrid AI (Manifest-First 2-Tahap)**:
- **Input & Multi-Signal Metadata:** URL YouTube (`yt-dlp`, termasuk *Most Replayed heatmap* & *chapters*) serta file video lokal.
- **Transkripsi Lokal:** `faster-whisper` dengan **Silero VAD** (`vad_filter=True`) + **word-level timestamps** & caching JSON.
- **Analisis & Pemilihan Klip (Cloud AI):** Google Gemini API (`google-genai`, model default `gemini-4-hydrogen`) dengan rubrik multi-kriteria (*hook*, *retention*, *completeness*) dan *sliding-window chunking* untuk video panjang.
- **Post-Processing Deterministik:** *Word/sentence boundary snapping*, padding napas (`+0.35s / +0.45s`), dan deduplikasi overlap (IoU).
- **Pemotongan Video Presisi:** `FFmpeg` dengan *hybrid two-pass seeking* (cepat & presisi frame), normalisasi volume `-14 LUFS`, dan `+faststart`.
- **Antarmuka:** Web UI lokal menggunakan `Streamlit`.

---

## Struktur Project

```text
Auto Clipper/
├── AGENTS.md                  # Konteks & aturan otomatis untuk Antigravity (lintas device)
├── README.md                  # Panduan instalasi, penggunaan, dan migrasi device
├── pyproject.toml             # Metadata & daftar dependency Python
├── .env.example               # Template environment variable (salin jadi .env)
├── .gitignore                 # Mengecualikan .env, .venv, cache, dan file video besar
├── .agents/
│   └── skills/
│       └── auto-clipping-playbook/  # Workspace skill Antigravity (SOP, FFmpeg, prompting)
├── app/
│   └── ui.py                  # Entry point Streamlit Web UI lokal (alur 2-tahap)
├── src/
│   └── auto_clipper/
│       ├── config.py          # Konfigurasi & path relatif terhadap root project
│       ├── models.py          # Model data Pydantic (source, heatmap, transcript, manifest, clip)
│       ├── ingest.py          # Download YouTube (yt-dlp + heatmap/chapters) & video lokal
│       ├── transcribe.py      # Transkripsi lokal dengan faster-whisper (VAD + word timestamps)
│       ├── analyze.py         # Prompt multi-sinyal & pemilihan klip dengan Gemini API
│       ├── postprocess.py     # Heatmap peaks, chunking, boundary snapping, padding, IoU dedup
│       ├── cutter.py          # Pemotongan klip FFmpeg 2-pass akurat + loudnorm -14 LUFS
│       └── pipeline.py        # Orkestrasi 2-tahap: discover_clips() -> render_manifest()
├── tests/                     # Unit tests (pytest)
├── docs/
│   ├── ARCHITECTURE.md        # Arsitektur pipeline & rencana ekspansi modul
│   └── PROGRESS.md            # Roadmap, log keputusan, & catatan progres
└── data/                      # Direktori kerja lokal (isi di-ignore Git)
    ├── inputs/
    ├── transcripts/
    ├── manifests/
    ├── outputs/
    └── temp/
```

---

## Prasyarat

1. **Python 3.11+** (diuji di Python 3.13)
2. **Git**
3. **FFmpeg** (wajib untuk ekstraksi audio & pemotongan video):
   - **Windows (PowerShell):** `winget install Gyan.FFmpeg` *(lalu restart terminal)*
   - **macOS:** `brew install ffmpeg`
   - **Ubuntu/Debian:** `sudo apt install ffmpeg`
4. **Gemini API Key** dari [Google AI Studio](https://aistudio.google.com/apikey)

---

## Setup Awal (Di PC Ini atau Device Baru)

### 1. Buat Virtual Environment & Install Dependency
Di Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Di macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Siapkan File `.env`
Salin `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY`:
```powershell
Copy-Item .env.example .env
```

### 3. Jalankan Aplikasi & Test
```powershell
# Jalankan unit test
pytest

# Jalankan Web UI lokal
streamlit run app/ui.py
```

---

## Panduan Backup & Pindah ke Device Lain

Project ini dirancang agar bisa dibackup dan dilanjutkan dengan Antigravity di device mana pun:

1. **Hubungkan ke Remote Git (GitHub / GitLab — disarankan *private repo*):**
   ```powershell
   git remote add origin <URL_REPO_KAMU>
   git push -u origin main
   ```
2. **Backup `.env` secara terpisah:** File `.env` sengaja tidak ikut ter-commit demi keamanan API key. Simpan nilainya di password manager atau catatan terenkripsi.
3. **Saat pindah ke device baru:**
   - Install **Python 3.11+**, **Git**, dan **FFmpeg**.
   - Clone repo: `git clone <URL_REPO_KAMU>`.
   - Ulangi langkah **Setup Awal** (buat `.venv`, `pip install -e ".[dev]"`, buat `.env`).
   - Buka folder project di **Antigravity** — `AGENTS.md` dan skill `.agents/skills/auto-clipping-playbook/` akan terbaca otomatis, lalu minta Antigravity membaca `docs/PROGRESS.md` untuk langsung melanjutkan pengerjaan dari titik terakhir.
