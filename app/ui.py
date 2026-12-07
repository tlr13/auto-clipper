"""Streamlit local Web UI for Auto Clipper (Manifest-First 2-Stage Workflow)."""

from __future__ import annotations

import streamlit as st

from auto_clipper.config import Settings

st.set_page_config(
    page_title="Auto Clipper",
    page_icon="🎬",
    layout="wide",
)


def main() -> None:
    settings = Settings.load()
    settings.ensure_directories()
    status = settings.check_environment()

    st.title("🎬 Auto Clipper")
    st.caption(
        "Hybrid AI Video Clipper — Local Whisper (VAD + Word Timestamps) "
        "+ Gemini Multi-Signal Analysis + Frame-Accurate FFmpeg"
    )

    with st.sidebar:
        st.header("Status Environment")
        st.write(
            f"- **FFmpeg**: {'Siap' if status['ffmpeg_available'] else 'Belum ditemukan di PATH'}"
        )
        st.write(
            f"- **Gemini API Key**: "
            f"{'Terkonfigurasi' if status['gemini_api_key_configured'] else 'Belum diisi di .env'}"
        )
        st.divider()
        st.subheader("Optimasi Aktif")
        st.code(
            f"GEMINI_MODEL={settings.gemini_model}\n"
            f"WHISPER_MODEL={settings.whisper_model} (VAD={settings.whisper_vad_filter}, "
            f"WORDS={settings.whisper_word_timestamps})\n"
            f"CLIP_RANGE={settings.default_min_clip_seconds}s-{settings.default_max_clip_seconds}s "
            f"(MAX={settings.default_max_clips})\n"
            f"PADDING=+{settings.clip_pad_start_seconds}s / +{settings.clip_pad_end_seconds}s\n"
            f"CHUNK={settings.transcript_chunk_minutes}m "
            f"(OVERLAP={settings.transcript_chunk_overlap_minutes}m)\n"
            f"AUDIO_LOUDNORM={settings.audio_loudnorm} (-14 LUFS)",
            language="ini",
        )

    st.info(
        "**Alur 2-Tahap (Manifest-First):** "
        "1) Analisis video & buat manifest kandidat klip (hemat CPU), "
        "2) Review/edit timestamp klip terbaik, lalu render hanya klip yang dipilih."
    )

    tab_youtube, tab_local = st.tabs(["YouTube URL (+ Heatmap)", "Video Lokal"])

    with tab_youtube:
        youtube_url = st.text_input(
            "Masukkan URL YouTube",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        if st.button("Tahap 1: Cari Klip dari YouTube", type="primary", disabled=not youtube_url):
            st.info(
                "Tahap 1 (yt-dlp + heatmap/chapters -> Whisper VAD -> Gemini -> Snap/Pad Manifest) "
                "siap dihubungkan saat implementasi Phase 1."
            )

    with tab_local:
        uploaded_file = st.file_uploader(
            "Upload file video lokal",
            type=["mp4", "mov", "mkv", "webm"],
        )
        if st.button(
            "Tahap 1: Cari Klip dari Video Lokal",
            type="primary",
            disabled=uploaded_file is None,
        ):
            st.info(
                "Tahap 1 (local ingest -> Whisper VAD -> Gemini -> Snap/Pad Manifest) "
                "siap dihubungkan saat implementasi Phase 1."
            )


if __name__ == "__main__":
    main()
