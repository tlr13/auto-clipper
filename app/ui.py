"""Streamlit local Web UI for Auto Clipper (Discovery + Multi-LLM + Face-Track + 9:16 Studio)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from auto_clipper.audio_assets import (
    StudioDefaults,
    ensure_default_audio_assets,
    list_available_bgm,
    list_available_sfx,
    load_studio_defaults,
    save_studio_defaults,
)
from auto_clipper.config import Settings
from auto_clipper.cookies import clear_cookies, inspect_cookies_file, save_cookies
from auto_clipper.diagnostics import (
    collect_hardware_diagnostics,
    format_diagnostics_report,
    upgrade_ytdlp,
)
from auto_clipper.discover import DISCOVERY_PRESETS, discover_viral_videos
from auto_clipper.editorial import (
    TTS_VOICE_CATALOG,
    evaluate_transformative_readiness,
    generate_editorial_commentary,
)
from auto_clipper.encoders import detect_video_encoder
from auto_clipper.gdrive import is_google_drive_url
from auto_clipper.i18n import UILanguage, t
from auto_clipper.ingest import save_uploaded_bytes
from auto_clipper.llm import DEFAULT_PROVIDER_BASE_URLS, DEFAULT_PROVIDER_MODELS
from auto_clipper.manual import (
    append_manual_clips_to_manifest,
    create_manual_manifest,
    parse_manual_clip_lines,
    parse_timestamp_to_seconds,
    populate_manual_clip_titles,
)
from auto_clipper.models import (
    CaptionLanguage,
    CaptionStyle,
    ClipCandidate,
    ClipManifest,
    ColorGradePreset,
    DiscoveredVideo,
    DiscoveryPlatform,
    EditorialCommentary,
    EditorialIntroMode,
    FacecamPosition,
    HardwareEncoderChoice,
    HookBannerStyle,
    HookDurationMode,
    HookTextSource,
    LayoutMode,
    LLMProvider,
    ManualClipSpec,
    MomentMix,
    OutroSfxMode,
    PipelineResult,
    RenderMode,
    RenderOptions,
    StoryBeat,
    StoryScript,
    StoryStyle,
    SubtitleSource,
    SubtitleTargetLanguage,
    SubtitleTranslationMode,
    TextCaseMode,
    TTSVoiceName,
    VoiceoverSource,
    WatermarkPosition,
    WatermarkType,
    format_timestamp,
)
from auto_clipper.nle_export import build_nle_zip_bytes
from auto_clipper.packaging import build_clips_zip_bytes
from auto_clipper.pipeline import (
    discover_clips,
    list_manifests,
    load_manifest,
    render_manifest,
    save_manifest,
)
from auto_clipper.profiles import (
    delete_profile,
    export_profile_json,
    import_profile_json,
    list_profiles,
    load_profile,
    save_profile,
)
from auto_clipper.qc import render_timeline_filmstrip
from auto_clipper.social import (
    export_manifest_captions,
    generate_social_captions,
    sync_existing_caption_sidecars,
)
from auto_clipper.story import generate_story_script
from auto_clipper.styling import STUDIO_FONTS
from auto_clipper.subtitles import (
    apply_edited_rows_to_segments,
    prepare_clip_subtitles,
    segments_to_editor_rows,
)
from auto_clipper.translate import TRANSLATION_LANGUAGE_NAMES

st.set_page_config(
    page_title="Auto Clipper Studio",
    page_icon="🎬",
    layout="wide",
)

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "distil-large-v3"]
GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-4-argon",
]

GEMINI_MODEL_LABELS: dict[str, str] = {
    "gemini-4-hydrogen": "gemini-4-hydrogen (Seimbang, auto-fallback 8 lapis)",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite (Tercepat & Hemat)",
    "gemini-3.6-flash": "gemini-3.6-flash (Cepat & Sangat Stabil)",
    "gemini-3.5-flash": "gemini-3.5-flash (Stabil & Tajam)",
    "gemini-4-argon": "gemini-4-argon (Reasoning Lebih Dalam)",
}

LLM_PROVIDER_LABELS: dict[LLMProvider, str] = {
    "gemini": "Google Gemini (Default — Interactions API)",
    "openrouter": "OpenRouter (Multi-Model Cloud)",
    "openai_compatible": "OpenAI-Compatible (OpenAI / Groq / DeepSeek)",
    "ollama": "Ollama (LLM Lokal Gratis)",
}

MOMENT_MIX_LABELS: dict[MomentMix, str] = {
    "balanced": "Balanced (Campuran Cerita + Hype)",
    "action": "Action / Streamer (Teriakan, Reaksi, Hype)",
    "dialogue": "Dialogue / Podcast (Hook, Cerita, Insight)",
}

LAYOUT_LABELS: dict[LayoutMode, str] = {
    "auto_ai": "🤖 AUTO AI — Smart Reframe (Single / Dual Speaker / Blur Fill)",
    "vertical_crop": "Vertikal 9:16 — Full Screen Crop (Support Face-Track)",
    "vertical_blur": "Vertikal 9:16 — Blurred Fill (Aman Podcast/Gameplay)",
    "vertical_split": "Vertikal 9:16 — Split Facecam + Gameplay (Streamer)",
    "vertical_dual_split": "Vertikal 9:16 — Dual Speaker Split (Podcast 2 Orang)",
    "portrait_crop": "Portrait 4:5 — Full Crop (1080×1350 Feed IG)",
    "portrait_blur": "Portrait 4:5 — Blurred Fill (1080×1350 Feed IG)",
    "square_crop": "Square 1:1 — Center/Face-Track Crop",
    "square_blur": "Square 1:1 — Blurred Fill (Feed IG/FB)",
    "original": "Original 16:9 (Tanpa Crop)",
}

FACECAM_LABELS: dict[FacecamPosition, str] = {
    "auto": "Auto-Detect Facecam (YuNet ONNX)",
    "mid_left": "Kiri Tengah (Kai Cenat / Among Us)",
    "top_right": "Kanan Atas (Standar Streamer)",
    "top_left": "Kiri Atas",
    "mid_right": "Kanan Tengah",
    "bottom_right": "Kanan Bawah",
    "bottom_left": "Kiri Bawah",
}

CAPTION_LABELS: dict[CaptionStyle, str] = {
    "hormozi": "Hormozi Pop (Kuning Aktif + Bold Besar)",
    "youtube_yellow": "Anton YouTube Yellow (Bold Tegas)",
    "mrbeast": "MrBeast Impact (Hijau Aktif)",
    "box_red": "Box Highlight Red (Kotak Merah Viral)",
    "box_yellow": "Box Highlight Yellow (Kotak Kuning Tegas)",
    "neon": "Cyber Neon Glow (Cyan Aktif)",
    "clean": "Clean Modern (Emas Halus)",
    "minimal_white": "Minimal Clean White (Inter Rapi)",
    "editorial_warm": "Editorial Warm (Poppins Amber)",
    "arcade_retro": "Retro Arcade (Bebas Magenta)",
    "none": "Tanpa Subtitle",
}

SUBTITLE_SOURCE_LABELS: dict[SubtitleSource, str] = {
    "gemini_audio": "Gemini Audio Multimodal (Terbaik Campur Bahasa + Bilingual — 1 req/klip)",
    "groq_whisper": "Groq Cloud Whisper (whisper-large-v3-turbo — Sangat Cepat)",
    "whisper": "Whisper Per-Klip (Lokal 0 Token — Cocok 1 Bahasa)",
    "captions": "Transkrip / YouTube Captions (Instan, bisa delay di live stream)",
}

SUBTITLE_TRANSLATION_LABELS: dict[SubtitleTranslationMode, str] = {
    "translate_en": "1 Baris Terjemahan (Rekomendasi Akun Global / Campur Bahasa)",
    "none": "Bahasa Asli Saja (Rekomendasi Akun Indonesia)",
    "bilingual_en": "Bilingual 2 Baris (Asli + Terjemahan di Bawah)",
}

HOOK_TEXT_SOURCE_LABELS: dict[HookTextSource, str] = {
    "title": "Judul Singkat Klip (Besar & Tegas — Rekomendasi)",
    "hook_line": "Kutipan Awal Dialog (Hook Line)",
}

HOOK_BANNER_STYLE_LABELS: dict[HookBannerStyle, str] = {
    "red_gradient": "🔴 Classic Red Pro · Gradasi Merah · Teks Putih",
    "white_pill": "⬜ Putih Bulat · Teks Hitam (Gaya Reels / TikTok)",
    "yellow_pill": "🟨 Kuning Bulat · Teks Hitam (Viral Highlight)",
    "black_pill": "⬛ Hitam Bulat · Teks Putih (Modern Pill)",
    "dark_box": "🎬 Kotak Gelap Klasik · Teks Putih (ASS)",
}

CAPTION_LANG_LABELS: dict[CaptionLanguage, str] = {
    "auto": "Otomatis (Ikuti bahasa video)",
    "en": "English (Target Global / US)",
    "id": "Bahasa Indonesia",
}

TEXT_CASE_LABELS: dict[TextCaseMode, str] = {
    "theme": "Ikuti Tema",
    "uppercase": "HURUF BESAR (UPPERCASE)",
    "title": "Title Case",
    "original": "Asli (Original)",
}

ENCODER_LABELS: dict[HardwareEncoderChoice, str] = {
    "auto": "Auto-Detect (GPU Terbaik -> CPU)",
    "qsv": "Intel QuickSync (h264_qsv)",
    "nvenc": "NVIDIA NVENC (h264_nvenc)",
    "amf": "AMD AMF (h264_amf)",
    "cpu": "CPU Software (libx264)",
}

WATERMARK_POS_LABELS: dict[WatermarkPosition, str] = {
    "top_right": "Kanan Atas",
    "top_left": "Kiri Atas",
    "bottom_right": "Kanan Bawah",
    "bottom_left": "Kiri Bawah",
    "center": "Tengah",
}

VOICEOVER_SOURCE_LABELS: dict[VoiceoverSource, str] = {
    "ai_tts": "🎙️ AI Host Otomatis (Gemini 3.8 TTS — Rekomendasi IG Reels)",
    "custom_file": "🎧 Upload Rekaman Suara Sendiri (MP3 / WAV / M4A)",
    "none": "Tanpa Voiceover (Visual Transformatif Saja)",
}

EDITORIAL_INTRO_MODE_LABELS: dict[EditorialIntroMode, str] = {
    "cold_open": "⚡ Cold-Open Teaser Klimaks + Narator (Struktur Non-Linear — Terbaik)",
    "overlay_duck": "🎚️ Overlay di Awal Klip + Auto-Duck Audio Asli (Durasi Tetap)",
}

STORY_STYLE_LABELS: dict[StoryStyle, str] = {
    "breakdown": "Breakdown / Analisis Kronologis (Setup → Eskalasi → Payoff)",
    "top_moments": "Top Moments Countdown (#3 → #2 → #1 Klimaks)",
    "recap": "Fast Stream Recap (Ringkas, Cepat, Mengalir)",
}

COLOR_GRADE_LABELS: dict[ColorGradePreset, str] = {
    "none": "Asli (Tanpa Color Grading)",
    "auto": "✨ Auto Per-Clip (Signalstats Terukur ±8%)",
    "subtle": "Subtle Clean (Kontras Halus & Natural)",
    "neutral_punch": "Neutral Punch (S-Curve Tajam & Cerah)",
    "warm_cinematic": "Warm Cinematic (Hangat & Film Look)",
}


def _on_transformative_toggle() -> None:
    """Sync default editorial & pacing presets safely before widgets instantiate."""
    enabled = bool(st.session_state.get("studio_transformative_mode", False))
    st.session_state["studio_vo_source"] = "ai_tts" if enabled else "none"
    st.session_state["studio_dyn_zoom"] = enabled
    st.session_state["studio_progress_bar"] = enabled
    st.session_state["studio_editorial_badge"] = enabled
    # Keep dead-air jump-cut opt-in so gaming/action clips preserve exact user-trimmed duration
    if not enabled:
        st.session_state["studio_dead_air_cut"] = False
    st.session_state["studio_color_grade"] = "auto" if enabled else "none"


def _persist_uploaded_asset(uploaded_file: object, uploads_dir: Path, prefix: str) -> Path | None:
    """Save an uploaded Streamlit asset (logo/BGM/SFX) into `uploads_dir` and return its Path."""
    if uploaded_file is None:
        return None
    name = getattr(uploaded_file, "name", "")
    getval = getattr(uploaded_file, "getvalue", None)
    if not name or getval is None:
        return None
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{prefix}_{Path(name).name}"
    target = uploads_dir / safe_name
    target.write_bytes(getval())
    return target


def _render_social_caption_box(
    clip: ClipCandidate,
    *,
    key_prefix: str,
    expanded: bool = False,
) -> None:
    """Display copy-ready YouTube Shorts, TikTok, and IG/FB Reels captions for a clip."""
    pack = clip.social_caption
    if pack is None:
        return

    with st.expander(
        "📋 Caption Siap Upload (YouTube Shorts · TikTok · IG/FB Reels)",
        expanded=expanded,
    ):
        t_yt, t_tt, t_ig = st.tabs(["YouTube Shorts", "TikTok", "IG & FB Reels"])
        with t_yt:
            st.caption("Judul YouTube Shorts (klik ikon copy di kanan atas):")
            st.code(pack.youtube_title, language=None)
            st.caption("Deskripsi YouTube Shorts:")
            st.code(pack.youtube_description, language=None)
        with t_tt:
            st.caption("Caption TikTok:")
            st.code(pack.tiktok_caption, language=None)
        with t_ig:
            st.caption("Caption Instagram & Facebook Reels:")
            st.code(pack.reels_caption, language=None)

        st.download_button(
            label="Unduh Caption (.txt)",
            data=pack.to_copy_text(clip_title=clip.title).encode("utf-8"),
            file_name=f"{key_prefix}.caption.txt",
            mime="text/plain",
            key=f"dl_cap_{key_prefix}",
        )


def _render_heatmap_timeline(manifest: ClipManifest, lang: UILanguage) -> None:
    """Render an interactive Altair timeline showing heatmap, audio excitement, and clip spans."""
    has_hm = bool(manifest.source.heatmap)
    has_ex = bool(manifest.source.excitement_peaks)
    has_clips = bool(manifest.candidates)
    if not (has_hm or has_ex or has_clips):
        return

    with st.expander(t("heatmap_title", lang), expanded=True):
        layers: list[alt.Chart] = []

        if has_clips:
            clip_rows = [
                {
                    "start_min": round(c.start_seconds / 60.0, 3),
                    "end_min": round(c.end_seconds / 60.0, 3),
                    "y0": 0.0,
                    "y1": 100.0,
                    "label": f"#{i + 1} {c.title}",
                    "range": (
                        f"{format_timestamp(c.start_seconds)} - {format_timestamp(c.end_seconds)}"
                    ),
                    "score": c.overall_score,
                    "status": "Selected" if c.selected else "Skipped",
                }
                for i, c in enumerate(manifest.candidates)
            ]
            clip_df = pd.DataFrame(clip_rows)
            clip_layer = (
                alt.Chart(clip_df)
                .mark_rect(opacity=0.22, stroke="#FF4B4B", strokeWidth=1)
                .encode(
                    x=alt.X("start_min:Q", title="Timeline (Menit / Minutes)"),
                    x2="end_min:Q",
                    y=alt.Y("y0:Q", scale=alt.Scale(domain=[0, 100]), title="Intensity (%)"),
                    y2="y1:Q",
                    color=alt.condition(
                        alt.datum.status == "Selected",
                        alt.value("#FF4B4B"),
                        alt.value("#888888"),
                    ),
                    tooltip=["label:N", "range:N", "score:Q", "status:N"],
                )
            )
            layers.append(clip_layer)

        if has_hm:
            hm_rows = [
                {
                    "time_min": round(((pt.start_time + pt.end_time) / 2.0) / 60.0, 3),
                    "intensity": round(pt.value * 100.0, 1),
                    "ts": format_timestamp(pt.start_time),
                }
                for pt in manifest.source.heatmap
            ]
            hm_df = pd.DataFrame(hm_rows)
            hm_layer = (
                alt.Chart(hm_df)
                .mark_area(line={"color": "#2E86DE"}, opacity=0.28, color="#2E86DE")
                .encode(
                    x=alt.X("time_min:Q", title="Timeline (Menit / Minutes)"),
                    y=alt.Y("intensity:Q", scale=alt.Scale(domain=[0, 100]), title="Intensity (%)"),
                    tooltip=["ts:N", "intensity:Q"],
                )
            )
            layers.append(hm_layer)

        if has_ex:
            ex_rows = [
                {
                    "time_min": round(pt.start_time / 60.0, 3),
                    "score_pct": round(pt.score * 100.0, 1),
                    "jump_db": round(pt.loudness_jump_db, 1),
                    "ts": format_timestamp(pt.start_time),
                }
                for pt in manifest.source.excitement_peaks
            ]
            ex_df = pd.DataFrame(ex_rows)
            ex_layer = (
                alt.Chart(ex_df)
                .mark_point(filled=True, size=65, color="#FF9F1C")
                .encode(
                    x="time_min:Q",
                    y=alt.Y("score_pct:Q", scale=alt.Scale(domain=[0, 100])),
                    tooltip=["ts:N", "score_pct:Q", "jump_db:Q"],
                )
            )
            layers.append(ex_layer)

        chart = alt.layer(*layers).properties(height=210).interactive()
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Biru = YouTube Most Replayed Heatmap · Oranye = Audio Excitement Spikes · "
            "Merah = Rentang Klip Terpilih"
            if lang == "id"
            else "Blue = YouTube Most Replayed Heatmap · Orange = Audio Excitement Spikes · "
            "Red = Selected Clip Spans"
        )


def _format_views(views: int | None) -> str:
    if views is None:
        return "-"
    if views >= 1_000_000:
        return f"{views / 1_000_000:.1f}M"
    if views >= 1_000:
        return f"{views / 1_000:.1f}K"
    return str(views)


def _render_cookies_manager(base_settings: Settings, lang: UILanguage) -> None:
    """Sidebar expander to upload/paste/clear Netscape or JSON YouTube cookies."""
    info = inspect_cookies_file(base_settings.cookies_path)
    badge = (
        f"Aktif ({info['count']} cookies)"
        if info["exists"]
        else ("Belum diisi" if lang == "id" else "Not set")
    )
    with st.expander(f"{t('cookies_header', lang)} · {badge}", expanded=False):
        if info["exists"]:
            if info["has_youtube_auth"]:
                st.success(f"Cookies YouTube siap ({info['count']} entri, auth terdeteksi).")
            else:
                st.info(f"Cookies tersimpan ({info['count']} entri).")
        else:
            st.caption(
                "Gunakan jika YouTube memunculkan error *'Sign in to confirm you're not a bot'*. "
                "Mendukung format Netscape `.txt` atau JSON (Cookie-Editor)."
                if lang == "id"
                else "Use when YouTube blocks downloads with bot verification. "
                "Accepts Netscape `.txt` or JSON browser exports."
            )

        uploaded_cookie = st.file_uploader(
            "Upload cookies (.txt / .json)",
            type=["txt", "json"],
            key="cookies_file_uploader",
        )
        pasted_cookie = st.text_area(
            "Atau paste isi cookies di sini",
            height=90,
            placeholder="# Netscape HTTP Cookie File ... atau [{...}]",
            key="cookies_text_input",
        )
        c_save, c_clear = st.columns(2)
        with c_save:
            if st.button("Simpan Cookies", width="stretch", key="btn_save_cookies"):
                raw = (
                    uploaded_cookie.getvalue().decode("utf-8", errors="ignore")
                    if uploaded_cookie is not None
                    else pasted_cookie
                )
                try:
                    _, count = save_cookies(raw, base_settings.cookies_path)
                    st.success(f"Tersimpan ({count} cookies).")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        with c_clear:
            if st.button(
                "Hapus Cookies",
                disabled=not info["exists"],
                width="stretch",
                key="btn_clear_cookies",
            ):
                clear_cookies(base_settings.cookies_path)
                st.info("Cookies dihapus.")
                st.rerun()


def _render_sidebar(base_settings: Settings) -> tuple[Settings, MomentMix, bool, UILanguage]:
    """Render environment status, Multi-LLM provider, cookies, signals, and manifest loader."""
    with st.sidebar:
        lang: UILanguage = st.radio(
            t("ui_language", "id"),
            options=["id", "en"],
            format_func=lambda code: "🇮🇩 Bahasa Indonesia" if code == "id" else "🇺🇸 English",
            horizontal=True,
            key="ui_language",
        )

        status = base_settings.check_environment()
        ffmpeg_exe = base_settings.resolve_ffmpeg_bin()

        st.header(t("env_status", lang))
        if status["ffmpeg_available"] and ffmpeg_exe:
            enc = detect_video_encoder(
                ffmpeg_exe,
                prefer_hardware=base_settings.use_hardware_encoder,
            )
            enc_tag = f"{enc.name} ({'GPU' if enc.is_hardware else 'CPU'})"
            st.success(f"FFmpeg: Siap · `{enc_tag}`")
        else:
            st.error("FFmpeg: Belum ditemukan di PATH")

        asset_bits = [
            f"YuNet ONNX: {'✅' if status['yunet_available'] else '❌'}",
            f"Fonts: {'✅' if status['fonts_available'] else '❌'}",
            f"Cookies: {'✅' if status['cookies_configured'] else '⚪'}",
        ]
        st.caption(" · ".join(asset_bits))

        st.divider()
        st.subheader(t("ai_provider_header", lang))
        provider_options: list[LLMProvider] = [
            "gemini",
            "openrouter",
            "openai_compatible",
            "ollama",
        ]
        default_prov_idx = (
            provider_options.index(base_settings.llm_provider)  # type: ignore[arg-type]
            if base_settings.llm_provider in provider_options
            else 0
        )
        llm_provider: LLMProvider = st.selectbox(
            "Provider AI",
            options=provider_options,
            index=default_prov_idx,
            format_func=lambda p: LLM_PROVIDER_LABELS[p],
        )

        selected_gemini_model = base_settings.gemini_model
        openai_base_url = base_settings.openai_base_url
        openai_api_key = base_settings.openai_api_key
        openai_model = base_settings.openai_model

        if llm_provider == "gemini":
            model_options = list(GEMINI_MODELS)
            if base_settings.gemini_model not in model_options:
                model_options.insert(0, base_settings.gemini_model)
            selected_gemini_model = st.selectbox(
                "Model Gemini Analisis",
                options=model_options,
                index=model_options.index(base_settings.gemini_model),
                format_func=lambda m: GEMINI_MODEL_LABELS.get(m, m),
            )
            if status["gemini_api_key_configured"]:
                st.success(f"Gemini API: Siap ({selected_gemini_model})")
            else:
                st.warning("GEMINI_API_KEY belum diisi di `.env`")
        else:
            default_url = openai_base_url or DEFAULT_PROVIDER_BASE_URLS.get(llm_provider, "")
            default_mod = openai_model or DEFAULT_PROVIDER_MODELS.get(llm_provider, "")
            openai_base_url = st.text_input(
                "Base URL API",
                value=default_url,
                key=f"base_url_{llm_provider}",
            )
            openai_model = st.text_input(
                "Nama Model",
                value=default_mod,
                key=f"model_{llm_provider}",
            )
            if llm_provider != "ollama":
                openai_api_key = st.text_input(
                    "API Key",
                    value=openai_api_key,
                    type="password",
                    key=f"api_key_{llm_provider}",
                )
            else:
                st.caption("Ollama lokal tidak membutuhkan API key (`ollama serve`).")

        enable_refinement = st.checkbox(
            "2-Pass AI Refinement (Global Rank + Boundary Polish)",
            value=base_settings.enable_multi_pass_refinement,
            help="Membandingkan semua kandidat secara global lalu memoles awal/akhir kalimat "
            "agar tidak dimulai di kata sambung atau berhenti sebelum punchline.",
        )
        st.checkbox(
            "Mode Auto-Highlight Lokal (0 Token / Tanpa API Key)",
            value=False,
            help="Pilih momen terbaik secara lokal memakai lonjakan energi audio, heatmap "
            "YouTube, dan kata kunci — 100% gratis tanpa memanggil LLM.",
            key="sidebar_local_heuristic",
        )
        st.text_input(
            "🎯 Fokus Momen AI (opsional)",
            placeholder="Mis: debat panas, momen lucu, plot twist...",
            help="Arahkan AI (atau mode lokal) memprioritaskan topik/reaksi tertentu.",
            key="sidebar_focus_prompt",
        )

        st.divider()
        st.subheader(t("speed_signals_header", lang))
        groq_key_input = st.text_input(
            "Groq API Key (Opsional — Cloud Whisper Cepat)",
            value=base_settings.groq_api_key,
            type="password",
            help="Gratis di console.groq.com/keys untuk transkripsi whisper-large-v3-turbo cepat.",
            key="sidebar_groq_api_key",
        )
        st.checkbox(
            "Gunakan Groq Cloud Whisper (saat transkripsi)",
            value=bool(base_settings.groq_api_key),
            disabled=not bool(groq_key_input.strip()),
            key="sidebar_use_groq_whisper",
        )
        audio_first = st.checkbox(
            "Audio-First (Unduh audio saja dulu)",
            value=base_settings.audio_first_youtube,
        )
        prefer_yt_captions = st.checkbox(
            "YouTube Captions Instan (sebelum Whisper)",
            value=base_settings.prefer_youtube_captions,
        )
        enable_excitement = st.checkbox(
            "Audio Excitement Detector",
            value=base_settings.enable_audio_excitement,
        )

        mix_options: list[MomentMix] = ["balanced", "action", "dialogue"]
        default_mix: MomentMix = (
            st.session_state.get("preferred_moment_mix")
            or (
                base_settings.default_moment_mix
                if base_settings.default_moment_mix in mix_options
                else "balanced"
            )
        )
        moment_mix: MomentMix = st.selectbox(
            "Mode Kurasi (Moment Mix)",
            options=mix_options,
            index=mix_options.index(default_mix),
            format_func=lambda m: MOMENT_MIX_LABELS[m],
        )

        _render_cookies_manager(base_settings, lang)

        st.divider()
        st.subheader(t("clip_rules_header", lang))
        default_whisper_idx = (
            WHISPER_MODELS.index(base_settings.whisper_model)
            if base_settings.whisper_model in WHISPER_MODELS
            else 2
        )
        whisper_model = st.selectbox(
            "Model Whisper Lokal (Fallback)",
            options=WHISPER_MODELS,
            index=default_whisper_idx,
        )
        col_min, col_max = st.columns(2)
        with col_min:
            min_clip = st.number_input(
                "Min (dtk)",
                min_value=5,
                max_value=180,
                value=base_settings.default_min_clip_seconds,
                step=5,
            )
        with col_max:
            max_clip = st.number_input(
                "Max (dtk)",
                min_value=10,
                max_value=300,
                value=max(base_settings.default_max_clip_seconds, int(min_clip) + 5),
                step=5,
            )

        max_clips = st.slider(
            "Maksimal Jumlah Klip",
            min_value=1,
            max_value=15,
            value=base_settings.default_max_clips,
        )
        audio_loudnorm = st.checkbox(
            "Normalisasi Audio -14 LUFS",
            value=base_settings.audio_loudnorm,
        )
        force_retranscribe = st.checkbox(
            "Paksa Transkripsi Ulang (abaikan cache)",
            value=False,
        )

        st.divider()
        st.subheader(t("manifest_history", lang))
        manifests = list_manifests(base_settings)
        if manifests:
            selected_file = st.selectbox(
                "Buka manifest tersimpan",
                options=manifests,
                format_func=lambda p: p.name.replace(".manifest.json", ""),
            )
            if st.button(t("load_manifest", lang), width="stretch"):
                st.session_state["active_manifest"] = load_manifest(selected_file)
                st.session_state["active_manifest_path"] = selected_file
                st.session_state["manifest_ui_ver"] = (
                    int(st.session_state.get("manifest_ui_ver", 0)) + 1
                )
                st.session_state["render_result"] = None
                st.session_state["last_render_options"] = None
                st.session_state["last_status_error"] = None
                st.rerun()
        else:
            st.caption("Belum ada manifest tersimpan di `data/manifests/`.")

        with st.expander("🔧 Maintenance & Diagnostik", expanded=False):
            if st.button(
                "⬆️ Update yt-dlp (Fix HTTP 403)",
                width="stretch",
                key="btn_upgrade_ytdlp",
            ):
                with st.spinner("Memperbarui yt-dlp..."):
                    ok_upd, msg_upd = upgrade_ytdlp()
                if ok_upd:
                    st.success(msg_upd)
                else:
                    st.error(msg_upd)
            diag_info = collect_hardware_diagnostics(base_settings)
            st.caption(
                f"Encoder: `{diag_info['encoder']}` · yt-dlp: `{diag_info['yt_dlp']}` · "
                f"CPU: `{diag_info['cpu_threads']}T`"
            )
            with st.popover("📋 Copy Diagnostics Report", width="stretch"):
                st.code(format_diagnostics_report(diag_info), language="text")

    runtime_settings = replace(
        base_settings,
        llm_provider=llm_provider,
        gemini_model=selected_gemini_model,
        openai_api_key=openai_api_key.strip(),
        openai_base_url=openai_base_url.strip(),
        openai_model=openai_model.strip(),
        groq_api_key=groq_key_input.strip(),
        enable_multi_pass_refinement=enable_refinement,
        audio_first_youtube=audio_first,
        prefer_youtube_captions=prefer_yt_captions,
        enable_audio_excitement=enable_excitement,
        default_moment_mix=moment_mix,
        whisper_model=whisper_model,
        default_min_clip_seconds=int(min_clip),
        default_max_clip_seconds=int(max_clip),
        default_max_clips=int(max_clips),
        audio_loudnorm=audio_loudnorm,
    )
    return runtime_settings, moment_mix, force_retranscribe, lang


def _queue_discovery(source_input: str, source_type: str, label: str) -> None:
    """Queue a Stage 1 discovery job so it runs in the prominent top full-width status panel."""
    st.session_state["pending_discovery"] = {
        "source_input": source_input,
        "source_type": source_type,
        "label": label,
    }
    st.session_state["last_status_error"] = None
    st.session_state["last_status_notice"] = None
    st.rerun()


def _queue_manual_job(
    source_input: str,
    source_type: str,
    label: str,
    specs: list[ManualClipSpec],
    *,
    auto_title_when_blank: bool,
    auto_title_now: bool,
    title_language: CaptionLanguage,
) -> None:
    """Queue a Manual Timestamp manifest creation job in the prominent top status panel."""
    st.session_state["pending_manual"] = {
        "source_input": source_input,
        "source_type": source_type,
        "label": label,
        "specs": [s.model_dump() for s in specs],
        "auto_title_when_blank": auto_title_when_blank,
        "auto_title_now": auto_title_now,
        "title_language": title_language,
    }
    st.session_state["last_status_error"] = None
    st.session_state["last_status_notice"] = None
    st.rerun()


def _run_manual_job(job: dict[str, object], settings: Settings) -> None:
    """Execute Manual Timestamp manifest setup (metadata-only + optional clip auto-titling)."""
    started = time.perf_counter()
    label = str(job.get("label") or "Klip Manual")
    raw_specs = job.get("specs") or []
    specs = [ManualClipSpec.model_validate(item) for item in raw_specs]  # type: ignore[union-attr]
    auto_when_blank = bool(job.get("auto_title_when_blank", True))
    auto_now = bool(job.get("auto_title_now", True))
    title_lang: CaptionLanguage = str(job.get("title_language") or "auto")  # type: ignore[assignment]

    with st.status(
        f"✂️ Menyiapkan {len(specs)} klip manual dari '{label}'...",
        expanded=True,
    ) as status_box:
        try:

            def _log(msg: str) -> None:
                elapsed = time.perf_counter() - started
                st.write(f"• `[+{elapsed:.1f}s]` {msg}")

            manifest, manifest_path = create_manual_manifest(
                str(job["source_input"]),
                str(job["source_type"]),  # type: ignore[arg-type]
                specs,
                settings,
                auto_title_when_blank=auto_when_blank,
                auto_title_now=auto_now,
                title_language=title_lang,
                progress_callback=_log,
            )
            total_s = time.perf_counter() - started
            st.session_state["active_manifest"] = manifest
            st.session_state["active_manifest_path"] = manifest_path
            st.session_state["manifest_ui_ver"] = (
                int(st.session_state.get("manifest_ui_ver", 0)) + 1
            )
            st.session_state["render_result"] = None
            st.session_state["last_status_error"] = None
            pending_auto = sum(1 for c in manifest.candidates if c.needs_auto_title)
            auto_note = (
                f" ({pending_auto} klip akan dibuatkan judul otomatis saat Render)"
                if pending_auto > 0
                else ""
            )
            st.session_state["last_status_notice"] = (
                f"Klip manual siap dalam {total_s:.1f} detik! "
                f"{len(manifest.candidates)} klip dari **{manifest.source.title}**{auto_note} "
                "siap direview & dirender di **Tahap 2**."
            )
            status_box.update(
                label=(
                    f"Klip manual siap ({total_s:.1f} dtk) — "
                    f"{len(manifest.candidates)} klip dimuat ke Studio!"
                ),
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            st.session_state["last_status_error"] = str(exc)
            status_box.update(label="Gagal menyiapkan klip manual", state="error", expanded=True)
            st.error(str(exc))


def _run_discovery(
    source_input: str,
    source_type: str,
    label: str,
    settings: Settings,
    *,
    moment_mix: MomentMix,
    force_retranscribe: bool,
) -> None:
    """Execute Stage 1 (Discover) in a prominent full-width container with elapsed timer."""
    started = time.perf_counter()
    with st.status(f"Tahap 1: Menganalisis '{label}'...", expanded=True) as status_box:
        try:

            def _log(msg: str) -> None:
                elapsed = time.perf_counter() - started
                st.write(f"• `[+{elapsed:.1f}s]` {msg}")

            manifest, manifest_path = discover_clips(
                source_input,
                source_type,  # type: ignore[arg-type]
                settings,
                moment_mix=moment_mix,
                force_retranscribe=force_retranscribe,
                focus_prompt=str(st.session_state.get("sidebar_focus_prompt") or ""),
                use_local_heuristic=bool(st.session_state.get("sidebar_local_heuristic", False)),
                use_groq_whisper=bool(
                    st.session_state.get("sidebar_use_groq_whisper", False)
                    and settings.groq_api_key
                ),
                progress_callback=_log,
            )
            total_s = time.perf_counter() - started
            st.session_state["active_manifest"] = manifest
            st.session_state["active_manifest_path"] = manifest_path
            st.session_state["render_result"] = None
            st.session_state["last_status_error"] = None
            st.session_state["last_status_notice"] = (
                f"Tahap 1 selesai dalam {total_s:.1f} detik! "
                f"{len(manifest.candidates)} kandidat klip dari **{manifest.source.title}** "
                "siap direview dan dirender di bagian **Tahap 2** di bawah."
            )
            status_box.update(
                label=(
                    f"Tahap 1 selesai ({total_s:.1f} dtk) — "
                    f"{len(manifest.candidates)} kandidat klip ditemukan!"
                ),
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            st.session_state["last_status_error"] = str(exc)
            status_box.update(label="Tahap 1 gagal", state="error", expanded=True)
            st.error(str(exc))


def _render_viral_discovery_tab(api_ready: bool, settings: Settings) -> None:
    """Render Viral Video Auto-Discovery tab for YouTube & Twitch with cookies support."""
    st.caption(
        "Cari video/VOD YouTube & Twitch yang sedang naik cepat berdasarkan "
        "**Viral Velocity (views/jam)**, durasi ideal, dan opsi cek *Most Replayed heatmap*."
    )

    preset_keys = [*DISCOVERY_PRESETS.keys(), "custom"]
    top_p1, top_p2 = st.columns([3, 2])
    with top_p1:
        selected_preset = st.selectbox(
            "Pilih Preset Niche / Streamer",
            options=preset_keys,
            format_func=lambda k: (
                DISCOVERY_PRESETS[k].label
                if k in DISCOVERY_PRESETS
                else "Custom — Ketik Kata Kunci, Username Twitch, atau URL Channel"
            ),
        )
    with top_p2:
        default_plat: DiscoveryPlatform = (
            DISCOVERY_PRESETS[selected_preset].default_platform
            if selected_preset in DISCOVERY_PRESETS
            else "both"
        )
        plat_options: list[DiscoveryPlatform] = ["both", "youtube", "twitch"]
        plat_labels: dict[DiscoveryPlatform, str] = {
            "both": "🔴🟣 YouTube + Twitch",
            "youtube": "🔴 YouTube Saja",
            "twitch": "🟣 Twitch Saja",
        }
        selected_platform: DiscoveryPlatform = st.selectbox(
            "Platform Sumber",
            options=plat_options,
            index=plat_options.index(default_plat),
            format_func=lambda p: plat_labels[p],
            key=f"discovery_platform_{selected_preset}",
        )

    custom_input = ""
    if selected_preset == "custom":
        custom_input = st.text_input(
            "Kata kunci, username Twitch, atau URL Channel (pisahkan koma jika lebih dari satu)",
            placeholder="Contoh: caseoh, kaicenat, Windah Basudara, atau https://www.twitch.tv/xqc",
        )
        if selected_platform in {"twitch", "both"}:
            st.caption(
                "Tip Twitch (tanpa API key): ketik **nama/username streamer** "
                "(mis. `caseoh`, `kaicenat`, `xqc`, `jynxzi`) atau tempel **URL channel Twitch** "
                "untuk memunculkan VOD arsip Twitch."
            )
    else:
        preset = DISCOVERY_PRESETS[selected_preset]
        info_parts: list[str] = []
        if preset.queries and selected_platform in {"youtube", "both"}:
            info_parts.append(f"YouTube: `{'`, `'.join(preset.queries)}`")
        if preset.twitch_channels and selected_platform in {"twitch", "both"}:
            info_parts.append(
                f"Twitch: `{'`, `'.join('@' + c for c in preset.twitch_channels)}`"
            )
        if info_parts:
            st.caption(" · ".join(info_parts))
        elif selected_platform == "twitch":
            st.info(
                "Preset ini belum punya daftar channel Twitch bawaan—pilih preset "
                "**🟣 Twitch Streamer Viral** atau mode **Custom** untuk mengetik username Twitch."
            )

    opt_col1, opt_col2, opt_col3 = st.columns([1, 1, 1])
    with opt_col1:
        min_minutes = st.number_input("Durasi minimal (menit)", min_value=1, max_value=60, value=5)
    with opt_col2:
        max_results = st.slider("Jumlah rekomendasi", min_value=3, max_value=15, value=8)
    with opt_col3:
        probe_heatmap = st.checkbox(
            "Cek Heatmap Top 3 (YouTube)",
            value=False,
            disabled=selected_platform == "twitch",
        )

    can_search = selected_preset != "custom" or bool(custom_input.strip())
    if st.button("Cari Video Berpotensi Viral", type="primary", disabled=not can_search):
        targets = (
            [t_item.strip() for t_item in custom_input.split(",") if t_item.strip()]
            if selected_preset == "custom"
            else list(DISCOVERY_PRESETS[selected_preset].queries)
        )
        preset_twitch = (
            list(DISCOVERY_PRESETS[selected_preset].twitch_channels)
            if selected_preset in DISCOVERY_PRESETS
            else []
        )
        with st.status("Memindai kandidat video viral...", expanded=True) as search_box:
            try:
                found = discover_viral_videos(
                    targets,
                    platform=selected_platform,
                    twitch_channels=preset_twitch,
                    per_query_limit=6,
                    max_results=int(max_results),
                    min_duration_seconds=int(min_minutes) * 60,
                    probe_heatmap_top_k=(
                        3 if (probe_heatmap and selected_platform != "twitch") else 0
                    ),
                    cookies_file=settings.resolve_cookies_file(),
                    progress_callback=lambda msg: st.write(f"• {msg}"),
                )
                st.session_state["discovered_videos"] = found
                if selected_preset in DISCOVERY_PRESETS:
                    st.session_state["preferred_moment_mix"] = DISCOVERY_PRESETS[
                        selected_preset
                    ].default_moment_mix
                search_box.update(
                    label=f"Ditemukan {len(found)} kandidat video berpotensi viral!",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                search_box.update(label="Pencarian gagal", state="error", expanded=True)
                st.error(str(exc))

    discovered: list[DiscoveredVideo] = st.session_state.get("discovered_videos") or []
    if discovered:
        st.markdown(f"#### Hasil Rekomendasi ({len(discovered)} Video)")
        cols = st.columns(2)
        for idx, vid in enumerate(discovered):
            with cols[idx % 2]:
                with st.container(border=True):
                    if vid.thumbnail_url and vid.thumbnail_url.startswith(("http://", "https://")):
                        try:
                            st.image(vid.thumbnail_url, width="stretch")
                        except Exception:
                            pass
                    plat_badge = (
                        "🟣 Twitch"
                        if vid.platform == "twitch"
                        else ("🔴 YouTube" if vid.platform == "youtube" else "🎬 Video")
                    )
                    st.markdown(f"**{idx + 1}. {vid.title}**")
                    dur_label = (
                        format_timestamp(vid.duration_seconds) if vid.duration_seconds else "-"
                    )
                    hm_badge = (
                        " · Heatmap: Ada"
                        if vid.has_heatmap is True
                        else (" · Heatmap: Tidak" if vid.has_heatmap is False else "")
                    )
                    vph_str = (
                        f" · `{_format_views(int(vid.views_per_hour))}/jam`"
                        if vid.views_per_hour > 0
                        else ""
                    )
                    st.caption(
                        f"{plat_badge} · {vid.channel} · Durasi `{dur_label}` · "
                        f"Views `{_format_views(vid.view_count)}`"
                        f"{vph_str} · **Viral Score `{vid.viral_score}/100`**{hm_badge}"
                    )
                    if st.button(
                        "Pilih & Analisis Klip Video Ini",
                        key=f"pick_viral_{idx}_{vid.video_id}",
                        type="primary",
                        disabled=not api_ready,
                        width="stretch",
                    ):
                        _queue_discovery(vid.url, "youtube", vid.title[:50])


def _render_manual_clip_tab(settings: Settings, lang: UILanguage) -> None:
    """Render Stage 1 tab for clipping exact known timestamps from Twitch/YouTube/Local VODs."""
    st.caption(
        "Sudah tahu timestamp momen terbaik di replay livestream **Twitch / YouTube / Kick** "
        "(atau file lokal)? Masukkan rentang waktunya langsung di sini — **tanpa unduh VOD penuh** "
        "dan **tanpa analisis AI seluruh video**!"
        if lang == "id"
        else "Already know the exact timestamps from a **Twitch / YouTube / Kick** VOD (or local "
        "file)? Enter them here to jump straight to Studio rendering without full-VOD analysis!"
    )

    src_mode = st.radio(
        "Sumber Replay / Video",
        options=["url", "local"],
        format_func=lambda m: (
            "🔗 URL Replay (YouTube / Twitch / Kick / Google Drive)"
            if m == "url"
            else "📁 File Video Lokal"
        ),
        horizontal=True,
        key="manual_source_mode",
    )

    manual_url = ""
    manual_upload = None
    if src_mode == "url":
        manual_url = st.text_input(
            "URL Replay Livestream / Video",
            placeholder="https://www.twitch.tv/videos/... atau https://www.youtube.com/watch?v=...",
            key="manual_source_url",
        )
        if manual_url.strip() and is_google_drive_url(manual_url):
            st.info("Link **Google Drive** terdeteksi otomatis! Pastikan file dibagikan publik.")
    else:
        manual_upload = st.file_uploader(
            "Upload file video lokal",
            type=["mp4", "mov", "mkv", "webm"],
            key="manual_local_upload",
        )

    input_mode = st.radio(
        "Cara Memasukkan Timestamp",
        options=["form", "paste"],
        format_func=lambda m: (
            "📝 Form Baris (Mudah — ketik Mulai, Selesai, Judul)"
            if m == "form"
            else "📋 Quick Paste (Tempel Banyak Timestamp Sekaligus)"
        ),
        horizontal=True,
        key="manual_input_mode",
    )

    parsed_specs: list[ManualClipSpec] = []
    parse_errors: list[str] = []

    if input_mode == "form":
        if "manual_row_count" not in st.session_state:
            st.session_state["manual_row_count"] = 1

        row_count = int(st.session_state["manual_row_count"])
        st.caption(
            "Format waktu fleksibel: `HH:MM:SS` (`01:23:10`), `MM:SS` (`15:30`), "
            "`1h23m10s`, atau detik (`95`). **Kosongkan kolom Judul** agar dibuatkan otomatis."
        )

        for r_idx in range(row_count):
            c_start, c_end, c_title, c_dur = st.columns([1.2, 1.2, 2.4, 0.9])
            with c_start:
                raw_start = st.text_input(
                    f"Mulai #{r_idx + 1}",
                    placeholder="01:23:10",
                    key=f"manual_form_start_{r_idx}",
                )
            with c_end:
                raw_end = st.text_input(
                    f"Selesai #{r_idx + 1}",
                    placeholder="01:23:55",
                    key=f"manual_form_end_{r_idx}",
                )
            with c_title:
                raw_title = st.text_input(
                    f"Judul #{r_idx + 1} (opsional)",
                    placeholder="Kosongkan -> otomatis dibuatkan dari klip",
                    key=f"manual_form_title_{r_idx}",
                )
            with c_dur:
                st.write("")
                st.write("")
                if raw_start.strip() or raw_end.strip():
                    try:
                        s_val = parse_timestamp_to_seconds(raw_start)
                        e_val = parse_timestamp_to_seconds(raw_end)
                        if e_val <= s_val:
                            parse_errors.append(
                                f"Baris #{r_idx + 1}: waktu selesai harus > waktu mulai."
                            )
                            st.caption("⚠️ Selesai ≤ Mulai")
                        else:
                            parsed_specs.append(
                                ManualClipSpec(
                                    start_seconds=s_val,
                                    end_seconds=e_val,
                                    title=raw_title.strip(),
                                )
                            )
                            st.caption(f"✅ `{e_val - s_val:.1f} dtk`")
                    except ValueError as exc:
                        parse_errors.append(f"Baris #{r_idx + 1}: {exc}")
                        st.caption("⚠️ Cek format")
                else:
                    st.caption("—")

        btn_add_col, btn_rem_col, _sp = st.columns([1.3, 1.3, 3.4])
        with btn_add_col:
            if st.button("➕ Tambah Baris Klip", key="btn_manual_add_row", width="stretch"):
                st.session_state["manual_row_count"] = min(20, row_count + 1)
                st.rerun()
        with btn_rem_col:
            if st.button(
                "➖ Kurangi Baris",
                key="btn_manual_rem_row",
                disabled=row_count <= 1,
                width="stretch",
            ):
                st.session_state["manual_row_count"] = max(1, row_count - 1)
                st.rerun()
    else:
        raw_paste = st.text_area(
            "Daftar Rentang Timestamp (1 klip per baris)",
            height=135,
            placeholder=(
                "01:23:10 - 01:23:55\n"
                "02:45:00 - 02:45:42 | Jumpscare paling parah\n"
                "15:10 - 15:50 | Plot twist ending | Wait what just happened?!"
            ),
            help=(
                "Format: `Mulai - Selesai` (judul kosong = otomatis), atau "
                "`Mulai - Selesai | Judul Klip` (atau tambah `| Hook Banner`). "
                "Mendukung `HH:MM:SS`, `MM:SS`, `1h2m3s`, maupun detik."
            ),
            key="manual_quick_paste_text",
        )
        if raw_paste.strip():
            try:
                parsed_specs = parse_manual_clip_lines(raw_paste)
                blank_count = sum(1 for s in parsed_specs if not s.title.strip())
                st.caption(
                    f"✅ Terbaca **{len(parsed_specs)} klip**"
                    + (
                        f" ({blank_count} tanpa judul → akan dibuatkan otomatis)."
                        if blank_count
                        else "."
                    )
                )
            except ValueError as exc:
                parse_errors.append(str(exc))

    for err in parse_errors:
        st.warning(err)

    with st.container(border=True):
        auto_when_blank = st.checkbox(
            "✨ Biarkan judul kosong → otomatis dibuatkan judul & hook dari potongan klip",
            value=True,
            help=(
                "Jika kolom Judul dikosongkan, Auto Clipper akan mendengarkan potongan klip "
                "(30–60 dtk itu saja, via Gemini Audio / Whisper lokal) untuk membuatkan "
                "judul pendek & hook menarik yang siap tampil di Hook Banner."
            ),
            key="manual_auto_title_when_blank",
        )
        at_c1, at_c2 = st.columns([2, 1.5])
        with at_c1:
            auto_timing = st.radio(
                "Waktu pembuatan judul otomatis",
                options=["now", "on_render"],
                format_func=lambda m: (
                    "Langsung saat muat (bisa direview & diedit dulu sebelum Render)"
                    if m == "now"
                    else "Nanti saat klik Render (Tahap 1 instan ~2 dtk, 1x proses)"
                ),
                disabled=not auto_when_blank,
                key="manual_auto_title_timing",
            )
        with at_c2:
            auto_title_lang: CaptionLanguage = st.selectbox(
                "Bahasa Judul Otomatis",
                options=["auto", "en", "id"],
                format_func=lambda code: CAPTION_LANG_LABELS[code],
                disabled=not auto_when_blank,
                key="manual_auto_title_lang",
            )

    merge_manual_clips = st.checkbox(
        "🔗 Gabungkan semua klip timestamp di atas menjadi 1 video utuh",
        value=len(parsed_specs) >= 2,
        disabled=len(parsed_specs) < 2,
        key="manual_merge_clips",
        help="Otomatis mengaktifkan mode Gabungan (Merged) di Studio Render. "
        "Jika Outro Meme SFX aktif, suara akhir hanya diputar 1x di penutup video gabungan.",
    )

    has_source = bool(manual_url.strip()) if src_mode == "url" else (manual_upload is not None)
    ready_to_load = has_source and bool(parsed_specs) and not parse_errors

    if st.button(
        f"✂️ Muat {len(parsed_specs) or ''} Klip Manual ke Studio".strip(),
        type="primary",
        disabled=not ready_to_load,
        key="btn_load_manual_clips",
    ):
        if merge_manual_clips and len(parsed_specs) >= 2:
            st.session_state["pending_manual_render_mode"] = "merged"
        if src_mode == "url":
            cleaned_url = manual_url.strip()
            src_kind = "gdrive" if is_google_drive_url(cleaned_url) else "youtube"
            _queue_manual_job(
                cleaned_url,
                src_kind,
                cleaned_url[:50],
                parsed_specs,
                auto_title_when_blank=auto_when_blank,
                auto_title_now=(auto_when_blank and auto_timing == "now"),
                title_language=auto_title_lang,
            )
        else:
            assert manual_upload is not None
            saved = save_uploaded_bytes(
                manual_upload.name,
                manual_upload.getvalue(),
                settings.inputs_dir,
                ffprobe_bin=settings.resolve_ffprobe_bin(),
            )
            _queue_manual_job(
                str(saved.local_path),
                "local",
                saved.title[:50],
                parsed_specs,
                auto_title_when_blank=auto_when_blank,
                auto_title_now=(auto_when_blank and auto_timing == "now"),
                title_language=auto_title_lang,
            )


def _apply_pending_profile_to_state(opts: RenderOptions) -> None:
    """Populate Streamlit widget keys safely before Studio widgets instantiate."""
    st.session_state["studio_layout_mode"] = opts.layout
    st.session_state["studio_face_track"] = opts.enable_face_tracking
    st.session_state["studio_caption_style"] = opts.caption_style
    st.session_state["studio_subtitle_source"] = opts.subtitle_source
    st.session_state["studio_subtitle_translation"] = opts.subtitle_translation
    st.session_state["studio_subtitle_target_lang"] = opts.subtitle_target_language
    st.session_state["studio_enable_word_alignment"] = opts.enable_word_alignment
    st.session_state["studio_hook_banner_style"] = opts.hook_banner_style
    st.session_state["studio_title_y_percent"] = (
        int(round(opts.title_y_percent)) if opts.title_y_percent is not None else 0
    )
    st.session_state["studio_show_source_badge"] = opts.show_source_badge
    st.session_state["studio_source_badge_text"] = opts.source_badge_text
    st.session_state["studio_isolate_subfolders"] = opts.isolate_render_subfolders
    st.session_state["studio_transformative_mode"] = opts.transformative_mode
    st.session_state["studio_vo_source"] = opts.voiceover_source
    st.session_state["studio_dyn_zoom"] = opts.enable_dynamic_zoom
    st.session_state["studio_progress_bar"] = opts.show_progress_bar
    st.session_state["studio_editorial_badge"] = opts.show_editorial_badge
    st.session_state["studio_dead_air_cut"] = opts.enable_dead_air_cut
    st.session_state["studio_color_grade"] = opts.color_grade
    st.session_state["studio_bgm_enabled"] = opts.bgm_enabled
    st.session_state["studio_sfx_enabled"] = opts.hook_sfx_enabled
    st.session_state["studio_outro_sfx_enabled"] = opts.outro_sfx_enabled
    st.session_state["studio_outro_sfx_mode"] = opts.outro_sfx_mode
    st.session_state["studio_render_mode"] = opts.render_mode
    st.session_state["studio_story_enable_tts"] = opts.story_enable_tts
    st.session_state["studio_auto_hdr"] = opts.auto_hdr_tonemap


def _render_clip_subtitle_editor(
    *,
    manifest: ClipManifest,
    manifest_path: Path | None,
    candidate_index: int,
    settings: Settings,
    key_prefix: str,
    allow_reburn: bool = False,
    rendered_slot_idx: int | None = None,
) -> None:
    """Reusable inline Caption Editor with search, word resync, & optional 0-token re-burn."""
    cand = manifest.candidates[candidate_index]
    segs = cand.subtitle_override or []
    header_lbl = (
        f"✏️ Perbaiki Subtitle & Re-Burn Klip #{candidate_index + 1} (0 Token)"
        if allow_reburn
        else f"📝 Editor Subtitle Manual Klip #{candidate_index + 1} ({len(segs)} baris)"
    )
    with st.expander(header_lbl, expanded=False):
        top_l, top_r = st.columns([2.2, 1.4])
        with top_l:
            search_q = st.text_input(
                "🔍 Cari kata di subtitle",
                placeholder="Ketik kata yang salah...",
                key=f"{key_prefix}_sub_search",
            )
        with top_r:
            st.write("")
            load_btn_lbl = "🔄 Muat Ulang Subtitle" if segs else "✨ Muat Subtitle Klip"
            if st.button(
                load_btn_lbl,
                key=f"{key_prefix}_btn_load_sub",
                width="stretch",
            ):
                active_opts: RenderOptions = (
                    st.session_state.get("last_render_options") or RenderOptions()
                )
                with st.status("Memuat subtitle klip...", expanded=True) as sub_box:
                    try:
                        fetched = prepare_clip_subtitles(
                            manifest,
                            candidate_index,
                            settings,
                            subtitle_source=st.session_state.get(
                                "studio_subtitle_source", active_opts.subtitle_source
                            ),
                            translation_mode=st.session_state.get(
                                "studio_subtitle_translation",
                                active_opts.subtitle_translation,
                            ),
                            target_language=st.session_state.get(
                                "studio_subtitle_target_lang",
                                active_opts.subtitle_target_language,
                            ),
                            progress_callback=lambda msg: st.write(f"• {msg}"),
                        )
                        updated_cands = list(manifest.candidates)
                        updated_cands[candidate_index] = cand.model_copy(
                            update={"subtitle_override": fetched}
                        )
                        new_m = manifest.model_copy(update={"candidates": updated_cands})
                        if manifest_path is not None:
                            save_manifest(new_m, manifest_path)
                        st.session_state["active_manifest"] = new_m
                        st.session_state["manifest_ui_ver"] = (
                            int(st.session_state.get("manifest_ui_ver", 0)) + 1
                        )
                        sub_box.update(
                            label=f"{len(fetched)} baris subtitle dimuat!",
                            state="complete",
                            expanded=False,
                        )
                        st.rerun()
                    except Exception as exc:
                        sub_box.update(label="Gagal memuat subtitle", state="error", expanded=True)
                        st.error(str(exc))

        if not segs:
            st.caption(
                "Belum ada subtitle tersimpan untuk klip ini. Klik **✨ Muat Subtitle Klip** "
                "atau render klip sekali agar teks muncul di sini untuk diedit."
            )
            return

        all_rows = segments_to_editor_rows(segs, clip_start=cand.start_seconds)
        for r_i, row in enumerate(all_rows):
            row["row_id"] = r_i
        q_lc = search_q.strip().lower()
        visible_rows = (
            [
                r
                for r in all_rows
                if q_lc in str(r["text"]).lower() or q_lc in str(r["translation"]).lower()
            ]
            if q_lc
            else all_rows
        )
        if not visible_rows:
            st.info(f"Tidak ada baris subtitle yang cocok dengan '{search_q}'.")
            return

        df_in = pd.DataFrame(visible_rows)[
            ["row_id", "start_rel", "end_rel", "text", "translation"]
        ]
        edited_df = st.data_editor(
            df_in,
            hide_index=True,
            num_rows="fixed" if q_lc else "dynamic",
            width="stretch",
            column_config={
                "row_id": st.column_config.NumberColumn("#", disabled=True, width="small"),
                "start_rel": st.column_config.NumberColumn(
                    "Mulai (dtk)", min_value=0.0, step=0.1, format="%.2f"
                ),
                "end_rel": st.column_config.NumberColumn(
                    "Selesai (dtk)", min_value=0.05, step=0.1, format="%.2f"
                ),
                "text": st.column_config.TextColumn("Teks Subtitle", width="large"),
                "translation": st.column_config.TextColumn("Terjemahan", width="medium"),
            },
            key=f"{key_prefix}_sub_editor",
        )

        def _collect_merged_segments():
            edited_list = edited_df.to_dict(orient="records")
            if q_lc:
                merged = list(all_rows)
                by_id = {int(r["row_id"]): r for r in edited_list if r.get("row_id") is not None}
                for idx_m, orig_r in enumerate(merged):
                    rid = int(orig_r["row_id"])
                    if rid in by_id:
                        merged[idx_m] = by_id[rid]
                return apply_edited_rows_to_segments(segs, merged, clip_start=cand.start_seconds)
            return apply_edited_rows_to_segments(segs, edited_list, clip_start=cand.start_seconds)

        if allow_reburn:
            act_l, act_r = st.columns([1, 1.8])
        else:
            act_l, act_r = st.columns([1.8, 1])

        with act_l:
            if st.button(
                "💾 Simpan Subtitle Editan (0 Token)",
                key=f"{key_prefix}_btn_save_sub",
                width="stretch",
            ):
                new_segs = _collect_merged_segments()
                updated_cands = list(manifest.candidates)
                updated_cands[candidate_index] = cand.model_copy(
                    update={"subtitle_override": new_segs}
                )
                new_m = manifest.model_copy(update={"candidates": updated_cands})
                if manifest_path is not None:
                    save_manifest(new_m, manifest_path)
                st.session_state["active_manifest"] = new_m
                st.session_state["manifest_ui_ver"] = (
                    int(st.session_state.get("manifest_ui_ver", 0)) + 1
                )
                st.success(f"{len(new_segs)} baris subtitle tersimpan (dipakai saat Render).")
                st.rerun()

        if allow_reburn:
            with act_r:
                if st.button(
                    "🔄 Simpan & Re-Burn Klip Ini (0 Token)",
                    type="primary",
                    key=f"{key_prefix}_btn_reburn_sub",
                    width="stretch",
                ):
                    new_segs = _collect_merged_segments()
                    updated_cands = list(manifest.candidates)
                    updated_cands[candidate_index] = cand.model_copy(
                        update={"subtitle_override": new_segs}
                    )
                    new_m = manifest.model_copy(update={"candidates": updated_cands})
                    if manifest_path is not None:
                        save_manifest(new_m, manifest_path)
                    st.session_state["active_manifest"] = new_m
                    retry_opts: RenderOptions = (
                        st.session_state.get("last_render_options") or RenderOptions()
                    )
                    with st.status(
                        f"Re-burn klip #{candidate_index + 1} dengan subtitle editan...",
                        expanded=True,
                    ) as rb_box:
                        try:
                            re_res = render_manifest(
                                new_m,
                                settings,
                                manifest_path=manifest_path,
                                render_options=retry_opts,
                                clip_indices=[candidate_index],
                                continue_on_error=False,
                                progress_callback=lambda msg: st.write(f"• {msg}"),
                            )
                            cur_res: PipelineResult | None = st.session_state.get("render_result")
                            if cur_res is not None and re_res.clips:
                                new_rc = re_res.clips[0]
                                new_list = list(cur_res.clips)
                                if (
                                    rendered_slot_idx is not None
                                    and 0 <= rendered_slot_idx < len(new_list)
                                ):
                                    new_list[rendered_slot_idx] = new_rc
                                else:
                                    replaced = False
                                    for i_c, item_c in enumerate(new_list):
                                        if item_c.candidate_index == candidate_index:
                                            new_list[i_c] = new_rc
                                            replaced = True
                                            break
                                    if not replaced:
                                        new_list.append(new_rc)
                                st.session_state["render_result"] = cur_res.model_copy(
                                    update={"clips": new_list, "manifest": re_res.manifest or new_m}
                                )
                            st.session_state["manifest_ui_ver"] = (
                                int(st.session_state.get("manifest_ui_ver", 0)) + 1
                            )
                            rb_box.update(
                                label="Re-burn selesai! Subtitle video sudah diperbarui.",
                                state="complete",
                                expanded=False,
                            )
                            st.rerun()
                        except Exception as exc:
                            rb_box.update(label="Re-burn gagal", state="error", expanded=True)
                            st.error(str(exc))


def _render_studio_panel(
    settings: Settings,
    lang: UILanguage,
    *,
    sample_candidate: ClipCandidate | None = None,
    source_channel_name: str = "",
) -> RenderOptions:
    """Render the 5-tab Studio configuration panel and return a typed `RenderOptions`."""
    if not st.session_state.get("audio_assets_ready"):
        ensure_default_audio_assets(
            settings.audio_dir,
            ffmpeg_bin=settings.resolve_ffmpeg_bin(),
        )
        st.session_state["audio_assets_ready"] = True

    pending_prof: RenderOptions | None = st.session_state.pop("pending_profile_options", None)
    if pending_prof is not None:
        _apply_pending_profile_to_state(pending_prof)

    pending_rm = st.session_state.pop("pending_manual_render_mode", None)
    if pending_rm in {"separate", "merged", "narrated_story"}:
        st.session_state["studio_render_mode"] = pending_rm

    defaults = load_studio_defaults(settings.studio_defaults_path)
    bgm_catalog = list_available_bgm(settings.audio_dir, settings.uploads_dir)
    sfx_catalog = list_available_sfx(settings.audio_dir, settings.uploads_dir)
    saved_profiles = list_profiles(settings.profiles_dir)

    with st.expander(t("studio_expander", lang), expanded=True):
        with st.container(border=True):
            pf_c1, pf_c2, pf_c3, pf_c4 = st.columns([2.1, 1.0, 1.8, 1.2])
            with pf_c1:
                prof_names = [n for n, _p in saved_profiles]
                prof_map = {n: p for n, p in saved_profiles}
                sel_prof = st.selectbox(
                    "Profil Pengaturan Studio",
                    options=prof_names if prof_names else ["(Belum ada profil)"],
                    disabled=not prof_names,
                    label_visibility="collapsed",
                    key="studio_profile_select",
                )
            with pf_c2:
                if st.button(
                    "📂 Terapkan",
                    disabled=not prof_names,
                    width="stretch",
                    key="btn_apply_profile",
                ):
                    loaded = load_profile(prof_map[sel_prof])
                    st.session_state["pending_profile_options"] = loaded.options
                    st.success(f"Profil '{loaded.name}' diterapkan.")
                    st.rerun()
            with pf_c3:
                new_prof_name = st.text_input(
                    "Nama Profil Baru",
                    placeholder="Simpan profil (mis: IG Reels Speed)",
                    label_visibility="collapsed",
                    key="studio_new_profile_name",
                )
            with pf_c4:
                save_prof_clicked = st.button(
                    "💾 Simpan Profil",
                    disabled=not new_prof_name.strip(),
                    width="stretch",
                    key="btn_save_profile",
                )
            pf_x1, pf_x2, pf_x3 = st.columns([1.2, 1.8, 2.0])
            with pf_x1:
                if st.button(
                    "🗑️ Hapus Profil",
                    disabled=not prof_names,
                    width="stretch",
                    key="btn_delete_profile",
                ):
                    delete_profile(prof_map[sel_prof])
                    st.rerun()
            with pf_x2:
                if prof_names:
                    cur_prof = load_profile(prof_map[sel_prof])
                    st.download_button(
                        "📥 Export JSON",
                        data=export_profile_json(cur_prof).encode("utf-8"),
                        file_name=f"{prof_map[sel_prof].name}",
                        mime="application/json",
                        width="stretch",
                        key="btn_export_profile",
                    )
            with pf_x3:
                imp_file = st.file_uploader(
                    "Import Profil JSON",
                    type=["json"],
                    label_visibility="collapsed",
                    key="studio_import_profile_json",
                )
                if imp_file is not None and st.button(
                    "📤 Import JSON", key="btn_do_import_profile"
                ):
                    try:
                        imp_prof, _ = import_profile_json(
                            imp_file.getvalue().decode("utf-8"),
                            settings.profiles_dir,
                        )
                        st.session_state["pending_profile_options"] = imp_prof.options
                        st.success(f"Profil '{imp_prof.name}' diimpor!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"JSON profil tidak valid: {exc}")

        active_pills: list[str] = []
        if defaults.show_opening_hook:
            active_pills.append("Hook Banner Besar")
        if defaults.bgm_enabled and bgm_catalog:
            active_pills.append(f"BGM Otomatis ({defaults.bgm_volume_pct}%)")
        if defaults.hook_sfx_enabled and sfx_catalog:
            active_pills.append("Hook SFX 0.0 dtk")
        if defaults.outro_sfx_enabled and defaults.outro_sfx_filename:
            active_pills.append(f"Outro SFX ({defaults.outro_sfx_filename})")
        if defaults.watermark_enabled and defaults.watermark_text:
            active_pills.append(f"Watermark `{defaults.watermark_text}`")
        if active_pills:
            st.caption("✨ **Default Otomatis Aktif:** " + " · ".join(active_pills))

        tab_layout, tab_typo, tab_transform, tab_brand, tab_batch = st.tabs(
            [
                t("studio_tab_layout", lang),
                t("studio_tab_typo", lang),
                t("studio_tab_transformative", lang),
                t("studio_tab_brand", lang),
                t("studio_tab_batch", lang),
            ]
        )

        with tab_layout:
            lc1, lc2, lc3 = st.columns(3)
            with lc1:
                layout_mode: LayoutMode = st.selectbox(
                    "Layout & Rasio Output",
                    options=[
                        "auto_ai",
                        "vertical_crop",
                        "vertical_blur",
                        "vertical_split",
                        "vertical_dual_split",
                        "portrait_crop",
                        "portrait_blur",
                        "square_crop",
                        "square_blur",
                        "original",
                    ],
                    index=1,
                    format_func=lambda m: LAYOUT_LABELS[m],
                    key="studio_layout_mode",
                )
                facecam_pos: FacecamPosition = "auto"
                if layout_mode == "vertical_split":
                    facecam_pos = st.selectbox(
                        "Posisi Facecam Streamer",
                        options=[
                            "auto",
                            "mid_left",
                            "top_right",
                            "top_left",
                            "mid_right",
                            "bottom_right",
                            "bottom_left",
                        ],
                        format_func=lambda p: FACECAM_LABELS[p],
                    )
            with lc2:
                enable_face_track = st.checkbox(
                    "Dynamic Auto Face-Tracking (YuNet ONNX)",
                    value=settings.enable_face_tracking
                    and layout_mode in {"vertical_crop", "portrait_crop", "square_crop"},
                    disabled=layout_mode not in {"vertical_crop", "portrait_crop", "square_crop"},
                    help="Melacak wajah pembicara secara otomatis dan menggeser crop mengikuti "
                    "pembicara aktif (ideal untuk podcast & talking head).",
                    key="studio_face_track",
                )
                use_manual_crop_x = st.checkbox(
                    "Override posisi crop horizontal manual",
                    value=False,
                    disabled=layout_mode not in {"vertical_crop", "portrait_crop", "square_crop"},
                )
                crop_x_pct: float | None = None
                if use_manual_crop_x and layout_mode in {
                    "vertical_crop",
                    "portrait_crop",
                    "square_crop",
                }:
                    crop_x_pct = float(
                        st.slider("Posisi Crop Horizontal (%)", 0, 100, 50, step=1)
                    )
            with lc3:
                hw_encoder: HardwareEncoderChoice = st.selectbox(
                    "Hardware Acceleration Encoder",
                    options=["auto", "qsv", "nvenc", "amf", "cpu"],
                    format_func=lambda e: ENCODER_LABELS[e],
                )
                enable_pause_snap = st.checkbox(
                    "Audio Pause Snapping (8 kHz RMS)",
                    value=settings.enable_audio_pause_snap,
                    help="Memangkas tipis tepi awal/akhir klip tepat di jeda hening audio (~60ms) "
                    "agar tidak ada sisa suku kata terpotong.",
                )
                color_grade: ColorGradePreset = st.selectbox(
                    "🎨 Color Grading Video",
                    options=["none", "auto", "subtle", "neutral_punch", "warm_cinematic"],
                    format_func=lambda g: COLOR_GRADE_LABELS[g],
                    help="Auto Per-Clip mengukur kecerahan/kontras klip via FFmpeg signalstats "
                    "lalu mengoreksi halus (±8%) tanpa merusak warna kulit.",
                    key="studio_color_grade",
                )
                auto_hdr_tonemap = st.checkbox(
                    "🌈 Auto HDR → SDR Tone Mapping (Anti-Washed)",
                    value=True,
                    help="Otomatis mendeteksi video HDR10/iPhone HLG (PQ/HLG) dan mengonversinya "
                    "ke Rec.709 SDR agar warna tidak pudar/silau di sosmed.",
                    key="studio_auto_hdr",
                )

        with tab_typo:
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                caption_style: CaptionStyle = st.selectbox(
                    "Tema Subtitle Karaoke (10 Preset)",
                    options=[
                        "hormozi",
                        "youtube_yellow",
                        "mrbeast",
                        "box_red",
                        "box_yellow",
                        "neon",
                        "clean",
                        "minimal_white",
                        "editorial_warm",
                        "arcade_retro",
                        "none",
                    ],
                    format_func=lambda c: CAPTION_LABELS[c],
                    key="studio_caption_style",
                )
                subtitle_source: SubtitleSource = st.selectbox(
                    "Sumber Timing Subtitle",
                    options=["gemini_audio", "groq_whisper", "whisper", "captions"],
                    index=0,
                    format_func=lambda s_src: SUBTITLE_SOURCE_LABELS[s_src],
                    disabled=caption_style == "none",
                    help="Gemini Audio Multimodal langsung mendengar suara klip (paling akurat "
                    "untuk campur bahasa + Bilingual). Groq Cloud Whisper sangat cepat. Whisper "
                    "lokal 0 token cocok untuk video 1 bahasa.",
                    key="studio_subtitle_source",
                )
                subtitle_translation: SubtitleTranslationMode = st.selectbox(
                    "Terjemahan Subtitle (8 Bahasa)",
                    options=["translate_en", "none", "bilingual_en"],
                    index=0,
                    format_func=lambda mode: SUBTITLE_TRANSLATION_LABELS[mode],
                    disabled=caption_style == "none",
                    help="Pilih '1 Baris Terjemahan' untuk akun global atau 'Bahasa Asli Saja' "
                    "untuk mempertahankan bahasa sumber.",
                    key="studio_subtitle_translation",
                )
                subtitle_target_lang: SubtitleTargetLanguage = "en"
                if subtitle_translation != "none" and caption_style != "none":
                    subtitle_target_lang = st.selectbox(
                        "Bahasa Target Terjemahan",
                        options=list(TRANSLATION_LANGUAGE_NAMES.keys()),
                        format_func=lambda code: (
                            f"{code.upper()} — {TRANSLATION_LANGUAGE_NAMES[code]}"
                        ),
                        key="studio_subtitle_target_lang",
                    )  # type: ignore[assignment]
                cap_font = st.selectbox(
                    "Font Subtitle (Bundled Studio Fonts)",
                    options=list(STUDIO_FONTS),
                    index=0,
                    disabled=caption_style == "none",
                )
                text_case: TextCaseMode = st.selectbox(
                    "Gaya Huruf Subtitle",
                    options=["theme", "uppercase", "title", "original"],
                    format_func=lambda m: TEXT_CASE_LABELS[m],
                    disabled=caption_style == "none",
                )
            with tc2:
                words_per_cap = st.slider(
                    "Kata per baris subtitle",
                    min_value=1,
                    max_value=6,
                    value=3,
                    disabled=caption_style == "none",
                )
                cap_size_custom = st.slider(
                    "Ukuran Font Subtitle (px, 0 = otomatis)",
                    min_value=0,
                    max_value=120,
                    value=0,
                    step=2,
                    disabled=caption_style == "none",
                )
                sub_y_custom = st.slider(
                    "Posisi Vertikal Subtitle (% dari atas, 0 = otomatis)",
                    min_value=0,
                    max_value=92,
                    value=0,
                    step=1,
                    disabled=caption_style == "none",
                )
                sub_offset = st.slider(
                    "Offset Sinkronisasi Subtitle (detik)",
                    min_value=-2.0,
                    max_value=2.0,
                    value=0.0,
                    step=0.05,
                    disabled=caption_style == "none",
                )
                enable_word_alignment = st.checkbox(
                    "Presisi Karaoke Per-Kata (stable-ts Alignment)",
                    value=defaults.enable_word_alignment,
                    disabled=caption_style == "none",
                    key="studio_enable_word_alignment",
                    help="Menyelaraskan perpindahan warna kata langsung ke gelombang suara "
                    "klip via stable-ts (0 token AI, akurasi ~20-50ms).",
                )
            with tc3:
                show_hook = st.checkbox(
                    "Tampilkan Opening Hook / Title Banner",
                    value=defaults.show_opening_hook,
                )
                hook_style_opts: list[HookBannerStyle] = [
                    "red_gradient",
                    "white_pill",
                    "yellow_pill",
                    "black_pill",
                    "dark_box",
                ]
                hook_banner_style: HookBannerStyle = st.selectbox(
                    "Gaya & Warna Hook Banner (5 Preset)",
                    options=hook_style_opts,
                    index=(
                        hook_style_opts.index(defaults.hook_banner_style)
                        if defaults.hook_banner_style in hook_style_opts
                        else 1
                    ),
                    format_func=lambda s: HOOK_BANNER_STYLE_LABELS[s],
                    disabled=not show_hook,
                    key="studio_hook_banner_style",
                    help="Pilih 'Classic Red Pro' untuk banner gradasi merah tajam atau "
                    "'Putih Bulat · Teks Hitam' gaya Reels & TikTok.",
                )
                hook_text_source: HookTextSource = st.selectbox(
                    "Sumber Teks Hook Banner",
                    options=["title", "hook_line"],
                    index=0,
                    format_func=lambda s: HOOK_TEXT_SOURCE_LABELS[s],
                    disabled=not show_hook,
                    help="Judul singkat (maks. 2 baris besar) jauh lebih mudah dibaca di Reels, "
                    "TikTok & Shorts dibanding kutipan dialog panjang.",
                )
                hook_mode_opts: list[HookDurationMode] = ["timed", "entire"]
                hook_mode: HookDurationMode = st.radio(
                    "Durasi Tampil Hook Banner",
                    options=hook_mode_opts,
                    index=hook_mode_opts.index(defaults.hook_duration_mode),
                    format_func=lambda m: (
                        "Detik Awal Saja" if m == "timed" else "Sepanjang Klip"
                    ),
                    horizontal=True,
                    disabled=not show_hook,
                )
                hook_seconds = st.slider(
                    "Durasi Hook Banner (detik)",
                    min_value=2.0,
                    max_value=10.0,
                    value=float(defaults.opening_hook_seconds),
                    step=0.5,
                    disabled=(not show_hook) or (hook_mode == "entire"),
                )
                if defaults.title_font in STUDIO_FONTS:
                    default_title_font_idx = list(STUDIO_FONTS).index(defaults.title_font)
                elif hook_banner_style != "dark_box" and "Inter" in STUDIO_FONTS:
                    default_title_font_idx = list(STUDIO_FONTS).index("Inter")
                else:
                    default_title_font_idx = 1
                title_font = st.selectbox(
                    "Font Hook Banner",
                    options=list(STUDIO_FONTS),
                    index=default_title_font_idx,
                    disabled=not show_hook,
                )
                title_size_custom = st.slider(
                    "Ukuran Font Hook Banner (px, 0 = otomatis 68px besar)",
                    min_value=0,
                    max_value=120,
                    value=int(defaults.title_font_size),
                    step=2,
                    disabled=not show_hook,
                )
                title_y_custom = st.slider(
                    "Posisi Vertikal Hook (% dari atas, 0 = otomatis)",
                    min_value=0,
                    max_value=80,
                    value=int(defaults.title_y_percent),
                    step=1,
                    disabled=not show_hook,
                    key="studio_title_y_percent",
                    help=(
                        "0 = otomatis. Di layout Split-Screen (9:16), otomatis ditempatkan tepat "
                        "di bawah batas facecam (38.3% / y=736px) agar dagu & mulut streamer "
                        "tidak tertutup banner."
                    ),
                )
                tp_col, ts_col = st.columns(2)
                with tp_col:
                    title_prefix = st.text_input("Prefix Judul", value="", disabled=not show_hook)
                with ts_col:
                    title_suffix = st.text_input("Suffix Judul", value="", disabled=not show_hook)

        with tab_transform:
            transformative_mode = st.checkbox(
                "✨ Aktifkan Mode Editorial Transformatif (IG Reels Meaningful Enhancement)",
                value=False,
                help=(
                    "Mengubah klip mentah menjadi konten editorial transformatif sesuai standar "
                    "orisinalitas Instagram: Voiceover 'Invisible Host', Cold-Open Teaser "
                    "Non-Linear, Dynamic Punch-In Zoom, Auto Jump-Cut Jeda Hening, Auto Color "
                    "Grade, Progress Bar, & Editorial Context Badge."
                ),
                key="studio_transformative_mode",
                on_change=_on_transformative_toggle,
            )

            tr_c1, tr_c2 = st.columns(2)
            with tr_c1:
                st.markdown("**🎙️ Narasi / Voiceover Komentar (Invisible Host)**")
                vo_source: VoiceoverSource = st.selectbox(
                    "Sumber Voiceover Intro",
                    options=["none", "ai_tts", "custom_file"],
                    format_func=lambda s: VOICEOVER_SOURCE_LABELS[s],
                    key="studio_vo_source",
                )
                editorial_intro_mode: EditorialIntroMode = st.radio(
                    "Struktur Intro Editorial",
                    options=["cold_open", "overlay_duck"],
                    format_func=lambda m: EDITORIAL_INTRO_MODE_LABELS[m],
                    disabled=vo_source == "none",
                    key="studio_intro_mode",
                )
                vo_lang: CaptionLanguage = "auto"
                vo_voice: TTSVoiceName = "Puck"
                vo_custom_path: Path | None = None
                if vo_source == "ai_tts":
                    vl_col, vv_col = st.columns([1.2, 1.8])
                    with vl_col:
                        vo_lang = st.selectbox(
                            "Bahasa Narator",
                            options=["auto", "en", "id"],
                            format_func=lambda code: CAPTION_LANG_LABELS[code],
                            key="studio_vo_lang",
                        )
                    with vv_col:
                        vo_voice = st.selectbox(
                            "Suara Host (Gemini 3.8 TTS)",
                            options=list(TTS_VOICE_CATALOG.keys()),
                            format_func=lambda v: TTS_VOICE_CATALOG[v],
                            key="studio_vo_voice",
                        )
                elif vo_source == "custom_file":
                    vo_upload = st.file_uploader(
                        "Upload Rekaman Voiceover Sendiri (mp3/wav/m4a)",
                        type=["mp3", "wav", "m4a", "ogg"],
                        key="studio_vo_upload",
                    )
                    if vo_upload is not None:
                        vo_custom_path = _persist_uploaded_asset(
                            vo_upload, settings.uploads_dir, "voiceover"
                        )
                        st.session_state["saved_vo_path"] = vo_custom_path
                    elif st.session_state.get("saved_vo_path"):
                        cand_vo = Path(st.session_state["saved_vo_path"])
                        if cand_vo.is_file():
                            vo_custom_path = cand_vo
                            st.caption(f"Voiceover aktif: `{cand_vo.name}`")

                vv1, vv2 = st.columns(2)
                with vv1:
                    vo_vol_pct = st.slider(
                        "Volume Voiceover (%)",
                        50,
                        200,
                        115,
                        step=5,
                        disabled=vo_source == "none",
                        key="studio_vo_vol",
                    )
                with vv2:
                    vo_duck_pct = st.slider(
                        "Volume Audio Asli Saat Narasi (%)",
                        0,
                        50,
                        16,
                        step=2,
                        disabled=vo_source == "none",
                        help="Audio asli otomatis di-duck kecil (15-20%) saat narator berbicara.",
                        key="studio_vo_duck",
                    )

            with tr_c2:
                st.markdown("**⚡ Dynamic Visual Pacing & Grafis Editorial**")
                enable_dyn_zoom = st.checkbox(
                    "Dynamic Punch-In Zoom (Pacing Otomatis)",
                    value=False,
                    help=(
                        "Memberi ritme zoom-in/zoom-out halus berkala agar visual dinamis "
                        "seperti editor profesional dan mencegah tampilan statis."
                    ),
                    key="studio_dyn_zoom",
                )
                dz1, dz2 = st.columns(2)
                with dz1:
                    dyn_zoom_pct = st.slider(
                        "Intensitas Zoom (%)",
                        4,
                        16,
                        8,
                        step=1,
                        disabled=not enable_dyn_zoom,
                        key="studio_dyn_zoom_pct",
                    )
                with dz2:
                    dyn_zoom_int = st.slider(
                        "Interval Pacing (detik)",
                        2.5,
                        8.0,
                        4.0,
                        step=0.5,
                        disabled=not enable_dyn_zoom,
                        key="studio_dyn_zoom_int",
                    )

                pb1, pb2 = st.columns([2, 1])
                with pb1:
                    show_progress_bar = st.checkbox(
                        "Tampilkan Progress Bar Retensi (Garis Atas)",
                        value=False,
                        key="studio_progress_bar",
                    )
                with pb2:
                    pbar_hex = st.color_picker(
                        "Warna Bar",
                        value="#F22914",
                        disabled=not show_progress_bar,
                        key="studio_pbar_color",
                    )

                show_editorial_badge = st.checkbox(
                    "Tampilkan Editorial Context Badge (Pojok Kiri Atas)",
                    value=False,
                    key="studio_editorial_badge",
                )
                editorial_badge_override = st.text_input(
                    "Teks Badge Khusus (kosongkan = otomatis dari naskah AI tiap klip)",
                    value="",
                    placeholder="Contoh: STREAM BREAKDOWN atau ANALISIS KLIP",
                    disabled=not show_editorial_badge,
                    key="studio_editorial_badge_text",
                )

                st.markdown("**✂️ Tight Jump-Cut Pacing (Potong Jeda Hening & Filler)**")
                enable_dead_air_cut = st.checkbox(
                    "Auto Potong Jeda Hening & Filler (Khusus Podcast / Talking-Head)",
                    value=False,
                    help=(
                        "Memangkas jeda yang benar-benar hening secara akustik & filler "
                        "('umm', 'uh', 'eee') dengan micro-fade 30ms. Momen aksi/ledakan "
                        "gameplay tetap dipertahankan otomatis; biarkan nonaktif jika ingin "
                        "durasi 100% persis sesuai trimmer."
                    ),
                    key="studio_dead_air_cut",
                )
                da1, da2 = st.columns(2)
                with da1:
                    dead_air_thresh = st.slider(
                        "Batas Jeda Hening (dtk)",
                        0.40,
                        2.00,
                        0.70,
                        step=0.05,
                        disabled=not enable_dead_air_cut,
                        key="studio_dead_air_thresh",
                    )
                with da2:
                    remove_fillers = st.checkbox(
                        "Hapus Filler ('umm', 'uh', 'eee')",
                        value=True,
                        disabled=not enable_dead_air_cut,
                        key="studio_remove_fillers",
                    )

            preview_audit_opts = RenderOptions(
                layout=layout_mode,
                enable_face_tracking=enable_face_track,
                show_opening_hook=show_hook,
                bgm_enabled=bool(
                    st.session_state.get("studio_bgm_enabled", defaults.bgm_enabled)
                    and bgm_catalog
                ),
                hook_sfx_enabled=bool(
                    st.session_state.get("studio_sfx_enabled", defaults.hook_sfx_enabled)
                    and sfx_catalog
                ),
                transformative_mode=transformative_mode,
                editorial_intro_mode=editorial_intro_mode,
                voiceover_source=vo_source,
                voiceover_custom_path=vo_custom_path,
                enable_dynamic_zoom=enable_dyn_zoom,
                dynamic_zoom_scale=1.0 + (dyn_zoom_pct / 100.0),
                show_progress_bar=show_progress_bar,
                show_editorial_badge=show_editorial_badge,
                enable_dead_air_cut=enable_dead_air_cut,
                render_mode=st.session_state.get("studio_render_mode", "separate"),
                story_enable_tts=bool(st.session_state.get("studio_story_enable_tts", True)),
            )
            audit = evaluate_transformative_readiness(
                preview_audit_opts, candidate=sample_candidate
            )
            with st.container(border=True):
                st.markdown(
                    f"**🛡️ Skor Kesiapan Transformatif IG: `{audit.score}/100` — {audit.grade}**"
                )
                st.progress(audit.score / 100.0)
                if audit.passed:
                    st.caption("✅ Aktif: " + " · ".join(audit.passed))
                if audit.missing:
                    st.caption("💡 Saran peningkatan: " + " | ".join(audit.missing[:2]))
                st.caption(
                    "💡 Tip IG Reels: Untuk menghindari deteksi *Unoriginal content* secara "
                    "struktural, pilih mode **🎬 Narrated Breakdown / Multi-Clip Story** "
                    "di Tab **Batch & Kompilasi** (menggabungkan 2–5 cuplikan pendek dengan "
                    "narasi host menyeluruh)."
                )
                st.caption(
                    "ℹ️ Instagram mengevaluasi orisinalitas secara bergulir dalam jendela 30 hari "
                    "(rolling 30-day window). Konsistensi konten transformatif/komentar membantu "
                    "membangun dan memulihkan kelayakan rekomendasi."
                )

        with tab_brand:
            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("**Watermark / Branding**")
                wm_enabled = st.checkbox(
                    "Aktifkan Watermark",
                    value=defaults.watermark_enabled,
                )
                wm_type: WatermarkType = st.radio(
                    "Jenis Watermark",
                    options=["text", "image"],
                    format_func=lambda m: "Teks (@handle)" if m == "text" else "Logo Gambar (PNG)",
                    horizontal=True,
                    disabled=not wm_enabled,
                )
                wm_text = ""
                wm_img_path: Path | None = None
                if wm_type == "text":
                    wm_text = st.text_input(
                        "Teks Watermark",
                        value=defaults.watermark_text,
                        placeholder="@ChannelKamu",
                        disabled=not wm_enabled,
                    )
                else:
                    wm_upload = st.file_uploader(
                        "Upload Logo Watermark (PNG/JPG)",
                        type=["png", "jpg", "jpeg", "webp"],
                        disabled=not wm_enabled,
                        key="studio_wm_upload",
                    )
                    if wm_upload is not None:
                        wm_img_path = _persist_uploaded_asset(
                            wm_upload, settings.uploads_dir, "watermark"
                        )
                        st.session_state["saved_wm_path"] = wm_img_path
                    elif st.session_state.get("saved_wm_path"):
                        cand = Path(st.session_state["saved_wm_path"])
                        if cand.is_file():
                            wm_img_path = cand
                            st.caption(f"Logo aktif: `{cand.name}`")

                wm_pos_opts: list[WatermarkPosition] = [
                    "top_right",
                    "top_left",
                    "bottom_right",
                    "bottom_left",
                    "center",
                ]
                wm_pos: WatermarkPosition = st.selectbox(
                    "Posisi Watermark",
                    options=wm_pos_opts,
                    index=(
                        wm_pos_opts.index(defaults.watermark_position)
                        if defaults.watermark_position in wm_pos_opts
                        else 0
                    ),
                    format_func=lambda p: WATERMARK_POS_LABELS[p],
                    disabled=not wm_enabled,
                )
                w1, w2 = st.columns(2)
                with w1:
                    wm_opacity = st.slider(
                        "Opacity (%)", 10, 100, 75, step=5, disabled=not wm_enabled
                    )
                with w2:
                    wm_scale = st.slider(
                        "Ukuran (%)", 5, 45, 16, step=1, disabled=not wm_enabled
                    )

                st.divider()
                st.markdown("**▶️ Creator Attribution (Source Badge)**")
                show_source_badge = st.checkbox(
                    "Tampilkan Badge Sumber Channel (Kiri Bawah)",
                    value=False,
                    help="Menampilkan stiker gelap bulat `▶ NAMA CHANNEL` untuk atribusi kreator.",
                    key="studio_show_source_badge",
                )
                source_badge_text = st.text_input(
                    "Teks Source Badge (kosongkan = otomatis nama channel)",
                    value=source_channel_name,
                    placeholder="Contoh: RADITYA DIKA",
                    disabled=not show_source_badge,
                    key="studio_source_badge_text",
                )

            with bc2:
                st.markdown("**Audio Mixing (Voice · BGM · Hook SFX)**")
                orig_vol_pct = st.slider("Volume Suara Asli (%)", 0, 200, 100, step=5)

                bgm_enabled = st.checkbox(
                    "🎵 Background Music (BGM) — Otomatis Aktif",
                    value=defaults.bgm_enabled,
                    key="studio_bgm_enabled",
                    help="Otomatis menambahkan BGM bebas copyright dengan volume lembut agar "
                    "audio klip lebih hidup & punya lapisan audio orisinal.",
                )
                bgm_path: Path | None = None
                bgm_upload = st.file_uploader(
                    "Upload BGM Sendiri (opsional, otomatis disimpan)",
                    type=["mp3", "wav", "m4a", "ogg"],
                    disabled=not bgm_enabled,
                    key="studio_bgm_upload",
                )
                if bgm_upload is not None:
                    uploaded_bgm = _persist_uploaded_asset(
                        bgm_upload, settings.uploads_dir, "bgm"
                    )
                    if uploaded_bgm is not None:
                        st.session_state["saved_bgm_path"] = uploaded_bgm
                        bgm_catalog = list_available_bgm(
                            settings.audio_dir, settings.uploads_dir
                        )
                        if defaults.bgm_filename != uploaded_bgm.name:
                            defaults = defaults.model_copy(
                                update={"bgm_filename": uploaded_bgm.name, "bgm_enabled": True}
                            )
                            save_studio_defaults(defaults, settings.studio_defaults_path)
                            st.session_state["studio_bgm_select"] = uploaded_bgm

                if bgm_catalog:
                    bgm_paths = [p for p, _lbl in bgm_catalog]
                    bgm_labels = {p: lbl for p, lbl in bgm_catalog}
                    bgm_def_idx = next(
                        (
                            i
                            for i, p in enumerate(bgm_paths)
                            if p.name == defaults.bgm_filename
                            or p.stem == Path(defaults.bgm_filename).stem
                        ),
                        0,
                    )
                    bgm_path = st.selectbox(
                        "Pilih Trek BGM Aktif",
                        options=bgm_paths,
                        index=bgm_def_idx,
                        format_func=lambda p: bgm_labels.get(p, p.name),
                        disabled=not bgm_enabled,
                        key="studio_bgm_select",
                    )
                    if bgm_enabled and bgm_path is not None and bgm_path.is_file():
                        st.audio(str(bgm_path))
                bg1, bg2 = st.columns(2)
                with bg1:
                    bgm_vol_pct = st.slider(
                        "Volume BGM (%)",
                        0,
                        100,
                        int(defaults.bgm_volume_pct),
                        step=2,
                        disabled=not bgm_enabled,
                    )
                with bg2:
                    bgm_offset = st.number_input(
                        "Mulai BGM di detik ke-",
                        min_value=0.0,
                        value=float(defaults.bgm_start_offset),
                        step=1.0,
                        disabled=not bgm_enabled,
                    )

                sfx_enabled = st.checkbox(
                    "⚡ Hook Sound Effect (SFX di 0.0 dtk) — Otomatis Aktif",
                    value=defaults.hook_sfx_enabled,
                    key="studio_sfx_enabled",
                    help="Memutar efek suara singkat di detik 0.0 untuk menarik perhatian "
                    "penonton pada 1 detik pertama.",
                )
                sfx_path: Path | None = None
                sfx_upload = st.file_uploader(
                    "Upload Hook SFX Sendiri (opsional, otomatis disimpan)",
                    type=["mp3", "wav", "m4a", "ogg"],
                    disabled=not sfx_enabled,
                    key="studio_sfx_upload",
                )
                if sfx_upload is not None:
                    uploaded_sfx = _persist_uploaded_asset(
                        sfx_upload, settings.uploads_dir, "sfx"
                    )
                    if uploaded_sfx is not None:
                        st.session_state["saved_sfx_path"] = uploaded_sfx
                        sfx_catalog = list_available_sfx(
                            settings.audio_dir, settings.uploads_dir
                        )
                        if defaults.sfx_filename != uploaded_sfx.name:
                            defaults = defaults.model_copy(
                                update={"sfx_filename": uploaded_sfx.name, "hook_sfx_enabled": True}
                            )
                            save_studio_defaults(defaults, settings.studio_defaults_path)
                            st.session_state["studio_sfx_select"] = uploaded_sfx

                if sfx_catalog:
                    sfx_paths = [p for p, _lbl in sfx_catalog]
                    sfx_labels = {p: lbl for p, lbl in sfx_catalog}
                    sfx_def_idx = next(
                        (
                            i
                            for i, p in enumerate(sfx_paths)
                            if p.name == defaults.sfx_filename
                            or p.stem == Path(defaults.sfx_filename).stem
                        ),
                        0,
                    )
                    sfx_path = st.selectbox(
                        "Pilih Hook SFX Aktif",
                        options=sfx_paths,
                        index=sfx_def_idx,
                        format_func=lambda p: sfx_labels.get(p, p.name),
                        disabled=not sfx_enabled,
                        key="studio_sfx_select",
                    )
                    if sfx_enabled and sfx_path is not None and sfx_path.is_file():
                        st.audio(str(sfx_path))
                sfx_vol_pct = st.slider(
                    "Volume Hook SFX (%)",
                    0,
                    100,
                    int(defaults.hook_sfx_volume_pct),
                    step=5,
                    disabled=not sfx_enabled,
                )

                st.divider()
                outro_sfx_enabled = st.checkbox(
                    "🔊 Outro / Meme SFX (Audio di Akhir Video — misal 'GET OUT')",
                    value=defaults.outro_sfx_enabled,
                    key="studio_outro_sfx_enabled",
                    help="Memutar suara meme / efek audio di bagian akhir video. Jika Mode Render "
                    "Gabungan (Merged) aktif, audio hanya diputar 1x di penutup video gabungan.",
                )
                outro_sfx_path: Path | None = None
                outro_sfx_upload = st.file_uploader(
                    "Upload Audio Meme / Outro (MP3/WAV/M4A — otomatis tersimpan)",
                    type=["mp3", "wav", "m4a", "ogg"],
                    disabled=not outro_sfx_enabled,
                    key="studio_outro_sfx_upload",
                )
                if outro_sfx_upload is not None:
                    uploaded_outro = _persist_uploaded_asset(
                        outro_sfx_upload, settings.uploads_dir, "sfx"
                    )
                    if uploaded_outro is not None:
                        st.session_state["saved_outro_sfx_path"] = uploaded_outro
                        sfx_catalog = list_available_sfx(
                            settings.audio_dir, settings.uploads_dir
                        )
                        if defaults.outro_sfx_filename != uploaded_outro.name:
                            defaults = defaults.model_copy(
                                update={
                                    "outro_sfx_filename": uploaded_outro.name,
                                    "outro_sfx_enabled": True,
                                }
                            )
                            save_studio_defaults(defaults, settings.studio_defaults_path)
                            st.session_state["studio_outro_sfx_select"] = uploaded_outro

                if sfx_catalog:
                    outro_paths = [p for p, _lbl in sfx_catalog]
                    outro_labels = {p: lbl for p, lbl in sfx_catalog}
                    outro_def_idx = next(
                        (
                            i
                            for i, p in enumerate(outro_paths)
                            if defaults.outro_sfx_filename
                            and (
                                p.name == defaults.outro_sfx_filename
                                or p.stem == Path(defaults.outro_sfx_filename).stem
                            )
                        ),
                        0,
                    )
                    outro_sfx_path = st.selectbox(
                        "Pilih Audio Outro / Meme Aktif",
                        options=outro_paths,
                        index=outro_def_idx,
                        format_func=lambda p: outro_labels.get(p, p.name),
                        disabled=not outro_sfx_enabled,
                        key="studio_outro_sfx_select",
                    )
                    if (
                        outro_sfx_enabled
                        and outro_sfx_path is not None
                        and outro_sfx_path.is_file()
                    ):
                        st.audio(str(outro_sfx_path))
                outro_sfx_mode: OutroSfxMode = st.radio(
                    "Gaya Pemasangan Audio Akhir",
                    options=["overlay", "append_freeze"],
                    index=0 if defaults.outro_sfx_mode == "overlay" else 1,
                    format_func=lambda m: (
                        "Timpa di detik terakhir video (Overlay — durasi tetap)"
                        if m == "overlay"
                        else "Freeze Frame terakhir + Putar penuh di ujung (Append Freeze)"
                    ),
                    disabled=not outro_sfx_enabled,
                    key="studio_outro_sfx_mode",
                )
                outro_sfx_vol_pct = st.slider(
                    "Volume Outro / Meme SFX (%)",
                    0,
                    150,
                    int(defaults.outro_sfx_volume_pct),
                    step=5,
                    disabled=not outro_sfx_enabled,
                )

                st.divider()
                pref_c1, pref_c2 = st.columns([2, 1])
                with pref_c1:
                    if st.button(
                        "💾 Simpan Pengaturan Ini Sebagai Default Permanen",
                        key="btn_save_studio_defaults",
                        width="stretch",
                    ):
                        new_defaults = StudioDefaults(
                            show_opening_hook=show_hook,
                            hook_banner_style=hook_banner_style,
                            hook_duration_mode=hook_mode,
                            opening_hook_seconds=float(hook_seconds),
                            title_font=title_font,
                            title_font_size=int(title_size_custom),
                            title_y_percent=int(title_y_custom),
                            bgm_enabled=bgm_enabled,
                            bgm_filename=bgm_path.name if bgm_path else defaults.bgm_filename,
                            bgm_volume_pct=int(bgm_vol_pct),
                            bgm_start_offset=float(bgm_offset),
                            hook_sfx_enabled=sfx_enabled,
                            sfx_filename=sfx_path.name if sfx_path else defaults.sfx_filename,
                            hook_sfx_volume_pct=int(sfx_vol_pct),
                            outro_sfx_enabled=outro_sfx_enabled,
                            outro_sfx_filename=(
                                outro_sfx_path.name
                                if outro_sfx_path
                                else defaults.outro_sfx_filename
                            ),
                            outro_sfx_volume_pct=int(outro_sfx_vol_pct),
                            outro_sfx_mode=outro_sfx_mode,
                            enable_word_alignment=enable_word_alignment,
                            watermark_enabled=wm_enabled,
                            watermark_text=wm_text.strip(),
                            watermark_position=wm_pos,
                        )
                        save_studio_defaults(new_defaults, settings.studio_defaults_path)
                        st.success(
                            "Tersimpan! Setiap kali Auto Clipper dibuka, pengaturan Hook, "
                            "Watermark, BGM, dan SFX ini otomatis aktif."
                        )
                with pref_c2:
                    if st.button(
                        "↩️ Reset Default",
                        key="btn_reset_studio_defaults",
                        width="stretch",
                    ):
                        save_studio_defaults(StudioDefaults(), settings.studio_defaults_path)
                        for k in (
                            "studio_bgm_enabled",
                            "studio_bgm_select",
                            "studio_sfx_enabled",
                            "studio_sfx_select",
                            "studio_outro_sfx_enabled",
                            "studio_outro_sfx_select",
                            "studio_outro_sfx_mode",
                            "studio_enable_word_alignment",
                            "studio_title_y_percent",
                        ):
                            st.session_state.pop(k, None)
                        st.rerun()

                st.divider()
                st.markdown("**🎚️ Mastering & Audio Craft**")
                enable_audio_edge_fades = st.checkbox(
                    "🔇 30ms Audio Micro-Fades (Anti-Klik / Anti-Pop)",
                    value=True,
                    help="Menambahkan fade-in & fade-out 30ms di setiap tepi klip/jump-cut agar "
                    "tidak ada bunyi klik/pop kasar.",
                    key="studio_audio_fades",
                )
                two_pass_loudnorm = st.checkbox(
                    "🔊 Mastering 2-Pass Linear Loudnorm (-14 LUFS QC)",
                    value=False,
                    help="Mengukur loudness dulu lalu menormalisasi secara linear ke -14 LUFS / "
                    "-1.0 dBTP (tanpa re-encode video) agar volume konsisten tanpa pumping.",
                    key="studio_two_pass_ln",
                )

        with tab_batch:
            bt1, bt2 = st.columns(2)
            with bt1:
                render_mode: RenderMode = st.radio(
                    "Mode Render Batch",
                    options=["separate", "merged", "narrated_story"],
                    format_func=lambda m: (
                        "Terpisah (1 file MP4 per klip)"
                        if m == "separate"
                        else (
                            "Gabungan + Terpisah (Merged Highlight Compilation)"
                            if m == "merged"
                            else "🎬 Narrated Breakdown / Multi-Clip Story (IG Reels Ready)"
                        )
                    ),
                    key="studio_render_mode",
                )
                story_style: StoryStyle = "breakdown"
                story_clip_max_seconds = 9.0
                story_enable_tts = True
                story_keep_separate = False
                if render_mode == "narrated_story":
                    story_style = st.selectbox(
                        "Gaya Cerita Multi-Klip",
                        options=list(STORY_STYLE_LABELS.keys()),
                        format_func=lambda s: STORY_STYLE_LABELS[s],
                        key="studio_story_style",
                    )
                    story_clip_max_seconds = st.slider(
                        "Maks. Durasi / Cuplikan Bukti (detik)",
                        min_value=5.0,
                        max_value=20.0,
                        value=9.0,
                        step=0.5,
                        key="studio_story_clip_max_s",
                    )
                    story_enable_tts = st.checkbox(
                        "Aktifkan Narasi Suara Gemini 3.8 TTS",
                        value=True,
                        help="Jika dimatikan atau TTS sedang error, sistem otomatis memakai "
                        "durasi baca narasi teks tanpa menggagalkan render.",
                        key="studio_story_enable_tts",
                    )
                    story_keep_separate = st.checkbox(
                        "Simpan juga file MP4 per klip terpisah",
                        value=False,
                        key="studio_story_keep_separate",
                    )
                compilation_title = st.text_input(
                    "Judul File Kompilasi (untuk mode Merged)",
                    placeholder="Contoh: best_moments_compilation",
                    disabled=render_mode != "merged",
                )
            with bt2:
                fn_prefix = st.text_input("Prefix Nama File Output", placeholder="Opsional")
                fn_suffix = st.text_input("Suffix Nama File Output", placeholder="Opsional")
                isolate_subfolders = st.checkbox(
                    "📁 Isolasi Subfolder Render Ulang (YYMMDD - Judul / Render 2)",
                    value=False,
                    help="Render ulang otomatis dipisah ke subfolder `Render 2`, `Render 3`, dst. "
                    "agar file klip lama tidak tercampur.",
                    key="studio_isolate_subfolders",
                )
                allow_full_fallback = st.checkbox(
                    "Izinkan fallback unduh video penuh untuk VOD > 20 menit",
                    value=False,
                    help="Biarkan nonaktif agar sistem tidak pernah diam-diam mengunduh video "
                    "panjang ber-GB jika unduh parsial terkena HTTP 403.",
                )

    built_options = RenderOptions(
        layout=layout_mode,
        facecam_position=facecam_pos,
        enable_face_tracking=enable_face_track,
        crop_x_percent=crop_x_pct,
        caption_style=caption_style,
        subtitle_source=subtitle_source,
        subtitle_translation=subtitle_translation,
        subtitle_target_language=subtitle_target_lang,
        caption_font=cap_font,
        caption_font_size=int(cap_size_custom) if cap_size_custom > 0 else None,
        text_case=text_case,
        subtitle_y_percent=float(sub_y_custom) if sub_y_custom > 0 else None,
        subtitle_offset_seconds=float(sub_offset),
        enable_word_alignment=enable_word_alignment,
        show_opening_hook=show_hook,
        hook_banner_style=hook_banner_style,
        hook_text_source=hook_text_source,
        hook_duration_mode=hook_mode,
        opening_hook_seconds=float(hook_seconds),
        title_font=title_font,
        title_font_size=int(title_size_custom) if title_size_custom > 0 else None,
        title_y_percent=float(title_y_custom) if title_y_custom > 0 else None,
        title_prefix=title_prefix,
        title_suffix=title_suffix,
        words_per_caption=int(words_per_cap),
        watermark_enabled=wm_enabled,
        watermark_type=wm_type,
        watermark_text=wm_text,
        watermark_image_path=wm_img_path,
        watermark_position=wm_pos,
        watermark_opacity=wm_opacity / 100.0,
        watermark_scale_percent=float(wm_scale),
        show_source_badge=show_source_badge,
        source_badge_text=source_badge_text.strip(),
        original_audio_volume=orig_vol_pct / 100.0,
        bgm_enabled=bgm_enabled,
        bgm_path=bgm_path,
        bgm_volume=bgm_vol_pct / 100.0,
        bgm_start_offset=float(bgm_offset),
        hook_sfx_enabled=sfx_enabled,
        hook_sfx_path=sfx_path,
        hook_sfx_volume=sfx_vol_pct / 100.0,
        outro_sfx_enabled=outro_sfx_enabled,
        outro_sfx_path=outro_sfx_path,
        outro_sfx_volume=outro_sfx_vol_pct / 100.0,
        outro_sfx_mode=outro_sfx_mode,
        enable_audio_pause_snap=enable_pause_snap,
        transformative_mode=transformative_mode,
        editorial_intro_mode=editorial_intro_mode,
        voiceover_source=vo_source,
        voiceover_language=vo_lang,
        voiceover_voice=vo_voice,
        voiceover_custom_path=vo_custom_path,
        voiceover_volume=vo_vol_pct / 100.0,
        voiceover_duck_volume=vo_duck_pct / 100.0,
        enable_dynamic_zoom=enable_dyn_zoom,
        dynamic_zoom_scale=1.0 + (dyn_zoom_pct / 100.0),
        dynamic_zoom_interval=float(dyn_zoom_int),
        show_progress_bar=show_progress_bar,
        progress_bar_color=pbar_hex.replace("#", "0x"),
        show_editorial_badge=show_editorial_badge,
        editorial_badge_text=editorial_badge_override.strip(),
        color_grade=color_grade,
        auto_hdr_tonemap=auto_hdr_tonemap,
        enable_dead_air_cut=enable_dead_air_cut,
        dead_air_threshold_seconds=float(dead_air_thresh),
        remove_filler_words=remove_fillers,
        enable_audio_edge_fades=enable_audio_edge_fades,
        two_pass_loudnorm=two_pass_loudnorm,
        file_name_prefix=fn_prefix,
        file_name_suffix=fn_suffix,
        hardware_encoder=hw_encoder,
        render_mode=render_mode,
        compilation_title=compilation_title,
        story_style=story_style,
        story_clip_max_seconds=float(story_clip_max_seconds),
        story_enable_tts=story_enable_tts,
        story_keep_separate_clips=story_keep_separate,
        isolate_render_subfolders=isolate_subfolders,
        allow_full_video_fallback=allow_full_fallback,
    )
    if save_prof_clicked and new_prof_name.strip():
        save_profile(new_prof_name.strip(), built_options, settings.profiles_dir)
        st.success(f"Profil '{new_prof_name.strip()}' berhasil disimpan!")
        st.rerun()
    return built_options


def _render_manifest_review(
    manifest: ClipManifest,
    manifest_path: Path | None,
    settings: Settings,
    lang: UILanguage,
) -> None:
    """Render Stage 2 heatmap chart, clip trimmer cards, social captions, and Studio panel."""
    st.divider()
    st.subheader(t("stage2_header", lang))

    meta_cols = st.columns(4)
    meta_cols[0].metric("Judul Sumber", manifest.source.title[:34])
    dur_text = (
        format_timestamp(manifest.source.duration_seconds)
        if manifest.source.duration_seconds
        else "-"
    )
    if manifest.source.transcript_source == "manual" and manifest.source.is_audio_only:
        mode_text = "Manual · Parsial HD"
    else:
        mode_text = "Audio-First" if manifest.source.is_audio_only else "Full Video"
    meta_cols[1].metric("Durasi & Mode", f"{dur_text} ({mode_text})")
    meta_cols[2].metric(
        "Transkrip & Mix",
        f"{manifest.source.transcript_source or 'whisper'} · {manifest.moment_mix}",
    )
    meta_cols[3].metric(
        "Sinyal Deteksi",
        f"{len(manifest.source.heatmap)} hm · {len(manifest.source.excitement_peaks)} audio",
    )
    if manifest.source.channel_name:
        st.caption(
            f"🎙️ **Streamer / Channel Terdeteksi:** `{manifest.source.channel_name}` "
            "(otomatis disertakan di Hook, Caption, & Komentar Host)"
        )

    # Quick inline adder to append extra manual timestamp clips to the active manifest
    with st.expander("➕ Tambah Klip Manual (Timestamp) ke Video Ini", expanded=False):
        add_c1, add_c2, add_c3 = st.columns([1.2, 1.2, 2.4])
        with add_c1:
            add_start_raw = st.text_input(
                "Mulai",
                placeholder="01:23:10",
                key="stage2_add_manual_start",
            )
        with add_c2:
            add_end_raw = st.text_input(
                "Selesai",
                placeholder="01:23:55",
                key="stage2_add_manual_end",
            )
        with add_c3:
            add_title_raw = st.text_input(
                "Judul Klip (kosongkan = otomatis)",
                placeholder="Kosongkan -> dibuatkan otomatis dari potongan klip",
                key="stage2_add_manual_title",
            )
        add_opt1, add_opt2, add_opt3 = st.columns([2, 1.5, 1.5])
        with add_opt1:
            add_auto_now = st.checkbox(
                "Langsung buatkan judul otomatis sekarang (jika judul kosong)",
                value=True,
                key="stage2_add_manual_auto_now",
            )
        with add_opt2:
            add_lang: CaptionLanguage = st.selectbox(
                "Bahasa Judul",
                options=["auto", "en", "id"],
                format_func=lambda code: CAPTION_LANG_LABELS[code],
                key="stage2_add_manual_lang",
            )
        with add_opt3:
            st.write("")
            if st.button(
                "➕ Tambahkan Klip",
                type="secondary",
                disabled=not (add_start_raw.strip() and add_end_raw.strip()),
                width="stretch",
                key="btn_stage2_append_manual",
            ):
                try:
                    s_val = parse_timestamp_to_seconds(add_start_raw)
                    e_val = parse_timestamp_to_seconds(add_end_raw)
                    spec = ManualClipSpec(
                        start_seconds=s_val,
                        end_seconds=e_val,
                        title=add_title_raw.strip(),
                    )
                    with st.status("Menambahkan klip manual...", expanded=True) as add_box:
                        new_manifest = append_manual_clips_to_manifest(
                            manifest,
                            [spec],
                            settings,
                            manifest_path=manifest_path,
                            auto_title_when_blank=True,
                            auto_title_now=add_auto_now and not spec.title,
                            title_language=add_lang,
                            progress_callback=lambda msg: st.write(f"• {msg}"),
                        )
                        st.session_state["active_manifest"] = new_manifest
                        st.session_state["manifest_ui_ver"] = (
                            int(st.session_state.get("manifest_ui_ver", 0)) + 1
                        )
                        add_box.update(
                            label="Klip manual ditambahkan!",
                            state="complete",
                            expanded=False,
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    if not manifest.candidates:
        st.warning(
            "Tidak ada kandidat klip yang lolos filter durasi/skor. "
            "Coba perlebar rentang durasi di sidebar atau tambahkan klip manual di atas."
        )
        return

    _render_heatmap_timeline(manifest, lang)

    # One-click auto-title bar when any manual clip still has `needs_auto_title=True`
    pending_auto_indices = [
        i for i, c in enumerate(manifest.candidates) if c.needs_auto_title
    ]
    if pending_auto_indices:
        with st.container(border=True):
            at_l, at_m, at_r = st.columns([2.5, 1.5, 1.8])
            with at_l:
                st.markdown(
                    f"**✨ {len(pending_auto_indices)} Klip Menunggu Judul Otomatis**  \n"
                    "Klik tombol di kanan untuk langsung membuatkan judul & hook dari audio "
                    "potongan klip sebelum dirender, atau biarkan otomatis dibuat saat Render."
                )
            with at_m:
                batch_title_lang: CaptionLanguage = st.selectbox(
                    "Bahasa Judul",
                    options=["auto", "en", "id"],
                    format_func=lambda code: CAPTION_LANG_LABELS[code],
                    key="stage2_batch_auto_title_lang",
                )
            with at_r:
                st.write("")
                if st.button(
                    f"✨ Buat Judul Otomatis ({len(pending_auto_indices)} Klip)",
                    type="primary",
                    width="stretch",
                    key="btn_stage2_populate_auto_titles",
                ):
                    with st.status(
                        f"Membuat judul otomatis untuk {len(pending_auto_indices)} klip...",
                        expanded=True,
                    ) as at_box:
                        try:
                            enriched = populate_manual_clip_titles(
                                manifest,
                                settings,
                                clip_indices=pending_auto_indices,
                                manifest_path=manifest_path,
                                language=batch_title_lang,
                                progress_callback=lambda msg: st.write(f"• {msg}"),
                            )
                            st.session_state["active_manifest"] = enriched
                            st.session_state["manifest_ui_ver"] = (
                                int(st.session_state.get("manifest_ui_ver", 0)) + 1
                            )
                            at_box.update(
                                label="Judul & hook otomatis selesai dibuat!",
                                state="complete",
                                expanded=False,
                            )
                            st.rerun()
                        except Exception as exc:
                            at_box.update(
                                label="Gagal membuat judul otomatis",
                                state="error",
                                expanded=True,
                            )
                            st.error(str(exc))

    manifest_key_prefix = manifest_path.stem if manifest_path else "active"
    # Ready-to-upload social caption generator panel
    api_ready = settings.is_llm_configured()
    with st.container(border=True):
        st.markdown("**✨ Generator Caption Siap Upload (YouTube Shorts · TikTok · IG/FB Reels)**")
        cap_c1, cap_c2, cap_c3 = st.columns([2, 2, 2])
        with cap_c1:
            cap_lang: CaptionLanguage = st.selectbox(
                "Bahasa Caption",
                options=["auto", "en", "id"],
                format_func=lambda code: CAPTION_LANG_LABELS[code],
                key="social_caption_lang",
            )
        with cap_c2:
            creator_credit = st.text_input(
                "Credit Kreator (opsional)",
                value=manifest.source.channel_name or "",
                placeholder="Contoh: @IShowSpeed atau Kai Cenat",
                key=f"social_creator_credit_{manifest_key_prefix}",
            )
        safe_caption_mode = st.checkbox(
            "🛡️ Mode Aman Moderasi (hindari kata pemicu filter otomatis TikTok / YouTube / Reels)",
            value=settings.safe_social_captions,
            help=(
                "Mencegah AI & filter pasca-proses memakai kata sensitif pemicu 0 views/moderasi "
                "(mis. tank, unhinged, bomb, kill, senjata, bom, bunuh, kata kasar, dll.) pada "
                "judul, caption, dan hashtag."
            ),
            key="social_safe_caption_mode",
        )
        gen_selected_count = sum(1 for c in manifest.candidates if c.selected)
        missing_selected_count = sum(
            1 for c in manifest.candidates if c.selected and c.social_caption is None
        )
        has_partial_captions = 0 < missing_selected_count < gen_selected_count
        overwrite_existing = False
        if has_partial_captions:
            overwrite_existing = st.checkbox(
                "Timpa caption yang sudah ada (buat ulang semua)",
                value=False,
                key="social_overwrite_existing",
            )
        target_cap_count = (
            gen_selected_count
            if (overwrite_existing or not has_partial_captions)
            else missing_selected_count
        )
        btn_cap_label = (
            f"✨ Lanjutkan Caption ({target_cap_count} Tersisa)"
            if (has_partial_captions and not overwrite_existing)
            else f"✨ Buat Caption ({target_cap_count} Klip Terpilih)"
        )

        with cap_c3:
            st.write("")
            generate_clicked = st.button(
                btn_cap_label,
                type="secondary",
                disabled=not api_ready or target_cap_count == 0,
                width="stretch",
                key="btn_generate_social_captions",
            )

        if generate_clicked:
            started = time.perf_counter()
            saved_batches = [0]

            def _save_partial(partial_manifest: ClipManifest) -> None:
                saved_batches[0] += 1
                if manifest_path is not None:
                    save_manifest(partial_manifest, manifest_path)
                st.session_state["active_manifest"] = partial_manifest

            with st.status(
                f"Membuat caption siap upload untuk {target_cap_count} klip...",
                expanded=True,
            ) as cap_box:
                try:
                    enriched = generate_social_captions(
                        manifest,
                        settings,
                        only_selected=True,
                        skip_existing=has_partial_captions and not overwrite_existing,
                        language=cap_lang,
                        creator_credit=creator_credit,
                        safe_mode=safe_caption_mode,
                        progress_callback=lambda msg: st.write(
                            f"• `[+{time.perf_counter() - started:.1f}s]` {msg}"
                        ),
                        on_batch_complete=_save_partial,
                    )
                    if manifest_path is not None:
                        save_manifest(enriched, manifest_path)
                    export_file = export_manifest_captions(enriched, settings.outputs_dir)
                    synced_sidecars = sync_existing_caption_sidecars(
                        enriched, settings.outputs_dir
                    )
                    st.session_state["active_manifest"] = enriched
                    sidecar_note = (
                        f" + {len(synced_sidecars)} file `.caption.txt` di folder outputs"
                        if synced_sidecars
                        else ""
                    )
                    st.session_state["last_status_notice"] = (
                        f"Caption siap upload selesai dibuat dalam "
                        f"{time.perf_counter() - started:.1f} detik! "
                        f"Tersimpan di manifest, `{export_file.name}`{sidecar_note}."
                    )
                    cap_box.update(
                        label="Caption siap upload berhasil dibuat!",
                        state="complete",
                        expanded=False,
                    )
                    st.rerun()
                except Exception as exc:
                    cap_box.update(label="Gagal membuat caption", state="error", expanded=True)
                    if saved_batches[0] > 0:
                        st.warning(
                            "Sebagian batch caption sudah tersimpan otomatis. "
                            "Klik tombol **Lanjutkan Caption** lagi untuk menyelesaikan sisanya."
                        )
                    st.error(str(exc))

        ready_captions = sum(1 for c in manifest.candidates if c.social_caption is not None)
        if ready_captions > 0:
            combined_txt = "\n\n".join(
                c.social_caption.to_copy_text(clip_title=f"CLIP #{i}: {c.title}")
                for i, c in enumerate(manifest.candidates, start=1)
                if c.social_caption is not None
            )
            stem = manifest.source.video_id or manifest.source.local_path.stem
            st.download_button(
                label=f"📥 Unduh Semua Caption ({ready_captions} Klip) sebagai .txt",
                data=combined_txt.encode("utf-8"),
                file_name=f"{stem}_all_captions.txt",
                mime="text/plain",
                key=f"dl_all_caps_{stem}",
            )

    # Manifest-first Editorial Commentary Script Generator (for IG Transformative Mode)
    with st.container(border=True):
        ed_h1, ed_h2, ed_h3 = st.columns([2.4, 1.5, 1.8])
        with ed_h1:
            ready_ed = sum(
                1
                for c in manifest.candidates
                if c.selected
                and c.editorial_commentary is not None
                and c.editorial_commentary.intro_script.strip()
            )
            st.markdown(
                f"**🎙️ Naskah Komentar Editorial (AI Host · IG Transformatif)** "
                f"`{ready_ed}/{gen_selected_count} siap`"
            )
            st.caption(
                "Buat naskah komentar pembuka bergaya *Invisible Host* yang bisa direview & diedit "
                "sebelum dirender dengan suara Gemini 3.8 TTS (Manifest-First)."
            )
        with ed_h2:
            ed_lang: CaptionLanguage = st.selectbox(
                "Bahasa Naskah Host",
                options=["auto", "en", "id"],
                format_func=lambda code: CAPTION_LANG_LABELS[code],
                key="editorial_script_lang",
            )
        with ed_h3:
            st.write("")
            gen_ed_clicked = st.button(
                f"🎙️ Buat Naskah Host ({gen_selected_count} Klip)",
                type="secondary",
                disabled=not api_ready or gen_selected_count == 0,
                width="stretch",
                key="btn_generate_editorial_scripts",
            )
        if gen_ed_clicked:
            def _save_ed_partial(partial_m: ClipManifest) -> None:
                if manifest_path is not None:
                    save_manifest(partial_m, manifest_path)
                st.session_state["active_manifest"] = partial_m

            with st.status(
                f"Menyusun naskah komentar editorial untuk {gen_selected_count} klip...",
                expanded=True,
            ) as ed_box:
                try:
                    enriched_ed = generate_editorial_commentary(
                        manifest,
                        settings,
                        only_selected=True,
                        skip_existing=False,
                        language=ed_lang,
                        safe_mode=safe_caption_mode,
                        progress_callback=lambda msg: st.write(f"• {msg}"),
                        on_batch_complete=_save_ed_partial,
                    )
                    if manifest_path is not None:
                        save_manifest(enriched_ed, manifest_path)
                    st.session_state["active_manifest"] = enriched_ed
                    st.session_state["manifest_ui_ver"] = (
                        int(st.session_state.get("manifest_ui_ver", 0)) + 1
                    )
                    ed_box.update(
                        label="Naskah komentar editorial siap direview di tiap kartu klip!",
                        state="complete",
                        expanded=False,
                    )
                    st.rerun()
                except Exception as exc:
                    ed_box.update(
                        label="Gagal membuat naskah komentar editorial",
                        state="error",
                        expanded=True,
                    )
                    st.error(str(exc))

    # Manifest-first Multi-Clip Narrated Story Script Generator & Editor
    story_expanded = (
        manifest.story_script is not None
        or st.session_state.get("studio_render_mode") == "narrated_story"
    )
    ui_ver = int(st.session_state.get("manifest_ui_ver", 0))
    updated_story_script: StoryScript | None = manifest.story_script
    with st.expander(
        "🎬 Naskah Narrated Breakdown / Multi-Clip Story (IG Reels Ready)",
        expanded=story_expanded,
    ):
        st.caption(
            "Rangkai 2–5 klip terpilih menjadi satu video storytelling utuh dengan intro host, "
            "jembatan narasi per cuplikan pendek, dan outro CTA (Manifest-First)."
        )
        st_c1, st_c2, st_c3, st_c4 = st.columns([2.0, 1.3, 1.4, 1.8])
        with st_c1:
            sc_style: StoryStyle = st.selectbox(
                "Gaya Cerita",
                options=list(STORY_STYLE_LABELS.keys()),
                format_func=lambda s: STORY_STYLE_LABELS[s],
                key="story_gen_style",
            )
        with st_c2:
            sc_lang: CaptionLanguage = st.selectbox(
                "Bahasa Naskah",
                options=["auto", "en", "id"],
                format_func=lambda code: CAPTION_LANG_LABELS[code],
                key="story_gen_lang",
            )
        with st_c3:
            sc_max_ev = st.slider(
                "Maks. / Cuplikan (dtk)",
                min_value=5.0,
                max_value=20.0,
                value=float(st.session_state.get("studio_story_clip_max_s", 9.0)),
                step=0.5,
                key="story_gen_max_ev",
            )
        with st_c4:
            st.write("")
            gen_story_clicked = st.button(
                f"✨ Susun Naskah Story ({gen_selected_count} Klip Terpilih)",
                type="secondary",
                disabled=not api_ready or gen_selected_count == 0,
                width="stretch",
                key="btn_generate_story_script",
            )
        if gen_story_clicked:
            with st.status(
                f"Menyusun naskah Narrated Story ({gen_selected_count} klip)...",
                expanded=True,
            ) as st_box:
                try:
                    enriched_story = generate_story_script(
                        manifest,
                        settings,
                        style=sc_style,
                        language=sc_lang,
                        max_evidence_seconds=float(sc_max_ev),
                        safe_mode=safe_caption_mode,
                        progress_callback=lambda msg: st.write(f"• {msg}"),
                    )
                    if manifest_path is not None:
                        save_manifest(enriched_story, manifest_path)
                    st.session_state["active_manifest"] = enriched_story
                    st.session_state["manifest_ui_ver"] = ui_ver + 1
                    st_box.update(
                        label="Naskah Narrated Story siap direview & diedit!",
                        state="complete",
                        expanded=False,
                    )
                    st.rerun()
                except Exception as exc:
                    st_box.update(
                        label="Gagal menyusun naskah Story",
                        state="error",
                        expanded=True,
                    )
                    st.error(str(exc))

        if manifest.story_script is not None:
            sc = manifest.story_script
            st_k = f"{manifest_key_prefix}_v{ui_ver}_story"
            s_top1, s_top2 = st.columns([2.4, 1.2])
            with s_top1:
                ed_story_title = st.text_input(
                    "Judul Story (Pill Banner Intro)",
                    value=sc.story_title,
                    key=f"{st_k}_title",
                )
            with s_top2:
                ed_story_badge = st.text_input(
                    "Badge Editorial",
                    value=sc.context_badge,
                    key=f"{st_k}_badge",
                )
            ed_opening_hook = st.text_area(
                "Narasi Opening Hook",
                value=sc.opening_hook,
                height=68,
                key=f"{st_k}_opening",
            )
            edited_beats: list[StoryBeat] = []
            for b_idx, beat in enumerate(sc.beats):
                with st.container(border=True):
                    bc_l, bc_r = st.columns([2.4, 1.0])
                    with bc_l:
                        b_label = st.text_input(
                            f"Label Chapter Beat #{b_idx + 1} (Klip #{beat.candidate_index + 1})",
                            value=beat.chapter_label,
                            key=f"{st_k}_b{b_idx}_label",
                        )
                    with bc_r:
                        b_ev = st.number_input(
                            "Durasi Bukti (dtk)",
                            min_value=3.0,
                            max_value=30.0,
                            value=float(beat.evidence_seconds),
                            step=0.5,
                            key=f"{st_k}_b{b_idx}_ev",
                        )
                    b_narr = st.text_input(
                        f"Narasi Jembatan Beat #{b_idx + 1}",
                        value=beat.narration_script,
                        key=f"{st_k}_b{b_idx}_narr",
                    )
                    edited_beats.append(
                        beat.model_copy(
                            update={
                                "chapter_label": b_label.strip(),
                                "narration_script": b_narr.strip(),
                                "evidence_seconds": float(b_ev),
                            }
                        )
                    )
            out_c1, out_c2 = st.columns([2.4, 1.2])
            with out_c1:
                ed_outro = st.text_input(
                    "Narasi Closing Outro",
                    value=sc.closing_outro,
                    key=f"{st_k}_outro",
                )
            with out_c2:
                ed_outro_cta = st.text_input(
                    "Pill Banner Outro CTA",
                    value=sc.outro_cta,
                    key=f"{st_k}_outro_cta",
                )
            updated_story_script = sc.model_copy(
                update={
                    "story_title": ed_story_title.strip(),
                    "context_badge": ed_story_badge.strip().upper(),
                    "opening_hook": ed_opening_hook.strip(),
                    "beats": edited_beats,
                    "closing_outro": ed_outro.strip(),
                    "outro_cta": ed_outro_cta.strip(),
                }
            )

    updated_candidates: list[ClipCandidate] = []
    has_invalid_range = False
    max_video_dur = float(manifest.source.duration_seconds or 0.0)

    for idx, clip in enumerate(manifest.candidates):
        with st.container(border=True):
            top_left, top_right = st.columns([3, 2])
            with top_left:
                badges: list[str] = []
                if clip.is_manual:
                    badges.append("✂️ Manual")
                if clip.needs_auto_title:
                    badges.append("✨ Auto-Judul saat Render")
                badge_suffix = f"  `{' · '.join(badges)}`" if badges else ""
                selected = st.checkbox(
                    f"#{idx + 1} — {clip.title}{badge_suffix}",
                    value=clip.selected,
                    key=f"{manifest_key_prefix}_sel_{idx}",
                )
            with top_right:
                extras: list[str] = []
                if clip.heatmap_score is not None:
                    extras.append(f"HM `{clip.heatmap_score:.2f}`")
                if clip.excitement_score is not None:
                    extras.append(f"Hype `{clip.excitement_score:.2f}`")
                extra_txt = f" | {' · '.join(extras)}" if extras else ""
                st.markdown(
                    f"**Skor: `{clip.overall_score}/10`** "
                    f"(Hook `{clip.hook_score}` · Ret `{clip.retention_score}` · "
                    f"Comp `{clip.completeness_score}`{extra_txt})"
                )

            if clip.hook_line:
                st.caption(f'**Hook:** "{clip.hook_line}"')
            st.write(clip.reason)

            # Inline Title, Hook, & Editorial Commentary Editor + Single-Clip Auto-Title button
            edited_title = clip.title
            edited_hook = clip.hook_line
            edited_needs_auto = clip.needs_auto_title
            edited_commentary = clip.editorial_commentary
            has_ed_script = bool(
                clip.editorial_commentary and clip.editorial_commentary.intro_script.strip()
            )
            if has_ed_script and clip.editorial_commentary is not None:
                ed_badge_lbl = clip.editorial_commentary.context_badge or "BREAKDOWN"
                st.caption(
                    f"**🎙️ Komentar Host (`{ed_badge_lbl}`):** "
                    f'"{clip.editorial_commentary.intro_script}"'
                )
            with st.expander(
                f"✏️ Edit Judul, Hook, & Komentar Host Klip #{idx + 1}",
                expanded=clip.is_manual or has_ed_script,
            ):
                ed_c1, ed_c2, ed_c3 = st.columns([2.2, 2.2, 1.4])
                with ed_c1:
                    raw_ed_title = st.text_input(
                        "Judul Klip (untuk Hook Banner & nama file)",
                        value="" if clip.needs_auto_title else clip.title,
                        placeholder="Kosongkan agar dibuat otomatis dari potongan klip",
                        key=f"{manifest_key_prefix}_v{ui_ver}_title_{idx}",
                    )
                with ed_c2:
                    raw_ed_hook = st.text_input(
                        "Hook Line (opsional)",
                        value=clip.hook_line,
                        placeholder="Kutipan pembuka / konteks singkat",
                        key=f"{manifest_key_prefix}_v{ui_ver}_hook_{idx}",
                    )
                with ed_c3:
                    st.write("")
                    if st.button(
                        "✨ Auto-Judul",
                        key=f"{manifest_key_prefix}_autotitle_btn_{idx}",
                        width="stretch",
                        help="Dengarkan potongan klip ini dan buatkan judul & hook otomatis.",
                    ):
                        with st.status(
                            f"Membuat judul otomatis untuk Klip #{idx + 1}...",
                            expanded=True,
                        ) as one_box:
                            try:
                                single_enriched = populate_manual_clip_titles(
                                    manifest,
                                    settings,
                                    clip_indices=[idx],
                                    manifest_path=manifest_path,
                                    language=st.session_state.get(
                                        "social_caption_lang", "auto"
                                    ),
                                    progress_callback=lambda msg: st.write(f"• {msg}"),
                                )
                                st.session_state["active_manifest"] = single_enriched
                                st.session_state["manifest_ui_ver"] = ui_ver + 1
                                one_box.update(
                                    label=f"Judul Klip #{idx + 1} diperbarui!",
                                    state="complete",
                                    expanded=False,
                                )
                                st.rerun()
                            except Exception as exc:
                                one_box.update(
                                    label="Gagal membuat judul otomatis",
                                    state="error",
                                    expanded=True,
                                )
                                st.error(str(exc))

                if raw_ed_title.strip():
                    edited_title = raw_ed_title.strip()
                    edited_needs_auto = False
                else:
                    edited_title = (
                        clip.title
                        if clip.needs_auto_title
                        else f"Klip Manual #{idx + 1} "
                        f"({format_timestamp(clip.start_seconds)} - "
                        f"{format_timestamp(clip.end_seconds)})"
                    )
                    edited_needs_auto = True
                edited_hook = raw_ed_hook.strip()

                ed_vo1, ed_vo2 = st.columns([3.0, 1.4])
                with ed_vo1:
                    raw_intro_vo = st.text_input(
                        "🎙️ Naskah Voiceover Komentar Intro (opsional — untuk IG Transformatif)",
                        value=(
                            clip.editorial_commentary.intro_script
                            if clip.editorial_commentary is not None
                            else ""
                        ),
                        placeholder=(
                            "Contoh: Watch closely how fast his reaction flips when he sees this..."
                        ),
                        key=f"{manifest_key_prefix}_v{ui_ver}_ed_intro_{idx}",
                    )
                with ed_vo2:
                    raw_ed_badge = st.text_input(
                        "🏷️ Badge Editorial",
                        value=(
                            clip.editorial_commentary.context_badge
                            if clip.editorial_commentary is not None
                            else ""
                        ),
                        placeholder="STREAM BREAKDOWN",
                        key=f"{manifest_key_prefix}_v{ui_ver}_ed_badge_{idx}",
                    )
                if raw_intro_vo.strip() or raw_ed_badge.strip():
                    base_ed = clip.editorial_commentary or EditorialCommentary()
                    edited_commentary = base_ed.model_copy(
                        update={
                            "intro_script": raw_intro_vo.strip(),
                            "context_badge": raw_ed_badge.strip().upper()[:24],
                        }
                    )
                elif clip.editorial_commentary is not None:
                    edited_commentary = None

            # Bi-directionally synced Visual Trimmer Slider + Exact Numeric Inputs
            trim_key = f"{manifest_key_prefix}_v{ui_ver}_trim_{idx}"
            start_key = f"{manifest_key_prefix}_v{ui_ver}_start_{idx}"
            end_key = f"{manifest_key_prefix}_v{ui_ver}_end_{idx}"

            if start_key not in st.session_state:
                st.session_state[start_key] = float(clip.start_seconds)
            if end_key not in st.session_state:
                st.session_state[end_key] = float(clip.end_seconds)

            cur_s_num = float(st.session_state[start_key])
            cur_e_num = float(st.session_state[end_key])
            slider_min = max(0.0, round(min(clip.start_seconds, cur_s_num) - 20.0, 1))
            slider_max = round(max(clip.end_seconds, cur_e_num) + 20.0, 1)
            if max_video_dur > 0:
                slider_max = min(
                    round(max_video_dur, 1),
                    max(slider_max, clip.end_seconds, cur_e_num),
                )
            if slider_max <= slider_min + 1.0:
                slider_max = slider_min + max(10.0, clip.duration_seconds + 5.0)

            expected_trim = (
                max(float(slider_min), min(float(slider_max), cur_s_num)),
                max(float(slider_min), min(float(slider_max), cur_e_num)),
            )
            if trim_key not in st.session_state or (
                cur_e_num > cur_s_num and st.session_state[trim_key] != expected_trim
            ):
                st.session_state[trim_key] = expected_trim

            def _sync_from_slider(
                tk: str = trim_key,
                sk: str = start_key,
                ek: str = end_key,
            ) -> None:
                lo, hi = st.session_state[tk]
                st.session_state[sk] = float(lo)
                st.session_state[ek] = float(hi)

            def _sync_from_numbers(
                tk: str = trim_key,
                sk: str = start_key,
                ek: str = end_key,
                smin: float = float(slider_min),
                smax: float = float(slider_max),
            ) -> None:
                s_val = float(st.session_state[sk])
                e_val = float(st.session_state[ek])
                if e_val > s_val:
                    st.session_state[tk] = (
                        max(smin, min(smax, s_val)),
                        max(smin, min(smax, e_val)),
                    )

            st.slider(
                f"✂️ Trimmer Rentang Klip #{idx + 1} (detik)",
                min_value=float(slider_min),
                max_value=float(slider_max),
                step=0.2,
                key=trim_key,
                on_change=_sync_from_slider,
            )

            c_start, c_end, c_info = st.columns([1, 1, 2])
            with c_start:
                new_start = st.number_input(
                    "Mulai (detik)",
                    min_value=0.0,
                    step=0.25,
                    format="%.2f",
                    key=start_key,
                    on_change=_sync_from_numbers,
                )
            with c_end:
                new_end = st.number_input(
                    "Selesai (detik)",
                    min_value=0.1,
                    step=0.25,
                    format="%.2f",
                    key=end_key,
                    on_change=_sync_from_numbers,
                )
            with c_info:
                if new_end <= new_start:
                    has_invalid_range = True
                    st.error("Waktu selesai harus lebih besar dari waktu mulai.")
                    updated_candidates.append(
                        clip.model_copy(
                            update={
                                "selected": selected,
                                "title": edited_title,
                                "hook_line": edited_hook,
                                "needs_auto_title": edited_needs_auto,
                                "editorial_commentary": edited_commentary,
                            }
                        )
                    )
                else:
                    dur = new_end - new_start
                    st.markdown(
                        f"**Rentang:** `{format_timestamp(new_start)} - "
                        f"{format_timestamp(new_end)}`  \n**Durasi:** `{dur:.1f} detik`"
                    )
                    updated_candidates.append(
                        clip.model_copy(
                            update={
                                "selected": selected,
                                "title": edited_title,
                                "hook_line": edited_hook,
                                "needs_auto_title": edited_needs_auto,
                                "editorial_commentary": edited_commentary,
                                "start_seconds": round(new_start, 3),
                                "end_seconds": round(new_end, 3),
                            }
                        )
                    )

            _render_clip_subtitle_editor(
                manifest=manifest,
                manifest_path=manifest_path,
                candidate_index=idx,
                settings=settings,
                key_prefix=f"{manifest_key_prefix}_v{ui_ver}_s2c{idx}",
                allow_reburn=False,
            )

            _render_social_caption_box(
                clip,
                key_prefix=f"{manifest_key_prefix}_clip{idx + 1:02d}",
                expanded=(idx == 0),
            )

    first_selected_cand = next((c for c in updated_candidates if c.selected), None)
    render_options = _render_studio_panel(
        settings,
        lang,
        sample_candidate=first_selected_cand,
        source_channel_name=manifest.source.channel_name or "",
    )

    updated_manifest = manifest.model_copy(
        update={
            "candidates": updated_candidates,
            "story_script": updated_story_script,
        }
    )
    selected_count = sum(1 for c in updated_manifest.candidates if c.selected)

    btn_save, btn_nle, btn_render = st.columns([1, 1.2, 1.8])
    with btn_save:
        if st.button(
            t("save_manifest_btn", lang),
            disabled=has_invalid_range or not manifest_path,
            width="stretch",
        ):
            if manifest_path is not None:
                save_manifest(updated_manifest, manifest_path)
                st.session_state["active_manifest"] = updated_manifest
                st.success(f"Manifest diperbarui: {manifest_path.name}")
    with btn_nle:
        nle_stem = updated_manifest.source.video_id or updated_manifest.source.local_path.stem
        nle_bytes = build_nle_zip_bytes(
            updated_manifest,
            settings.temp_dir,
            ffprobe_bin=settings.resolve_ffprobe_bin(),
            translation_mode=render_options.subtitle_translation,
        )
        st.download_button(
            label="🎞️ Export NLE (.ZIP)",
            data=nle_bytes,
            file_name=f"{nle_stem}_NLE_Premiere_Resolve.zip",
            mime="application/zip",
            width="stretch",
            help="Berisi _Premiere.xml, .fcpxml v1.10 (DaVinci Resolve), .srt gabungan, "
            "dan .srt per klip.",
            key=f"dl_nle_s2_{nle_stem}_{selected_count}",
        )

    with btn_render:
        ffmpeg_ready = settings.resolve_ffmpeg_bin() is not None
        render_disabled = has_invalid_range or selected_count == 0 or not ffmpeg_ready
        render_btn_label = (
            f"🎬 Tahap 2: Render Narrated Story ({selected_count} Klip → 1 Video)"
            if render_options.render_mode == "narrated_story"
            else t("render_btn", lang, count=selected_count)
        )
        if st.button(
            render_btn_label,
            type="primary",
            disabled=render_disabled,
            width="stretch",
        ):
            st.session_state["active_manifest"] = updated_manifest
            st.session_state["last_render_options"] = render_options
            started = time.perf_counter()
            with st.status(
                f"Tahap 2: Merender {selected_count} klip "
                f"({LAYOUT_LABELS[render_options.layout]})...",
                expanded=True,
            ) as render_box:
                try:
                    result = render_manifest(
                        updated_manifest,
                        settings,
                        manifest_path=manifest_path,
                        render_options=render_options,
                        continue_on_error=True,
                        progress_callback=lambda msg: st.write(
                            f"• `[+{time.perf_counter() - started:.1f}s]` {msg}"
                        ),
                    )
                    st.session_state["render_result"] = result
                    if result.manifest is not None:
                        st.session_state["active_manifest"] = result.manifest
                        st.session_state["manifest_ui_ver"] = (
                            int(st.session_state.get("manifest_ui_ver", 0)) + 1
                        )
                    total_s = time.perf_counter() - started
                    fail_note = f", {len(result.failed_clips)} gagal" if result.failed_clips else ""
                    if result.story_path and not result.clips:
                        done_label = f"Narrated Story selesai dirender ({total_s:.1f} dtk)!"
                    elif result.story_path:
                        done_label = (
                            f"Selesai merender {len(result.clips)} klip + 1 Narrated Story"
                            f"{fail_note} ({total_s:.1f} dtk)!"
                        )
                    else:
                        done_label = (
                            f"Selesai merender {len(result.clips)} klip{fail_note} "
                            f"({total_s:.1f} dtk)!"
                        )
                    render_box.update(
                        label=done_label,
                        state="complete",
                        expanded=bool(result.failed_clips),
                    )
                except Exception as exc:
                    render_box.update(label="Render gagal", state="error", expanded=True)
                    st.error(str(exc))


def _render_outputs(
    result: PipelineResult,
    manifest: ClipManifest | None,
    manifest_path: Path | None,
    settings: Settings,
    lang: UILanguage,
) -> None:
    """Display rendered MP4 clips, Batch ZIP download, Merged Compilation, and Failed Retry."""
    st.divider()
    output_count = len(result.clips) + (1 if result.story_path else 0)
    st.subheader(t("outputs_header", lang, count=output_count))

    # Batch .ZIP download + Export NLE + Selective Retry for failed clips
    top_act_l, top_act_m, top_act_r = st.columns([1.9, 1.1, 1.0])
    with top_act_l:
        if result.clips or result.story_path:
            zip_bytes = build_clips_zip_bytes(
                result.clips,
                include_captions=True,
                compilation_path=result.compilation_path,
                story_path=result.story_path,
            )
            stem = result.source.video_id or result.source.local_path.stem
            st.download_button(
                label=t("download_zip_btn", lang, count=output_count),
                data=zip_bytes,
                file_name=f"{stem}_clips_bundle.zip",
                mime="application/zip",
                type="primary",
                width="stretch",
                key=f"dl_zip_{stem}_{output_count}",
            )

    with top_act_m:
        if manifest is not None:
            nle_out_stem = result.source.video_id or result.source.local_path.stem
            last_opts: RenderOptions = (
                st.session_state.get("last_render_options") or RenderOptions()
            )
            nle_out_bytes = build_nle_zip_bytes(
                manifest,
                settings.temp_dir,
                ffprobe_bin=settings.resolve_ffprobe_bin(),
                translation_mode=last_opts.subtitle_translation,
            )
            st.download_button(
                label="🎞️ Export NLE (.ZIP)",
                data=nle_out_bytes,
                file_name=f"{nle_out_stem}_NLE_Premiere_Resolve.zip",
                mime="application/zip",
                width="stretch",
                key=f"dl_nle_s3_{nle_out_stem}_{output_count}",
            )

    with top_act_r:
        if result.failed_clips and manifest is not None:
            if st.button(
                t("retry_failed_btn", lang, count=len(result.failed_clips)),
                type="secondary",
                width="stretch",
                key="btn_retry_failed_clips",
            ):
                failed_indices = [f.candidate_index for f in result.failed_clips]
                retry_opts: RenderOptions = (
                    st.session_state.get("last_render_options") or RenderOptions()
                )
                with st.status(
                    f"Mencoba ulang {len(failed_indices)} klip yang gagal...",
                    expanded=True,
                ) as retry_box:
                    retried = render_manifest(
                        manifest,
                        settings,
                        manifest_path=manifest_path,
                        render_options=retry_opts,
                        clip_indices=failed_indices,
                        continue_on_error=True,
                        progress_callback=lambda msg: st.write(f"• {msg}"),
                    )
                    merged_clips = [*result.clips, *retried.clips]
                    st.session_state["render_result"] = result.model_copy(
                        update={
                            "clips": merged_clips,
                            "failed_clips": retried.failed_clips,
                            "compilation_path": retried.compilation_path or result.compilation_path,
                        }
                    )
                    retry_box.update(
                        label=f"Retry selesai ({len(retried.clips)} berhasil, "
                        f"{len(retried.failed_clips)} gagal).",
                        state="complete",
                        expanded=bool(retried.failed_clips),
                    )
                    st.rerun()

    if result.failed_clips:
        with st.expander(f"⚠️ {len(result.failed_clips)} Klip Gagal Dirender", expanded=True):
            for failed in result.failed_clips:
                st.error(f"**Klip #{failed.candidate_index + 1} — {failed.title}**: {failed.error}")

    if result.story_path is not None and result.story_path.is_file():
        with st.container(border=True):
            dur_badge = (
                f" (`{result.story_duration_seconds:.1f} dtk`)"
                if result.story_duration_seconds
                else ""
            )
            st.markdown(f"#### {t('story_header', lang)}{dur_badge}")
            st.video(str(result.story_path))
            st.download_button(
                label=f"Unduh Narrated Story ({result.story_path.name})",
                data=result.story_path.read_bytes(),
                file_name=result.story_path.name,
                mime="video/mp4",
                key=f"dl_story_{result.story_path.name}",
                type="primary",
                width="stretch",
            )
            story_cap_path = result.story_path.with_suffix(".caption.txt")
            if story_cap_path.is_file():
                cap_txt = story_cap_path.read_text(encoding="utf-8")
                with st.expander("📋 Caption Siap Upload Story (.caption.txt)", expanded=False):
                    st.code(cap_txt, language=None)
                    st.download_button(
                        label=f"Unduh {story_cap_path.name}",
                        data=cap_txt.encode("utf-8"),
                        file_name=story_cap_path.name,
                        mime="text/plain",
                        key=f"dl_story_cap_{story_cap_path.name}",
                    )
            story_qc_key = f"qc_story_{result.story_path.stem}"
            if st.button(
                "🎞️ Inspeksi Filmstrip + Waveform Story (QC)",
                key=f"btn_qc_story_{result.story_path.stem}",
                width="stretch",
            ):
                try:
                    qc_png = settings.temp_dir / f"qc_{result.story_path.stem}.png"
                    ffmpeg_exe = settings.resolve_ffmpeg_bin() or settings.ffmpeg_bin
                    render_timeline_filmstrip(
                        result.story_path,
                        qc_png,
                        ffmpeg_bin=ffmpeg_exe,
                        ffprobe_bin=settings.resolve_ffprobe_bin(),
                        fonts_dir=settings.resolve_fonts_dir(),
                    )
                    st.session_state[story_qc_key] = str(qc_png)
                except Exception as qc_exc:
                    st.error(f"Gagal membuat filmstrip QC Story: {qc_exc}")
            saved_story_qc = st.session_state.get(story_qc_key)
            if saved_story_qc and Path(saved_story_qc).is_file():
                st.image(
                    saved_story_qc,
                    caption="Filmstrip Visual + Waveform RMS Story",
                    width="stretch",
                )

    if result.compilation_path is not None and result.compilation_path.is_file():
        with st.container(border=True):
            st.markdown(f"#### {t('compilation_header', lang)}")
            st.video(str(result.compilation_path))
            st.download_button(
                label=f"Unduh Kompilasi ({result.compilation_path.name})",
                data=result.compilation_path.read_bytes(),
                file_name=result.compilation_path.name,
                mime="video/mp4",
                key=f"dl_comp_{result.compilation_path.name}",
                width="stretch",
            )

    cols = st.columns(2)
    for idx, rendered in enumerate(result.clips):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(
                    f"**{idx + 1}. {rendered.candidate.title}** "
                    f"(`{rendered.duration_seconds:.1f} dtk`)"
                )
                qc_badges: list[str] = []
                if rendered.loudness_lufs is not None:
                    tp_part = (
                        f" · TP `{rendered.true_peak_dbtp:.1f} dBTP`"
                        if rendered.true_peak_dbtp is not None
                        else ""
                    )
                    qc_badges.append(f"🔊 `{rendered.loudness_lufs:.1f} LUFS`{tp_part}")
                if rendered.dead_air_removed_seconds > 0.0:
                    qc_badges.append(
                        f"✂️ Hemat `{rendered.dead_air_removed_seconds:.2f} dtk` jeda hening"
                    )
                if qc_badges:
                    st.caption(" | ".join(qc_badges))
                if rendered.output_path.is_file():
                    st.video(str(rendered.output_path))
                    st.download_button(
                        label=f"Unduh {rendered.output_path.name}",
                        data=rendered.output_path.read_bytes(),
                        file_name=rendered.output_path.name,
                        mime="video/mp4",
                        key=f"dl_{idx}_{rendered.output_path.name}",
                        width="stretch",
                    )
                    srt_file = rendered.output_path.with_suffix(".srt")
                    if srt_file.is_file():
                        st.download_button(
                            label=f"📝 Unduh Subtitle ({srt_file.name})",
                            data=srt_file.read_bytes(),
                            file_name=srt_file.name,
                            mime="text/plain",
                            key=f"dl_srt_{idx}_{srt_file.name}",
                            width="stretch",
                        )
                    if manifest is not None:
                        target_cand_idx = (
                            rendered.candidate_index
                            if rendered.candidate_index is not None
                            else idx
                        )
                        if 0 <= target_cand_idx < len(manifest.candidates):
                            out_ui_ver = int(st.session_state.get("manifest_ui_ver", 0))
                            _render_clip_subtitle_editor(
                                manifest=manifest,
                                manifest_path=manifest_path,
                                candidate_index=target_cand_idx,
                                settings=settings,
                                key_prefix=f"out_v{out_ui_ver}_s3c{idx}_{target_cand_idx}",
                                allow_reburn=True,
                                rendered_slot_idx=idx,
                            )
                    qc_state_key = f"qc_filmstrip_{idx}_{rendered.output_path.stem}"
                    if st.button(
                        "🎞️ Inspeksi Filmstrip + Waveform (QC)",
                        key=f"btn_qc_{idx}_{rendered.output_path.stem}",
                        width="stretch",
                    ):
                        try:
                            qc_png = settings.temp_dir / f"qc_{rendered.output_path.stem}.png"
                            ffmpeg_exe = settings.resolve_ffmpeg_bin() or settings.ffmpeg_bin
                            render_timeline_filmstrip(
                                rendered.output_path,
                                qc_png,
                                ffmpeg_bin=ffmpeg_exe,
                                ffprobe_bin=settings.resolve_ffprobe_bin(),
                                fonts_dir=settings.resolve_fonts_dir(),
                            )
                            st.session_state[qc_state_key] = str(qc_png)
                        except Exception as qc_exc:
                            st.error(f"Gagal membuat filmstrip QC: {qc_exc}")
                    saved_qc = st.session_state.get(qc_state_key)
                    if saved_qc and Path(saved_qc).is_file():
                        st.image(
                            saved_qc,
                            caption=(
                                "Filmstrip Visual + Waveform RMS + "
                                "Deteksi Jeda Hening (>=0.4 dtk)"
                            ),
                            width="stretch",
                        )
                    _render_social_caption_box(
                        rendered.candidate,
                        key_prefix=f"out_{idx}_{rendered.output_path.stem}",
                        expanded=True,
                    )
                else:
                    st.warning(f"File tidak ditemukan: {rendered.output_path}")


def main() -> None:
    base_settings = Settings.load()
    base_settings.ensure_directories()
    settings, moment_mix, force_retranscribe, lang = _render_sidebar(base_settings)
    api_ready = settings.is_llm_configured() or bool(
        st.session_state.get("sidebar_local_heuristic", False)
    )

    st.title("🎬 Auto Clipper Studio")
    st.caption(t("app_subtitle", lang))

    pending = st.session_state.pop("pending_discovery", None)
    if pending is not None:
        _run_discovery(
            pending["source_input"],
            pending["source_type"],
            pending["label"],
            settings,
            moment_mix=moment_mix,
            force_retranscribe=force_retranscribe,
        )

    pending_manual = st.session_state.pop("pending_manual", None)
    if pending_manual is not None:
        _run_manual_job(pending_manual, settings)

    if st.session_state.get("last_status_notice"):
        st.success(st.session_state["last_status_notice"])
    if st.session_state.get("last_status_error"):
        st.error(f"Error terakhir: {st.session_state['last_status_error']}")

    active_manifest: ClipManifest | None = st.session_state.get("active_manifest")
    active_manifest_path: Path | None = st.session_state.get("active_manifest_path")
    if active_manifest is not None:
        _render_manifest_review(active_manifest, active_manifest_path, settings, lang)

    render_result: PipelineResult | None = st.session_state.get("render_result")
    if render_result is not None and (
        render_result.clips or render_result.failed_clips or render_result.story_path
    ):
        _render_outputs(render_result, active_manifest, active_manifest_path, settings, lang)

    st.divider()
    st.subheader(t("stage1_header", lang))
    tab_discover, tab_url, tab_manual, tab_local = st.tabs(
        [
            t("tab_discover", lang),
            t("tab_url", lang),
            t("tab_manual", lang),
            t("tab_local", lang),
        ]
    )

    with tab_discover:
        _render_viral_discovery_tab(api_ready, settings)

    with tab_url:
        video_url = st.text_input(
            t("url_input_label", lang),
            placeholder="https://www.youtube.com/watch?v=... atau https://drive.google.com/file/d/...",
        )
        detected_gdrive = is_google_drive_url(video_url)
        if detected_gdrive:
            st.info("Link **Google Drive** terdeteksi otomatis! Pastikan file dibagikan publik.")
        btn_url_label = (
            "Tahap 1: Unduh & Analisis Video Google Drive"
            if detected_gdrive
            else (
                "Tahap 1: Analisis & Cari Klip (Audio-First)"
                if settings.audio_first_youtube
                else "Tahap 1: Analisis & Cari Klip (Full Video)"
            )
        )
        if st.button(
            btn_url_label,
            type="primary",
            disabled=not video_url.strip() or not api_ready,
        ):
            src_kind = "gdrive" if detected_gdrive else "youtube"
            _queue_discovery(video_url.strip(), src_kind, video_url.strip()[:50])

    with tab_manual:
        _render_manual_clip_tab(settings, lang)

    with tab_local:
        uploaded_file = st.file_uploader(
            "Upload file video lokal",
            type=["mp4", "mov", "mkv", "webm"],
        )
        if st.button(
            "Tahap 1: Analisis & Cari Klip dari Video Lokal",
            type="primary",
            disabled=uploaded_file is None or not api_ready,
        ):
            assert uploaded_file is not None
            saved = save_uploaded_bytes(
                uploaded_file.name,
                uploaded_file.getvalue(),
                settings.inputs_dir,
                ffprobe_bin=settings.resolve_ffprobe_bin(),
            )
            _queue_discovery(str(saved.local_path), "local", saved.title[:50])

    if not api_ready:
        st.info(
            "Isi API Key untuk provider AI aktif di `.env` atau sidebar "
            "(atau pilih Ollama lokal) untuk mengaktifkan tombol analisis AI."
        )


if __name__ == "__main__":
    main()
