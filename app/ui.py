"""Streamlit local Web UI for Auto Clipper (Discovery + Multi-LLM + Face-Track + 9:16 Studio)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from auto_clipper.config import Settings
from auto_clipper.cookies import clear_cookies, inspect_cookies_file, save_cookies
from auto_clipper.discover import DISCOVERY_PRESETS, discover_viral_videos
from auto_clipper.encoders import detect_video_encoder
from auto_clipper.gdrive import is_google_drive_url
from auto_clipper.i18n import UILanguage, t
from auto_clipper.ingest import save_uploaded_bytes
from auto_clipper.llm import DEFAULT_PROVIDER_BASE_URLS, DEFAULT_PROVIDER_MODELS
from auto_clipper.models import (
    CaptionLanguage,
    CaptionStyle,
    ClipCandidate,
    ClipManifest,
    DiscoveredVideo,
    FacecamPosition,
    HardwareEncoderChoice,
    HookDurationMode,
    LayoutMode,
    LLMProvider,
    MomentMix,
    PipelineResult,
    RenderMode,
    RenderOptions,
    TextCaseMode,
    WatermarkPosition,
    WatermarkType,
    format_timestamp,
)
from auto_clipper.packaging import build_clips_zip_bytes
from auto_clipper.pipeline import (
    discover_clips,
    list_manifests,
    load_manifest,
    render_manifest,
    save_manifest,
)
from auto_clipper.social import (
    export_manifest_captions,
    generate_social_captions,
    sync_existing_caption_sidecars,
)
from auto_clipper.styling import STUDIO_FONTS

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
    "vertical_blur": "Vertikal 9:16 — Blurred Fill (Aman Podcast/Gameplay)",
    "vertical_crop": "Vertikal 9:16 — Full Screen Crop (Support Face-Track)",
    "vertical_split": "Vertikal 9:16 — Split Facecam + Gameplay (Streamer)",
    "square_blur": "Square 1:1 — Blurred Fill (Feed IG/FB)",
    "square_crop": "Square 1:1 — Center/Face-Track Crop",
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
    "hormozi": "Hormozi (Kuning Aktif + Bold Besar)",
    "mrbeast": "MrBeast (Hijau Aktif + Impact)",
    "neon": "Neon (Cyan Glow)",
    "clean": "Clean Modern (Emas Halus)",
    "none": "Tanpa Subtitle",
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

        st.divider()
        st.subheader(t("speed_signals_header", lang))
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
                st.session_state["render_result"] = None
                st.session_state["last_render_options"] = None
                st.session_state["last_status_error"] = None
                st.rerun()
        else:
            st.caption("Belum ada manifest tersimpan di `data/manifests/`.")

    runtime_settings = replace(
        base_settings,
        llm_provider=llm_provider,
        gemini_model=selected_gemini_model,
        openai_api_key=openai_api_key.strip(),
        openai_base_url=openai_base_url.strip(),
        openai_model=openai_model.strip(),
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
    """Render Viral Video Auto-Discovery tab with cookies support."""
    st.caption(
        "Cari video/VOD yang sedang naik cepat berdasarkan **Viral Velocity (views/jam)**, "
        "durasi ideal, dan opsi cek *Most Replayed heatmap*."
    )

    preset_keys = [*DISCOVERY_PRESETS.keys(), "custom"]
    selected_preset = st.selectbox(
        "Pilih Preset Niche / Streamer",
        options=preset_keys,
        format_func=lambda k: (
            DISCOVERY_PRESETS[k].label
            if k in DISCOVERY_PRESETS
            else "Custom — Ketik Kata Kunci atau URL Channel YouTube"
        ),
    )

    custom_input = ""
    if selected_preset == "custom":
        custom_input = st.text_input(
            "Kata kunci pencarian atau URL Channel (pisahkan koma jika lebih dari satu)",
            placeholder="Contoh: IShowSpeed stream, https://www.youtube.com/@IShowSpeed/streams",
        )
    else:
        preset = DISCOVERY_PRESETS[selected_preset]
        st.caption(f"Query aktif: `{'`, `'.join(preset.queries)}`")

    opt_col1, opt_col2, opt_col3 = st.columns([1, 1, 1])
    with opt_col1:
        min_minutes = st.number_input("Durasi minimal (menit)", min_value=1, max_value=60, value=5)
    with opt_col2:
        max_results = st.slider("Jumlah rekomendasi", min_value=3, max_value=15, value=8)
    with opt_col3:
        probe_heatmap = st.checkbox(
            "Cek Heatmap Top 3 (lebih detail)",
            value=False,
        )

    can_search = selected_preset != "custom" or bool(custom_input.strip())
    if st.button("Cari Video Berpotensi Viral", type="primary", disabled=not can_search):
        targets = (
            [t_item.strip() for t_item in custom_input.split(",") if t_item.strip()]
            if selected_preset == "custom"
            else list(DISCOVERY_PRESETS[selected_preset].queries)
        )
        with st.status("Memindai kandidat video viral...", expanded=True) as search_box:
            try:
                found = discover_viral_videos(
                    targets,
                    per_query_limit=6,
                    max_results=int(max_results),
                    min_duration_seconds=int(min_minutes) * 60,
                    probe_heatmap_top_k=3 if probe_heatmap else 0,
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
                    if vid.thumbnail_url:
                        st.image(vid.thumbnail_url, width="stretch")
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
                        f"{vid.channel} · Durasi `{dur_label}` · "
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


def _render_studio_panel(settings: Settings, lang: UILanguage) -> RenderOptions:
    """Render the 4-tab Studio configuration panel and return a typed `RenderOptions`."""
    with st.expander(t("studio_expander", lang), expanded=True):
        tab_layout, tab_typo, tab_brand, tab_batch = st.tabs(
            [
                t("studio_tab_layout", lang),
                t("studio_tab_typo", lang),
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
                        "vertical_blur",
                        "vertical_crop",
                        "vertical_split",
                        "square_blur",
                        "square_crop",
                        "original",
                    ],
                    format_func=lambda m: LAYOUT_LABELS[m],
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
                    and layout_mode in {"vertical_crop", "square_crop"},
                    disabled=layout_mode not in {"vertical_crop", "square_crop"},
                    help="Melacak wajah pembicara secara otomatis dan menggeser crop mengikuti "
                    "pembicara aktif (ideal untuk podcast & talking head).",
                )
                use_manual_crop_x = st.checkbox(
                    "Override posisi crop horizontal manual",
                    value=False,
                    disabled=layout_mode not in {"vertical_crop", "square_crop"},
                )
                crop_x_pct: float | None = None
                if use_manual_crop_x and layout_mode in {"vertical_crop", "square_crop"}:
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

        with tab_typo:
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                caption_style: CaptionStyle = st.selectbox(
                    "Tema Subtitle Karaoke",
                    options=["hormozi", "mrbeast", "neon", "clean", "none"],
                    format_func=lambda c: CAPTION_LABELS[c],
                )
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
            with tc3:
                show_hook = st.checkbox(
                    "Tampilkan Opening Hook / Title Banner",
                    value=True,
                )
                hook_mode: HookDurationMode = st.radio(
                    "Durasi Tampil Hook Banner",
                    options=["timed", "entire"],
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
                    value=4.5,
                    step=0.5,
                    disabled=(not show_hook) or (hook_mode == "entire"),
                )
                title_font = st.selectbox(
                    "Font Hook Banner",
                    options=list(STUDIO_FONTS),
                    index=1,
                    disabled=not show_hook,
                )
                title_y_custom = st.slider(
                    "Posisi Vertikal Hook (% dari atas, 0 = otomatis)",
                    min_value=0,
                    max_value=80,
                    value=0,
                    step=1,
                    disabled=not show_hook,
                )
                tp_col, ts_col = st.columns(2)
                with tp_col:
                    title_prefix = st.text_input("Prefix Judul", value="", disabled=not show_hook)
                with ts_col:
                    title_suffix = st.text_input("Suffix Judul", value="", disabled=not show_hook)

        with tab_brand:
            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("**Watermark / Branding**")
                wm_enabled = st.checkbox("Aktifkan Watermark", value=False)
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

                wm_pos: WatermarkPosition = st.selectbox(
                    "Posisi Watermark",
                    options=["top_right", "top_left", "bottom_right", "bottom_left", "center"],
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

            with bc2:
                st.markdown("**Audio Mixing (Voice · BGM · Hook SFX)**")
                orig_vol_pct = st.slider("Volume Suara Asli (%)", 0, 200, 100, step=5)

                bgm_enabled = st.checkbox("Tambah Background Music (BGM)", value=False)
                bgm_path: Path | None = None
                bgm_upload = st.file_uploader(
                    "Upload File BGM (mp3/wav/m4a)",
                    type=["mp3", "wav", "m4a", "ogg"],
                    disabled=not bgm_enabled,
                    key="studio_bgm_upload",
                )
                if bgm_upload is not None:
                    bgm_path = _persist_uploaded_asset(bgm_upload, settings.uploads_dir, "bgm")
                    st.session_state["saved_bgm_path"] = bgm_path
                elif st.session_state.get("saved_bgm_path"):
                    cand = Path(st.session_state["saved_bgm_path"])
                    if cand.is_file():
                        bgm_path = cand
                        st.caption(f"BGM aktif: `{cand.name}`")
                bg1, bg2 = st.columns(2)
                with bg1:
                    bgm_vol_pct = st.slider(
                        "Volume BGM (%)", 0, 100, 20, step=5, disabled=not bgm_enabled
                    )
                with bg2:
                    bgm_offset = st.number_input(
                        "Mulai BGM di detik ke-",
                        min_value=0.0,
                        value=0.0,
                        step=1.0,
                        disabled=not bgm_enabled,
                    )

                sfx_enabled = st.checkbox("Tambah Hook Sound Effect (SFX di 0.0 dtk)", value=False)
                sfx_path: Path | None = None
                sfx_upload = st.file_uploader(
                    "Upload Hook SFX (mp3/wav)",
                    type=["mp3", "wav", "m4a", "ogg"],
                    disabled=not sfx_enabled,
                    key="studio_sfx_upload",
                )
                if sfx_upload is not None:
                    sfx_path = _persist_uploaded_asset(sfx_upload, settings.uploads_dir, "sfx")
                    st.session_state["saved_sfx_path"] = sfx_path
                elif st.session_state.get("saved_sfx_path"):
                    cand = Path(st.session_state["saved_sfx_path"])
                    if cand.is_file():
                        sfx_path = cand
                        st.caption(f"SFX aktif: `{cand.name}`")
                sfx_vol_pct = st.slider(
                    "Volume Hook SFX (%)", 0, 100, 80, step=5, disabled=not sfx_enabled
                )

        with tab_batch:
            bt1, bt2 = st.columns(2)
            with bt1:
                render_mode: RenderMode = st.radio(
                    "Mode Render Batch",
                    options=["separate", "merged"],
                    format_func=lambda m: (
                        "Terpisah (1 file MP4 per klip)"
                        if m == "separate"
                        else "Gabungan + Terpisah (Merged Highlight Compilation)"
                    ),
                )
                compilation_title = st.text_input(
                    "Judul File Kompilasi (untuk mode Merged)",
                    placeholder="Contoh: best_moments_compilation",
                    disabled=render_mode != "merged",
                )
            with bt2:
                fn_prefix = st.text_input("Prefix Nama File Output", placeholder="Opsional")
                fn_suffix = st.text_input("Suffix Nama File Output", placeholder="Opsional")

    return RenderOptions(
        layout=layout_mode,
        facecam_position=facecam_pos,
        enable_face_tracking=enable_face_track,
        crop_x_percent=crop_x_pct,
        caption_style=caption_style,
        caption_font=cap_font,
        caption_font_size=int(cap_size_custom) if cap_size_custom > 0 else None,
        text_case=text_case,
        subtitle_y_percent=float(sub_y_custom) if sub_y_custom > 0 else None,
        subtitle_offset_seconds=float(sub_offset),
        show_opening_hook=show_hook,
        hook_duration_mode=hook_mode,
        opening_hook_seconds=float(hook_seconds),
        title_font=title_font,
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
        original_audio_volume=orig_vol_pct / 100.0,
        bgm_enabled=bgm_enabled,
        bgm_path=bgm_path,
        bgm_volume=bgm_vol_pct / 100.0,
        bgm_start_offset=float(bgm_offset),
        hook_sfx_enabled=sfx_enabled,
        hook_sfx_path=sfx_path,
        hook_sfx_volume=sfx_vol_pct / 100.0,
        enable_audio_pause_snap=enable_pause_snap,
        file_name_prefix=fn_prefix,
        file_name_suffix=fn_suffix,
        hardware_encoder=hw_encoder,
        render_mode=render_mode,
        compilation_title=compilation_title,
    )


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

    if not manifest.candidates:
        st.warning(
            "Tidak ada kandidat klip yang lolos filter durasi/skor. "
            "Coba perlebar rentang durasi di sidebar lalu analisis ulang."
        )
        return

    _render_heatmap_timeline(manifest, lang)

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
                placeholder="Contoh: @IShowSpeed atau Kai Cenat",
                key="social_creator_credit",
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

    updated_candidates: list[ClipCandidate] = []
    has_invalid_range = False
    manifest_key_prefix = manifest_path.stem if manifest_path else "active"
    max_video_dur = float(manifest.source.duration_seconds or 0.0)

    for idx, clip in enumerate(manifest.candidates):
        with st.container(border=True):
            top_left, top_right = st.columns([3, 2])
            with top_left:
                selected = st.checkbox(
                    f"#{idx + 1} — {clip.title}",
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

            # Bi-directionally synced Visual Trimmer Slider + Exact Numeric Inputs
            slider_min = max(0.0, round(clip.start_seconds - 20.0, 1))
            slider_max = round(clip.end_seconds + 20.0, 1)
            if max_video_dur > 0:
                slider_max = min(round(max_video_dur, 1), max(slider_max, clip.end_seconds))
            if slider_max <= slider_min + 1.0:
                slider_max = slider_min + max(10.0, clip.duration_seconds + 5.0)

            trim_key = f"{manifest_key_prefix}_trim_{idx}"
            start_key = f"{manifest_key_prefix}_start_{idx}"
            end_key = f"{manifest_key_prefix}_end_{idx}"

            if start_key not in st.session_state:
                st.session_state[start_key] = float(clip.start_seconds)
            if end_key not in st.session_state:
                st.session_state[end_key] = float(clip.end_seconds)
            if trim_key not in st.session_state:
                st.session_state[trim_key] = (
                    max(float(slider_min), min(float(slider_max), float(clip.start_seconds))),
                    max(float(slider_min), min(float(slider_max), float(clip.end_seconds))),
                )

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
                    updated_candidates.append(clip.model_copy(update={"selected": selected}))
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
                                "start_seconds": round(new_start, 3),
                                "end_seconds": round(new_end, 3),
                            }
                        )
                    )

            _render_social_caption_box(
                clip,
                key_prefix=f"{manifest_key_prefix}_clip{idx + 1:02d}",
                expanded=(idx == 0),
            )

    render_options = _render_studio_panel(settings, lang)

    updated_manifest = manifest.model_copy(update={"candidates": updated_candidates})
    selected_count = sum(1 for c in updated_manifest.candidates if c.selected)

    btn_save, btn_render = st.columns([1, 2])
    with btn_save:
        if st.button(
            t("save_manifest_btn", lang),
            disabled=has_invalid_range or not manifest_path,
        ):
            if manifest_path is not None:
                save_manifest(updated_manifest, manifest_path)
                st.session_state["active_manifest"] = updated_manifest
                st.success(f"Manifest diperbarui: {manifest_path.name}")

    with btn_render:
        ffmpeg_ready = settings.resolve_ffmpeg_bin() is not None
        render_disabled = has_invalid_range or selected_count == 0 or not ffmpeg_ready
        if st.button(
            t("render_btn", lang, count=selected_count),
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
                    total_s = time.perf_counter() - started
                    fail_note = f", {len(result.failed_clips)} gagal" if result.failed_clips else ""
                    render_box.update(
                        label=(
                            f"Selesai merender {len(result.clips)} klip{fail_note} "
                            f"({total_s:.1f} dtk)!"
                        ),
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
    st.subheader(t("outputs_header", lang, count=len(result.clips)))

    # Batch .ZIP download + Selective Retry for failed clips
    top_act_l, top_act_r = st.columns([2, 1])
    with top_act_l:
        if result.clips:
            zip_bytes = build_clips_zip_bytes(
                result.clips,
                include_captions=True,
                compilation_path=result.compilation_path,
            )
            stem = result.source.video_id or result.source.local_path.stem
            st.download_button(
                label=t("download_zip_btn", lang, count=len(result.clips)),
                data=zip_bytes,
                file_name=f"{stem}_clips_bundle.zip",
                mime="application/zip",
                type="primary",
                width="stretch",
                key=f"dl_zip_{stem}_{len(result.clips)}",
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
    api_ready = settings.is_llm_configured()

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

    if st.session_state.get("last_status_notice"):
        st.success(st.session_state["last_status_notice"])
    if st.session_state.get("last_status_error"):
        st.error(f"Error terakhir: {st.session_state['last_status_error']}")

    active_manifest: ClipManifest | None = st.session_state.get("active_manifest")
    active_manifest_path: Path | None = st.session_state.get("active_manifest_path")
    if active_manifest is not None:
        _render_manifest_review(active_manifest, active_manifest_path, settings, lang)

    render_result: PipelineResult | None = st.session_state.get("render_result")
    if render_result is not None and (render_result.clips or render_result.failed_clips):
        _render_outputs(render_result, active_manifest, active_manifest_path, settings, lang)

    st.divider()
    st.subheader(t("stage1_header", lang))
    tab_discover, tab_url, tab_local = st.tabs(
        [
            t("tab_discover", lang),
            t("tab_url", lang),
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
