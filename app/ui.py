"""Streamlit local Web UI for Auto Clipper (All-in-One: Discovery + Audio-First + 9:16 Studio)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import streamlit as st

from auto_clipper.config import Settings
from auto_clipper.discover import DISCOVERY_PRESETS, discover_viral_videos
from auto_clipper.encoders import detect_video_encoder
from auto_clipper.ingest import save_uploaded_bytes
from auto_clipper.models import (
    CaptionLanguage,
    CaptionStyle,
    ClipCandidate,
    ClipManifest,
    DiscoveredVideo,
    FacecamPosition,
    LayoutMode,
    MomentMix,
    PipelineResult,
    RenderOptions,
    format_timestamp,
)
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

st.set_page_config(
    page_title="Auto Clipper",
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

MOMENT_MIX_LABELS: dict[MomentMix, str] = {
    "balanced": "Balanced (Campuran Cerita + Hype)",
    "action": "Action / Streamer (Teriakan, Reaksi, Hype)",
    "dialogue": "Dialogue / Podcast (Hook, Cerita, Insight)",
}

LAYOUT_LABELS: dict[LayoutMode, str] = {
    "original": "Original 16:9 (Tanpa Crop)",
    "vertical_blur": "Vertikal 9:16 — Blurred Fill (Aman Podcast/Gameplay)",
    "vertical_crop": "Vertikal 9:16 — Full Screen Center Crop",
    "vertical_split": "Vertikal 9:16 — Split Facecam + Gameplay (Streamer)",
}

FACECAM_LABELS: dict[FacecamPosition, str] = {
    "mid_left": "Kiri Tengah (Kai Cenat / Among Us)",
    "top_right": "Kanan Atas (Standar Streamer)",
    "top_left": "Kiri Atas",
    "mid_right": "Kanan Tengah",
    "bottom_right": "Kanan Bawah",
    "bottom_left": "Kiri Bawah",
}

CAPTION_LABELS: dict[CaptionStyle, str] = {
    "none": "Tanpa Subtitle",
    "hormozi": "Hormozi (Kuning Aktif + Bold Besar)",
    "mrbeast": "MrBeast (Hijau Aktif + Impact)",
    "neon": "Neon (Cyan Glow)",
    "clean": "Clean Modern (Emas Halus)",
}

CAPTION_LANG_LABELS: dict[CaptionLanguage, str] = {
    "auto": "Otomatis (Ikuti bahasa video)",
    "en": "English (Target Global / US)",
    "id": "Bahasa Indonesia",
}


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


def _format_views(views: int | None) -> str:
    if views is None:
        return "-"
    if views >= 1_000_000:
        return f"{views / 1_000_000:.1f}M"
    if views >= 1_000:
        return f"{views / 1_000:.1f}K"
    return str(views)


def _render_sidebar(base_settings: Settings) -> tuple[Settings, MomentMix, bool]:
    """Render environment status, Paket 1 speed/signal settings, and manifest loader."""
    status = base_settings.check_environment()
    ffmpeg_exe = base_settings.resolve_ffmpeg_bin()

    with st.sidebar:
        st.header("Status Environment")
        if status["ffmpeg_available"] and ffmpeg_exe:
            enc = detect_video_encoder(
                ffmpeg_exe,
                prefer_hardware=base_settings.use_hardware_encoder,
            )
            enc_tag = f"{enc.name} ({'GPU' if enc.is_hardware else 'CPU'})"
            st.success(f"FFmpeg: Siap · Encoder `{enc_tag}`")
        else:
            st.error("FFmpeg: Belum ditemukan di PATH")

        if status["gemini_api_key_configured"]:
            fallback_info = (
                f" -> {base_settings.gemini_fallback_model}"
                if base_settings.gemini_fallback_model
                and base_settings.gemini_fallback_model != base_settings.gemini_model
                else ""
            )
            st.success(f"Gemini API: Siap ({base_settings.gemini_model}{fallback_info})")
        else:
            st.warning("Gemini API Key: Belum diisi di `.env`")

        st.divider()
        st.subheader("Mode Cepat & Sinyal (Paket 1)")
        model_options = list(GEMINI_MODELS)
        if base_settings.gemini_model not in model_options:
            model_options.insert(0, base_settings.gemini_model)
        selected_gemini_model = st.selectbox(
            "Model Gemini Analisis",
            options=model_options,
            index=model_options.index(base_settings.gemini_model),
            format_func=lambda m: GEMINI_MODEL_LABELS.get(m, m),
            help="Jika model utama sedang padat (503), otomatis langsung beralih ke fallback "
            "tanpa menunggu lama.",
        )
        audio_first = st.checkbox(
            "Audio-First (Unduh audio saja dulu)",
            value=base_settings.audio_first_youtube,
            help="Hemat 5-10x waktu & kuota untuk VOD/stream panjang; "
            "saat render hanya mengunduh potongan klip terpilih.",
        )
        prefer_yt_captions = st.checkbox(
            "YouTube Captions Instan (sebelum Whisper)",
            value=base_settings.prefer_youtube_captions,
            help="Ambil word-timed captions bawaan YouTube (~2 detik); "
            "otomatis fallback ke faster-whisper jika tidak tersedia.",
        )
        enable_excitement = st.checkbox(
            "Audio Excitement Detector",
            value=base_settings.enable_audio_excitement,
            help="Deteksi lonjakan volume & teriakan 2-4 kHz (sangat efektif untuk streamer).",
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

        st.divider()
        st.subheader("Pengaturan Klip")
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
            help="Standar loudness EBU R128 untuk YouTube Shorts, TikTok, dan Reels.",
        )
        force_retranscribe = st.checkbox(
            "Paksa Transkripsi Ulang (abaikan cache)",
            value=False,
        )

        st.divider()
        st.subheader("Riwayat Manifest")
        manifests = list_manifests(base_settings)
        if manifests:
            selected_file = st.selectbox(
                "Buka manifest tersimpan",
                options=manifests,
                format_func=lambda p: p.name.replace(".manifest.json", ""),
            )
            if st.button("Muat Manifest", width="stretch"):
                st.session_state["active_manifest"] = load_manifest(selected_file)
                st.session_state["active_manifest_path"] = selected_file
                st.session_state["render_result"] = None
                st.session_state["last_status_error"] = None
                st.rerun()
        else:
            st.caption("Belum ada manifest tersimpan di `data/manifests/`.")

    runtime_settings = replace(
        base_settings,
        gemini_model=selected_gemini_model,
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
    return runtime_settings, moment_mix, force_retranscribe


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


def _render_viral_discovery_tab(api_ready: bool) -> None:
    """Render Paket 2: Viral Video Auto-Discovery tab."""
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
            help="Mengecek ketersediaan grafik Most Replayed & umur pasti pada 3 video teratas.",
        )

    can_search = selected_preset != "custom" or bool(custom_input.strip())
    if st.button("Cari Video Berpotensi Viral", type="primary", disabled=not can_search):
        targets = (
            [t.strip() for t in custom_input.split(",") if t.strip()]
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


def _render_manifest_review(
    manifest: ClipManifest,
    manifest_path: Path | None,
    settings: Settings,
) -> None:
    """Render Stage 2 review/edit cards + Paket 3 9:16 layout/caption studio."""
    st.divider()
    st.subheader("Tahap 2: Review Manifest, Gaya 9:16, & Render Klip")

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

    # Ready-to-upload social caption generator panel (works on new or saved manifests!)
    api_ready = settings.check_environment()["gemini_api_key_configured"]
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
                            "Klik tombol **Lanjutkan Caption** lagi dalam beberapa detik "
                            "untuk menyelesaikan klip sisanya."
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

            c_start, c_end, c_info = st.columns([1, 1, 2])
            with c_start:
                new_start = st.number_input(
                    "Mulai (detik)",
                    min_value=0.0,
                    value=float(clip.start_seconds),
                    step=0.5,
                    format="%.2f",
                    key=f"{manifest_key_prefix}_start_{idx}",
                )
            with c_end:
                new_end = st.number_input(
                    "Selesai (detik)",
                    min_value=0.1,
                    value=float(clip.end_seconds),
                    step=0.5,
                    format="%.2f",
                    key=f"{manifest_key_prefix}_end_{idx}",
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

    # Paket 3: Output Styling Studio (9:16 Layout + Opening Hook Banner + Karaoke Captions)
    with st.expander(
        "Gaya Output Shorts / TikTok / Reels (9:16, Hook Banner, Subtitle Karaoke)",
        expanded=True,
    ):
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            layout_mode: LayoutMode = st.selectbox(
                "Layout Video",
                options=["vertical_blur", "vertical_split", "vertical_crop", "original"],
                format_func=lambda m: LAYOUT_LABELS[m],
            )
            facecam_pos: FacecamPosition = "mid_left"
            if layout_mode == "vertical_split":
                facecam_pos = st.selectbox(
                    "Posisi Facecam Streamer",
                    options=[
                        "mid_left",
                        "top_right",
                        "top_left",
                        "mid_right",
                        "bottom_right",
                        "bottom_left",
                    ],
                    format_func=lambda p: FACECAM_LABELS[p],
                )
        with s_col2:
            caption_style: CaptionStyle = st.selectbox(
                "Subtitle Karaoke Word-by-Word",
                options=["hormozi", "mrbeast", "neon", "clean", "none"],
                format_func=lambda c: CAPTION_LABELS[c],
            )
            words_per_cap = st.slider(
                "Kata per baris subtitle",
                min_value=1,
                max_value=5,
                value=3,
                disabled=caption_style == "none",
            )
        with s_col3:
            show_hook = st.checkbox(
                "Tampilkan Opening Hook Banner",
                value=True,
                help="Menampilkan judul pancingan kontras di bagian atas klip pada detik awal.",
            )
            hook_seconds = st.slider(
                "Durasi Hook Banner (detik)",
                min_value=2.0,
                max_value=10.0,
                value=4.5,
                step=0.5,
                disabled=not show_hook,
            )

    render_options = RenderOptions(
        layout=layout_mode,
        facecam_position=facecam_pos,
        caption_style=caption_style,
        show_opening_hook=show_hook,
        opening_hook_seconds=float(hook_seconds),
        words_per_caption=int(words_per_cap),
    )

    updated_manifest = manifest.model_copy(update={"candidates": updated_candidates})
    selected_count = sum(1 for c in updated_manifest.candidates if c.selected)

    btn_save, btn_render = st.columns([1, 2])
    with btn_save:
        if st.button("Simpan Perubahan Manifest", disabled=has_invalid_range or not manifest_path):
            if manifest_path is not None:
                save_manifest(updated_manifest, manifest_path)
                st.session_state["active_manifest"] = updated_manifest
                st.success(f"Manifest diperbarui: {manifest_path.name}")

    with btn_render:
        ffmpeg_ready = settings.resolve_ffmpeg_bin() is not None
        render_disabled = has_invalid_range or selected_count == 0 or not ffmpeg_ready
        if st.button(
            f"Tahap 2: Render {selected_count} Klip Terpilih (FFmpeg)",
            type="primary",
            disabled=render_disabled,
            width="stretch",
        ):
            st.session_state["active_manifest"] = updated_manifest
            started = time.perf_counter()
            with st.status(
                f"Tahap 2: Merender {selected_count} klip ({LAYOUT_LABELS[layout_mode]})...",
                expanded=True,
            ) as render_box:
                try:
                    result = render_manifest(
                        updated_manifest,
                        settings,
                        manifest_path=manifest_path,
                        render_options=render_options,
                        progress_callback=lambda msg: st.write(
                            f"• `[+{time.perf_counter() - started:.1f}s]` {msg}"
                        ),
                    )
                    st.session_state["render_result"] = result
                    total_s = time.perf_counter() - started
                    render_box.update(
                        label=f"Selesai merender {len(result.clips)} klip ({total_s:.1f} dtk)!",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    render_box.update(label="Render gagal", state="error", expanded=True)
                    st.error(str(exc))


def _render_outputs(result: PipelineResult) -> None:
    """Display rendered MP4 clips with inline video player and download buttons."""
    st.divider()
    st.subheader(f"Hasil Render ({len(result.clips)} Klip)")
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
    settings, moment_mix, force_retranscribe = _render_sidebar(base_settings)
    env_status = settings.check_environment()
    api_ready = env_status["gemini_api_key_configured"]

    st.title("🎬 Auto Clipper")
    st.caption(
        "Audio-First Hybrid AI Clipper — YouTube Captions / Whisper VAD + "
        "Audio Excitement + Gemini 4 + 9:16 Karaoke Studio"
    )

    # Prominent full-width execution & feedback banner right at the top of the page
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
        _render_manifest_review(active_manifest, active_manifest_path, settings)

    render_result: PipelineResult | None = st.session_state.get("render_result")
    if render_result is not None and render_result.clips:
        _render_outputs(render_result)

    st.divider()
    st.subheader("Tahap 1: Cari Video Viral atau Pilih Sumber")
    tab_discover, tab_url, tab_local = st.tabs(
        [
            "🔍 Cari Video Viral (Auto Discovery)",
            "🔗 URL Video (YouTube / Twitch / Kick)",
            "📁 Video Lokal",
        ]
    )

    with tab_discover:
        _render_viral_discovery_tab(api_ready)

    with tab_url:
        video_url = st.text_input(
            "Masukkan URL YouTube, Twitch, atau Kick",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        if st.button(
            "Tahap 1: Analisis & Cari Klip (Audio-First)"
            if settings.audio_first_youtube
            else "Tahap 1: Analisis & Cari Klip (Full Video)",
            type="primary",
            disabled=not video_url.strip() or not api_ready,
        ):
            _queue_discovery(video_url.strip(), "youtube", video_url.strip()[:50])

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
            "Isi `GEMINI_API_KEY` di `.env` (dan restart Streamlit) "
            "untuk mengaktifkan tombol analisis AI."
        )


if __name__ == "__main__":
    main()
