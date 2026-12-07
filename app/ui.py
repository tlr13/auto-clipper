"""Streamlit local Web UI for Auto Clipper (Manifest-First 2-Stage Workflow)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import streamlit as st

from auto_clipper.config import Settings
from auto_clipper.ingest import save_uploaded_bytes
from auto_clipper.models import ClipCandidate, ClipManifest, PipelineResult, format_timestamp
from auto_clipper.pipeline import (
    discover_clips,
    list_manifests,
    load_manifest,
    render_manifest,
    save_manifest,
)

st.set_page_config(
    page_title="Auto Clipper",
    page_icon="🎬",
    layout="wide",
)

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "distil-large-v3"]


def _render_sidebar(base_settings: Settings) -> tuple[Settings, bool]:
    """Render environment status, runtime overrides, and saved manifest loader."""
    status = base_settings.check_environment()

    with st.sidebar:
        st.header("Status Environment")
        if status["ffmpeg_available"]:
            st.success("FFmpeg: Siap")
        else:
            st.error("FFmpeg: Belum ditemukan di PATH")

        if status["gemini_api_key_configured"]:
            fallback_info = (
                f" -> fallback {base_settings.gemini_fallback_model}"
                if base_settings.gemini_fallback_model
                and base_settings.gemini_fallback_model != base_settings.gemini_model
                else ""
            )
            st.success(f"Gemini API: Siap ({base_settings.gemini_model}{fallback_info})")
        else:
            st.warning("Gemini API Key: Belum diisi di `.env`")

        st.divider()
        st.subheader("Pengaturan Klip")

        default_whisper_idx = (
            WHISPER_MODELS.index(base_settings.whisper_model)
            if base_settings.whisper_model in WHISPER_MODELS
            else 2
        )
        whisper_model = st.selectbox(
            "Model Whisper Lokal",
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
            if st.button("Muat Manifest", use_container_width=True):
                st.session_state["active_manifest"] = load_manifest(selected_file)
                st.session_state["active_manifest_path"] = selected_file
                st.session_state["render_result"] = None
                st.rerun()
        else:
            st.caption("Belum ada manifest tersimpan di `data/manifests/`.")

    runtime_settings = replace(
        base_settings,
        whisper_model=whisper_model,
        default_min_clip_seconds=int(min_clip),
        default_max_clip_seconds=int(max_clip),
        default_max_clips=int(max_clips),
        audio_loudnorm=audio_loudnorm,
    )
    return runtime_settings, force_retranscribe


def _run_discovery(
    source_input: str,
    source_type: str,
    settings: Settings,
    *,
    force_retranscribe: bool,
) -> None:
    """Execute Stage 1 (Discover) inside a live Streamlit status container."""
    with st.status("Tahap 1: Menjalankan analisis video...", expanded=True) as status_box:
        try:
            manifest, manifest_path = discover_clips(
                source_input,
                source_type,  # type: ignore[arg-type]
                settings,
                force_retranscribe=force_retranscribe,
                progress_callback=lambda msg: st.write(f"• {msg}"),
            )
            st.session_state["active_manifest"] = manifest
            st.session_state["active_manifest_path"] = manifest_path
            st.session_state["render_result"] = None
            status_box.update(
                label=f"Tahap 1 selesai! {len(manifest.candidates)} kandidat klip siap direview.",
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            status_box.update(label="Tahap 1 gagal", state="error", expanded=True)
            st.error(str(exc))


def _render_manifest_review(
    manifest: ClipManifest,
    manifest_path: Path | None,
    settings: Settings,
) -> None:
    """Render Stage 2 review/edit cards and trigger FFmpeg rendering."""
    st.divider()
    st.subheader("Tahap 2: Review Manifest & Render Klip")

    meta_cols = st.columns(4)
    meta_cols[0].metric("Judul Sumber", manifest.source.title[:36])
    meta_cols[1].metric(
        "Durasi Video",
        format_timestamp(manifest.source.duration_seconds)
        if manifest.source.duration_seconds
        else "-",
    )
    meta_cols[2].metric("Kandidat Klip", len(manifest.candidates))
    meta_cols[3].metric(
        "Sinyal YouTube",
        f"{len(manifest.source.heatmap)} heatmap / {len(manifest.source.chapters)} chapter",
    )

    if not manifest.candidates:
        st.warning(
            "Tidak ada kandidat klip yang lolos filter durasi/skor. "
            "Coba perlebar rentang durasi di sidebar lalu analisis ulang."
        )
        return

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
                heatmap_badge = (
                    f" | Heatmap `{clip.heatmap_score:.2f}`"
                    if clip.heatmap_score is not None
                    else ""
                )
                st.markdown(
                    f"**Skor Total: `{clip.overall_score}/10`** "
                    f"(Hook `{clip.hook_score}` · Retention `{clip.retention_score}` · "
                    f"Complete `{clip.completeness_score}`{heatmap_badge})"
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
            use_container_width=True,
        ):
            st.session_state["active_manifest"] = updated_manifest
            with st.status(
                f"Tahap 2: Merender {selected_count} klip dengan FFmpeg...",
                expanded=True,
            ) as render_box:
                try:
                    result = render_manifest(
                        updated_manifest,
                        settings,
                        manifest_path=manifest_path,
                        progress_callback=lambda msg: st.write(f"• {msg}"),
                    )
                    st.session_state["render_result"] = result
                    render_box.update(
                        label=f"Selesai merender {len(result.clips)} klip!",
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
                        use_container_width=True,
                    )
                else:
                    st.warning(f"File tidak ditemukan: {rendered.output_path}")


def main() -> None:
    base_settings = Settings.load()
    base_settings.ensure_directories()
    settings, force_retranscribe = _render_sidebar(base_settings)
    env_status = settings.check_environment()

    st.title("🎬 Auto Clipper")
    st.caption(
        "Hybrid AI Video Clipper — Local Whisper (Silero VAD + Word Timestamps) "
        "+ Gemini Multi-Signal Analysis + Frame-Accurate FFmpeg"
    )

    st.subheader("Tahap 1: Pilih Sumber Video & Analisis AI")
    tab_youtube, tab_local = st.tabs(["YouTube URL (+ Heatmap)", "Video Lokal"])

    with tab_youtube:
        youtube_url = st.text_input(
            "Masukkan URL YouTube",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        if st.button(
            "Tahap 1: Analisis & Cari Klip dari YouTube",
            type="primary",
            disabled=not youtube_url.strip() or not env_status["gemini_api_key_configured"],
        ):
            _run_discovery(
                youtube_url.strip(),
                "youtube",
                settings,
                force_retranscribe=force_retranscribe,
            )

    with tab_local:
        uploaded_file = st.file_uploader(
            "Upload file video lokal",
            type=["mp4", "mov", "mkv", "webm"],
        )
        if st.button(
            "Tahap 1: Analisis & Cari Klip dari Video Lokal",
            type="primary",
            disabled=uploaded_file is None or not env_status["gemini_api_key_configured"],
        ):
            assert uploaded_file is not None
            saved = save_uploaded_bytes(
                uploaded_file.name,
                uploaded_file.getvalue(),
                settings.inputs_dir,
                ffprobe_bin=settings.resolve_ffprobe_bin(),
            )
            _run_discovery(
                str(saved.local_path),
                "local",
                settings,
                force_retranscribe=force_retranscribe,
            )

    if not env_status["gemini_api_key_configured"]:
        st.info(
            "Salin `.env.example` menjadi `.env` lalu isi `GEMINI_API_KEY` "
            "(dan restart Streamlit) untuk mengaktifkan tombol analisis AI."
        )

    active_manifest: ClipManifest | None = st.session_state.get("active_manifest")
    active_manifest_path: Path | None = st.session_state.get("active_manifest_path")
    if active_manifest is not None:
        _render_manifest_review(active_manifest, active_manifest_path, settings)

    render_result: PipelineResult | None = st.session_state.get("render_result")
    if render_result is not None and render_result.clips:
        _render_outputs(render_result)


if __name__ == "__main__":
    main()
