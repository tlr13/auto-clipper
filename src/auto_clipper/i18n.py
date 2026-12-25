"""Bilingual (Indonesian / English) UI string dictionary for Auto Clipper."""

from __future__ import annotations

from typing import Literal

UILanguage = Literal["id", "en"]

TRANSLATIONS: dict[str, dict[UILanguage, str]] = {
    "app_subtitle": {
        "id": (
            "Audio-First Hybrid AI Clipper — YouTube / Google Drive / Lokal + "
            "Multi-Provider AI (2-Pass Refinement) + YuNet Face-Tracking + 9:16 Studio"
        ),
        "en": (
            "Audio-First Hybrid AI Clipper — YouTube / Google Drive / Local + "
            "Multi-Provider AI (2-Pass Refinement) + YuNet Face-Tracking + 9:16 Studio"
        ),
    },
    "env_status": {"id": "Status Environment", "en": "Environment Status"},
    "ui_language": {"id": "Bahasa UI / Language", "en": "UI Language / Bahasa"},
    "ai_provider_header": {"id": "AI Provider & Analisis", "en": "AI Provider & Analysis"},
    "speed_signals_header": {"id": "Mode Cepat & Sinyal", "en": "Speed & Smart Signals"},
    "clip_rules_header": {"id": "Pengaturan Klip", "en": "Clip Rules"},
    "cookies_header": {"id": "🍪 YouTube Cookies Manager", "en": "🍪 YouTube Cookies Manager"},
    "manifest_history": {"id": "Riwayat Manifest", "en": "Manifest History"},
    "load_manifest": {"id": "Muat Manifest", "en": "Load Manifest"},
    "stage1_header": {
        "id": "Tahap 1: Cari Video Viral atau Pilih Sumber",
        "en": "Stage 1: Discover Viral Videos or Choose Source",
    },
    "tab_discover": {
        "id": "🔍 Cari Video Viral (Auto Discovery)",
        "en": "🔍 Viral Video Discovery",
    },
    "tab_url": {
        "id": "🔗 URL (YouTube / Twitch / Kick / Google Drive)",
        "en": "🔗 URL (YouTube / Twitch / Kick / Google Drive)",
    },
    "tab_manual": {
        "id": "✂️ Klip Manual (Timestamp)",
        "en": "✂️ Manual Timestamp Clip",
    },
    "tab_local": {"id": "📁 Video Lokal", "en": "📁 Local Video"},
    "url_input_label": {
        "id": "Masukkan URL YouTube, Twitch, Kick, atau Google Drive",
        "en": "Enter a YouTube, Twitch, Kick, or Google Drive URL",
    },
    "stage2_header": {
        "id": "Tahap 2: Timeline Heatmap, Review Klip, & Studio Render",
        "en": "Stage 2: Heatmap Timeline, Clip Review, & Studio Render",
    },
    "heatmap_title": {
        "id": "📈 Visualisasi Heatmap, Audio Excitement, & Rentang Klip",
        "en": "📈 Heatmap, Audio Excitement, & Clip Timeline",
    },
    "studio_expander": {
        "id": (
            "🎨 Studio Output (9:16 / 1:1 · Face-Tracking · Tipografi · "
            "IG Transformatif · Watermark · BGM/SFX · Batch)"
        ),
        "en": (
            "🎨 Output Studio (9:16 / 1:1 · Face-Tracking · Typography · "
            "IG Transformative · Watermark · BGM/SFX · Batch)"
        ),
    },
    "studio_tab_layout": {"id": "📐 Layout & Face-Tracking", "en": "📐 Layout & Face-Tracking"},
    "studio_tab_typo": {"id": "🔤 Subtitle & Hook Banner", "en": "🔤 Subtitles & Hook Banner"},
    "studio_tab_transformative": {
        "id": "✨ IG Transformatif (Editorial)",
        "en": "✨ IG Transformative (Editorial)",
    },
    "studio_tab_brand": {"id": "🎨 Watermark & Audio Mix", "en": "🎨 Watermark & Audio Mix"},
    "studio_tab_batch": {"id": "📦 Batch & Kompilasi", "en": "📦 Batch & Compilation"},
    "save_manifest_btn": {"id": "Simpan Perubahan Manifest", "en": "Save Manifest Changes"},
    "render_btn": {
        "id": "Tahap 2: Render {count} Klip Terpilih (FFmpeg)",
        "en": "Stage 2: Render {count} Selected Clips (FFmpeg)",
    },
    "outputs_header": {
        "id": "Hasil Render ({count} Klip)",
        "en": "Rendered Outputs ({count} Clips)",
    },
    "download_zip_btn": {
        "id": "📦 Unduh Semua ({count} Klip + Caption) sebagai .ZIP",
        "en": "📦 Download All ({count} Clips + Captions) as .ZIP",
    },
    "retry_failed_btn": {
        "id": "🔄 Retry {count} Klip yang Gagal",
        "en": "🔄 Retry {count} Failed Clips",
    },
    "compilation_header": {
        "id": "🎞️ Video Kompilasi Gabungan (Merged Highlight)",
        "en": "🎞️ Merged Compilation Highlight Video",
    },
    "story_header": {
        "id": "🎬 Video Narrated Breakdown / Multi-Clip Story",
        "en": "🎬 Narrated Breakdown / Multi-Clip Story Video",
    },
}


def t(key: str, lang: UILanguage = "id", **kwargs: object) -> str:
    """Return translated UI string for `key` in `lang` (`id` or `en`)."""
    entry = TRANSLATIONS.get(key)
    if entry is None:
        return key
    template = entry.get(lang) or entry.get("id") or key
    return template.format(**kwargs) if kwargs else template
