"""Post-render QC tools adopted from `browser-use/video-use`:

- Filmstrip + Audio Waveform + Silence-Gap composite PNG (`render_timeline_filmstrip`)
  using cross-platform bundled studio fonts (zero OS-specific font paths).
- Two-pass linear EBU R128 loudnorm (`-14 LUFS`, `-1.0 dBTP`, `-c:v copy`) + loudness QC probe.
- Compact phrase-level transcript packer (`pack_transcript_phrases`) grouping on >= 0.5s silence.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from auto_clipper.models import Transcript

LOUDNORM_TARGET_I = -14.0
LOUDNORM_TARGET_TP = -1.0
LOUDNORM_TARGET_LRA = 11.0


@dataclass(frozen=True)
class LoudnessMetrics:
    """Measured EBU R128 loudness stats returned by FFmpeg `loudnorm` pass 1."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    target_offset: float


def measure_audio_loudness(
    media_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> LoudnessMetrics | None:
    """Measure integrated LUFS, true peak (dBTP), and LRA via FFmpeg `loudnorm` pass 1."""
    if not media_path.is_file():
        return None
    flt = (
        f"loudnorm=I={LOUDNORM_TARGET_I}:TP={LOUDNORM_TARGET_TP}:"
        f"LRA={LOUDNORM_TARGET_LRA}:print_format=json"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-nostats",
        "-i",
        str(media_path),
        "-af",
        flt,
        "-vn",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None

    stderr = proc.stderr or ""
    start = stderr.rfind("{")
    end = stderr.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(stderr[start : end + 1])
        return LoudnessMetrics(
            input_i=float(data["input_i"]),
            input_tp=float(data["input_tp"]),
            input_lra=float(data["input_lra"]),
            input_thresh=float(data["input_thresh"]),
            target_offset=float(data["target_offset"]),
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def apply_two_pass_loudnorm(
    media_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> LoudnessMetrics | None:
    """Apply exact 2-pass `linear=true` loudnorm in-place (`-c:v copy`, zero video re-encode).

    Returns final measured `LoudnessMetrics` (or pass-1 measurement if pass-2 cannot run).
    """
    measured = measure_audio_loudness(media_path, ffmpeg_bin=ffmpeg_bin)
    if measured is None:
        return None

    # Skip pass-2 rewrite if clip is already within +/- 0.4 LU of -14.0 LUFS & safe peak
    if abs(measured.input_i - LOUDNORM_TARGET_I) <= 0.4 and measured.input_tp <= -0.8:
        return measured

    flt = (
        f"loudnorm=I={LOUDNORM_TARGET_I}:TP={LOUDNORM_TARGET_TP}:LRA={LOUDNORM_TARGET_LRA}"
        f":measured_I={measured.input_i:.2f}"
        f":measured_TP={measured.input_tp:.2f}"
        f":measured_LRA={measured.input_lra:.2f}"
        f":measured_thresh={measured.input_thresh:.2f}"
        f":offset={measured.target_offset:.2f}"
        ":linear=true"
    )
    tmp_out = media_path.with_name(f"{media_path.stem}.ln2{media_path.suffix}")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-nostats",
        "-i",
        str(media_path),
        "-c:v",
        "copy",
        "-af",
        flt,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 100:
            tmp_out.replace(media_path)
            gain_db = LOUDNORM_TARGET_I - measured.input_i
            est_tp = min(LOUDNORM_TARGET_TP, round(measured.input_tp + gain_db, 2))
            return LoudnessMetrics(
                input_i=LOUDNORM_TARGET_I,
                input_tp=est_tp,
                input_lra=measured.input_lra,
                input_thresh=measured.input_thresh,
                target_offset=0.0,
            )
    except OSError:
        pass
    finally:
        tmp_out.unlink(missing_ok=True)
    return measured


def pack_transcript_phrases(
    transcript: Transcript,
    *,
    silence_threshold: float = 0.5,
) -> str:
    """Pack word-level transcript into compact phrase lines broken on >= `silence_threshold` gaps.

    Adopted from `video-use/helpers/pack_transcripts.py` for token-efficient editorial review.
    """
    all_words: list[tuple[float, float, str]] = []
    for seg in transcript.segments:
        if seg.words:
            for w in seg.words:
                tok = w.word.strip()
                if tok:
                    all_words.append((w.start, w.end, tok))
        elif seg.text.strip():
            all_words.append((seg.start, seg.end, seg.text.strip()))

    if not all_words:
        return ""

    all_words.sort(key=lambda item: (item[0], item[1]))
    lines: list[str] = []
    bucket: list[tuple[float, float, str]] = []

    def _flush() -> None:
        if not bucket:
            return
        start_t = bucket[0][0]
        end_t = bucket[-1][1]
        text = " ".join(tok for _, _, tok in bucket)
        text = text.replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!")
        lines.append(f"[{start_t:06.2f}-{end_t:06.2f}] {text}")
        bucket.clear()

    for w_s, w_e, tok in all_words:
        if bucket and (w_s - bucket[-1][1]) >= silence_threshold:
            _flush()
        bucket.append((w_s, w_e, tok))
    _flush()
    return "\n".join(lines)


def _load_qc_font(
    size: int, fonts_dir: Path | None = None
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if fonts_dir is not None and fonts_dir.is_dir():
        for name in ("Inter.ttf", "Montserrat.ttf", "Poppins.ttf", "Outfit.ttf"):
            cand = fonts_dir / name
            if cand.is_file():
                try:
                    return ImageFont.truetype(str(cand), size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _compute_audio_envelope(
    video_path: Path,
    start: float,
    end: float,
    *,
    samples: int = 1200,
    ffmpeg_bin: str = "ffmpeg",
) -> np.ndarray:
    """Compute normalized [0..1] 16 kHz mono RMS audio envelope over `[start, end]`."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, start):.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{max(0.1, end - start):.3f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size == 0:
            return np.zeros(samples, dtype=np.float32)

        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size == 0:
            return np.zeros(samples, dtype=np.float32)

        window = max(1, pcm.size // samples)
        usable = (pcm.size // window) * window
        env = np.sqrt(np.mean(pcm[:usable].reshape(-1, window) ** 2, axis=1))
        if env.size < samples:
            env = np.pad(env, (0, samples - env.size))
        elif env.size > samples:
            env = env[:samples]
        peak = float(env.max())
        if peak > 0.0:
            env = env / peak
        return env
    except Exception:
        return np.zeros(samples, dtype=np.float32)
    finally:
        wav_path.unlink(missing_ok=True)


def render_timeline_filmstrip(
    video_path: Path,
    output_path: Path,
    *,
    start: float = 0.0,
    end: float | None = None,
    n_frames: int = 10,
    transcript: Transcript | None = None,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str | None = None,
    fonts_dir: Path | None = None,
) -> Path:
    """Render a Filmstrip + Audio Waveform + Silence-Gap QC PNG (inspired by `timeline_view`)."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found for QC filmstrip: {video_path}")

    resolved_end = end
    if resolved_end is None:
        probe_exe = ffprobe_bin or "ffprobe"
        res = subprocess.run(
            [
                probe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        resolved_end = (
            float(res.stdout.strip())
            if (res.returncode == 0 and res.stdout.strip())
            else 10.0
        )

    start_s = max(0.0, start)
    end_s = max(start_s + 0.2, resolved_end)
    frame_count = max(2, min(14, n_frames))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        step = (end_s - start_s) / max(1, frame_count - 1)
        times = [min(end_s - 0.05, start_s + i * step) for i in range(frame_count)]
        imgs: list[Image.Image] = []
        for idx, ts in enumerate(times):
            frame_jpg = tmp_dir / f"f_{idx:03d}.jpg"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-ss",
                    f"{max(0.0, ts):.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "4",
                    "-vf",
                    "scale=-2:200",
                    str(frame_jpg),
                ],
                capture_output=True,
                check=False,
            )
            if frame_jpg.is_file() and frame_jpg.stat().st_size > 0:
                with Image.open(frame_jpg) as raw_im:
                    imgs.append(raw_im.convert("RGB"))

        if not imgs:
            raise RuntimeError("Tidak ada frame yang berhasil diekstrak untuk filmstrip QC.")

        frame_h = 190
        resized_imgs: list[Image.Image] = []
        for im in imgs:
            new_w = max(60, int(round(frame_h * (im.width / max(1, im.height)))))
            resized_imgs.append(im.resize((new_w, frame_h), Image.Resampling.LANCZOS))

        margin_x = 36
        gap_px = 4
        strip_w = sum(im.width for im in resized_imgs) + (len(resized_imgs) - 1) * gap_px
        canvas_w = max(860, min(2000, strip_w + 2 * margin_x))
        avail_strip_w = canvas_w - 2 * margin_x

        header_h = 46
        wave_y = header_h + frame_h + 24
        wave_h = 160
        canvas_h = wave_y + wave_h + 52

        canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 22))
        draw = ImageDraw.Draw(canvas, "RGBA")
        hdr_font = _load_qc_font(20, fonts_dir)
        lbl_font = _load_qc_font(13, fonts_dir)

        draw.text(
            (margin_x, 12),
            f"QC Filmstrip: {video_path.name}  |  {start_s:.2f}s -> {end_s:.2f}s "
            f"({end_s - start_s:.2f}s, {len(resized_imgs)} frames)",
            fill=(238, 238, 242),
            font=hdr_font,
        )

        # Paste filmstrip scaled cleanly to fit `avail_strip_w`
        scale = min(1.0, avail_strip_w / max(1, strip_w))
        cursor_x = margin_x
        for im in resized_imgs:
            w_draw = max(40, int(round(im.width * scale)))
            h_draw = max(60, int(round(frame_h * scale)))
            scaled_im = im.resize((w_draw, h_draw), Image.Resampling.LANCZOS)
            canvas.paste(scaled_im, (cursor_x, header_h + (frame_h - h_draw) // 2))
            cursor_x += w_draw + max(2, int(round(gap_px * scale)))

        actual_span = max(200, cursor_x - margin_x - gap_px)
        x0 = margin_x
        x1 = margin_x + actual_span

        def _time_to_x(t_val: float) -> int:
            frac = max(0.0, min(1.0, (t_val - start_s) / max(1e-6, end_s - start_s)))
            return int(x0 + frac * actual_span)

        # Waveform backdrop
        draw.rectangle((x0, wave_y, x1, wave_y + wave_h), fill=(28, 30, 38, 255))

        # Audio RMS waveform + low-energy silence band highlighting
        env = _compute_audio_envelope(
            video_path, start_s, end_s, samples=max(400, actual_span), ffmpeg_bin=ffmpeg_bin
        )
        # Highlight acoustic silence bands (env < 0.06 for >= 0.4s)
        sec_per_bin = (end_s - start_s) / max(1, len(env))
        min_silent_bins = max(1, int(round(0.40 / max(1e-6, sec_per_bin))))
        silent_mask = env < 0.06
        run_start: int | None = None
        silence_count = 0
        for b_idx, is_sil in enumerate(silent_mask):
            if is_sil and run_start is None:
                run_start = b_idx
            elif (not is_sil) and run_start is not None:
                if (b_idx - run_start) >= min_silent_bins:
                    xa = x0 + int(run_start * actual_span / max(1, len(env)))
                    xb = x0 + int(b_idx * actual_span / max(1, len(env)))
                    draw.rectangle((xa, wave_y, xb, wave_y + wave_h), fill=(55, 95, 160, 115))
                    silence_count += 1
                run_start = None
        if run_start is not None and (len(env) - run_start) >= min_silent_bins:
            xa = x0 + int(run_start * actual_span / max(1, len(env)))
            draw.rectangle((xa, wave_y, x1, wave_y + wave_h), fill=(55, 95, 160, 115))
            silence_count += 1

        mid_y = wave_y + wave_h // 2
        max_amp = (wave_h // 2) - 8
        pts_top: list[tuple[int, int]] = []
        pts_bot: list[tuple[int, int]] = []
        for idx_e, val in enumerate(env):
            xi = x0 + int(idx_e * actual_span / max(1, len(env) - 1))
            amp = int(float(val) * max_amp)
            pts_top.append((xi, mid_y - amp))
            pts_bot.append((xi, mid_y + amp))
        if pts_top:
            draw.polygon(pts_top + list(reversed(pts_bot)), fill=(130, 190, 255, 85))
            draw.line(pts_top, fill=(140, 200, 255, 255), width=2)
            draw.line(pts_bot, fill=(140, 200, 255, 255), width=2)

        # Optional transcript word labels above waveform
        if transcript is not None:
            last_x = -9999
            for seg in transcript.segments:
                for w in seg.words:
                    if w.end <= start_s or w.start >= end_s:
                        continue
                    cx = _time_to_x((w.start + w.end) * 0.5)
                    if cx - last_x < 42:
                        continue
                    draw.line((cx, wave_y - 4, cx, wave_y), fill=(150, 155, 170), width=1)
                    draw.text(
                        (cx + 2, wave_y - 18),
                        w.word[:12],
                        fill=(235, 235, 240),
                        font=lbl_font,
                    )
                    last_x = cx

        # Time ruler
        ruler_y = wave_y + wave_h + 4
        n_ticks = 6
        for i in range(n_ticks + 1):
            frac = i / n_ticks
            t_lbl = start_s + frac * (end_s - start_s)
            xi = x0 + int(frac * actual_span)
            draw.line((xi, ruler_y, xi, ruler_y + 6), fill=(140, 145, 160), width=1)
            draw.text(
                (max(x0, xi - 18), ruler_y + 8),
                f"{t_lbl:.1f}s",
                fill=(165, 170, 185),
                font=lbl_font,
            )

        draw.text(
            (x0, ruler_y + 28),
            f"Blok biru = jeda hening >= 0.4s ({silence_count} area) · Garis atas = frame preview",
            fill=(135, 145, 165),
            font=lbl_font,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path, format="PNG", optimize=True)
        return output_path
