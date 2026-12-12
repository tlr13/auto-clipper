"""Unit tests for acoustic audio pause snapping and YuNet ONNX face tracking."""

from __future__ import annotations

from auto_clipper.audio_snap import compute_pause_trims
from auto_clipper.config import Settings
from auto_clipper.face_track import (
    FaceDetection,
    build_dynamic_crop_x_expr,
    compute_facecam_box_from_detections,
    smooth_track_points,
)


def test_compute_pause_trims_snaps_head_and_tail_quiet_runs() -> None:
    # 5 seconds @ 0.02s/frame = 250 frames:
    # frames 0..9 quiet (0.20s), frames 10..239 loud speech, frames 240..249 quiet (0.20s)
    rms = [50.0] * 10 + [2000.0] * 230 + [40.0] * 10
    trim_start, trim_end = compute_pause_trims(rms, frame_seconds=0.02, search_seconds=0.35)
    # Keeps 1 safety frame before speech (frame 9 -> 0.18s) and 1 after speech (0.18s)
    assert trim_start == 0.18
    assert trim_end == 0.18


def test_compute_pause_trims_skips_too_short_or_silent_clips() -> None:
    assert compute_pause_trims([0.0] * 100) == (0.0, 0.0)
    assert compute_pause_trims([1000.0] * 50, min_clip_after_trim=3.0) == (0.0, 0.0)


def test_face_track_smoothing_and_ffmpeg_crop_expressions() -> None:
    # Nearly static face -> compact single clip() expression
    static_kf = smooth_track_points([(0.0, 0.50), (1.0, 0.51), (2.0, 0.50)])
    static_expr = build_dynamic_crop_x_expr(static_kf)
    assert static_expr.startswith("clip(iw*")
    assert "if(lt(t," not in static_expr

    # Moving speaker from left (0.22) to right (0.78) -> piecewise-linear expression
    pan_kf = smooth_track_points(
        [(0.0, 0.22), (1.0, 0.24), (2.0, 0.50), (3.0, 0.76), (4.0, 0.78)]
    )
    pan_expr = build_dynamic_crop_x_expr(pan_kf)
    assert "if(lt(t," in pan_expr
    assert pan_expr.startswith("clip(iw*(")


def test_compute_facecam_box_from_detections() -> None:
    detections = [
        FaceDetection(cx=0.82, cy=0.22, w=0.10, h=0.14),
        FaceDetection(cx=0.83, cy=0.21, w=0.11, h=0.14),
        FaceDetection(cx=0.81, cy=0.23, w=0.10, h=0.13),
    ]
    box = compute_facecam_box_from_detections(detections)
    assert box is not None
    assert 0.0 <= box.x <= 1.0 - box.w + 1e-4
    assert 0.0 <= box.y <= 1.0 - box.h + 1e-4
    crop_str = box.to_ffmpeg_crop()
    assert crop_str.startswith("crop=iw*")


def test_bundled_yunet_model_and_fonts_exist() -> None:
    settings = Settings.load()
    yunet = settings.resolve_yunet_model()
    fonts_dir = settings.resolve_fonts_dir()
    assert yunet is not None and yunet.is_file()
    assert fonts_dir is not None and fonts_dir.is_dir()
