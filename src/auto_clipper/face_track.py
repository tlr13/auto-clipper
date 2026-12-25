"""CPU-lightweight dynamic face tracking & auto facecam detection using YuNet ONNX."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MIN_FACE_WIDTH_RATIO = 0.04


@dataclass(frozen=True)
class SceneFramingDecision:
    """Smart `AUTO AI` framing decision derived from YuNet/Haar face detections."""

    mode: Literal["single_face", "dual_split", "blur_fill"]
    crop_x_expr: str | None = None
    top_crop_expr: str | None = None
    bottom_crop_expr: str | None = None


@dataclass(frozen=True)
class FaceDetection:
    """Normalized face bounding box (`0.0..1.0`) with optional mouth-openness metric."""

    cx: float
    cy: float
    w: float
    h: float
    mouth_span: float = 0.0


@dataclass(frozen=True)
class FacecamBox:
    """Normalized crop box `(x, y, w, h)` in `[0.0, 1.0]` for streamer facecam split layout."""

    x: float
    y: float
    w: float
    h: float

    def to_ffmpeg_crop(self) -> str:
        """Convert to a resolution-independent FFmpeg `crop` expression."""
        return f"crop=iw*{self.w:.4f}:ih*{self.h:.4f}:iw*{self.x:.4f}:ih*{self.y:.4f}"


def _build_face_detector(cv2_mod: Any, yunet_model_path: Path | None) -> Any | None:
    """Return a `detect(bgr_frame) -> list[FaceDetection]` callable (YuNet or Haar fallback)."""
    if yunet_model_path is not None and yunet_model_path.is_file():
        try:
            yunet = cv2_mod.FaceDetectorYN.create(
                str(yunet_model_path),
                "",
                (320, 320),
                0.65,
                0.3,
                5000,
            )

            def _detect_yunet(frame: Any) -> list[FaceDetection]:
                fh, fw = frame.shape[:2]
                if fw <= 0 or fh <= 0:
                    return []
                yunet.setInputSize((fw, fh))
                _, faces = yunet.detect(frame)
                found: list[FaceDetection] = []
                if faces is not None:
                    for f in faces:
                        x, y, w, h = (float(v) for v in f[0:4])
                        if (w / fw) < MIN_FACE_WIDTH_RATIO:
                            continue
                        mouth_span = 0.0
                        if len(f) >= 14:
                            # Right mouth corner (10,11) and left mouth corner (12,13)
                            dx = float(f[12]) - float(f[10])
                            dy = float(f[13]) - float(f[11])
                            mouth_span = ((dx * dx + dy * dy) ** 0.5) / max(1.0, w)
                        found.append(
                            FaceDetection(
                                cx=max(0.0, min(1.0, (x + w / 2.0) / fw)),
                                cy=max(0.0, min(1.0, (y + h / 2.0) / fh)),
                                w=max(0.0, min(1.0, w / fw)),
                                h=max(0.0, min(1.0, h / fh)),
                                mouth_span=mouth_span,
                            )
                        )
                return found

            return _detect_yunet
        except Exception:
            pass

    # Fallback: OpenCV Haar cascade (ships inside opencv-python-headless)
    try:
        cascade_dir = getattr(getattr(cv2_mod, "data", None), "haarcascades", "") or ""
        cascade_file = Path(cascade_dir) / "haarcascade_frontalface_default.xml"
        if cascade_file.is_file():
            cascade = cv2_mod.CascadeClassifier(str(cascade_file))

            def _detect_haar(frame: Any) -> list[FaceDetection]:
                fh, fw = frame.shape[:2]
                if fw <= 0 or fh <= 0:
                    return []
                gray = cv2_mod.cvtColor(frame, cv2_mod.COLOR_BGR2GRAY)
                boxes = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5)
                found: list[FaceDetection] = []
                for x, y, w, h in boxes:
                    if (w / fw) < MIN_FACE_WIDTH_RATIO:
                        continue
                    found.append(
                        FaceDetection(
                            cx=max(0.0, min(1.0, (float(x) + w / 2.0) / fw)),
                            cy=max(0.0, min(1.0, (float(y) + h / 2.0) / fh)),
                            w=max(0.0, min(1.0, float(w) / fw)),
                            h=max(0.0, min(1.0, float(h) / fh)),
                        )
                    )
                return found

            return _detect_haar
    except Exception:
        pass

    return None


def _pick_primary_face(
    faces: list[FaceDetection],
    prev_cx: float | None,
) -> FaceDetection:
    """Pick the active/dominant speaker face with mild hysteresis to prevent jitter."""
    if len(faces) == 1:
        return faces[0]

    def _score(face: FaceDetection) -> float:
        area_score = face.w * face.h * 4.0
        center_bias = 1.0 - abs(face.cx - 0.5) * 0.4
        mouth_bonus = face.mouth_span * 0.35
        continuity_bonus = (1.0 - abs(face.cx - prev_cx)) * 0.45 if prev_cx is not None else 0.0
        return area_score + center_bias + mouth_bonus + continuity_bonus

    return max(faces, key=_score)


def smooth_track_points(
    samples: list[tuple[float, float]],
    *,
    alpha: float = 0.35,
    max_keyframes: int = 16,
    min_delta: float = 0.025,
) -> list[tuple[float, float]]:
    """Smooth `(t_rel, cx)` face center samples and compress into clean pan keyframes."""
    if not samples:
        return []

    ordered = sorted(samples, key=lambda pair: pair[0])
    # 3-point median pass removes single-frame false positive jumps
    median_vals: list[float] = []
    for idx in range(len(ordered)):
        lo = max(0, idx - 1)
        hi = min(len(ordered), idx + 2)
        window_vals = sorted(ordered[j][1] for j in range(lo, hi))
        median_vals.append(window_vals[len(window_vals) // 2])

    # Exponential moving average for smooth camera pans
    smoothed: list[tuple[float, float]] = []
    ema = median_vals[0]
    for (t_val, _), med_val in zip(ordered, median_vals, strict=True):
        ema = alpha * med_val + (1.0 - alpha) * ema
        smoothed.append((round(t_val, 3), round(max(0.0, min(1.0, ema)), 4)))

    if len(smoothed) <= 2:
        return smoothed

    # Keep keyframes where horizontal movement exceeds `min_delta`
    keyframes: list[tuple[float, float]] = [smoothed[0]]
    for pt in smoothed[1:-1]:
        if abs(pt[1] - keyframes[-1][1]) >= min_delta:
            keyframes.append(pt)
    keyframes.append(smoothed[-1])

    if len(keyframes) > max_keyframes:
        step = (len(keyframes) - 1) / (max_keyframes - 1)
        keyframes = [keyframes[int(round(i * step))] for i in range(max_keyframes)]

    return keyframes


def build_dynamic_crop_x_expr(
    keyframes: list[tuple[float, float]],
    *,
    static_tolerance: float = 0.03,
) -> str:
    """Build an FFmpeg `crop` X-offset expression centering horizontally on tracked `cx` keyframes.

    Uses `iw` (input width) and `ow` (output crop width) evaluated per frame with timestamp `t`.
    """
    if not keyframes:
        return "(iw-ow)/2"

    xs = [cx for _, cx in keyframes]
    if (max(xs) - min(xs)) <= static_tolerance or len(keyframes) == 1:
        mean_cx = sum(xs) / len(xs)
        return f"clip(iw*{mean_cx:.4f}-ow/2,0,iw-ow)"

    # Build nested piecewise-linear interpolation over `t`
    expr = f"{keyframes[-1][1]:.4f}"
    for idx in range(len(keyframes) - 2, -1, -1):
        t0, c0 = keyframes[idx]
        t1, c1 = keyframes[idx + 1]
        dt = max(0.001, t1 - t0)
        slope = (c1 - c0) / dt
        interp = f"({c0:.4f}+({slope:.5f})*(t-{t0:.3f}))"
        expr = f"if(lt(t,{t1:.3f}),{interp},{expr})"

    first_t, first_c = keyframes[0]
    if first_t > 0.0:
        expr = f"if(lt(t,{first_t:.3f}),{first_c:.4f},{expr})"

    return f"clip(iw*({expr})-ow/2,0,iw-ow)"


def track_face_crop_expression(
    video_path: Path,
    start_seconds: float,
    end_seconds: float,
    *,
    yunet_model_path: Path | None = None,
    max_samples: int = 32,
) -> str | None:
    """Sample frames in `[start_seconds, end_seconds]` and return a dynamic FFmpeg crop X expr.

    Returns `None` when OpenCV is unavailable or no faces are detected (caller uses center).
    """
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not video_path.is_file():
        return None

    try:
        import cv2
    except ImportError:
        return None

    detector = _build_face_detector(cv2, yunet_model_path)
    if detector is None:
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    samples: list[tuple[float, float]] = []
    try:
        num_samples = max(4, min(max_samples, int(duration * 1.5)))
        step = duration / max(1, num_samples - 1)
        prev_cx: float | None = None

        for idx in range(num_samples):
            t_rel = min(duration, idx * step)
            t_abs_ms = (start_seconds + t_rel) * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, t_abs_ms)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            # Downscale wide HD frames to max 640px width for fast CPU detection
            fh, fw = frame.shape[:2]
            if fw > 640:
                scale = 640.0 / fw
                frame = cv2.resize(frame, (640, max(1, int(fh * scale))))

            faces = detector(frame)
            if not faces:
                continue

            primary = _pick_primary_face(faces, prev_cx)
            prev_cx = primary.cx
            samples.append((t_rel, primary.cx))
    finally:
        cap.release()

    if not samples:
        return None

    keyframes = smooth_track_points(samples)
    return build_dynamic_crop_x_expr(keyframes)


def compute_facecam_box_from_detections(detections: list[FaceDetection]) -> FacecamBox | None:
    """Derive a clean streamer facecam crop region from sampled face detections."""
    if not detections:
        return None

    med_cx = sorted(d.cx for d in detections)[len(detections) // 2]
    med_cy = sorted(d.cy for d in detections)[len(detections) // 2]
    med_w = sorted(d.w for d in detections)[len(detections) // 2]
    med_h = sorted(d.h for d in detections)[len(detections) // 2]

    # Expand tightly around the face to include shoulders/headroom typical of a webcam overlay
    box_w = max(0.24, min(0.45, med_w * 3.0))
    box_h = max(0.26, min(0.50, med_h * 2.6))

    x = max(0.0, min(1.0 - box_w, med_cx - box_w / 2.0))
    y = max(0.0, min(1.0 - box_h, med_cy - box_h * 0.45))
    return FacecamBox(x=round(x, 4), y=round(y, 4), w=round(box_w, 4), h=round(box_h, 4))


def detect_facecam_region(
    video_path: Path,
    start_seconds: float,
    end_seconds: float,
    *,
    yunet_model_path: Path | None = None,
    num_samples: int = 8,
) -> FacecamBox | None:
    """Auto-detect the streamer's webcam box using YuNet ONNX across sampled clip frames."""
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not video_path.is_file():
        return None

    try:
        import cv2
    except ImportError:
        return None

    detector = _build_face_detector(cv2, yunet_model_path)
    if detector is None:
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    detections: list[FaceDetection] = []
    try:
        count = max(3, num_samples)
        step = duration / max(1, count - 1)
        for idx in range(count):
            t_abs_ms = (start_seconds + min(duration, idx * step)) * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, t_abs_ms)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            if fw > 640:
                scale = 640.0 / fw
                frame = cv2.resize(frame, (640, max(1, int(fh * scale))))
            faces = detector(frame)
            if faces:
                detections.append(_pick_primary_face(faces, None))
    finally:
        cap.release()

    return compute_facecam_box_from_detections(detections)


def _speaker_split_crop(cx: float, *, half_w: float = 0.50) -> str:
    """Build a horizontal speaker crop expression centered at normalized `cx`."""
    safe_x = max(0.0, min(1.0 - half_w, cx - half_w / 2.0))
    return f"crop=iw*{half_w:.4f}:ih:iw*{safe_x:.4f}:0"


def decide_framing_from_frame_faces(
    frame_faces: list[list[FaceDetection]],
    frame_times: list[float],
    *,
    dual_min_sep: float = 0.22,
    dual_ratio_threshold: float = 0.35,
    single_ratio_threshold: float = 0.25,
) -> SceneFramingDecision:
    """Classify a clip into `dual_split`, `single_face`, or `blur_fill` from face detections."""
    total_frames = max(1, len(frame_faces))
    dual_left: list[float] = []
    dual_right: list[float] = []
    primary_samples: list[tuple[float, float]] = []
    prev_cx: float | None = None

    for faces, t_rel in zip(frame_faces, frame_times, strict=False):
        if not faces:
            continue
        if len(faces) >= 2:
            ordered = sorted(faces, key=lambda f: f.cx)
            left_f, right_f = ordered[0], ordered[-1]
            if (right_f.cx - left_f.cx) >= dual_min_sep:
                dual_left.append(left_f.cx)
                dual_right.append(right_f.cx)
        primary = _pick_primary_face(faces, prev_cx)
        prev_cx = primary.cx
        primary_samples.append((t_rel, primary.cx))

    if (len(dual_left) / total_frames) >= dual_ratio_threshold and len(dual_left) >= 2:
        med_left = sorted(dual_left)[len(dual_left) // 2]
        med_right = sorted(dual_right)[len(dual_right) // 2]
        return SceneFramingDecision(
            mode="dual_split",
            top_crop_expr=_speaker_split_crop(med_left, half_w=0.48),
            bottom_crop_expr=_speaker_split_crop(med_right, half_w=0.48),
        )

    if (len(primary_samples) / total_frames) >= single_ratio_threshold and primary_samples:
        keyframes = smooth_track_points(primary_samples)
        return SceneFramingDecision(
            mode="single_face",
            crop_x_expr=build_dynamic_crop_x_expr(keyframes),
        )

    return SceneFramingDecision(mode="blur_fill")


def classify_clip_framing(
    video_path: Path,
    start_seconds: float,
    end_seconds: float,
    *,
    yunet_model_path: Path | None = None,
    max_samples: int = 20,
) -> SceneFramingDecision:
    """Sample frames in `[start_seconds, end_seconds]` and return an `AUTO AI` framing decision."""
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not video_path.is_file():
        return SceneFramingDecision(mode="blur_fill")

    try:
        import cv2
    except ImportError:
        return SceneFramingDecision(mode="blur_fill")

    detector = _build_face_detector(cv2, yunet_model_path)
    if detector is None:
        return SceneFramingDecision(mode="blur_fill")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return SceneFramingDecision(mode="blur_fill")

    frame_faces: list[list[FaceDetection]] = []
    frame_times: list[float] = []
    try:
        count = max(4, min(max_samples, int(duration * 1.0) + 4))
        step = duration / max(1, count - 1)
        for idx in range(count):
            t_rel = min(duration, idx * step)
            cap.set(cv2.CAP_PROP_POS_MSEC, (start_seconds + t_rel) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            if fw > 640:
                scale = 640.0 / fw
                frame = cv2.resize(frame, (640, max(1, int(fh * scale))))
            frame_faces.append(detector(frame))
            frame_times.append(t_rel)
    finally:
        cap.release()

    return decide_framing_from_frame_faces(frame_faces, frame_times)
