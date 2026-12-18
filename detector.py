"""Dual-model YOLOv8/YOLO11 road-damage detection, quality checks, EXIF GPS extraction, and visual severity."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("ROADSENSE_MODELS_DIR", ROOT_DIR / "models"))

LOW_CONFIDENCE_THRESHOLD = float(os.getenv("ROADSENSE_LOW_CONF_THRESHOLD", "0.40"))
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("ROADSENSE_CONF_THRESHOLD", "0.25"))
DEFAULT_POTHOLE_CONF_THRESHOLD = float(os.getenv("ROADSENSE_POTHOLE_CONF_THRESHOLD", "0.25"))
DUAL_MODEL_ENABLED = os.getenv("ROADSENSE_DUAL_MODEL", "true").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

GENERAL_MODEL_ID = "rdd2022_yolov8s"
POTHOLE_MODEL_ID = "pothole_yolo11n"

# Canonical class mapping for RDD2022 general detector
GENERAL_CLASS_ALIASES: dict[str, str] = {
    "d00": "longitudinal_crack",
    "longitudinal crack": "longitudinal_crack",
    "longitudinal_crack": "longitudinal_crack",
    "d10": "transverse_crack",
    "transverse crack": "transverse_crack",
    "transverse_crack": "transverse_crack",
    "d20": "alligator_crack",
    "alligator crack": "alligator_crack",
    "alligator_crack": "alligator_crack",
    "d40": "pothole",
    "pothole": "pothole",
    "potholes": "pothole",
}

# Specialized pothole model maps only pothole; Sewage-Manhole is explicitly excluded
POTHOLE_CLASS_ALIASES: dict[str, str] = {
    "pothole": "pothole",
    "potholes": "pothole",
}

EXCLUDED_CLASS_NAMES = {"sewage-manhole", "sewage_manhole", "manhole", "marking_manhole"}

DISPLAY_LABELS: dict[str, str] = {
    "pothole": "Pothole",
    "alligator_crack": "Alligator Crack",
    "transverse_crack": "Transverse Crack",
    "longitudinal_crack": "Longitudinal Crack",
}

SEVERITY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "critical": (38, 38, 220),   # Red
    "high": (22, 115, 249),      # Orange
    "moderate": (8, 179, 234),   # Amber
    "low": (129, 185, 16),       # Emerald
}

SEVERITY_RANK = {"none": 0, "low": 1, "moderate": 2, "high": 3, "critical": 4}


def _resolve_weights_path(env_var: str, candidates: tuple[str, ...]) -> Path | None:
    env_path = os.getenv(env_var)
    if env_path is not None:
        if not env_path.strip():
            return None
        p = Path(env_path)
        if not p.is_absolute():
            p = ROOT_DIR / p
        return p if p.exists() else None

    for candidate in candidates:
        p = MODELS_DIR / candidate
        if p.exists():
            return p
    return None


def normalize_class_label(raw_label: str, aliases: dict[str, str]) -> str | None:
    key = raw_label.strip().lower().replace("-", "_")
    raw_lower = raw_label.strip().lower()
    if raw_lower in EXCLUDED_CLASS_NAMES or key in EXCLUDED_CLASS_NAMES:
        return None
    if key in aliases:
        return aliases[key]
    for alias, canonical in aliases.items():
        if alias in key:
            return canonical
    return None


def validate_model_classes(model: YOLO, aliases: dict[str, str], label: str) -> dict[int, str]:
    names = model.names
    if isinstance(names, list):
        names_dict = {idx: str(name) for idx, name in enumerate(names)}
    elif isinstance(names, dict):
        names_dict = {int(k): str(v) for k, v in names.items()}
    else:
        raise ValueError(f"Unexpected {label} model.names type: {type(names)}")

    lower_vals = {v.strip().lower() for v in names_dict.values()}
    if len(names_dict) >= 80 and {"person", "bicycle", "car"}.issubset(lower_vals):
        raise ValueError(
            f"Refusing to load generic COCO model for {label}. RoadSense AI requires road-damage-trained weights."
        )

    mapped: dict[int, str] = {}
    for idx, raw in names_dict.items():
        canonical = normalize_class_label(raw, aliases)
        if canonical is not None:
            mapped[idx] = canonical

    if not mapped:
        raise ValueError(f"Loaded {label} model classes {names_dict} contain no supported road damage classes.")
    return mapped


class _LoadedModelSlot:
    def __init__(
        self,
        model_id: str,
        display_name: str,
        path: Path | None,
        aliases: dict[str, str],
        enabled: bool = True,
    ) -> None:
        self.model_id = model_id
        self.display_name = display_name
        self.path = path
        self.model: YOLO | None = None
        self.class_map: dict[int, str] = {}
        self.loaded = False
        self.error: str | None = None

        if not enabled:
            self.error = "Disabled by ROADSENSE_DUAL_MODEL=false"
            return

        if path is None or not path.exists():
            self.error = f"Weights file not found in {MODELS_DIR}"
            return

        try:
            loaded_model = YOLO(str(path))
            self.class_map = validate_model_classes(loaded_model, aliases, model_id)
            self.model = loaded_model
            self.loaded = True
        except Exception as exc:
            self.error = str(exc)

    def to_status(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "name": self.display_name,
            "loaded": self.loaded,
            "file": self.path.name if self.path else None,
            "raw_classes": self.model.names if self.model is not None else {},
            "mapped_classes": sorted(set(self.class_map.values())),
            "error": self.error,
        }


class RoadDamageDetector:
    """Singleton wrapper managing dual-model RDD2022 + specialized pothole inference."""

    def __init__(self) -> None:
        general_path = _resolve_weights_path(
            "ROADSENSE_MODEL_PATH",
            ("rdd2022_yolov8.pt", "YOLOv8_Small_RDD.pt", "best.pt"),
        )
        pothole_path = _resolve_weights_path(
            "ROADSENSE_POTHOLE_MODEL_PATH",
            ("pothole_yolo11n.pt", "pothole2v.pt"),
        )

        self.general_slot = _LoadedModelSlot(
            model_id=GENERAL_MODEL_ID,
            display_name="General Road Damage (YOLOv8s RDD2022)",
            path=general_path,
            aliases=GENERAL_CLASS_ALIASES,
            enabled=True,
        )
        self.pothole_slot = _LoadedModelSlot(
            model_id=POTHOLE_MODEL_ID,
            display_name="Specialized Pothole Detector (YOLO11n)",
            path=pothole_path,
            aliases=POTHOLE_CLASS_ALIASES,
            enabled=DUAL_MODEL_ENABLED,
        )

        if not self.general_slot.loaded and not self.pothole_slot.loaded:
            raise FileNotFoundError(
                f"Neither road-damage model could be loaded from {MODELS_DIR}. "
                f"General error: {self.general_slot.error}; Pothole error: {self.pothole_slot.error}. "
                "Run scripts/download_model.py to acquire validated weights."
            )

        self.preferred_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    def get_status(self) -> dict[str, Any]:
        supported = sorted(
            set(self.general_slot.class_map.values()) | set(self.pothole_slot.class_map.values())
        )
        degraded = not (self.general_slot.loaded and self.pothole_slot.loaded)
        return {
            "model_loaded": self.general_slot.loaded or self.pothole_slot.loaded,
            "dual_model_enabled": DUAL_MODEL_ENABLED,
            "dual_model_active": self.general_slot.loaded and self.pothole_slot.loaded,
            "degraded": degraded,
            "model_file": (
                f"{self.general_slot.path.name} + {self.pothole_slot.path.name}"
                if self.general_slot.loaded and self.pothole_slot.loaded and self.general_slot.path and self.pothole_slot.path
                else (self.general_slot.path.name if self.general_slot.loaded and self.general_slot.path else (self.pothole_slot.path.name if self.pothole_slot.path else "unavailable"))
            ),
            "device": self.preferred_device,
            "gpu_name": self.gpu_name,
            "cuda_available": torch.cuda.is_available(),
            "raw_classes": self.general_slot.model.names if self.general_slot.model else {},
            "supported_classes": supported,
            "models": {
                "general": self.general_slot.to_status(),
                "pothole": self.pothole_slot.to_status(),
            },
        }

    def _predict_slot(
        self,
        slot: _LoadedModelSlot,
        frame_bgr: np.ndarray,
        conf_threshold: float,
        width: int,
        height: int,
        frame_index: int | None = None,
        timestamp_sec: float | None = None,
    ) -> tuple[list[dict[str, Any]], str, float]:
        if not slot.loaded or slot.model is None:
            return [], self.preferred_device, 0.0

        device = self.preferred_device
        t0 = time.perf_counter()
        with torch.inference_mode():
            try:
                results = slot.model.predict(
                    source=frame_bgr,
                    conf=conf_threshold,
                    iou=0.45,
                    imgsz=640,
                    device=device,
                    verbose=False,
                )
            except RuntimeError:
                device = "cpu"
                results = slot.model.predict(
                    source=frame_bgr,
                    conf=conf_threshold,
                    iou=0.45,
                    imgsz=640,
                    device="cpu",
                    verbose=False,
                )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        dets = extract_detections(
            results[0],
            width,
            height,
            slot.class_map,
            source_model=slot.model_id,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )
        return dets, device, elapsed_ms

    def _predict_dual(
        self,
        frame_bgr: np.ndarray,
        general_conf: float,
        pothole_conf: float,
        frame_index: int | None = None,
        timestamp_sec: float | None = None,
    ) -> tuple[list[dict[str, Any]], str, dict[str, float]]:
        height, width = frame_bgr.shape[:2]

        gen_dets, dev_g, gen_ms = self._predict_slot(
            self.general_slot, frame_bgr, general_conf, width, height, frame_index, timestamp_sec
        )
        pot_dets, dev_p, pot_ms = self._predict_slot(
            self.pothole_slot, frame_bgr, pothole_conf, width, height, frame_index, timestamp_sec
        )

        fused = fuse_dual_detections(gen_dets, pot_dets)
        device_used = "cpu" if ("cpu" in (dev_g, dev_p) and (dev_g == "cpu" or dev_p == "cpu")) else self.preferred_device
        if not self.general_slot.loaded:
            device_used = dev_p
        elif not self.pothole_slot.loaded:
            device_used = dev_g

        latencies = {
            "general_ms": round(gen_ms, 2),
            "pothole_ms": round(pot_ms, 2),
            "total_ms": round(gen_ms + pot_ms, 2),
        }
        return fused, device_used, latencies

    def detect_image(
        self,
        image_path: Path,
        annotated_out_path: Path,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        pothole_conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError("Unable to decode image file. Ensure it is a valid JPG, PNG, or WEBP image.")

        height, width = frame.shape[:2]
        quality = assess_image_quality(frame)
        exif_gps = extract_exif_gps(image_path)

        pothole_conf = pothole_conf_threshold if pothole_conf_threshold is not None else conf_threshold
        detections, device_used, latencies = self._predict_dual(frame, conf_threshold, pothole_conf)

        annotated = draw_detections(frame, detections)
        annotated_out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_out_path), annotated)

        highest_severity, priority_score = summarize_severity_and_priority(detections)

        return {
            "image_width": width,
            "image_height": height,
            "quality_status": quality["status"],
            "quality_notes": quality["notes"],
            "exif_gps": exif_gps,
            "device_used": device_used,
            "inference_time_ms": latencies["total_ms"],
            "model_latencies_ms": latencies,
            "detections": detections,
            "highest_severity": highest_severity,
            "priority_score": priority_score,
        }

    def detect_video(
        self,
        video_path: Path,
        annotated_out_path: Path,
        keyframes_dir: Path,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        pothole_conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file. Ensure it is a valid MP4, MOV, AVI, or WEBM video.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if fps <= 0 or fps > 120:
            fps = 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Video stream has invalid frame dimensions.")

        stride = max(1, total_frames // 90) if total_frames > 0 else 5
        pothole_conf = pothole_conf_threshold if pothole_conf_threshold is not None else conf_threshold

        annotated_out_path.parent.mkdir(parents=True, exist_ok=True)
        keyframes_dir.mkdir(parents=True, exist_ok=True)

        writer, final_video_path = _create_video_writer(annotated_out_path, fps, width, height)

        unique_detections: list[dict[str, Any]] = []
        recent_tracks: list[dict[str, Any]] = []
        timeline: list[dict[str, Any]] = []
        keyframe_paths: list[Path] = []
        quality_samples: list[dict[str, Any]] = []

        total_gen_ms = 0.0
        total_pot_ms = 0.0
        frames_processed = 0
        device_used = self.preferred_device
        last_detections: list[dict[str, Any]] = []

        frame_idx = 0
        max_frames_cap = 3600
        try:
            while frame_idx < max_frames_cap:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % stride == 0:
                    if len(quality_samples) < 10:
                        quality_samples.append(assess_image_quality(frame))

                    timestamp_sec = round(frame_idx / fps, 2)
                    frame_dets, device_used, frame_lat = self._predict_dual(
                        frame,
                        conf_threshold,
                        pothole_conf,
                        frame_index=frame_idx,
                        timestamp_sec=timestamp_sec,
                    )
                    total_gen_ms += frame_lat["general_ms"]
                    total_pot_ms += frame_lat["pothole_ms"]
                    frames_processed += 1
                    last_detections = frame_dets

                    if frame_dets:
                        timeline.append(
                            {
                                "frame_index": frame_idx,
                                "timestamp_sec": timestamp_sec,
                                "count": len(frame_dets),
                                "types": sorted({d["damage_type"] for d in frame_dets}),
                                "max_confidence": max(d["confidence"] for d in frame_dets),
                            }
                        )
                        if len(keyframe_paths) < 8:
                            kf_path = keyframes_dir / f"frame_{frame_idx:05d}.jpg"
                            cv2.imwrite(str(kf_path), draw_detections(frame, frame_dets))
                            keyframe_paths.append(kf_path)

                    for det in frame_dets:
                        if not _is_duplicate_across_frames(det, recent_tracks, frame_idx, stride):
                            unique_detections.append(det)
                            recent_tracks.append({**det, "last_frame": frame_idx})

                annotated_frame = draw_detections(frame, last_detections)
                writer.write(annotated_frame)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        if frames_processed == 0:
            raise ValueError("Video contained no readable frames.")

        if not keyframe_paths:
            cap2 = cv2.VideoCapture(str(video_path))
            ret, first_frame = cap2.read()
            cap2.release()
            if ret:
                kf_path = keyframes_dir / "frame_00000.jpg"
                cv2.imwrite(str(kf_path), first_frame)
                keyframe_paths.append(kf_path)

        worst_quality = _aggregate_video_quality(quality_samples)
        highest_severity, priority_score = summarize_severity_and_priority(unique_detections)
        duration_sec = round(frame_idx / fps, 2)
        total_ms = round(total_gen_ms + total_pot_ms, 2)

        return {
            "image_width": width,
            "image_height": height,
            "quality_status": worst_quality["status"],
            "quality_notes": worst_quality["notes"],
            "device_used": device_used,
            "inference_time_ms": total_ms,
            "model_latencies_ms": {
                "general_ms": round(total_gen_ms, 2),
                "pothole_ms": round(total_pot_ms, 2),
                "total_ms": total_ms,
            },
            "detections": unique_detections,
            "highest_severity": highest_severity,
            "priority_score": priority_score,
            "video_frames_processed": frames_processed,
            "video_duration_sec": duration_sec,
            "timeline": timeline,
            "annotated_video_path": final_video_path,
            "keyframe_paths": keyframe_paths,
        }


def _box_intersection(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    inter = _box_intersection(box_a, box_b)
    if inter <= 0:
        return 0.0
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _containment_ratio(box_a: list[float], box_b: list[float]) -> float:
    inter = _box_intersection(box_a, box_b)
    if inter <= 0:
        return 0.0
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = min(area_a, area_b)
    return inter / denom if denom > 0 else 0.0


def fuse_dual_detections(
    general_dets: list[dict[str, Any]],
    pothole_dets: list[dict[str, Any]],
    iou_threshold: float = 0.40,
    containment_threshold: float = 0.65,
) -> list[dict[str, Any]]:
    """
    Class-aware duplicate suppression across the general RDD2022 detector and specialized
    pothole detector. Does not compare raw cross-model confidences directly; when both models
    detect an overlapping pothole, prefers the specialized pothole detector's box while
    preserving its exact original confidence score and source_model provenance.
    """
    kept_potholes: list[dict[str, Any]] = []
    for pdet in sorted(pothole_dets, key=lambda d: d["confidence"], reverse=True):
        if any(_bbox_iou(pdet["bbox"], existing["bbox"]) >= 0.55 for existing in kept_potholes):
            continue
        kept_potholes.append(pdet)

    fused: list[dict[str, Any]] = list(kept_potholes)
    for gdet in general_dets:
        if gdet["damage_type"] == "pothole":
            overlaps = any(
                _bbox_iou(gdet["bbox"], pdet["bbox"]) >= iou_threshold
                or _containment_ratio(gdet["bbox"], pdet["bbox"]) >= containment_threshold
                for pdet in kept_potholes
            )
            if overlaps:
                continue
        fused.append(gdet)

    fused.sort(key=lambda d: (SEVERITY_RANK[d["estimated_severity"]], d["confidence"]), reverse=True)
    return fused


def _create_video_writer(target_path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, Path]:
    candidates = [
        (target_path.with_suffix(".mp4"), "avc1"),
        (target_path.with_suffix(".webm"), "VP80"),
        (target_path.with_suffix(".mp4"), "mp4v"),
    ]
    for path, fourcc_str in candidates:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, path
        writer.release()
    raise RuntimeError("Could not initialize OpenCV VideoWriter for annotated output.")


def _is_duplicate_across_frames(
    det: dict[str, Any],
    recent_tracks: list[dict[str, Any]],
    frame_idx: int,
    stride: int,
) -> bool:
    window = stride * 4
    for tr in recent_tracks:
        if frame_idx - tr["last_frame"] > window:
            continue
        if tr["damage_type"] == det["damage_type"] and _bbox_iou(tr["bbox"], det["bbox"]) >= 0.30:
            tr["last_frame"] = frame_idx
            return True
    return False


def assess_image_quality(frame_bgr: np.ndarray) -> dict[str, Any]:
    height, width = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    notes: list[str] = []
    status = "good"

    if min(height, width) < 240:
        notes.append(f"Low image resolution ({width}x{height}); small cracks may be missed.")
        status = "poor"
    elif min(height, width) < 480:
        notes.append(f"Moderate resolution ({width}x{height}); higher resolution improves crack recall.")
        status = "warning"

    if blur_score < 35.0:
        notes.append(f"Significant motion/focus blur detected (sharpness={blur_score:.1f}).")
        status = "poor"
    elif blur_score < 85.0:
        notes.append(f"Slight blur detected (sharpness={blur_score:.1f}).")
        if status == "good":
            status = "warning"

    if brightness < 45.0:
        notes.append(f"Underexposed / dark scene (brightness={brightness:.1f}/255).")
        if status == "good":
            status = "warning"
    elif brightness > 220.0:
        notes.append(f"Overexposed / bright glare detected (brightness={brightness:.1f}/255).")
        if status == "good":
            status = "warning"

    if not notes:
        notes.append(f"Clear visual quality ({width}x{height}, sharpness={blur_score:.1f}).")

    return {"status": status, "blur_score": blur_score, "brightness": brightness, "notes": notes}


def _aggregate_video_quality(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"status": "good", "notes": ["Video stream decoded cleanly."]}
    statuses = [s["status"] for s in samples]
    if "poor" in statuses:
        status = "poor"
    elif "warning" in statuses:
        status = "warning"
    else:
        status = "good"
    unique_notes: list[str] = []
    for s in samples:
        for n in s["notes"]:
            if n not in unique_notes:
                unique_notes.append(n)
    return {"status": status, "notes": unique_notes[:4]}


def estimate_visual_severity(damage_type: str, area_ratio: float, confidence: float) -> str:
    """
    Estimate visual severity from distress category and bounding-box area ratio.
    Note: Monocular RGB images cannot measure physical pothole depth.
    """
    if damage_type == "pothole":
        if area_ratio >= 0.06:
            return "critical"
        if area_ratio >= 0.02:
            return "high"
        if area_ratio >= 0.006:
            return "moderate"
        return "low"

    if damage_type == "alligator_crack":
        if area_ratio >= 0.10:
            return "critical"
        if area_ratio >= 0.04:
            return "high"
        if area_ratio >= 0.012:
            return "moderate"
        return "low"

    if area_ratio >= 0.12:
        return "high"
    if area_ratio >= 0.03:
        return "moderate"
    return "low"


def extract_detections(
    result: Any,
    width: int,
    height: int,
    class_map: dict[int, str],
    source_model: str = GENERAL_MODEL_ID,
    frame_index: int | None = None,
    timestamp_sec: float | None = None,
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections

    img_area = max(1.0, float(width * height))
    names = result.names

    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        damage_type = class_map.get(cls_id)
        if damage_type is None:
            continue

        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        box_area = max(0.0, (x2 - x1) * (y2 - y1))
        area_ratio = box_area / img_area
        severity = estimate_visual_severity(damage_type, area_ratio, conf)

        raw_class = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        detections.append(
            {
                "damage_type": damage_type,
                "raw_class": str(raw_class),
                "source_model": source_model,
                "confidence": round(conf, 4),
                "low_confidence": conf < LOW_CONFIDENCE_THRESHOLD,
                "estimated_severity": severity,
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "area_ratio": round(area_ratio, 5),
                "frame_index": frame_index,
                "timestamp_sec": timestamp_sec,
            }
        )

    detections.sort(key=lambda d: (SEVERITY_RANK[d["estimated_severity"]], d["confidence"]), reverse=True)
    return detections


def summarize_severity_and_priority(detections: list[dict[str, Any]]) -> tuple[str, float]:
    if not detections:
        return "none", 0.0

    highest = max(detections, key=lambda d: SEVERITY_RANK[d["estimated_severity"]])["estimated_severity"]
    base_score = {"low": 25.0, "moderate": 50.0, "high": 75.0, "critical": 90.0}[highest]
    pothole_bonus = sum(4.0 for d in detections if d["damage_type"] == "pothole")
    alligator_bonus = sum(3.0 for d in detections if d["damage_type"] == "alligator_crack")
    count_bonus = min(10.0, max(0, len(detections) - 1) * 2.0)
    priority_score = min(100.0, round(base_score + min(10.0, pothole_bonus + alligator_bonus) + count_bonus, 1))
    return highest, priority_score


def draw_detections(frame_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 300)))
    font_scale = max(0.45, min(0.85, min(h, w) / 900.0))

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        sev = det["estimated_severity"]
        color = SEVERITY_COLORS_BGR.get(sev, (22, 115, 249))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label_name = DISPLAY_LABELS.get(det["damage_type"], det["damage_type"])
        pct = int(round(det["confidence"] * 100))
        tag = f"{label_name} {pct}% ({sev.upper()})"

        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        text_y = max(th + 8, y1)
        cv2.rectangle(
            canvas,
            (x1, text_y - th - 8),
            (min(w, x1 + tw + 10), text_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            tag,
            (x1 + 5, text_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    try:
        def _ratio(val: Any) -> float:
            if hasattr(val, "numerator") and hasattr(val, "denominator"):
                return float(val.numerator) / float(val.denominator) if val.denominator else 0.0
            if isinstance(val, tuple) and len(val) == 2:
                return float(val[0]) / float(val[1]) if val[1] else 0.0
            return float(val)

        deg = _ratio(dms[0])
        minutes = _ratio(dms[1])
        seconds = _ratio(dms[2])
        decimal = deg + minutes / 60.0 + seconds / 3600.0
        if ref in ("S", "W"):
            decimal = -decimal
        return round(decimal, 6)
    except Exception:
        return None


def extract_exif_gps(image_path: Path) -> tuple[float, float] | None:
    try:
        with Image.open(image_path) as img:
            exif_raw = img.getexif()
            if not exif_raw:
                return None
            gps_ifd = exif_raw.get_ifd(34853)
            if not gps_ifd:
                return None
            gps_data = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            lat_vals = gps_data.get("GPSLatitude")
            lat_ref = gps_data.get("GPSLatitudeRef", "N")
            lon_vals = gps_data.get("GPSLongitude")
            lon_ref = gps_data.get("GPSLongitudeRef", "E")
            if not (lat_vals and lon_vals):
                return None
            lat = _dms_to_decimal(lat_vals, str(lat_ref))
            lon = _dms_to_decimal(lon_vals, str(lon_ref))
            if lat is None or lon is None:
                return None
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                return (lat, lon)
    except Exception:
        return None
    return None
