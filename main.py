"""FastAPI backend for RoadSense AI."""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from database import (
    STORAGE_DIR,
    create_inspection,
    delete_inspection,
    export_inspections_csv,
    get_dashboard_stats,
    get_inspection,
    get_map_markers,
    init_db,
    list_inspections,
    update_repair,
)
from detector import DEFAULT_CONFIDENCE_THRESHOLD, RoadDamageDetector

ROOT_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = STORAGE_DIR / "uploads"
ANNOTATED_DIR = STORAGE_DIR / "annotated"

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
MAX_UPLOAD_BYTES = int(os.getenv("ROADSENSE_MAX_UPLOAD_MB", "100")) * 1024 * 1024

detector: RoadDamageDetector | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global detector
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    detector = RoadDamageDetector()
    yield


app = FastAPI(
    title="RoadSense AI API",
    description="AI-Based Road Anomaly Detection and Maintenance Management API",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = os.getenv(
    "ROADSENSE_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")


class RepairUpdateRequest(BaseModel):
    repair_status: str | None = Field(default=None, pattern="^(pending|assigned|in_progress|completed)$")
    assigned_to: str | None = Field(default=None, max_length=120)
    human_reviewed: bool | None = None
    review_notes: str | None = Field(default=None, max_length=1000)


def _get_detector() -> RoadDamageDetector:
    if detector is None:
        raise HTTPException(status_code=503, detail="AI detector is not initialized.")
    return detector


def _parse_coordinates(
    latitude: float | None,
    longitude: float | None,
    location_source: str,
) -> tuple[float | None, float | None, str]:
    if latitude is None and longitude is None:
        return None, None, "none"
    if latitude is None or longitude is None:
        raise HTTPException(status_code=400, detail="Both latitude and longitude must be provided together.")
    if not (-90.0 <= latitude <= 90.0) or not (-180.0 <= longitude <= 180.0):
        raise HTTPException(status_code=400, detail="Coordinates out of valid range.")
    src = location_source if location_source in ("browser", "manual", "exif") else "manual"
    return round(latitude, 6), round(longitude, 6), src


def _to_storage_url(path: Path) -> str:
    rel = path.resolve().relative_to(STORAGE_DIR.resolve())
    return "/storage/" + rel.as_posix()


async def _save_upload(upload: UploadFile, allowed_exts: set[str], prefix: str) -> Path:
    original_name = Path(upload.filename or "upload").name
    ext = Path(original_name).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(allowed_exts))}",
        )

    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    token = uuid.uuid4().hex[:12]
    dest = UPLOADS_DIR / f"{prefix}_{token}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


@app.get("/api/health")
def health() -> dict[str, Any]:
    det = _get_detector()
    return {
        "status": "ok",
        "database": "sqlite",
        **det.get_status(),
    }


@app.get("/api/dashboard")
def dashboard() -> dict[str, Any]:
    return get_dashboard_stats()


@app.post("/api/detect/image")
async def detect_image_endpoint(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    location_source: str = Form(default="none"),
    location_label: str | None = Form(default=None),
    confidence_threshold: float = Form(default=DEFAULT_CONFIDENCE_THRESHOLD, ge=0.05, le=0.95),
    pothole_confidence_threshold: float | None = Form(default=None, ge=0.05, le=0.95),
) -> dict[str, Any]:
    det = _get_detector()
    lat, lon, loc_src = _parse_coordinates(latitude, longitude, location_source)
    upload_path = await _save_upload(file, ALLOWED_IMAGE_EXTS, "img")
    annotated_path = ANNOTATED_DIR / f"{upload_path.stem}_annotated.jpg"

    try:
        result = det.detect_image(
            upload_path,
            annotated_path,
            conf_threshold=confidence_threshold,
            pothole_conf_threshold=pothole_confidence_threshold,
        )
    except ValueError as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Use EXIF GPS only if user did not explicitly supply browser/manual coordinates
    if lat is None and result["exif_gps"] is not None:
        lat, lon = result["exif_gps"]
        loc_src = "exif"

    return create_inspection(
        source_type="image",
        filename=Path(file.filename or upload_path.name).name,
        original_media_path=_to_storage_url(upload_path),
        annotated_media_path=_to_storage_url(annotated_path),
        latitude=lat,
        longitude=lon,
        location_source=loc_src,
        location_label=location_label.strip() if location_label else None,
        device_used=result["device_used"],
        inference_time_ms=result["inference_time_ms"],
        image_width=result["image_width"],
        image_height=result["image_height"],
        quality_status=result["quality_status"],
        quality_notes=result["quality_notes"],
        highest_severity=result["highest_severity"],
        priority_score=result["priority_score"],
        detections=result["detections"],
        model_latencies_ms=result["model_latencies_ms"],
    )


@app.post("/api/detect/video")
async def detect_video_endpoint(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    location_source: str = Form(default="none"),
    location_label: str | None = Form(default=None),
    confidence_threshold: float = Form(default=DEFAULT_CONFIDENCE_THRESHOLD, ge=0.05, le=0.95),
    pothole_confidence_threshold: float | None = Form(default=None, ge=0.05, le=0.95),
) -> dict[str, Any]:
    det = _get_detector()
    lat, lon, loc_src = _parse_coordinates(latitude, longitude, location_source)
    upload_path = await _save_upload(file, ALLOWED_VIDEO_EXTS, "vid")
    annotated_target = ANNOTATED_DIR / f"{upload_path.stem}_annotated.mp4"
    keyframes_dir = ANNOTATED_DIR / f"{upload_path.stem}_keyframes"

    try:
        result = det.detect_video(
            upload_path,
            annotated_target,
            keyframes_dir,
            conf_threshold=confidence_threshold,
            pothole_conf_threshold=pothole_confidence_threshold,
        )
    except ValueError as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return create_inspection(
        source_type="video",
        filename=Path(file.filename or upload_path.name).name,
        original_media_path=_to_storage_url(upload_path),
        annotated_media_path=_to_storage_url(result["annotated_video_path"]),
        latitude=lat,
        longitude=lon,
        location_source=loc_src,
        location_label=location_label.strip() if location_label else None,
        device_used=result["device_used"],
        inference_time_ms=result["inference_time_ms"],
        image_width=result["image_width"],
        image_height=result["image_height"],
        quality_status=result["quality_status"],
        quality_notes=result["quality_notes"],
        highest_severity=result["highest_severity"],
        priority_score=result["priority_score"],
        detections=result["detections"],
        video_frames_processed=result["video_frames_processed"],
        video_duration_sec=result["video_duration_sec"],
        timeline=result["timeline"],
        keyframe_urls=[_to_storage_url(p) for p in result["keyframe_paths"]],
        model_latencies_ms=result["model_latencies_ms"],
    )


@app.get("/api/inspections")
def get_inspections(
    severity: str | None = Query(default=None),
    repair_status: str | None = Query(default=None),
    source_type: str | None = Query(default=None),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="newest"),
    limit: int = Query(default=200, ge=1, le=500),
) -> list[dict[str, Any]]:
    return list_inspections(
        severity=severity,
        repair_status=repair_status,
        source_type=source_type,
        search=search,
        sort_by=sort_by,
        limit=limit,
    )


@app.get("/api/inspections/{inspection_id}")
def get_inspection_detail(inspection_id: int) -> dict[str, Any]:
    item = get_inspection(inspection_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return item


@app.patch("/api/inspections/{inspection_id}/repair")
def patch_inspection_repair(inspection_id: int, payload: RepairUpdateRequest) -> dict[str, Any]:
    updated = update_repair(
        inspection_id,
        repair_status=payload.repair_status,
        assigned_to=payload.assigned_to,
        human_reviewed=payload.human_reviewed,
        review_notes=payload.review_notes,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return updated


@app.delete("/api/inspections/{inspection_id}")
def remove_inspection(inspection_id: int) -> dict[str, Any]:
    deleted = delete_inspection(inspection_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")

    # Remove stored media files cleanly
    for url_path in [deleted["original_media_path"], deleted["annotated_media_path"], *deleted.get("keyframe_urls", [])]:
        if url_path.startswith("/storage/"):
            rel = url_path[len("/storage/") :]
            target = (STORAGE_DIR / rel).resolve()
            if STORAGE_DIR.resolve() in target.parents and target.exists():
                target.unlink(missing_ok=True)
    return {"deleted": True, "id": inspection_id}


@app.get("/api/map/markers")
def map_markers(
    severity: str | None = Query(default=None),
    repair_status: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    return get_map_markers(severity=severity, repair_status=repair_status)


@app.get("/api/reports/export.csv")
def export_csv_report() -> PlainTextResponse:
    csv_body = export_inspections_csv()
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="roadsense_inspections.csv"'},
    )
