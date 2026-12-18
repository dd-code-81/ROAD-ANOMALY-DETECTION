"""End-to-end backend tests for RoadSense AI dual-model pipeline and SQLite persistence."""

from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

TMP_STORAGE = Path(tempfile.mkdtemp(prefix="roadsense_test_"))
os.environ["ROADSENSE_STORAGE_DIR"] = str(TMP_STORAGE)
os.environ["ROADSENSE_DB_PATH"] = str(TMP_STORAGE / "test_roadsense.db")

import database  # noqa: E402
import detector  # noqa: E402
from main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_dual_models_loaded(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["dual_model_active"] is True
    assert data["degraded"] is False
    assert data["models"]["general"]["loaded"] is True
    assert data["models"]["pothole"]["loaded"] is True
    assert set(data["supported_classes"]) == {
        "pothole",
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
    }


def test_class_normalization_excludes_manhole():
    assert detector.normalize_class_label("Pothole", detector.POTHOLE_CLASS_ALIASES) == "pothole"
    assert detector.normalize_class_label("Sewage-Manhole", detector.POTHOLE_CLASS_ALIASES) is None
    assert detector.normalize_class_label("D00", detector.GENERAL_CLASS_ALIASES) == "longitudinal_crack"
    assert detector.normalize_class_label("D10", detector.GENERAL_CLASS_ALIASES) == "transverse_crack"
    assert detector.normalize_class_label("D20", detector.GENERAL_CLASS_ALIASES) == "alligator_crack"
    assert detector.normalize_class_label("D40", detector.GENERAL_CLASS_ALIASES) == "pothole"


def test_fusion_deduplicates_potholes_and_keeps_cracks():
    general_dets = [
        {
            "damage_type": "pothole",
            "raw_class": "pothole",
            "source_model": "rdd2022_yolov8s",
            "confidence": 0.55,
            "low_confidence": False,
            "estimated_severity": "high",
            "bbox": [100.0, 100.0, 260.0, 220.0],
            "area_ratio": 0.05,
        },
        {
            "damage_type": "longitudinal_crack",
            "raw_class": "longitudinal_crack",
            "source_model": "rdd2022_yolov8s",
            "confidence": 0.62,
            "low_confidence": False,
            "estimated_severity": "moderate",
            "bbox": [10.0, 10.0, 60.0, 180.0],
            "area_ratio": 0.03,
        },
    ]
    pothole_dets = [
        {
            "damage_type": "pothole",
            "raw_class": "Pothole",
            "source_model": "pothole_yolo11n",
            "confidence": 0.91,
            "low_confidence": False,
            "estimated_severity": "high",
            "bbox": [105.0, 102.0, 258.0, 218.0],
            "area_ratio": 0.05,
        }
    ]
    fused = detector.fuse_dual_detections(general_dets, pothole_dets)
    assert len(fused) == 2
    potholes = [d for d in fused if d["damage_type"] == "pothole"]
    cracks = [d for d in fused if d["damage_type"] == "longitudinal_crack"]
    assert len(potholes) == 1
    assert potholes[0]["source_model"] == "pothole_yolo11n"
    assert potholes[0]["confidence"] == 0.91
    assert len(cracks) == 1


def test_degraded_mode_when_specialist_disabled(monkeypatch):
    monkeypatch.setattr(detector, "DUAL_MODEL_ENABLED", False)
    det = detector.RoadDamageDetector()
    status = det.get_status()
    assert status["model_loaded"] is True
    assert status["dual_model_active"] is False
    assert status["degraded"] is True
    assert status["models"]["general"]["loaded"] is True
    assert status["models"]["pothole"]["loaded"] is False


def test_db_migration_preserves_existing_records():
    mig_db = TMP_STORAGE / "legacy_migration.db"
    conn = sqlite3.connect(str(mig_db))
    conn.executescript(
        """
        CREATE TABLE inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            source_type TEXT NOT NULL, filename TEXT NOT NULL,
            original_media_path TEXT NOT NULL, annotated_media_path TEXT NOT NULL,
            latitude REAL, longitude REAL, location_source TEXT NOT NULL DEFAULT 'none',
            location_label TEXT, device_used TEXT NOT NULL, inference_time_ms REAL NOT NULL,
            image_width INTEGER NOT NULL, image_height INTEGER NOT NULL,
            quality_status TEXT NOT NULL, quality_notes TEXT NOT NULL DEFAULT '[]',
            detection_count INTEGER NOT NULL DEFAULT 0, highest_severity TEXT NOT NULL DEFAULT 'none',
            priority_score REAL NOT NULL DEFAULT 0.0, repair_status TEXT NOT NULL DEFAULT 'pending',
            assigned_to TEXT, human_reviewed INTEGER NOT NULL DEFAULT 0, review_notes TEXT,
            video_frames_processed INTEGER, video_duration_sec REAL, extra_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id INTEGER NOT NULL,
            damage_type TEXT NOT NULL, raw_class TEXT NOT NULL,
            confidence REAL NOT NULL, low_confidence INTEGER NOT NULL DEFAULT 0,
            estimated_severity TEXT NOT NULL,
            bbox_x1 REAL NOT NULL, bbox_y1 REAL NOT NULL, bbox_x2 REAL NOT NULL, bbox_y2 REAL NOT NULL,
            area_ratio REAL NOT NULL, frame_index INTEGER, timestamp_sec REAL
        );
        INSERT INTO inspections (
            created_at, updated_at, source_type, filename, original_media_path, annotated_media_path,
            device_used, inference_time_ms, image_width, image_height, quality_status
        ) VALUES ('2026-12-17T00:00:00Z', '2026-12-17T00:00:00Z', 'image', 'legacy.jpg', '/a', '/b', 'cpu', 80.0, 640, 480, 'good');
        """
    )
    conn.commit()
    conn.close()

    orig_db = database.DB_PATH
    try:
        database.DB_PATH = mig_db
        database.init_db()
        items = database.list_inspections()
        assert len(items) == 1
        assert items[0]["filename"] == "legacy.jpg"
        with sqlite3.connect(str(mig_db)) as check_conn:
            cols = {r[1] for r in check_conn.execute("PRAGMA table_info(detections)").fetchall()}
            assert "source_model" in cols
    finally:
        database.DB_PATH = orig_db


def test_image_inference_and_persistence(client: TestClient):
    sample_img = TMP_STORAGE / "sample_road.jpg"
    arr = np.full((480, 640, 3), 110, dtype=np.uint8)
    cv2.imwrite(str(sample_img), arr)

    with sample_img.open("rb") as f:
        res = client.post(
            "/api/detect/image",
            files={"file": (sample_img.name, f, "image/jpeg")},
            data={
                "confidence_threshold": "0.25",
                "pothole_confidence_threshold": "0.25",
                "latitude": "28.6139",
                "longitude": "77.2090",
                "location_source": "manual",
                "location_label": "Test Corridor",
            },
        )
    assert res.status_code == 200
    item = res.json()
    assert item["id"] >= 1
    assert item["source_type"] == "image"
    assert item["inference_time_ms"] > 0
    assert item["model_latencies_ms"]["total_ms"] > 0
    assert item["latitude"] == pytest.approx(28.6139, abs=1e-4)
    assert item["longitude"] == pytest.approx(77.2090, abs=1e-4)

    hist = client.get("/api/inspections")
    assert hist.status_code == 200
    assert any(x["id"] == item["id"] for x in hist.json())

    markers = client.get("/api/map/markers")
    assert markers.status_code == 200
    assert any(x["id"] == item["id"] for x in markers.json())

    upd = client.patch(
        f"/api/inspections/{item['id']}/repair",
        json={
            "repair_status": "assigned",
            "assigned_to": "Crew Alpha",
            "human_reviewed": True,
            "review_notes": "Verified in automated test",
        },
    )
    assert upd.status_code == 200
    assert upd.json()["repair_status"] == "assigned"
    assert upd.json()["human_reviewed"] is True

    csv_res = client.get("/api/reports/export.csv")
    assert csv_res.status_code == 200
    assert "source_models" in csv_res.text

    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    assert dash.json()["summary"]["total_inspections"] >= 1


def test_real_pothole_samples_if_present(client: TestClient):
    p1 = ROOT_DIR / "storage" / "uploads" / "img_a382030b2242.jpg"
    p2 = ROOT_DIR / "storage" / "uploads" / "img_d802e5518b96.jpg"
    if not (p1.exists() and p2.exists()):
        pytest.skip("Saved storage pothole samples not present")

    for src, min_potholes in ((p1, 1), (p2, 3)):
        tmp_copy = TMP_STORAGE / src.name
        shutil.copy2(src, tmp_copy)
        with tmp_copy.open("rb") as f:
            res = client.post(
                "/api/detect/image",
                files={"file": (tmp_copy.name, f, "image/jpeg")},
                data={"confidence_threshold": "0.25", "pothole_confidence_threshold": "0.25"},
            )
        assert res.status_code == 200
        data = res.json()
        potholes = [d for d in data["detections"] if d["damage_type"] == "pothole"]
        assert len(potholes) >= min_potholes
        assert any(d["source_model"] == "pothole_yolo11n" for d in potholes)


def test_video_inference(client: TestClient):
    vid_path = TMP_STORAGE / "sample_road.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    for i in range(15):
        frame = np.full((480, 640, 3), 100 + i, dtype=np.uint8)
        cv2.line(frame, (100, 240), (540, 240), (40, 40, 40), 4)
        writer.write(frame)
    writer.release()

    with vid_path.open("rb") as f:
        res = client.post(
            "/api/detect/video",
            files={"file": ("sample_road.mp4", f, "video/mp4")},
            data={"confidence_threshold": "0.25"},
        )
    assert res.status_code == 200
    item = res.json()
    assert item["source_type"] == "video"
    assert item["video_frames_processed"] >= 1
    assert len(item["keyframe_urls"]) >= 1


def test_rejects_invalid_upload(client: TestClient):
    res = client.post(
        "/api/detect/image",
        files={"file": ("malicious.exe", b"not an image", "application/octet-stream")},
    )
    assert res.status_code == 400
