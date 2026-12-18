"""SQLite database layer for RoadSense AI."""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.getenv("ROADSENSE_STORAGE_DIR", ROOT_DIR / "storage"))
DB_PATH = Path(os.getenv("ROADSENSE_DB_PATH", STORAGE_DIR / "roadsense.db"))

VALID_REPAIR_STATUSES = ("pending", "assigned", "in_progress", "completed")
SEVERITY_ORDER = {"none": 0, "low": 1, "moderate": 2, "high": 3, "critical": 4}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                source_type TEXT NOT NULL CHECK (source_type IN ('image', 'video')),
                filename TEXT NOT NULL,
                original_media_path TEXT NOT NULL,
                annotated_media_path TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                location_source TEXT NOT NULL DEFAULT 'none',
                location_label TEXT,
                device_used TEXT NOT NULL,
                inference_time_ms REAL NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                quality_status TEXT NOT NULL,
                quality_notes TEXT NOT NULL DEFAULT '[]',
                detection_count INTEGER NOT NULL DEFAULT 0,
                highest_severity TEXT NOT NULL DEFAULT 'none',
                priority_score REAL NOT NULL DEFAULT 0.0,
                repair_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (repair_status IN ('pending', 'assigned', 'in_progress', 'completed')),
                assigned_to TEXT,
                human_reviewed INTEGER NOT NULL DEFAULT 0,
                review_notes TEXT,
                video_frames_processed INTEGER,
                video_duration_sec REAL,
                extra_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id INTEGER NOT NULL REFERENCES inspections(id) ON DELETE CASCADE,
                damage_type TEXT NOT NULL,
                raw_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                low_confidence INTEGER NOT NULL DEFAULT 0,
                estimated_severity TEXT NOT NULL,
                bbox_x1 REAL NOT NULL,
                bbox_y1 REAL NOT NULL,
                bbox_x2 REAL NOT NULL,
                bbox_y2 REAL NOT NULL,
                area_ratio REAL NOT NULL,
                frame_index INTEGER,
                timestamp_sec REAL
            );

            CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_inspections_priority ON inspections(priority_score DESC);
            CREATE INDEX IF NOT EXISTS idx_detections_inspection ON detections(inspection_id);
            """
        )
        # Non-destructive migration for existing SQLite databases
        det_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(detections)").fetchall()
        }
        if "source_model" not in det_cols:
            conn.execute(
                "ALTER TABLE detections ADD COLUMN source_model TEXT NOT NULL DEFAULT 'rdd2022_yolov8s'"
            )


def _row_to_inspection(row: sqlite3.Row, detections: list[dict[str, Any]]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    try:
        extra = json.loads(row["extra_json"] or "{}")
    except json.JSONDecodeError:
        extra = {}

    quality_notes: list[str] = []
    try:
        quality_notes = json.loads(row["quality_notes"] or "[]")
    except json.JSONDecodeError:
        quality_notes = []

    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "source_type": row["source_type"],
        "filename": row["filename"],
        "original_media_path": row["original_media_path"],
        "annotated_media_path": row["annotated_media_path"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "location_source": row["location_source"],
        "location_label": row["location_label"],
        "device_used": row["device_used"],
        "inference_time_ms": round(float(row["inference_time_ms"]), 2),
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "quality_status": row["quality_status"],
        "quality_notes": quality_notes,
        "detection_count": row["detection_count"],
        "highest_severity": row["highest_severity"],
        "priority_score": round(float(row["priority_score"]), 1),
        "repair_status": row["repair_status"],
        "assigned_to": row["assigned_to"],
        "human_reviewed": bool(row["human_reviewed"]),
        "review_notes": row["review_notes"],
        "video_frames_processed": row["video_frames_processed"],
        "video_duration_sec": row["video_duration_sec"],
        "timeline": extra.get("timeline", []),
        "keyframe_urls": extra.get("keyframe_urls", []),
        "model_latencies_ms": extra.get("model_latencies_ms"),
        "detections": detections,
    }


def _row_to_detection(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "inspection_id": row["inspection_id"],
        "damage_type": row["damage_type"],
        "raw_class": row["raw_class"],
        "source_model": row["source_model"] if "source_model" in row.keys() else "rdd2022_yolov8s",
        "confidence": round(float(row["confidence"]), 4),
        "low_confidence": bool(row["low_confidence"]),
        "estimated_severity": row["estimated_severity"],
        "bbox": [
            round(float(row["bbox_x1"]), 1),
            round(float(row["bbox_y1"]), 1),
            round(float(row["bbox_x2"]), 1),
            round(float(row["bbox_y2"]), 1),
        ],
        "area_ratio": round(float(row["area_ratio"]), 5),
        "frame_index": row["frame_index"],
        "timestamp_sec": row["timestamp_sec"],
    }


def create_inspection(
    *,
    source_type: str,
    filename: str,
    original_media_path: str,
    annotated_media_path: str,
    latitude: float | None,
    longitude: float | None,
    location_source: str,
    location_label: str | None,
    device_used: str,
    inference_time_ms: float,
    image_width: int,
    image_height: int,
    quality_status: str,
    quality_notes: list[str],
    highest_severity: str,
    priority_score: float,
    detections: list[dict[str, Any]],
    video_frames_processed: int | None = None,
    video_duration_sec: float | None = None,
    timeline: list[dict[str, Any]] | None = None,
    keyframe_urls: list[str] | None = None,
    model_latencies_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    repair_status = "completed" if len(detections) == 0 else "pending"
    extra_payload: dict[str, Any] = {
        "timeline": timeline or [],
        "keyframe_urls": keyframe_urls or [],
    }
    if model_latencies_ms is not None:
        extra_payload["model_latencies_ms"] = model_latencies_ms
    extra = json.dumps(extra_payload)

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO inspections (
                created_at, updated_at, source_type, filename,
                original_media_path, annotated_media_path,
                latitude, longitude, location_source, location_label,
                device_used, inference_time_ms, image_width, image_height,
                quality_status, quality_notes, detection_count,
                highest_severity, priority_score, repair_status,
                video_frames_processed, video_duration_sec, extra_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                now,
                source_type,
                filename,
                original_media_path,
                annotated_media_path,
                latitude,
                longitude,
                location_source,
                location_label,
                device_used,
                inference_time_ms,
                image_width,
                image_height,
                quality_status,
                json.dumps(quality_notes),
                len(detections),
                highest_severity,
                priority_score,
                repair_status,
                video_frames_processed,
                video_duration_sec,
                extra,
            ),
        )
        inspection_id = int(cur.lastrowid)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conn.execute(
                """
                INSERT INTO detections (
                    inspection_id, damage_type, raw_class, source_model, confidence,
                    low_confidence, estimated_severity,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                    area_ratio, frame_index, timestamp_sec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inspection_id,
                    det["damage_type"],
                    det["raw_class"],
                    det.get("source_model", "rdd2022_yolov8s"),
                    det["confidence"],
                    1 if det.get("low_confidence") else 0,
                    det["estimated_severity"],
                    x1,
                    y1,
                    x2,
                    y2,
                    det["area_ratio"],
                    det.get("frame_index"),
                    det.get("timestamp_sec"),
                ),
            )

    created = get_inspection(inspection_id)
    assert created is not None
    return created


def get_inspection(inspection_id: int) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if row is None:
            return None
        det_rows = conn.execute(
            "SELECT * FROM detections WHERE inspection_id = ? ORDER BY confidence DESC",
            (inspection_id,),
        ).fetchall()
        return _row_to_inspection(row, [_row_to_detection(d) for d in det_rows])


def list_inspections(
    *,
    severity: str | None = None,
    repair_status: str | None = None,
    source_type: str | None = None,
    search: str | None = None,
    sort_by: str = "newest",
    limit: int = 200,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    if severity and severity != "all":
        clauses.append("highest_severity = ?")
        params.append(severity)
    if repair_status and repair_status != "all":
        clauses.append("repair_status = ?")
        params.append(repair_status)
    if source_type and source_type != "all":
        clauses.append("source_type = ?")
        params.append(source_type)
    if search:
        clauses.append("(filename LIKE ? OR COALESCE(location_label, '') LIKE ? OR COALESCE(assigned_to, '') LIKE ?)")
        like = f"%{search.strip()}%"
        params.extend([like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order_sql = "ORDER BY priority_score DESC, id DESC" if sort_by == "priority" else "ORDER BY id DESC"

    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM inspections {where_sql} {order_sql} LIMIT ?",
            (*params, limit),
        ).fetchall()
        if not rows:
            return []

        ids = [r["id"] for r in rows]
        placeholders = ",".join("?" for _ in ids)
        det_rows = conn.execute(
            f"SELECT * FROM detections WHERE inspection_id IN ({placeholders}) ORDER BY confidence DESC",
            ids,
        ).fetchall()

        det_map: dict[int, list[dict[str, Any]]] = {i: [] for i in ids}
        for d in det_rows:
            det_map[d["inspection_id"]].append(_row_to_detection(d))

        return [_row_to_inspection(r, det_map.get(r["id"], [])) for r in rows]


def update_repair(
    inspection_id: int,
    *,
    repair_status: str | None = None,
    assigned_to: str | None = None,
    human_reviewed: bool | None = None,
    review_notes: str | None = None,
) -> dict[str, Any] | None:
    existing = get_inspection(inspection_id)
    if existing is None:
        return None

    updates: list[str] = ["updated_at = ?"]
    params: list[Any] = [utc_now_iso()]

    if repair_status is not None:
        if repair_status not in VALID_REPAIR_STATUSES:
            raise ValueError(f"Invalid repair_status: {repair_status}")
        updates.append("repair_status = ?")
        params.append(repair_status)
    if assigned_to is not None:
        updates.append("assigned_to = ?")
        params.append(assigned_to.strip() or None)
    if human_reviewed is not None:
        updates.append("human_reviewed = ?")
        params.append(1 if human_reviewed else 0)
    if review_notes is not None:
        updates.append("review_notes = ?")
        params.append(review_notes.strip() or None)

    params.append(inspection_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE inspections SET {', '.join(updates)} WHERE id = ?", params)

    return get_inspection(inspection_id)


def delete_inspection(inspection_id: int) -> dict[str, Any] | None:
    existing = get_inspection(inspection_id)
    if existing is None:
        return None
    with get_conn() as conn:
        conn.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
    return existing


def get_map_markers(severity: str | None = None, repair_status: str | None = None) -> list[dict[str, Any]]:
    clauses = ["latitude IS NOT NULL", "longitude IS NOT NULL"]
    params: list[Any] = []
    if severity and severity != "all":
        clauses.append("highest_severity = ?")
        params.append(severity)
    if repair_status and repair_status != "all":
        clauses.append("repair_status = ?")
        params.append(repair_status)

    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM inspections WHERE {' AND '.join(clauses)} ORDER BY priority_score DESC, id DESC",
            params,
        ).fetchall()
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        placeholders = ",".join("?" for _ in ids)
        det_rows = conn.execute(
            f"SELECT * FROM detections WHERE inspection_id IN ({placeholders})",
            ids,
        ).fetchall()
        det_map: dict[int, list[dict[str, Any]]] = {i: [] for i in ids}
        for d in det_rows:
            det_map[d["inspection_id"]].append(_row_to_detection(d))
        return [_row_to_inspection(r, det_map.get(r["id"], [])) for r in rows]


def get_dashboard_stats() -> dict[str, Any]:
    with get_conn() as conn:
        total_inspections = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        total_detections = conn.execute("SELECT COALESCE(SUM(detection_count), 0) FROM inspections").fetchone()[0]
        critical_count = conn.execute(
            "SELECT COUNT(*) FROM inspections WHERE highest_severity IN ('critical', 'high') AND repair_status != 'completed'"
        ).fetchone()[0]
        pending_repairs = conn.execute(
            "SELECT COUNT(*) FROM inspections WHERE detection_count > 0 AND repair_status IN ('pending', 'assigned', 'in_progress')"
        ).fetchone()[0]
        completed_repairs = conn.execute(
            "SELECT COUNT(*) FROM inspections WHERE detection_count > 0 AND repair_status = 'completed'"
        ).fetchone()[0]
        avg_inf_row = conn.execute("SELECT AVG(inference_time_ms) FROM inspections").fetchone()[0]
        avg_inference_ms = round(float(avg_inf_row), 1) if avg_inf_row is not None else 0.0
        geo_tagged_count = conn.execute(
            "SELECT COUNT(*) FROM inspections WHERE latitude IS NOT NULL AND longitude IS NOT NULL"
        ).fetchone()[0]

        cat_rows = conn.execute(
            "SELECT damage_type, COUNT(*) AS cnt FROM detections GROUP BY damage_type ORDER BY cnt DESC"
        ).fetchall()
        damage_distribution = [{"damage_type": r["damage_type"], "count": r["cnt"]} for r in cat_rows]

        sev_rows = conn.execute(
            "SELECT highest_severity AS severity, COUNT(*) AS cnt FROM inspections GROUP BY highest_severity"
        ).fetchall()
        sev_map = {r["severity"]: r["cnt"] for r in sev_rows}
        severity_distribution = [
            {"severity": s, "count": sev_map.get(s, 0)}
            for s in ("critical", "high", "moderate", "low", "none")
        ]

        trend_rows = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS day,
                   COUNT(*) AS inspections,
                   COALESCE(SUM(detection_count), 0) AS detections
            FROM inspections
            GROUP BY day
            ORDER BY day ASC
            LIMIT 30
            """
        ).fetchall()
        trends = [
            {"date": r["day"], "inspections": r["inspections"], "detections": r["detections"]}
            for r in trend_rows
        ]

    recent = list_inspections(sort_by="newest", limit=6)
    top_priorities = list_inspections(sort_by="priority", limit=5)
    top_priorities = [item for item in top_priorities if item["detection_count"] > 0 and item["repair_status"] != "completed"]

    return {
        "summary": {
            "total_inspections": total_inspections,
            "total_detections": total_detections,
            "high_critical_active": critical_count,
            "pending_repairs": pending_repairs,
            "completed_repairs": completed_repairs,
            "avg_inference_ms": avg_inference_ms,
            "geo_tagged_count": geo_tagged_count,
        },
        "damage_distribution": damage_distribution,
        "severity_distribution": severity_distribution,
        "trends": trends,
        "recent_inspections": recent,
        "top_priorities": top_priorities,
    }


def export_inspections_csv() -> str:
    items = list_inspections(limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "inspection_id",
            "created_at",
            "source_type",
            "filename",
            "detection_count",
            "damage_types",
            "source_models",
            "highest_severity",
            "priority_score",
            "repair_status",
            "assigned_to",
            "human_reviewed",
            "latitude",
            "longitude",
            "location_source",
            "location_label",
            "quality_status",
            "device_used",
            "inference_time_ms",
            "review_notes",
        ]
    )
    for item in items:
        damage_types = ", ".join(sorted({d["damage_type"] for d in item["detections"]})) or "none"
        source_models = ", ".join(sorted({d.get("source_model", "unknown") for d in item["detections"]})) or "none"
        writer.writerow(
            [
                item["id"],
                item["created_at"],
                item["source_type"],
                item["filename"],
                item["detection_count"],
                damage_types,
                source_models,
                item["highest_severity"],
                item["priority_score"],
                item["repair_status"],
                item["assigned_to"] or "",
                "yes" if item["human_reviewed"] else "no",
                item["latitude"] if item["latitude"] is not None else "",
                item["longitude"] if item["longitude"] is not None else "",
                item["location_source"],
                item["location_label"] or "",
                item["quality_status"],
                item["device_used"],
                item["inference_time_ms"],
                item["review_notes"] or "",
            ]
        )
    return output.getvalue()
