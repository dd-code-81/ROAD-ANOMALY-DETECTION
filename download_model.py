"""Download and validate RoadSense AI dual-model weights (RDD2022 YOLOv8s + Pothole YOLO11n)."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

GENERAL_WEIGHTS = MODELS_DIR / "rdd2022_yolov8.pt"
GENERAL_HF_REPO = "dronefreak/rdd2022-yolov8s"
GENERAL_HF_FILE = "best.pt"
GENERAL_FALLBACK_URL = (
    "https://github.com/oracl4/RoadDamageDetection/raw/main/models/YOLOv8_Small_RDD.pt"
)

POTHOLE_WEIGHTS = MODELS_DIR / "pothole_yolo11n.pt"
POTHOLE_HF_REPO = "tahaUgan/pothole-yolo11n"
POTHOLE_HF_FILE = "pothole2v.pt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights(weights_path: Path, expected_keywords: set[str]) -> dict[int, str]:
    model = YOLO(str(weights_path))
    names = model.names
    names_dict = (
        {i: str(v) for i, v in enumerate(names)}
        if isinstance(names, list)
        else {int(k): str(v) for k, v in names.items()}
    )
    lower_vals = {v.strip().lower() for v in names_dict.values()}
    if len(names_dict) >= 80 and {"person", "bicycle", "car"}.issubset(lower_vals):
        raise RuntimeError(f"Rejected generic COCO weights: {names_dict}")
    if not any(kw in v for v in lower_vals for kw in expected_keywords):
        raise RuntimeError(f"Unexpected class mapping in {weights_path.name}: {names_dict}")
    print(f"[{weights_path.name}] Classes:", names_dict)
    print(f"[{weights_path.name}] Size (MB):", round(weights_path.stat().st_size / (1024 * 1024), 2))
    print(f"[{weights_path.name}] SHA-256:", sha256_file(weights_path))
    return names_dict


def ensure_general_model() -> None:
    if GENERAL_WEIGHTS.exists() and GENERAL_WEIGHTS.stat().st_size > 1_000_000:
        print(f"Found existing general road damage weights: {GENERAL_WEIGHTS}")
        verify_weights(GENERAL_WEIGHTS, {"pothole", "crack"})
        return

    try:
        print(f"Downloading {GENERAL_HF_REPO}/{GENERAL_HF_FILE}...")
        cached = Path(hf_hub_download(repo_id=GENERAL_HF_REPO, filename=GENERAL_HF_FILE))
        GENERAL_WEIGHTS.write_bytes(cached.read_bytes())
    except Exception as exc:
        print(f"HF download failed ({exc}); trying GitHub fallback...")
        urllib.request.urlretrieve(GENERAL_FALLBACK_URL, GENERAL_WEIGHTS)
    verify_weights(GENERAL_WEIGHTS, {"pothole", "crack"})


def ensure_pothole_model() -> None:
    if POTHOLE_WEIGHTS.exists() and POTHOLE_WEIGHTS.stat().st_size > 1_000_000:
        print(f"Found existing specialized pothole weights: {POTHOLE_WEIGHTS}")
        verify_weights(POTHOLE_WEIGHTS, {"pothole"})
        return

    print(f"Downloading {POTHOLE_HF_REPO}/{POTHOLE_HF_FILE}...")
    cached = Path(hf_hub_download(repo_id=POTHOLE_HF_REPO, filename=POTHOLE_HF_FILE))
    POTHOLE_WEIGHTS.write_bytes(cached.read_bytes())
    verify_weights(POTHOLE_WEIGHTS, {"pothole"})


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_general_model()
    ensure_pothole_model()
    return 0


if __name__ == "__main__":
    sys.exit(main())
