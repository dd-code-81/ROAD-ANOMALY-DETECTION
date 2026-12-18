# RoadSense AI

**AI-Based Road Anomaly Detection and Intelligent Maintenance Management System**  
*Detect. Analyze. Prioritize. Repair.*

RoadSense AI detects road damage (potholes, longitudinal cracks, transverse cracks, alligator cracks) from road images and inspection videos using a **Dual-Model Computer Vision Pipeline**, estimates visual severity, records optional GPS coordinates, maps damaged road segments, and helps municipal teams prioritize and track repairs.

---

## Dual-Model AI Architecture

RoadSense AI combines two complementary pretrained detectors loaded once at backend startup (`backend/detector.py`) under `torch.inference_mode()`:

1. **Model A — General Road Damage Detector (`rdd2022_yolov8s`)**
   - File: `models/rdd2022_yolov8.pt` (21.48 MB, `11,137,148` params)
   - Source: `dronefreak/rdd2022-yolov8s` (`best.pt`), trained on RDD2022
   - Classes: `longitudinal_crack` (`D00`), `transverse_crack` (`D10`), `alligator_crack` (`D20`), `pothole` (`D40`)
2. **Model B — Specialized Pothole Detector (`pothole_yolo11n`)**
   - File: `models/pothole_yolo11n.pt` (5.29 MB, `2,590,230` params)
   - Source: `tahaUgan/pothole-yolo11n` (`pothole2v.pt`)
   - Classes: `Pothole` (mapped to `pothole`), `Sewage-Manhole` (**explicitly excluded** from road damage results)

### Detection Fusion Methodology

- Both models execute sequentially on uploaded images and sampled video frames (`imgsz=640`) with independent, user-configurable confidence thresholds (`confidence_threshold` and `pothole_confidence_threshold`).
- Confidence scores from the two models are **never compared directly across architectures**.
- **Class-Aware IoU & Containment Deduplication (`fuse_dual_detections`)**:
  - Intra-model duplicate potholes from the specialist model (`IoU >= 0.55`) are suppressed.
  - General-model `pothole` predictions overlapping a specialist `pothole` prediction (`IoU >= 0.40` or containment `>= 0.65`) are suppressed to prevent double counting, preserving the specialist box, confidence, and `source_model` provenance.
  - All crack classes (`longitudinal_crack`, `transverse_crack`, `alligator_crack`) from Model A are preserved untouched.
- **Degraded Operation & Rollback**: If Model B is disabled or missing, `/api/health` reports `degraded: true` while Model A continues operating.

### Attribution: Pretrained Weights vs. Original Engineering

- **Third-Party Pretrained Weights**:
  - `dronefreak/rdd2022-yolov8s` — **AGPL-3.0** (inherited from Ultralytics YOLOv8) and **RDD2022** academic dataset terms.
  - `tahaUgan/pothole-yolo11n` (`pothole2v.pt`) — **CC-BY-4.0** (dataset/card) and Ultralytics framework terms (**AGPL-3.0**).
- **Original RoadSense AI Contributions**:
  - Dual-model orchestration, class-aware IoU/containment deduplication, `Sewage-Manhole` exclusion, model provenance tracking, image quality diagnostics, EXIF GPS extraction, visual severity & priority scoring, SQLite persistence/migrations, FastAPI REST API, and the 5-page React/Leaflet/Recharts web application.

---

## Features & Pages

1. **Dashboard**: Live SQLite KPIs, damage category distribution, estimated visual severity breakdown, top repair priorities, and recent inspections.
2. **AI Detection**: Unified image & video analysis, dual confidence sliders, bounding boxes, per-detection `source_model` provenance, image quality checks, low-confidence warnings, individual + total inference latency, and GPS tagging (EXIF, browser GPS, or manual coordinates).
3. **Road Map**: Interactive Leaflet + OpenStreetMap view with severity-colored GPS markers and filters.
4. **Detection History**: Searchable, filterable archive with evidence modal, CSV export (`/api/reports/export.csv`), and printable reports.
5. **Repair Management**: Priority-ranked repair queue (`pending`, `assigned`, `in_progress`, `completed`), crew assignment, human review verification, and maintenance notes.

---

## Benchmark & Validation Results (CPU: `torch 2.16.0+cpu`, `imgsz=640`)

### 1. Real-World Failed User Pothole Images (Before vs. After)

| Test Image | Single Model (`rdd2022_yolov8s`, `@0.25`) | Dual-Model Pipeline (`@0.25`) | Dual-Model Latency |
| :--- | :--- | :--- | :--- |
| `pothole 1.jpg` (water-filled, `740x473`) | `0` detections (`154.7 ms`) | **1** `pothole` (`94.21%`, `CRITICAL`, `pothole_yolo11n`) | `175.0 ms` (`74.6 ms` + `100.4 ms`) |
| `pothole 2.jpg` (3 dry potholes, `780x470`) | `0` detections (`77.4 ms`) | **3** `pothole` (`94.62%`, `93.97%`, `93.83%`, `pothole_yolo11n`) | `102.5 ms` (`73.1 ms` + `29.4 ms`) |

### 2. Held-Out RDD2022 Evaluation (`ashmeera/rdd2022-yolo`, 60 images: 30 `India/test` + 30 `Japan/test`, 76 GT boxes)

| Metric (`conf >= 0.25`, `IoU >= 0.50`) | Original Single Model | Dual-Model Pipeline |
| :--- | :--- | :--- |
| TP / FP / FN | `27` / `33` / `49` | **`28` / `32` / `48`** |
| Precision / Recall / F1 | `0.4500` / `0.3553` / `0.3971` | **`0.4667` / `0.3684` / `0.4118`** |
| `mAP50` / `mAP50-95` | `0.4961` / `0.2061` | **`0.4969` / `0.2066`** |
| `longitudinal_crack` (`16` GT) | `P=0.600, R=0.375, AP50=0.495` | `P=0.600, R=0.375, AP50=0.495` |
| `transverse_crack` (`25` GT) | `P=0.900, R=0.360, AP50=0.758` | `P=0.900, R=0.360, AP50=0.758` |
| `alligator_crack` (`21` GT) | `P=0.857, R=0.571, AP50=0.731` | `P=0.857, R=0.571, AP50=0.731` |
| `pothole` (`14` GT) | `TP=0, FP=26, FN=14` | `TP=1, FP=25, FN=13` |
| Avg Inference Latency (CPU) | `157.2 ms` | `158.3 ms` |

- **Memory Footprint**: Dual-model startup load takes `96.1 ms` and adds `+68.8 MB` RSS (`227.0 MB` -> `295.8 MB`; `640.0 MB` peak during evaluation).
- **Healthy Road & Edge Cases**: `0` false positives on synthetic clean pavement with road markings + shadows; on `22` held-out healthy RDD2022 images (`0` GT labels), Original had `2` FPs and Dual-Model had `3` FPs (`pothole_yolo11n` added `1`).

---

## Limitations & Safety Guardrails

- **Visual Severity Only**: Severity (`low`, `moderate`, `high`, `critical`) is an *estimated visual severity* derived from bounding-box area coverage and distress class. Monocular 2D RGB images/videos cannot measure physical pothole depth.
- **Zero Detections ≠ Defect-Free Road**: Challenging lighting, severe motion blur, heavy water reflections, or distant angles can cause missed defects.
- **Manhole Confusion in General RDD2022 Model**: While `pothole_yolo11n` excludes `Sewage-Manhole` predictions, `rdd2022_yolov8s` occasionally confuses `D50` utility/manhole covers in Japan/India dashcam imagery for `pothole` (`D40`), explaining most `pothole` FPs on the RDD2022 split. Human review is flagged for high/critical repairs.
- **No Fabricated GPS**: Inspections without EXIF GPS, browser geolocation, or manual coordinates remain unmapped (`None`).

---

## CPU & GPU Compatibility

- Current local `.venv` uses `torch 2.16.0+cpu` (`CUDA: False`), running dual-model CPU inference in `~100–175 ms` per image.
- `detector.py` automatically uses `device="cuda"` when GPU-enabled PyTorch (e.g., `cu128` for NVIDIA RTX 5060 `sm_120`) is installed, with automatic per-inference fallback to `cpu` on CUDA runtime errors.

---

## Installation & Startup

### 1. Setup

```powershell
# Backend (Python 3.12)
py -3.12 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\backend\.venv\Scripts\python.exe scripts\download_model.py

# Frontend
cd frontend
npm install
cd ..
```

### 2. Run Application

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**
```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend (`http://127.0.0.1:5173`)**
```powershell
cd frontend
npm run dev
```

Open **http://127.0.0.1:5173** (API Swagger docs: **http://127.0.0.1:8000/docs**).

### 3. Rollback to Single-Model Mode

To disable the specialized pothole detector without modifying code or deleting weights/records, set:

```powershell
$env:ROADSENSE_DUAL_MODEL = "false"
```

Then restart the backend server; `/api/health` will report `degraded: true` and inference will use `models/rdd2022_yolov8.pt` alone.

### 4. Automated Tests

```powershell
.\backend\.venv\Scripts\pytest.exe tests\test_api.py -v
```
