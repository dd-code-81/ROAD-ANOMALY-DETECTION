"""Reproducible Phase 4 evaluation and CPU-vs-GPU benchmark script for RoadSense AI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import torch
import yaml
from huggingface_hub import HfApi, hf_hub_download
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import detector as det_mod  # noqa: E402

CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
CODE_TO_CANON = {
    "D00": "longitudinal_crack",
    "D10": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
}
COUNTRIES = ["India", "Japan", "Czech", "Norway"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def fuse_h2plus(
    general_dets: list[dict[str, Any]],
    pothole_dets: list[dict[str, Any]],
    manhole_boxes: list[list[float]],
) -> list[dict[str, Any]]:
    """
    H2+ fusion strategy:
    1. Keep general cracks intact.
    2. Use Sewage-Manhole boxes as negative evidence to suppress overlapping potholes
       without suppressing genuine potholes merely adjacent to a manhole.
    3. Deduplicate intra-model specialist potholes (IoU >= 0.55).
    4. Prefer Model A (oracl4) on overlapping pothole detections; add non-overlapping
       high-confidence Model B (pothole_yolo11n) detections.
    """
    def overlaps_manhole(box: list[float]) -> bool:
        for mb in manhole_boxes:
            if det_mod._bbox_iou(box, mb) >= 0.40:
                return True
            if det_mod._containment_ratio(box, mb) >= 0.70:
                box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
                mb_area = max(1.0, (mb[2] - mb[0]) * (mb[3] - mb[1]))
                if max(box_area, mb_area) / min(box_area, mb_area) <= 2.2:
                    return True
        return False

    kept_general: list[dict[str, Any]] = []
    kept_general_potholes: list[dict[str, Any]] = []
    for gd in general_dets:
        if gd["damage_type"] == "pothole":
            if overlaps_manhole(gd["bbox"]):
                continue
            kept_general_potholes.append(gd)
        kept_general.append(gd)

    kept_specialist: list[dict[str, Any]] = []
    for pd in sorted(pothole_dets, key=lambda d: d["confidence"], reverse=True):
        if overlaps_manhole(pd["bbox"]):
            continue
        if any(det_mod._bbox_iou(pd["bbox"], ex["bbox"]) >= 0.55 for ex in kept_specialist):
            continue
        if any(
            det_mod._bbox_iou(pd["bbox"], gp["bbox"]) >= 0.40
            or det_mod._containment_ratio(pd["bbox"], gp["bbox"]) >= 0.65
            for gp in kept_general_potholes
        ):
            continue
        kept_specialist.append(pd)

    return kept_general + kept_specialist


def load_eval_dataset(per_country: int = 100) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    api = HfApi()
    all_files = set(api.list_repo_files("ashmeera/rdd2022-yolo", repo_type="dataset"))

    country_maps: dict[str, tuple[dict[int, str], dict[int, str]]] = {}
    for c in COUNTRIES:
        yp = hf_hub_download("ashmeera/rdd2022-yolo", filename=f"{c}/data.yaml", repo_type="dataset")
        cfg = yaml.safe_load(Path(yp).read_text())
        names = cfg["names"] if isinstance(cfg["names"], dict) else {i: n for i, n in enumerate(cfg["names"])}
        raw_names = {int(k): str(v) for k, v in names.items()}
        cmap = {k: CODE_TO_CANON[v] for k, v in raw_names.items() if v in CODE_TO_CANON}
        country_maps[c] = (raw_names, cmap)

    # Collect val hashes for duplicate/overlap check against test split
    val_hashes: set[str] = set()
    for c in COUNTRIES:
        v_imgs = sorted([f for f in all_files if f.startswith(f"{c}/images/val/") and f.endswith(".jpg")])[:25]
        for rel_img in v_imgs:
            lp = Path(hf_hub_download("ashmeera/rdd2022-yolo", filename=rel_img, repo_type="dataset"))
            val_hashes.add(sha256_file(lp))

    dataset: list[dict[str, Any]] = []
    test_hashes: dict[str, str] = {}
    exact_dups_in_test = 0
    overlap_with_val = 0

    for c in COUNTRIES:
        raw_names, cmap = country_maps[c]
        imgs = sorted([f for f in all_files if f.startswith(f"{c}/images/test/") and f.endswith(".jpg")])[:per_country]
        for rel_img in imgs:
            rel_lbl = rel_img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            local_img = Path(hf_hub_download("ashmeera/rdd2022-yolo", filename=rel_img, repo_type="dataset"))
            digest = sha256_file(local_img)
            if digest in test_hashes:
                exact_dups_in_test += 1
            test_hashes[digest] = rel_img
            if digest in val_hashes:
                overlap_with_val += 1

            fr = cv2.imread(str(local_img))
            h, w = fr.shape[:2]
            gts: list[dict[str, Any]] = []
            raw_gts: list[tuple[str, list[float]]] = []
            if rel_lbl in all_files:
                local_lbl = Path(hf_hub_download("ashmeera/rdd2022-yolo", filename=rel_lbl, repo_type="dataset"))
                for line in local_lbl.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(parts[0])
                        rn = raw_names.get(cid, str(cid))
                        cx, cy, bw, bh = map(float, parts[1:])
                        box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                        raw_gts.append((rn, box))
                        if cid in cmap:
                            gts.append({"damage_type": cmap[cid], "bbox": box})
            dataset.append(
                {
                    "id": f"{c}/{local_img.name}",
                    "country": c,
                    "path": str(local_img),
                    "sha256": digest,
                    "width": w,
                    "height": h,
                    "frame": fr,
                    "gts": gts,
                    "raw_gts": raw_gts,
                }
            )

    audit_info = {
        "total_images": len(dataset),
        "per_country": {c: sum(1 for d in dataset if d["country"] == c) for c in COUNTRIES},
        "exact_duplicates_within_test": exact_dups_in_test,
        "exact_overlap_with_val_100": overlap_with_val,
        "truly_healthy_zero_raw_labels": sum(1 for d in dataset if len(d["raw_gts"]) == 0),
        "zero_target4_labels": sum(1 for d in dataset if len(d["gts"]) == 0),
        "d50_manhole_boxes": sum(1 for d in dataset for rn, _ in d["raw_gts"] if rn == "D50"),
    }
    return dataset, audit_info


def run_raw_predictions(
    model: YOLO,
    dataset: list[dict[str, Any]],
    device: str,
    half: bool = False,
) -> tuple[list[list[tuple[int, str, float, list[float]]]], dict[str, float]]:
    # Warmup
    if dataset:
        model.predict(source=dataset[0]["frame"], conf=0.001, imgsz=640, device=device, half=half, verbose=False)
        if device == "cuda":
            torch.cuda.synchronize()

    cache: list[list[tuple[int, str, float, list[float]]]] = []
    lats: list[float] = []
    for item in dataset:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(
            source=item["frame"],
            conf=0.001,
            iou=0.45,
            imgsz=640,
            device=device,
            half=half,
            verbose=False,
        )[0]
        if device == "cuda":
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
        out: list[tuple[int, str, float, list[float]]] = []
        if res.boxes is not None:
            names = res.names
            for b in res.boxes:
                cid = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                box = [float(v) for v in b.xyxy[0].tolist()]
                rn = names.get(cid, str(cid)) if isinstance(names, dict) else str(cid)
                out.append((cid, str(rn), conf, box))
        cache.append(out)

    arr = np.array(lats)
    stats = {
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }
    return cache, stats


def evaluate_predictions(
    name: str,
    dataset: list[dict[str, Any]],
    preds_op: list[list[dict[str, Any]]],
    preds_sweep: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    # 1. Operating-point metrics (IoU >= 0.50)
    tot_tp = tot_fp = tot_fn = 0
    per_cls = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    per_country = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in COUNTRIES}
    healthy_fp_imgs = 0
    healthy_total = 0
    d50_total = 0
    d50_pothole_fp = 0

    for idx, item in enumerate(dataset):
        if len(item["raw_gts"]) == 0:
            healthy_total += 1
            if len(preds_op[idx]) > 0:
                healthy_fp_imgs += 1

        d50_boxes = [box for rn, box in item["raw_gts"] if rn == "D50"]
        d50_total += len(d50_boxes)
        for mb in d50_boxes:
            if any(
                p["damage_type"] == "pothole" and det_mod._bbox_iou(p["bbox"], mb) >= 0.40
                for p in preds_op[idx]
            ):
                d50_pothole_fp += 1

        used = set()
        for p in sorted(preds_op[idx], key=lambda x: x["confidence"], reverse=True):
            dt = p["damage_type"]
            bi, bg = 0.0, -1
            for gi, g in enumerate(item["gts"]):
                if gi in used or g["damage_type"] != dt:
                    continue
                iou = det_mod._bbox_iou(p["bbox"], g["bbox"])
                if iou > bi:
                    bi, bg = iou, gi
            if bi >= 0.50 and bg >= 0:
                used.add(bg)
                tot_tp += 1
                per_cls[dt]["tp"] += 1
                per_country[item["country"]]["tp"] += 1
            else:
                tot_fp += 1
                per_cls[dt]["fp"] += 1
                per_country[item["country"]]["fp"] += 1

        for gi, g in enumerate(item["gts"]):
            dt = g["damage_type"]
            per_cls[dt]["gt"] += 1
            per_country[item["country"]]["gt"] += 1
            if gi not in used:
                tot_fn += 1
                per_cls[dt]["fn"] += 1
                per_country[item["country"]]["fn"] += 1

    # 2. Ultralytics ap_per_class on full sweep (conf >= 0.001)
    iou_v = np.linspace(0.5, 0.95, 10)
    tp_rows, conf_rows, pcls_rows, tcls_rows = [], [], [], []
    for idx, item in enumerate(dataset):
        for g in item["gts"]:
            tcls_rows.append(CLASSES.index(g["damage_type"]))
        sweep = sorted(preds_sweep[idx], key=lambda x: x["confidence"], reverse=True)
        correct = np.zeros((len(sweep), len(iou_v)), dtype=bool)
        for p in sweep:
            pcls_rows.append(CLASSES.index(p["damage_type"]))
            conf_rows.append(p["confidence"])
        for ti, thr in enumerate(iou_v):
            used_g = set()
            for pi, p in enumerate(sweep):
                bi, bg = 0.0, -1
                for gi, g in enumerate(item["gts"]):
                    if gi in used_g or g["damage_type"] != p["damage_type"]:
                        continue
                    iou = det_mod._bbox_iou(p["bbox"], g["bbox"])
                    if iou > bi:
                        bi, bg = iou, gi
                if bi >= thr and bg >= 0:
                    correct[pi, ti] = True
                    used_g.add(bg)
        if len(sweep):
            tp_rows.append(correct)

    ap50_cls = {c: 0.0 for c in CLASSES}
    ap5095_cls = {c: 0.0 for c in CLASSES}
    if tp_rows:
        _, _, _, _, _, ap_u, ap_cls_idx, *_ = ap_per_class(
            np.vstack(tp_rows),
            np.array(conf_rows),
            np.array(pcls_rows),
            np.array(tcls_rows),
            plot=False,
            names=dict(enumerate(CLASSES)),
        )
        for i, ci in enumerate(ap_cls_idx):
            cname = CLASSES[int(ci)]
            ap50_cls[cname] = round(float(ap_u[i, 0]), 4)
            ap5095_cls[cname] = round(float(ap_u[i].mean()), 4)

    def prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    per_cls_out = {}
    for c in CLASSES:
        s = per_cls[c]
        per_cls_out[c] = {"gt": s["gt"], **prf(s["tp"], s["fp"], s["fn"]), "ap50": ap50_cls[c], "ap50_95": ap5095_cls[c]}

    per_country_out = {}
    for c in COUNTRIES:
        s = per_country[c]
        per_country_out[c] = {"gt": s["gt"], **prf(s["tp"], s["fp"], s["fn"])}

    return {
        "name": name,
        "overall": prf(tot_tp, tot_fp, tot_fn),
        "map50": round(float(np.mean(list(ap50_cls.values()))), 4),
        "map50_95": round(float(np.mean(list(ap5095_cls.values()))), 4),
        "healthy_fp_images": f"{healthy_fp_imgs}/{healthy_total}",
        "healthy_fp_rate": round(healthy_fp_imgs / healthy_total, 4) if healthy_total else 0.0,
        "d50_manhole_pothole_fps": f"{d50_pothole_fp}/{d50_total}",
        "d50_manhole_fp_rate": round(d50_pothole_fp / d50_total, 4) if d50_total else 0.0,
        "per_class": per_cls_out,
        "per_country": per_country_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-country", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "storage" / "phase4_eval")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Phase 4 evaluation on device={device}, per_country={args.per_country}")

    dataset, audit_info = load_eval_dataset(per_country=args.per_country)
    print("Dataset Audit:", json.dumps(audit_info, indent=2))

    # Save reproducible dataset manifest
    manifest = [
        {"id": d["id"], "country": d["country"], "sha256": d["sha256"], "w": d["width"], "h": d["height"], "gt_count": len(d["gts"])}
        for d in dataset
    ]
    (args.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))

    m_df = YOLO(str(ROOT_DIR / "models" / "rdd2022_yolov8.pt"))
    m_or = YOLO(str(ROOT_DIR / "models" / "oracl4_yolov8s_rdd.pt"))
    m_sp = YOLO(str(ROOT_DIR / "models" / "pothole_yolo11n.pt"))

    df_map = det_mod.validate_model_classes(m_df, det_mod.GENERAL_CLASS_ALIASES, "dronefreak")
    or_map = det_mod.validate_model_classes(m_or, det_mod.GENERAL_CLASS_ALIASES, "oracl4")
    sp_map = det_mod.validate_model_classes(m_sp, det_mod.POTHOLE_CLASS_ALIASES, "pothole_yolo11n")

    raw_df, lat_df = run_raw_predictions(m_df, dataset, device)
    raw_or, lat_or = run_raw_predictions(m_or, dataset, device)
    raw_sp, lat_sp = run_raw_predictions(m_sp, dataset, device)

    def convert(raw_list, cmap, src_id, thr):
        return [
            {"damage_type": cmap[cid], "confidence": cf, "bbox": bx, "source_model": src_id, "estimated_severity": "moderate"}
            for cid, rn, cf, bx in raw_list
            if cid in cmap and cf >= thr
        ]

    def manholes(raw_list, thr=0.25):
        return [bx for cid, rn, cf, bx in raw_list if "manhole" in rn.lower() and cf >= thr]

    n = len(dataset)
    # 1. Original Single (dronefreak)
    e1_op = [convert(raw_df[i], df_map, "rdd2022_yolov8s", 0.25) for i in range(n)]
    e1_sw = [convert(raw_df[i], df_map, "rdd2022_yolov8s", 0.001) for i in range(n)]
    # 2. Old Dual (dronefreak @0.25 + specialist @0.25)
    e2_op = [det_mod.fuse_dual_detections(convert(raw_df[i], df_map, "rdd2022_yolov8s", 0.25), convert(raw_sp[i], sp_map, "pothole_yolo11n", 0.25)) for i in range(n)]
    e2_sw = [det_mod.fuse_dual_detections(convert(raw_df[i], df_map, "rdd2022_yolov8s", 0.001), convert(raw_sp[i], sp_map, "pothole_yolo11n", 0.001)) for i in range(n)]
    # 3. H1 (oracl4 alone @0.25)
    e3_op = [convert(raw_or[i], or_map, "oracl4_yolov8s_rdd", 0.25) for i in range(n)]
    e3_sw = [convert(raw_or[i], or_map, "oracl4_yolov8s_rdd", 0.001) for i in range(n)]
    # 4. H2+ (oracl4 @0.25 + specialist @0.85, prefer oracl4 on overlap, manhole negative suppression)
    e4_op = [fuse_h2plus(convert(raw_or[i], or_map, "oracl4_yolov8s_rdd", 0.25), convert(raw_sp[i], sp_map, "pothole_yolo11n", 0.85), manholes(raw_sp[i], 0.25)) for i in range(n)]
    e4_sw = [fuse_h2plus(convert(raw_or[i], or_map, "oracl4_yolov8s_rdd", 0.001), convert(raw_sp[i], sp_map, "pothole_yolo11n", 0.001), manholes(raw_sp[i], 0.25)) for i in range(n)]

    results = [
        evaluate_predictions("1_Original_Single_dronefreak", dataset, e1_op, e1_sw),
        evaluate_predictions("2_Old_Dual_dronefreak_plus_yolo11n_0.25", dataset, e2_op, e2_sw),
        evaluate_predictions("3_H1_oracl4_Single", dataset, e3_op, e3_sw),
        evaluate_predictions("4_H2plus_oracl4_0.25_plus_yolo11n_0.85_ManholeSupp", dataset, e4_op, e4_sw),
    ]

    # Check FP16 parity on H1+H2+ if CUDA available
    fp16_summary = None
    if device == "cuda":
        raw_or_16, lat_or_16 = run_raw_predictions(m_or, dataset, device, half=True)
        raw_sp_16, lat_sp_16 = run_raw_predictions(m_sp, dataset, device, half=True)
        e4_16_op = [fuse_h2plus(convert(raw_or_16[i], or_map, "oracl4_yolov8s_rdd", 0.25), convert(raw_sp_16[i], sp_map, "pothole_yolo11n", 0.85), manholes(raw_sp_16[i], 0.25)) for i in range(n)]
        e4_16_sw = [fuse_h2plus(convert(raw_or_16[i], or_map, "oracl4_yolov8s_rdd", 0.001), convert(raw_sp_16[i], sp_map, "pothole_yolo11n", 0.001), manholes(raw_sp_16[i], 0.25)) for i in range(n)]
        fp16_res = evaluate_predictions("4b_H2plus_FP16", dataset, e4_16_op, e4_16_sw)
        fp16_summary = {"metrics": fp16_res, "lat_oracl4": lat_or_16, "lat_yolo11n": lat_sp_16}

    # Save up to 8 failure examples for H2+
    fail_dir = args.out_dir / "h2plus_failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    saved_fails = 0
    for idx, item in enumerate(dataset):
        if saved_fails >= 8:
            break
        used = set()
        fps = []
        for p in e4_op[idx]:
            if not any(g["damage_type"] == p["damage_type"] and det_mod._bbox_iou(p["bbox"], g["bbox"]) >= 0.50 for g in item["gts"]):
                fps.append(p)
        fns = [g for g in item["gts"] if not any(p["damage_type"] == g["damage_type"] and det_mod._bbox_iou(p["bbox"], g["bbox"]) >= 0.50 for p in e4_op[idx])]
        if fps or (fns and item["country"] in ("India", "Japan")):
            canvas = item["frame"].copy()
            for g in item["gts"]:
                x1, y1, x2, y2 = [int(round(v)) for v in g["bbox"]]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(canvas, f"GT:{g['damage_type'][:4]}", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
            for p in e4_op[idx]:
                x1, y1, x2, y2 = [int(round(v)) for v in p["bbox"]]
                is_fp = p in fps
                col = (0, 0, 255) if is_fp else (255, 160, 0)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
                cv2.putText(canvas, f"{'FP' if is_fp else 'TP'}:{p['damage_type'][:4]} {p['confidence']:.2f}", (x1, min(item['height']-6, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            cv2.imwrite(str(fail_dir / item["id"].replace("/", "_")), canvas)
            saved_fails += 1

    # Municipal regression examples (kept separate)
    municipal = {}
    for label, rel in [("pothole_1_water", "storage/uploads/img_a382030b2242.jpg"), ("pothole_2_dry", "storage/uploads/img_d802e5518b96.jpg")]:
        fp = ROOT_DIR / rel
        if fp.exists():
            fr = cv2.imread(str(fp))
            ro = m_or.predict(source=fr, conf=0.25, imgsz=640, device=device, verbose=False)[0]
            rs = m_sp.predict(source=fr, conf=0.85, imgsz=640, device=device, verbose=False)[0]
            g_dets = convert([(int(b.cls[0]), ro.names[int(b.cls[0])], float(b.conf[0]), [float(v) for v in b.xyxy[0].tolist()]) for b in (ro.boxes or [])], or_map, "oracl4_yolov8s_rdd", 0.25)
            s_raw = [(int(b.cls[0]), rs.names[int(b.cls[0])], float(b.conf[0]), [float(v) for v in b.xyxy[0].tolist()]) for b in (rs.boxes or [])]
            s_dets = convert(s_raw, sp_map, "pothole_yolo11n", 0.85)
            fused = fuse_h2plus(g_dets, s_dets, manholes(s_raw, 0.25))
            municipal[label] = [{"damage_type": d["damage_type"], "confidence": round(d["confidence"], 4), "source_model": d["source_model"], "bbox": [round(v, 1) for v in d["bbox"]]} for d in fused]

    report = {
        "device": device,
        "audit": audit_info,
        "latencies_ms": {"dronefreak": lat_df, "oracl4": lat_or, "yolo11n": lat_sp},
        "results": results,
        "fp16": fp16_summary,
        "municipal_regression": municipal,
        "rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1),
    }
    (args.out_dir / "phase4_metrics.json").write_text(json.dumps(report, indent=2))
    print("\n=== SUMMARY ===")
    for r in results:
        ov = r["overall"]
        pot = r["per_class"]["pothole"]
        print(f"{r['name']:52s} | P={ov['precision']:.4f} R={ov['recall']:.4f} F1={ov['f1']:.4f} mAP50={r['map50']:.4f} mAP50-95={r['map50_95']:.4f} | Pot(TP={pot['tp']},FP={pot['fp']},FN={pot['fn']},P={pot['precision']:.3f},R={pot['recall']:.3f}) | HealthyFP={r['healthy_fp_images']} | D50_FP={r['d50_manhole_pothole_fps']}")
    print("Municipal regression:", json.dumps(municipal))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
