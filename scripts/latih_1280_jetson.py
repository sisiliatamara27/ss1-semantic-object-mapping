#!/usr/bin/env python3
"""Latih ulang YOLOv8s-seg imgsz=1280 di Jetson. Semua argumen disalin dari args.yaml run lama
(runs/L01-L13_seg_20261120/args.yaml); hanya imgsz (1280), data (jalur lokal), project/name, device dan bila perlu batch berbeda.
  python latih_1280_jetson.py --batch 8
"""
import argparse, json, yaml
from pathlib import Path
TA = Path.home() / "ta"
LAMA = TA / "runs" / "L01-L13_seg_20261120" / "args.yaml"
DUK = TA / "runs" / "_dukung_yolov8s_seg_1280_20261127"
ap = argparse.ArgumentParser(); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--name", default="yolov8s_seg_1280_20261127")
a = ap.parse_args()
lama = yaml.safe_load(open(LAMA))
data = DUK / "data_lokal.yaml"
data.write_text(open(TA / "data_L01-L12/yolo_seg_L01-L13_20261120/data.yaml").read()
                .replace("path: /content/yolo_seg_L01-L13_20261120", f"path: {TA}/data_L01-L12/yolo_seg_L01-L13_20261120"))
buang = {"task", "mode", "model", "data", "project", "name", "save_dir", "device", "imgsz", "batch", "exist_ok", "resume", "cfg", "tracker"}
kw = {k: v for k, v in lama.items() if k not in buang}
kw.update(data=str(data), imgsz=1280, batch=a.batch, device=0, project=str(TA / "runs"), name=a.name, exist_ok=False)
json.dump({"argumen_dikirim": kw, "beda_dengan_lama": {k: [lama.get(k), kw[k]] for k in ["imgsz", "batch", "data", "project", "name"] if lama.get(k) != kw[k]}},
          open(DUK / f"argumen_batch{a.batch}.json", "w"), indent=1, default=str)
from ultralytics import YOLO
YOLO("yolov8s-seg.pt").train(**kw)
