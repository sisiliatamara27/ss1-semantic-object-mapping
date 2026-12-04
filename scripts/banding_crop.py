#!/usr/bin/env python3
"""Gambar perbandingan sebelum/sesudah crop untuk beberapa frame.
python ~/ta/scripts/banding_crop.py --sesi-dir ~/ta/lingkungan_nyata/L13d_terang --detik 0 20 38"""
import argparse, json, os
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--sesi-dir", required=True)
ap.add_argument("--detik", type=int, nargs="+", default=[0, 20, 38]); a = ap.parse_args()
d = os.path.expanduser(a.sesi_dir).rstrip("/"); s = os.path.basename(d)
roi = json.load(open(os.path.join(d, "roi.json"))); P = np.array(roi["titik"], np.int32); x0, y0, x1, y1 = roi["bbox_xyxy"]
baris = []
for t in a.detik:
    asli = cv2.imread(f"{d}/frames_asli/{s}_t{t:03d}.png"); v = asli.copy()
    cv2.polylines(v, [P], True, (0, 255, 255), 2); cv2.rectangle(v, (x0, y0), (x1, y1), (0, 255, 0), 2)
    kol = [v]
    for akh in ("_crop.png", "_crop_mask.png"):
        p = f"{d}/frames_crop/{s}_t{t:03d}{akh}"
        if os.path.exists(p):
            c = cv2.imread(p); kanvas = np.full_like(asli, 255); kanvas[:c.shape[0], :c.shape[1]] = c; kol.append(kanvas)
    for i, lab in enumerate(["asli (kuning=poligon, hijau=crop)", "crop", "crop + mask"][:len(kol)]):
        cv2.putText(kol[i], f"t{t:03d} {lab}", (10, 30), 0, 0.9, (0, 0, 0), 4); cv2.putText(kol[i], f"t{t:03d} {lab}", (10, 30), 0, 0.9, (255, 255, 255), 2)
    baris.append(cv2.hconcat(kol))
out = os.path.join(d, "perbandingan_crop.png"); g = cv2.vconcat(baris)
cv2.imwrite(out, cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)); print(out)
