#!/usr/bin/env python3
"""prelabel_coco19.py -- tebakan awal (BUKAN label final) untuk Label Studio 19 kelas memakai model COCO
(yolov8n-seg pralatih). Hanya kelas COCO yang namanya sepadan dipakai:
bed, book, bowl, cup, fork, knife, spoon, chair, dining table->table. Kelas lain (rak piring, galon, boneka, dst.)
harus digambar sendiri.
  python prelabel_coco19.py --images ~/ta/data_L01-L12/label_frame/terang --out ~/ta/data_L01-L12/label_frame/prelabel_terang \
     --url-prefix "/data/local-files/?d=data_L01-L12/label_frame/terang/"
"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prelabel import sederhanakan, ke_tugas_ls
import kelas_19 as K

PETA = {"bed": "bed", "book": "book", "bowl": "bowl", "cup": "cup", "fork": "fork", "knife": "knife",
        "spoon": "spoon", "chair": "chair", "dining table": "table"}
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.expanduser("~/ta/yolov8n-seg.pt"))
ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--url-prefix", required=True); ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args()
assert all(v in K.ID_OF for v in PETA.values())
from ultralytics import YOLO
m = YOLO(a.model)
os.makedirs(a.out, exist_ok=True)
tugas, rekap = [], {}
for f in sorted(glob.glob(os.path.join(a.images, "*.png"))):
    r = m.predict(f, conf=a.conf, device="cpu", retina_masks=True, verbose=False)[0]
    H, W = r.orig_shape; inst = []
    if r.masks is not None:
        for c, s, poly in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.masks.xyn):
            nama = PETA.get(m.names[int(c)])
            if nama is None: continue
            p = sederhanakan(poly, W, H)
            if p is not None:
                inst.append((nama, s, p)); rekap[nama] = rekap.get(nama, 0) + 1
    t = ke_tugas_ls(a.url_prefix + os.path.basename(f), W, H, inst, versi="coco-yolov8n-seg")
    tugas.append(t); print(os.path.basename(f), [(n, round(s, 2)) for n, s, _ in inst])
json.dump(tugas, open(os.path.join(a.out, "tasks_prelabel.json"), "w"), indent=1)
with open(os.path.join(a.out, "laporan_prelabel.txt"), "w") as fh:
    fh.write(f"model {a.model}, conf {a.conf}, {len(tugas)} gambar\n" + "\n".join(f"{k} {v}" for k, v in sorted(rekap.items())) + "\n")
print("rekap:", rekap)
