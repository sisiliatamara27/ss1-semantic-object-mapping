#!/usr/bin/env python3
"""Langkah 6: hitung ulang metrik uji DENGAN dan TANPA gambar uji yang hampir kembar dengan gambar LATIH.
Ambang (ditetapkan sebelum melihat hasil, parameter_ditetapkan.json): korelasi abu-abu 160x90 ternormalisasi >= 0,99.
Angka lama tidak diubah; keluaran baru di runs/L01-L13_seg_20261120/jetson_20261120/kebocoran/.

  source ~/ta/venv_gpu/bin/activate && python scripts/cek_kebocoran.py
"""
import csv
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

TA = Path(__file__).resolve().parent.parent
DS = TA / "data_L01-L12" / "yolo_seg_L01-L13_20261120"
RUN = TA / "runs" / "L01-L13_seg_20261120"
OUT = RUN / "jetson_20261120" / "kebocoran"
AMBANG = json.load(open(TA / "hasil/peta_semantik_20261120/parameter_ditetapkan.json"))["kebocoran_ambang"]
THR = 0.99


def g(f):
    i = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY)
    i = cv2.resize(i, (160, 90), interpolation=cv2.INTER_AREA).astype(float)
    return (i - i.mean()) / i.std()


def main():
    from ultralytics import YOLO
    import runpy
    names = runpy.run_path(str(TA / "seg_3d_map/kelas_19.py"))["NAMES"]
    OUT.mkdir(parents=True, exist_ok=False)
    latih = sorted((DS / "images/train").glob("*.png"))
    L = {p.name: g(p) for p in latih}
    rows, keluar = [], {}
    for sub in ["test_terang", "test_redup"]:
        keluar[sub] = []
        for p in sorted((DS / "images" / sub).glob("*.png")):
            q = g(p)
            c = {k: float((q * v).mean()) for k, v in L.items()}
            k = max(c, key=c.get)
            kembar = c[k] >= THR
            rows.append(dict(subset=sub, gambar=p.name, korelasi_maks_latih=round(c[k], 4), paling_mirip=k, hampir_kembar=kembar))
            if kembar:
                keluar[sub].append(p.name)
    with open(OUT / "kemiripan_uji_vs_latih.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    hasil = {"ambang": AMBANG, "dikeluarkan": keluar, "metrik": {}}
    model = YOLO(str(RUN / "weights/best.pt"))
    for sub in ["test_terang", "test_redup"]:
        for versi in ["semua", "tanpa_kembar"]:
            imgs = [p for p in sorted((DS / "images" / sub).glob("*.png")) if versi == "semua" or p.name not in keluar[sub]]
            nm = f"{sub}_{versi}"
            (OUT / "ds/images" / nm).mkdir(parents=True); (OUT / "ds/labels" / nm).mkdir(parents=True)
            for p in imgs:
                os.symlink(p, OUT / "ds/images" / nm / p.name)
                os.symlink(DS / "labels" / sub / (p.stem + ".txt"), OUT / "ds/labels" / nm / (p.stem + ".txt"))
            y = OUT / f"data_{nm}.yaml"
            y.write_text(f"path: {OUT/'ds'}\ntrain: images/{nm}\nval: images/{nm}\ntest: images/{nm}\nnc: {len(names)}\nnames:\n"
                         + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
            r = model.val(data=str(y), split="test", imgsz=640, batch=8, device=0, project=str(OUT), name=nm, plots=False, verbose=False)
            hasil["metrik"][nm] = {"gambar": [p.name for p in imgs], "objek": int(sum(1 for p in imgs for ln in open(DS / "labels" / sub / (p.stem + ".txt")) if ln.strip())),
                                   **{k: float(v) for k, v in r.results_dict.items()}}
            print(nm, len(imgs), {k: round(v, 3) for k, v in hasil["metrik"][nm].items() if k.startswith("metrics")})
    json.dump(hasil, open(OUT / "hasil_kebocoran.json", "w"), indent=1)
    for f in glob.glob(str(OUT / "ds/labels/*.cache")):
        os.remove(f)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
