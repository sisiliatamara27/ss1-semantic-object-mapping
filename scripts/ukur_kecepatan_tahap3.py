#!/usr/bin/env python3
"""Kecepatan model saja (PyTorch GPU, predict ultralytics, batch 1) pada 10 gambar uji (terang+redup), bergiliran.
Pemanasan 20 kali (dibuang), lalu 200 kali diukur. Waktu dinding per gambar = praproses+inferensi+pascaproses (predict lengkap).
  source ~/ta/venv_gpu/bin/activate; python ~/ta/scripts/ukur_kecepatan_tahap3.py
Keluaran: ~/ta/hasil/tahap3_ulang_1280_20261128/kecepatan_jetson.csv
"""
import csv, glob, statistics as st, subprocess, time
from pathlib import Path
import torch, ultralytics
from ultralytics import YOLO
TA = Path.home() / "ta"; OUT = TA / "hasil" / "tahap3_ulang_1280_20261128"
imgs = sorted(glob.glob(str(OUT / "ds/images/uji_terang/*.png")) + glob.glob(str(OUT / "ds/images/uji_redup/*.png")))
mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.splitlines()[0].strip()
KONF = [("A_lama_640", "runs/L01-L13_seg_20261120/weights/best.pt", 640),
        ("C_baru_1280", "runs/yolov8s_seg_1280_ultra8.4.110/weights/best.pt", 1280)]
PANAS, N = 20, 200
rows = []
for label, w, sz in KONF:
    m = YOLO(str(TA / w), task="segment")
    for i in range(PANAS):
        m.predict(imgs[i % len(imgs)], imgsz=sz, device=0, verbose=False)
    tot, pre, inf, post = [], [], [], []
    for i in range(N):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        r = m.predict(imgs[i % len(imgs)], imgsz=sz, device=0, verbose=False)[0]
        torch.cuda.synchronize(); tot.append((time.perf_counter() - t0) * 1000)
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    f = lambda x: (round(st.mean(x), 2), round(st.stdev(x), 2))
    row = dict(label=label, weights=w, imgsz=sz, mode_daya=mode, perangkat=torch.cuda.get_device_name(0),
               ultralytics=ultralytics.__version__, torch=torch.__version__, n_gambar=len(imgs), pemanasan=PANAS, n_ukur=N,
               ms_total_rata=f(tot)[0], ms_total_sd=f(tot)[1], fps_total=round(1000 / st.mean(tot), 2),
               ms_praproses_rata=f(pre)[0], ms_praproses_sd=f(pre)[1], ms_inferensi_rata=f(inf)[0], ms_inferensi_sd=f(inf)[1],
               fps_inferensi_saja=round(1000 / st.mean(inf), 2), ms_pascaproses_rata=f(post)[0], ms_pascaproses_sd=f(post)[1],
               ms_total_median=round(st.median(tot), 2), ms_total_min=round(min(tot), 2), ms_total_maks=round(max(tot), 2))
    print(row); rows.append(row)
with open(OUT / "kecepatan_jetson.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
