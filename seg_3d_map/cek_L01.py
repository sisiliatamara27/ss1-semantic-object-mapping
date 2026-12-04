#!/usr/bin/env python3
"""Pemeriksaan rekaman L01 (terang vs redup) dan perbandingan dengan S04.
   python cek_L01.py
- Baca tiap SVO BERURUTAN dari frame 0 (tanpa set_svo_position): jumlah frame, cap waktu, fps nyata,
  simpan frame 0 dan frame terakhir ke folder sesi (nama *_f0000.png, *_fakhir.png, file baru).
- Kecerahan rata-rata (abu-abu 0-255) gambar _awal.png.
- Pergeseran kamera: phase correlation gambar penuh (tepi Sobel) + patch 128 px di 7 penanda
  (piksel dari kalibrasi_20261117.json).
- Orang di frame 0 dan terakhir: yolov8n-seg COCO kelas 0, conf 0,25, CPU.
Keluaran: ~/ta/scan_20261118/cek_L01.csv dan cetak ringkasan."""
import csv, json, os
import numpy as np, cv2
import pyzed.sl as sl
from ultralytics import YOLO

H = os.path.expanduser
ROOT = H("~/ta/scan_20261118")
SESI = ["L01_terang", "L01_redup"]
S04 = H("~/ta/scan_20261117/S04/S04_awal.png")
KAL = H("~/ta/seg_3d_map/kalibrasi_20261117.json")
NM = ["K1", "K2", "K3", "K4", "K5", "V1", "V2"]
px = json.load(open(KAL))["piksel"]
model = YOLO(H("~/ta/yolov8n-seg.pt"))
rows = []


def baca_urut(s):
    i = sl.InitParameters(); i.set_from_svo_file(f"{ROOT}/{s}/{s}.svo2")
    i.depth_mode = sl.DEPTH_MODE.NONE; i.svo_real_time_mode = False
    c = sl.Camera(); assert c.open(i) == sl.ERROR_CODE.SUCCESS
    n_svo = c.get_svo_number_of_frames(); m = sl.Mat(); n = 0; t0 = t1 = None; f0 = fl = None
    while c.grab() == sl.ERROR_CODE.SUCCESS:
        c.retrieve_image(m, sl.VIEW.LEFT)
        t = c.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        img = m.get_data()[:, :, :3].copy()
        if n == 0: f0, t0 = img, t
        fl, t1 = img, t; n += 1
    c.close()
    return n, n_svo, (t1 - t0) / 1e9, f0, fl


def orang(img):
    r = model.predict(img, classes=[0], conf=0.25, device="cpu", verbose=False)[0]
    return len(r.boxes), [round(float(x), 2) for x in r.boxes.conf]


def geser(A, B):
    """A, B abu-abu float32. Kembalikan (dx, dy, respons) gambar penuh pada tepi Sobel."""
    def tepi(g):
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        return cv2.magnitude(gx, gy)
    win = cv2.createHanningWindow(A.shape[::-1], cv2.CV_32F)
    (dx, dy), r = cv2.phaseCorrelate(tepi(A), tepi(B), win)
    return dx, dy, r


def geser_penanda(A, B):
    win = cv2.createHanningWindow((128, 128), cv2.CV_32F); out = []
    for n, (u, v) in zip(NM, px):
        u0 = min(max(int(u) - 64, 0), A.shape[1] - 128); v0 = min(max(int(v) - 64, 0), A.shape[0] - 128)
        (dx, dy), r = cv2.phaseCorrelate(A[v0:v0+128, u0:u0+128], B[v0:v0+128, u0:u0+128], win)
        out.append((n, dx, dy, r))
    return out


gray = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY).astype(np.float32)

for s in SESI:
    n, n_svo, dur, f0, fl = baca_urut(s)
    cv2.imwrite(f"{ROOT}/{s}/{s}_f0000.png", f0); cv2.imwrite(f"{ROOT}/{s}/{s}_fakhir.png", fl)
    o0, c0 = orang(f0); o1, c1 = orang(fl)
    g = gray(f"{ROOT}/{s}/{s}_awal.png")
    rows.append(dict(jenis="sesi", a=s, b="", nilai=f"frame_dibaca={n};frame_svo={n_svo};rentang_dtk={dur:.3f};"
                     f"fps_nyata={(n-1)/dur:.2f};kecerahan_awal={g.mean():.2f};"
                     f"orang_f0={o0}{c0};orang_fakhir={o1}{c1}"))

pas = [("L01_terang", "L01_redup", f"{ROOT}/L01_terang/L01_terang_awal.png", f"{ROOT}/L01_redup/L01_redup_awal.png"),
       ("S04", "L01_terang", S04, f"{ROOT}/L01_terang/L01_terang_awal.png")]
for na, nb, pa, pb in pas:
    A, B = gray(pa), gray(pb)
    dx, dy, r = geser(A, B)
    rows.append(dict(jenis="geser_penuh", a=na, b=nb, nilai=f"dx={dx:.2f};dy={dy:.2f};respons={r:.3f}"))
    for n, dx, dy, r in geser_penanda(A, B):
        rows.append(dict(jenis="geser_penanda", a=na, b=nb, nilai=f"{n};dx={dx:.2f};dy={dy:.2f};respons={r:.2f}"))
    # beda absolut per piksel (untuk melihat perabot berpindah); simpan peta beda
    d = cv2.absdiff(A, B); rows.append(dict(jenis="beda_abs_rata", a=na, b=nb, nilai=f"{d.mean():.2f}"))
    cv2.imwrite(f"{ROOT}/beda_{na}_{nb}.png", np.clip(d * 3, 0, 255).astype(np.uint8))

with open(f"{ROOT}/cek_L01.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
