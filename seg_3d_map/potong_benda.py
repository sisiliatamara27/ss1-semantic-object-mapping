#!/usr/bin/env python3
"""Potong dan perbesar area benda di frame 0, 600, terakhir (file <sesi>_f0000/_f0600/_fakhir.png di folder cek).
   python potong_benda.py --cek ~/ta/data_L01-L12/L07/cek --sesi L07_terang --area meja_kayu=430,410,620,480,3 ...
Keluaran: dekat_<area>_<kondisi>.png (atas ke bawah: frame 0 / 600 / terakhir)."""
import argparse, cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--cek", required=True); ap.add_argument("--sesi", required=True)
ap.add_argument("--area", nargs="+", required=True, help="nama=x0,y0,x1,y1,perbesar")
a = ap.parse_args(); kond = a.sesi.split("_", 1)[1]
fr = [cv2.imread(f"{a.cek}/{a.sesi}_{k}.png") for k in ("f0000", "f0600", "fakhir")]
for s in a.area:
    n, v = s.split("="); x0, y0, x1, y1, f = [float(t) for t in v.split(",")]; x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
    t = [cv2.resize(im[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC) for im in fr]
    sep = np.full((6, t[0].shape[1], 3), 255, np.uint8)
    cv2.imwrite(f"{a.cek}/dekat_{n}_{kond}.png", np.vstack([t[0], sep, t[1], sep, t[2]]))
print("ok")
