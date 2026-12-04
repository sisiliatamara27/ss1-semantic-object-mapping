#!/usr/bin/env python3
"""Ukur pergeseran gambar (phase correlation) sesi lain terhadap sesi acuan di sekitar piksel K/V.
   python cek_geser.py --acuan s01 --sesi s04 s05 --frame 60 --out ~/ta/hasil/x.csv
Respons < 0,5 = kurang yakin (pola ubin berulang, gelap, atau tertutup benda)."""
import argparse, csv, json, os
import numpy as np, cv2
import pyzed.sl as sl
NM = ["K1", "K2", "K3", "K4", "K5", "V1", "V2"]
ap = argparse.ArgumentParser()
ap.add_argument("--acuan", default="s01"); ap.add_argument("--sesi", nargs="+", required=True)
ap.add_argument("--frame", type=int, default=60); ap.add_argument("--kal", default="kalibrasi.json")
ap.add_argument("--root", default=os.path.expanduser("~/ta/scan_20261111")); ap.add_argument("--out", required=True)
a = ap.parse_args()
px = json.load(open(a.kal))["piksel"]
def frame(s):
    i = sl.InitParameters(); i.set_from_svo_file(f"{a.root}/{s}/{s}.svo2")
    i.depth_mode = sl.DEPTH_MODE.NONE; i.svo_real_time_mode = False
    c = sl.Camera(); c.open(i); c.set_svo_position(a.frame); c.grab(); m = sl.Mat(); c.retrieve_image(m, sl.VIEW.LEFT)
    g = cv2.cvtColor(m.get_data()[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32); c.close(); return g
A = frame(a.acuan); win = cv2.createHanningWindow((128, 128), cv2.CV_32F); rows = []
for s in a.sesi:
    B = frame(s)
    for n, (u, v) in zip(NM, px):
        u0 = min(max(u - 64, 0), A.shape[1] - 128); v0 = min(max(v - 64, 0), A.shape[0] - 128)
        (dx, dy), r = cv2.phaseCorrelate(A[v0:v0+128, u0:u0+128], B[v0:v0+128, u0:u0+128], win)
        rows.append(dict(acuan=a.acuan, sesi=s, frame=a.frame, titik=n, px_u=u, px_v=v,
                         geser_u=round(dx, 1), geser_v=round(dy, 1), respons=round(r, 2)))
os.makedirs(os.path.dirname(os.path.expanduser(a.out)), exist_ok=True)
with open(os.path.expanduser(a.out), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
