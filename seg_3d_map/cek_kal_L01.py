#!/usr/bin/env python3
"""Apakah kalibrasi_20261117.json (S00) masih berlaku untuk L01_terang?
   python cek_kal_L01.py
1. ORB + RANSAC: S00_awal.png -> L01_terang_awal.png (putar, geser).
2. Untuk S00 dan L01_terang, baca SVO BERURUTAN sampai frame 60, lalu 30 frame (60-89), depth NEURAL,
   ambil XYZ median patch 9x9 di piksel penanda, ubah ke koordinat global dengan R,t kalibrasi S00,
   bandingkan dengan koordinat acuan. Penanda yang terlihat di L01: K1, K4, K5, V1 (K2/K3 tertutup meja,
   V2 tidak tampak). L01 dihitung dua cara: piksel lama (S00) dan piksel yang dipindah dengan transformasi ORB.
Keluaran: ~/ta/scan_20261118/cek_kal_L01.csv"""
import csv, json, os
import numpy as np, cv2
import pyzed.sl as sl
from kalibrasi_validasi import maju_ke

H = os.path.expanduser
kal = json.load(open(H("~/ta/seg_3d_map/kalibrasi_20261117.json")))
R, t, z45 = np.array(kal["R"]), np.array(kal["t"]), kal["z45"]
NM = ["K1", "K2", "K3", "K4", "K5", "V1", "V2"]
G = dict(K1=(0, 0, 0), K4=(2.4, 1.8, z45), K5=(2.4, 0, z45), V1=(1.2, 1.8, 0))
PX = {n: p for n, p in zip(NM, kal["piksel"])}
S00 = H("~/ta/scan_20261117/S00"); L01 = H("~/ta/scan_20261118/L01_terang")

g = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
A, B = g(f"{S00}/S00_awal.png"), g(f"{L01}/L01_terang_awal.png")
orb = cv2.ORB_create(5000)
ka, da = orb.detectAndCompute(A, None); kb, db = orb.detectAndCompute(B, None)
m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
M, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3)
print(f"S00->L01_terang ORB: inlier={int(inl.sum())} putar={np.degrees(np.arctan2(M[1,0],M[0,0])):.3f} deg "
      f"tx={M[0,2]:.2f} ty={M[1,2]:.2f}")
PX_baru = {n: tuple(int(round(v)) for v in M @ np.array([u, v_, 1.0])) for n, (u, v_) in PX.items()}


def xyz_di(xyz, u, v, r=4):
    p = xyz[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    return np.median(p, 0) if len(p) >= 5 else None


def ukur(folder, sesi, daftar_px, f0=60, n=30):
    i = sl.InitParameters(); i.set_from_svo_file(f"{folder}/{sesi}.svo2")
    i.depth_mode = sl.DEPTH_MODE.NEURAL; i.coordinate_units = sl.UNIT.METER; i.svo_real_time_mode = False
    c = sl.Camera(); assert c.open(i) == sl.ERROR_CODE.SUCCESS
    c.grab(); maju_ke(c, f0)
    xyz = sl.Mat(); hasil = {k: [] for k in daftar_px}
    for k in range(n):
        if k: assert c.grab() == sl.ERROR_CODE.SUCCESS
        c.retrieve_measure(xyz, sl.MEASURE.XYZ); X = xyz.get_data()[:, :, :3]
        for nama, pxs in daftar_px.items():
            for tit, (u, v) in pxs.items():
                p = xyz_di(X, u, v)
                if p is not None: hasil[nama].append((tit, R @ p + t))
    c.close(); return hasil


rows = []
for sesi, folder, daftar in [("S00", S00, {"S00_piksel_S00": PX}),
                             ("L01_terang", L01, {"L01_piksel_lama": PX, "L01_piksel_geser_ORB": PX_baru})]:
    h = ukur(folder, sesi, {k: {n: v[n] for n in G} for k, v in daftar.items()})
    for cara, lst in h.items():
        for tit in G:
            P = np.array([q for n, q in lst if n == tit])
            if not len(P): rows.append(dict(cara=cara, titik=tit, n=0)); continue
            e = np.linalg.norm(P - np.array(G[tit]), axis=1)
            mx = P.mean(0)
            rows.append(dict(cara=cara, titik=tit, n=len(P), x=round(mx[0], 3), y=round(mx[1], 3), z=round(mx[2], 3),
                             galat_3d_rata=round(e.mean(), 3), galat_3d_sd=round(e.std(), 3)))
with open(H("~/ta/scan_20261118/cek_kal_L01.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["cara", "titik", "n", "x", "y", "z", "galat_3d_rata", "galat_3d_sd"])
    w.writeheader(); w.writerows(rows)
for r in rows: print(r)
print("piksel lama :", {n: PX[n] for n in G}); print("piksel baru :", {n: PX_baru[n] for n in G})
