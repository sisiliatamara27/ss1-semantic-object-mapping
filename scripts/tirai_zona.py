#!/usr/bin/env python3
"""Tirai zona (permintaan dosen): tutup bagian gambar kamera di luar ruangan uji 5,4 x 3,6 m (meja kelas sebelah).
Satu frame kedalaman NEURAL dari rekaman U2 (kamera tetap, pose = kalibrasi U2) -> titik 3D -> koordinat ruangan (R x + t)
-> piksel di luar [0,5.4]x[0,3.6] (+ toleransi M) ditandai. Piksel tanpa kedalaman memakai label piksel valid terdekat.
Keluaran: ~/ta/hasil/tirai_zona/tirai_mask_<sisi>.png (1280x720, putih = ditutup) + pratinjau.  Pakai: source ~/ta/venv_ta/bin/activate
  python ~/ta/scripts/tirai_zona.py --margin 0.20"""
import argparse, json, os
import numpy as np, cv2, pyzed.sl as sl
ap = argparse.ArgumentParser(); ap.add_argument('--margin', type=float, default=0.20); ap.add_argument('--frame', type=int, default=300)
ap.add_argument('--sisi', choices=['semua', 'kiri'], default='kiri', help='kiri = hanya melewati garis y=3,6 m (sisi kiri di gambar)')
a = ap.parse_args()
H = '/home/labros/ta'; OUT = f'{H}/hasil/tirai_zona'; os.makedirs(OUT, exist_ok=True)
SVO = f'{H}/ukur_20261130/sesi/U2_terang.svo2'
kal = json.load(open(f'{H}/ukur_20261130/sesi/U2_terang_kalibrasi.json')); R = np.array(kal['R']); T = np.array(kal['t'])
init = sl.InitParameters(); init.depth_mode = sl.DEPTH_MODE.NEURAL; init.coordinate_units = sl.UNIT.METER
init.set_from_svo_file(SVO); init.svo_real_time_mode = False
cam = sl.Camera(); assert cam.open(init) == sl.ERROR_CODE.SUCCESS
img = sl.Mat(); xyz = sl.Mat(); rt = sl.RuntimeParameters()
for _ in range(a.frame + 1):                       # baca berurutan (seek SVO H.264 tidak tepat)
    assert cam.grab(rt) == sl.ERROR_CODE.SUCCESS
cam.retrieve_image(img, sl.VIEW.LEFT); cam.retrieve_measure(xyz, sl.MEASURE.XYZ)
bgr = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR); P = xyz.get_data()[:, :, :3].astype(np.float64); cam.close()
valid = np.isfinite(P).all(axis=2)
Q = np.zeros_like(P); Q[valid] = P[valid] @ R.T + T            # titik ruangan
m = a.margin
if a.sisi == 'semua': out_pt = valid & ((Q[..., 0] < -m) | (Q[..., 0] > 5.4 + m) | (Q[..., 1] < -m) | (Q[..., 1] > 3.6 + m))
else: out_pt = valid & (Q[..., 1] > 3.6 + m)      # sisi kiri di gambar = melewati y = 3,6 m
lab = out_pt.astype(np.uint8)
# label piksel valid terdekat untuk piksel tanpa kedalaman
ys, xs = np.nonzero(valid)
_, near = cv2.distanceTransformWithLabels((~valid).astype(np.uint8) * 1, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
# pemetaan label -> koordinat piksel nol (sumber) dengan cara aman
zero_lab = near[valid]; 
tab = np.zeros(near.max() + 1, np.int64); tab[zero_lab] = np.arange(len(ys))
full = lab.copy()
inv_idx = ~valid
full[inv_idx] = lab[ys[tab[near[inv_idx]]], xs[tab[near[inv_idx]]]]
full = cv2.morphologyEx(full, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
n, cc, st, _ = cv2.connectedComponentsWithStats(full, 8)      # buang pulau kecil (<400 px)
keep = np.zeros_like(full)
for i in range(1, n):
    if st[i, cv2.CC_STAT_AREA] >= 400: keep[cc == i] = 1
keep = cv2.dilate(keep, np.ones((7, 7), np.uint8))
cv2.imwrite(f'{OUT}/tirai_mask_{a.sisi}.png', keep * 255)
prev = bgr.copy(); prev[keep == 1] = (prev[keep == 1] * 0.25 + np.array([40, 40, 46]) * 0.75).astype(np.uint8)
cv2.imwrite(f'{OUT}/pratinjau_{a.sisi}.png', cv2.resize(np.hstack([bgr, prev]), (1920, 540)))
print('valid %.1f%%  ditutup %.1f%% piksel  margin %.2f' % (100 * valid.mean(), 100 * keep.mean(), m))
