#!/usr/bin/env python3
"""Perkiraan posisi global (x, y, z) dan jarak ke kamera untuk piksel benda yang dipilih dari gambar.
   python posisi_piksel.py --svo L06/L06_terang/L06_terang.svo2 --out L06/cek/posisi_piksel.csv \
       --titik panci=570,465 gelas=380,430
SVO dibaca BERURUTAN dari frame 0 sampai --frame, lalu --frames frame berturut-turut; depth NEURAL, median
patch 9x9, R,t dari kalibrasi_20261117.json (S00). Ini perkiraan sistem, BUKAN ukur manual.
Zona: kamar x < 2,4; dapur A x >= 2,4 dan y < 1,8; ruang makan B x >= 2,4 dan y >= 1,8."""
import argparse, csv, json, os
import numpy as np
import pyzed.sl as sl
from kalibrasi_validasi import maju_ke

ap = argparse.ArgumentParser()
ap.add_argument("--svo", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--kal", default=os.path.expanduser("~/ta/seg_3d_map/kalibrasi_20261117.json"))
ap.add_argument("--frame", type=int, default=60); ap.add_argument("--frames", type=int, default=30)
ap.add_argument("--titik", nargs="+", required=True, help="nama=u,v")
a = ap.parse_args()
kal = json.load(open(a.kal)); R, t = np.array(kal["R"]), np.array(kal["t"])
T = {s.split("=")[0]: tuple(int(v) for v in s.split("=")[1].split(",")) for s in a.titik}
i = sl.InitParameters(); i.set_from_svo_file(a.svo)
i.depth_mode = sl.DEPTH_MODE.NEURAL; i.coordinate_units = sl.UNIT.METER; i.svo_real_time_mode = False
c = sl.Camera(); assert c.open(i) == sl.ERROR_CODE.SUCCESS
c.grab(); maju_ke(c, a.frame)
xyz = sl.Mat(); kum = {n: [] for n in T}
for k in range(a.frames):
    if k: assert c.grab() == sl.ERROR_CODE.SUCCESS
    c.retrieve_measure(xyz, sl.MEASURE.XYZ); X = xyz.get_data()[:, :, :3]
    for n, (u, v) in T.items():
        p = X[max(v-4, 0):v+5, max(u-4, 0):u+5].reshape(-1, 3); p = p[np.isfinite(p).all(1)]
        if len(p) >= 5:
            pc = np.median(p, 0); kum[n].append((R @ pc + t, np.linalg.norm(pc)))
c.close()
rows = []
for n, L in kum.items():
    if not L: rows.append(dict(benda=n, u=T[n][0], v=T[n][1], n=0)); continue
    g = np.array([q[0] for q in L]); d = np.array([q[1] for q in L]); x, y, z = g.mean(0)
    zona = "kamar" if x < 2.4 else ("dapur A" if y < 1.8 else "ruang makan B")
    rows.append(dict(benda=n, u=T[n][0], v=T[n][1], n=len(L), x=round(x, 2), y=round(y, 2), z=round(z, 2),
                     jarak_kamera_m=round(d.mean(), 2), ke_garis_x24_m=round(x - 2.4, 2),
                     ke_garis_y18_m=round(y - 1.8, 2), zona_perkiraan=zona))
with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(max(rows, key=len))); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
