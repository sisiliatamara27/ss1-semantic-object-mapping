#!/usr/bin/env python3
"""Baca SVO BERURUTAN dari frame 0, simpan frame 0/600/terakhir dan lembar kontak (tiap --tiap frame)
untuk pemeriksaan orang/kursi dengan mata; cetak kecerahan dan beda maksimum terhadap frame 0.
   python lembar_frame.py --svo ~/ta/data_L01-L12/L13/L13a_terang/L13a_terang.svo2 --out ~/ta/data_L01-L12/L13/cek"""
import argparse, os
import numpy as np, cv2
import pyzed.sl as sl

ap = argparse.ArgumentParser()
ap.add_argument("--svo", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tiap", type=int, default=60)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
s = os.path.basename(a.svo).replace(".svo2", "")
i = sl.InitParameters(); i.set_from_svo_file(a.svo); i.depth_mode = sl.DEPTH_MODE.NONE; i.svo_real_time_mode = False
c = sl.Camera(); assert c.open(i) == sl.ERROR_CODE.SUCCESS
m = sl.Mat(); n = 0; f0 = None; kecil = []; beda = []; terang = []
while c.grab() == sl.ERROR_CODE.SUCCESS:
    c.retrieve_image(m, sl.VIEW.LEFT); img = m.get_data()[:, :, :3].copy()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); terang.append(g.mean())
    if n == 0: f0 = img; g0 = g.astype(np.int16)
    if n == 600: cv2.imwrite(f"{a.out}/{s}_f0600.png", img)
    beda.append(np.abs(g.astype(np.int16) - g0).mean())
    if n % a.tiap == 0:
        t = cv2.resize(img, (320, 180)); cv2.putText(t, str(n), (5, 20), 0, 0.6, (0, 0, 255), 2); kecil.append(t)
    last = img; n += 1
c.close()
cv2.imwrite(f"{a.out}/{s}_f0000.png", f0); cv2.imwrite(f"{a.out}/{s}_fakhir.png", last)
while len(kecil) % 4: kecil.append(np.zeros_like(kecil[0]))
cv2.imwrite(f"{a.out}/{s}_lembar.png", np.vstack([np.hstack(kecil[k:k+4]) for k in range(0, len(kecil), 4)]))
b = np.array(beda); print(f"{s}: frame={n} ukuran={f0.shape[1]}x{f0.shape[0]}x{f0.shape[2]} "
      f"kecerahan_f0={terang[0]:.2f} rata={np.mean(terang):.2f} beda_maks={b.max():.2f}@{b.argmax()} "
      f"beda_median={np.median(b):.2f}")
