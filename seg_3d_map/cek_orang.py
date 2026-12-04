#!/usr/bin/env python3
"""Periksa orang di SEMUA frame satu rekaman (SVO dibaca BERURUTAN dari frame 0).
   python cek_orang.py --svo ~/ta/data_L01-L12/L07/L07_terang/L07_terang.svo2 --out ~/ta/data_L01-L12/L07/cek
Per frame:
  - perubahan gambar terhadap frame 0: rata-rata |beda| abu-abu seluruh gambar dan bagian kiri (meja komputer,
    x 0-300, y 60-480); orang yang masuk menaikkan angka ini walau detektor gagal;
  - YOLO yolov8n-seg COCO kelas orang (conf 0,15, CPU) pada gambar yang DICERAHKAN bila gelap
    (rata-rata abu-abu < 80: CLAHE pada kanal L + gamma 0,5).
Simpan frame 0, 600, terakhir (<sesi>_f0000.png, _f0600.png, _fakhir.png), frame dengan perubahan terbesar,
dan frame pertama yang ada deteksi orang (bila ada). CSV per frame: orang_<sesi>.csv. Ringkasan dicetak."""
import argparse, csv, os
import numpy as np, cv2
import pyzed.sl as sl
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--svo", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--conf", type=float, default=0.15)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
sesi = os.path.splitext(os.path.basename(a.svo))[0]
model = YOLO(os.path.expanduser("~/ta/yolov8n-seg.pt"))
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
lut = np.array([((i / 255.0) ** 0.5) * 255 for i in range(256)], np.uint8)


def cerahkan(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB); lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.LUT(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), lut)


i = sl.InitParameters(); i.set_from_svo_file(a.svo)
i.depth_mode = sl.DEPTH_MODE.NONE; i.svo_real_time_mode = False
c = sl.Camera(); assert c.open(i) == sl.ERROR_CODE.SUCCESS
m = sl.Mat(); n = 0; ref = None; rows = []; maks = (-1, None, None); pertama = None; last = None
while c.grab() == sl.ERROR_CODE.SUCCESS:
    c.retrieve_image(m, sl.VIEW.LEFT); im = m.get_data()[:, :, :3].copy(); pos = c.get_svo_position()
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if ref is None: ref = g
    d = np.abs(g - ref); bs, bk = float(d.mean()), float(d[60:480, 0:300].mean())
    gelap = g.mean() < 80
    r = model.predict(cerahkan(im) if gelap else im, classes=[0], conf=a.conf, device="cpu", verbose=False)[0]
    cf = [round(float(x), 2) for x in r.boxes.conf]
    rows.append(dict(frame=pos, beda_seluruh=round(bs, 2), beda_kiri=round(bk, 2), dicerahkan=gelap,
                     orang=len(cf), conf=" ".join(map(str, cf))))
    if n == 0: cv2.imwrite(f"{a.out}/{sesi}_f0000.png", im)
    if n == 600: cv2.imwrite(f"{a.out}/{sesi}_f0600.png", im)
    if bk > maks[0]: maks = (bk, pos, im)
    if cf and pertama is None:
        pertama = pos; cv2.imwrite(f"{a.out}/{sesi}_orang_pertama_f{pos:04d}.png", im)
    last = im; n += 1
c.close()
cv2.imwrite(f"{a.out}/{sesi}_fakhir.png", last)
cv2.imwrite(f"{a.out}/{sesi}_beda_kiri_maks_f{maks[1]:04d}.png", maks[2])
with open(f"{a.out}/orang_{sesi}.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
bk = np.array([r["beda_kiri"] for r in rows]); bs = np.array([r["beda_seluruh"] for r in rows])
fo = [r["frame"] for r in rows if r["orang"]]
print(f"{sesi}: frame dibaca {n}, dicerahkan {sum(r['dicerahkan'] for r in rows)} frame, "
      f"frame berdeteksi orang {len(fo)} {('(frame ' + str(fo[0]) + '-' + str(fo[-1]) + ')') if fo else ''}, "
      f"beda kiri maks {bk.max():.2f} (frame {maks[1]}), beda seluruh maks {bs.max():.2f}, frame beda kiri > 3: {int((bk > 3).sum())}")
