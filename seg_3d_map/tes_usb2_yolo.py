#!/usr/bin/env python3
"""Tes kamera ZED 2 di lajur lambat (USB 2, 480M) TANPA ZED SDK.
Membaca kamera sebagai kamera USB biasa, mengukur FPS, lalu menjalankan model bantu
pada gambar kiri. Tidak ada depth, jadi tidak ada posisi dan tidak ada peta.

  python tes_usb2_yolo.py                 # VGA   (2 x 672 x 376)
  python tes_usb2_yolo.py --w 2560 --h 720   # HD720 (2 x 1280 x 720)
"""
import argparse, os, time
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--w", type=int, default=1344)
ap.add_argument("--h", type=int, default=376)
ap.add_argument("--n", type=int, default=30, help="jumlah frame untuk mengukur FPS")
ap.add_argument("--model", default=os.path.expanduser("~/ta/best.pt"))
ap.add_argument("--conf", type=float, default=0.15)
ap.add_argument("--out", default=os.path.expanduser("~/ta/hasil"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

c = cv2.VideoCapture(0, cv2.CAP_V4L2)
c.set(cv2.CAP_PROP_FRAME_WIDTH, a.w); c.set(cv2.CAP_PROP_FRAME_HEIGHT, a.h)
if not c.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka. Cek: ls /dev/video*  dan tutup ZED Explorer.")

f = None
for _ in range(40):                      # pemanasan, biar kecerahan menyesuaikan
    ok, x = c.read()
    if ok: f = x
if f is None:
    c.release(); raise SystemExit("Tidak ada gambar yang masuk pada ukuran ini.")

t0 = time.time(); got = 0
for _ in range(a.n):
    ok, x = c.read()
    if ok: f = x; got += 1
dt = time.time() - t0
c.release()

H, W = f.shape[:2]
kiri = f[:, : W // 2]
print(f"Ukuran diminta : {a.w} x {a.h}")
print(f"Ukuran didapat : {W} x {H}  (gambar kiri {kiri.shape[1]} x {kiri.shape[0]})")
print(f"FPS            : {got/dt:.1f}  ({got} frame dalam {dt:.1f} detik)")
print(f"Kecerahan rata : {kiri.mean():.1f} (0-255)")
tag = f"{W}x{H}"
cv2.imwrite(os.path.join(a.out, f"tes_usb2_kiri_{tag}.png"), kiri)

try:
    from ultralytics import YOLO
    r = YOLO(a.model).predict(kiri, conf=a.conf, device="cpu", verbose=False)[0]
    nama = [r.names[int(k)] for k in r.boxes.cls.tolist()]
    skor = [round(s, 2) for s in r.boxes.conf.tolist()]
    print(f"Deteksi (model bantu, conf>={a.conf}): {len(nama)}")
    for n, s in zip(nama, skor): print(f"  {n}: {s}")
    p = os.path.join(a.out, f"tes_usb2_deteksi_{tag}.png")
    cv2.imwrite(p, r.plot()); print("Gambar deteksi:", p)
except Exception as e:
    print("Deteksi dilewati:", e)
