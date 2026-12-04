#!/usr/bin/env python3
"""Tampilan langsung kamera ZED 2 di lajur lambat (USB 2, 480M) TANPA ZED SDK.

  python lihat_usb2.py                    # VGA
  python lihat_usb2.py --w 2560 --h 720   # HD720 (lebih tajam, FPS lebih rendah)

Tombol:  D = deteksi model bantu hidup/mati   B = tampil kiri saja / kiri+kanan
         S = simpan gambar ke ~/ta/hasil      Q atau ESC = keluar
"""
import argparse, os, time
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--w", type=int, default=1344)
ap.add_argument("--h", type=int, default=376)
ap.add_argument("--model", default=os.path.expanduser("~/ta/best.pt"))
ap.add_argument("--conf", type=float, default=0.15)
ap.add_argument("--out", default=os.path.expanduser("~/ta/hasil"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

c = cv2.VideoCapture(0, cv2.CAP_V4L2)
c.set(cv2.CAP_PROP_FRAME_WIDTH, a.w); c.set(cv2.CAP_PROP_FRAME_HEIGHT, a.h)
if not c.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka. Cek: ls /dev/video*  dan tutup ZED Explorer.")

WIN = "ZED 2 lewat USB 2 (tanpa SDK)"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1280, 720)
model = None; deteksi = False; kiri_saja = True
fps = 0.0; t_prev = time.time(); gagal = 0; n_simpan = 0

while True:
    ok, f = c.read()
    if not ok:
        gagal += 1
        if gagal > 50:
            print("Gambar berhenti masuk. Sambungan kamera mungkin putus."); break
        continue
    gagal = 0
    now = time.time(); dt = now - t_prev; t_prev = now
    if dt > 0: fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

    H, W = f.shape[:2]
    kiri = f[:, : W // 2]
    v = kiri.copy() if kiri_saja else f.copy()
    ket = ""
    if deteksi:
        if model is None:
            from ultralytics import YOLO
            model = YOLO(a.model)
        r = model.predict(kiri, conf=a.conf, device="cpu", verbose=False)[0]
        hasil = r.plot()
        if kiri_saja: v = hasil
        else: v[:, : W // 2] = hasil
        ket = f" | deteksi: {len(r.boxes)} (model bantu)"
    cv2.putText(v, f"{W}x{H}  kiri {kiri.shape[1]}x{kiri.shape[0]}  {fps:.1f} fps{ket}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(v, "D=deteksi  B=kiri/keduanya  S=simpan  Q=keluar",
                (8, v.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imshow(WIN, v)
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("q"), 27): break
    elif k in (ord("d"), ord("D")): deteksi = not deteksi
    elif k in (ord("b"), ord("B")): kiri_saja = not kiri_saja
    elif k in (ord("s"), ord("S")):
        n_simpan += 1
        p = os.path.join(a.out, f"lihat_usb2_{time.strftime('%H%M%S')}_{n_simpan}.png")
        cv2.imwrite(p, v); print("Tersimpan:", p)

c.release(); cv2.destroyAllWindows()
