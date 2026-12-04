#!/usr/bin/env python3
"""ambil_frame_label.py -- ambil frame kiri dengan indeks tertentu dari SVO2, dibaca BERURUTAN (tanpa set_svo_position).
  python ambil_frame_label.py --svo A.svo2 B.svo2 ... --frame 600 --out ~/ta/data_L01-L12/label_frame
Keluaran: <out>/<cahaya>/<sesi>_f0600.png (cahaya = terang/redup dari nama sesi) + <out>/ambil_frame.csv (ditambah)."""
import argparse, csv, os, datetime
import pyzed.sl as sl, cv2

ap = argparse.ArgumentParser()
ap.add_argument("--svo", nargs="+", required=True)
ap.add_argument("--frame", type=int, default=600)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
log = os.path.join(a.out, "ambil_frame.csv"); baru = not os.path.exists(log)
with open(log, "a", newline="") as fh:
    w = csv.writer(fh)
    if baru: w.writerow(["sesi", "cahaya", "frame", "file_png", "svo", "ukuran_wxh", "kecerahan", "waktu"])
    for svo in a.svo:
        sesi = os.path.basename(svo).rsplit(".", 1)[0]
        cahaya = "redup" if sesi.endswith("_redup") else "terang" if sesi.endswith("_terang") else "lain"
        dst = os.path.join(a.out, cahaya, f"{sesi}_f{a.frame:04d}.png")
        if os.path.exists(dst):
            print("sudah ada, dilewati:", dst); continue
        ip = sl.InitParameters(); ip.set_from_svo_file(svo); ip.svo_real_time_mode = False
        ip.depth_mode = sl.DEPTH_MODE.NONE
        cam = sl.Camera(); assert cam.open(ip) == sl.ERROR_CODE.SUCCESS, svo
        img = sl.Mat(); i = -1
        while i < a.frame:
            if cam.grab() != sl.ERROR_CODE.SUCCESS: break
            i += 1
        assert i == a.frame, f"{svo}: hanya {i+1} frame"
        cam.retrieve_image(img, sl.VIEW.LEFT)
        bgr = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR); cam.close()
        os.makedirs(os.path.dirname(dst), exist_ok=True); cv2.imwrite(dst, bgr)
        k = round(float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean()), 2)
        w.writerow([sesi, cahaya, a.frame, dst, svo, f"{bgr.shape[1]}x{bgr.shape[0]}", k, datetime.datetime.now().isoformat(timespec="seconds")])
        print(sesi, a.frame, bgr.shape, k)
