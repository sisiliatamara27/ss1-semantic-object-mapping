#!/usr/bin/env python3
"""Ambil satu frame kiri dari ZED 2 langsung (HD1080, tanpa depth) ke folder baru.
   python ambil_frame.py --out ~/ta/scan_20261115/live_HHMMSS --pemanasan 30"""
import argparse, datetime, json, os
import cv2, pyzed.sl as sl
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--pemanasan", type=int, default=30)
a = ap.parse_args(); out = os.path.expanduser(a.out)
if os.path.exists(out): raise SystemExit(f"{out} sudah ada, tidak ditimpa")
os.makedirs(out)
i = sl.InitParameters(); i.camera_resolution = sl.RESOLUTION.HD1080; i.camera_fps = 30; i.depth_mode = sl.DEPTH_MODE.NONE
c = sl.Camera(); e = c.open(i)
if e != sl.ERROR_CODE.SUCCESS: raise SystemExit(f"Gagal buka ZED: {e}")
m = sl.Mat()
for _ in range(a.pemanasan + 1): c.grab()
c.retrieve_image(m, sl.VIEW.LEFT); img = m.get_data()[:, :, :3].copy()
info = c.get_camera_information()
meta = dict(waktu=datetime.datetime.now().isoformat(timespec="seconds"), serial=info.serial_number,
            resolusi=[img.shape[1], img.shape[0]], pemanasan=a.pemanasan, sdk=sl.Camera.get_sdk_version())
c.close()
cv2.imwrite(os.path.join(out, "live_kiri.png"), img)
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1); print(meta)
