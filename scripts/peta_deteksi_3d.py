#!/usr/bin/env python3
"""Langkah 2: deteksi + mask (best.pt, PyTorch GPU) -> posisi 3D ruangan per instance, dari SVO (OFFLINE).

Parameter tetap di hasil/peta_semantik_20261120/parameter_ditetapkan.json (ditulis sebelum dijalankan).
Data mentah hanya dibaca. Keluaran per sesi di hasil/peta_semantik_20261120/<sesi>/:
  deteksi.csv        satu baris per instance per frame
  hitung_grid.npz    jumlah frame per sel 5 cm per kelas (titik mask), dan voxel 5 cm per kelas
  waktu.csv          ms per frame: baca ZED (grab+gambar+XYZ NEURAL), inferensi, proyeksi, pembaruan peta, total

  source ~/ta/venv_gpu/bin/activate
  python scripts/peta_deteksi_3d.py --sesi S04 --svo scan_20261117/S04/S04.svo2
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

TA = Path(__file__).resolve().parent.parent
OUT = TA / "hasil" / "peta_semantik_20261120"
P = json.load(open(OUT / "parameter_ditetapkan.json"))
STATIS = set(P["kelas_statis"])
SEL = P["ruang"]["sel_m"]
NX, NY = P["ruang"]["ukuran_grid"]
X0, X1 = P["ruang"]["x"]
Y0, Y1 = P["ruang"]["y"]
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
STEP = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sesi", required=True)
    ap.add_argument("--svo", required=True)
    ap.add_argument("--kal", default=str(TA / "seg_3d_map" / "kalibrasi_20261117.json"))
    ap.add_argument("--maks", type=int, default=0, help="0 = semua frame")
    a = ap.parse_args()

    import pyzed.sl as sl
    import torch
    from ultralytics import YOLO

    kal = json.load(open(a.kal))
    R, t = np.array(kal["R"]), np.array(kal["t"])
    model = YOLO(str(TA / P["model"]))
    names = model.names
    nc = len(names)
    od = OUT / a.sesi
    od.mkdir(parents=True, exist_ok=False)

    init = sl.InitParameters()
    init.set_from_svo_file(str(TA / a.svo))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS:
        raise SystemExit("gagal buka SVO")
    n_svo = cam.get_svo_number_of_frames()
    img_m, xyz_m = sl.Mat(), sl.Mat()

    grid = np.zeros((nc, NX, NY), np.int32)          # jumlah frame per sel per kelas (titik mask statis & dinamis)
    vox = {}                                          # (kelas, ix, iy, iz) -> jumlah frame
    fd = open(od / "deteksi.csv", "w", newline="")
    wd = csv.writer(fd)
    wd.writerow(["sesi", "frame", "instance", "kelas_id", "kelas", "statis", "confidence", "x", "y", "z", "d_hat_m",
                 "titik_valid", "titik_mask", "rasio_kedalaman_valid", "erosi_dipakai", "ukuran_x", "ukuran_y", "ukuran_z",
                 "u_pusat_momen", "v_pusat_momen"])
    ft = open(od / "waktu.csv", "w", newline="")
    wt = csv.writer(ft)
    wt.writerow(["frame", "baca_zed_ms", "inferensi_ms", "proyeksi_ms", "peta_ms", "total_ms", "n_instance"])

    fr = 0
    while True:
        t0 = time.perf_counter()
        if cam.grab() != sl.ERROR_CODE.SUCCESS:
            break
        cam.retrieve_image(img_m, sl.VIEW.LEFT)
        cam.retrieve_measure(xyz_m, sl.MEASURE.XYZ)
        bgr = np.ascontiguousarray(img_m.get_data()[:, :, :3])
        xyz = xyz_m.get_data()[:, :, :3]
        t1 = time.perf_counter()
        r = model.predict(bgr, conf=P["conf"], iou=P["iou"], imgsz=P["imgsz"], retina_masks=P["retina_masks"],
                          max_det=P["max_det"], device=0, verbose=False)[0]
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
        else:
            masks, cls, confs = np.zeros((0,) + bgr.shape[:2], bool), np.zeros(0, int), np.zeros(0)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        rows, upd = [], []
        for i, (m, c, cf) in enumerate(zip(masks, cls, confs)):
            mu8 = m.astype(np.uint8)
            me = cv2.erode(mu8, KER, iterations=1).astype(bool)
            pts = xyz[me]
            pts = pts[np.isfinite(pts).all(1)]
            erosi = True
            if len(pts) < 20:
                pts = xyz[m]; pts = pts[np.isfinite(pts).all(1)]; erosi = False
            n_mask = int((me if erosi else m).sum())
            if len(pts) == 0:
                rows.append([a.sesi, fr, i, c, names[c], int(names[c] in STATIS), round(float(cf), 4)] + [""] * 4 +
                            [0, n_mask, 0.0, int(erosi)] + [""] * 3 + ["", ""])
                continue
            pc = np.median(pts, 0)
            g = R @ pc + t
            sub = pts[::max(1, len(pts) // 5000)]          # ukuran saja: maks ~5000 titik (posisi tetap dari semua titik)
            G = sub @ R.T + t
            lo, hi = np.percentile(G, [5, 95], 0)
            mo = cv2.moments(mu8, binaryImage=True)
            us, vs = mo["m10"] / max(mo["m00"], 1), mo["m01"] / max(mo["m00"], 1)
            rows.append([a.sesi, fr, i, c, names[c], int(names[c] in STATIS), round(float(cf), 4),
                         round(g[0], 4), round(g[1], 4), round(g[2], 4), round(float(np.linalg.norm(pc)), 4),
                         len(pts), n_mask, round(len(pts) / max(1, n_mask), 4), int(erosi),
                         round(hi[0] - lo[0], 3), round(hi[1] - lo[1], 3), round(hi[2] - lo[2], 3),
                         int(us), int(vs)])
            # titik untuk peta (sampling tiap STEP piksel, dari mask tererosi bila dipakai)
            mm = (me if erosi else m)[::STEP, ::STEP]
            q = xyz[::STEP, ::STEP][mm]
            q = q[np.isfinite(q).all(1)]
            if len(q):
                upd.append((c, q @ R.T + t))
        t3 = time.perf_counter()
        for c, Gq in upd:
            ok = (Gq[:, 2] > -0.2) & (Gq[:, 2] < 2.5)
            Gq = Gq[ok]
            ix = np.floor(Gq[:, 0] / SEL).astype(int); iy = np.floor(Gq[:, 1] / SEL).astype(int); iz = np.floor(Gq[:, 2] / SEL).astype(int)
            din = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
            cel = np.unique(np.stack([ix[din], iy[din]], 1), axis=0)
            if len(cel):
                grid[c, cel[:, 0], cel[:, 1]] += 1
            for k in np.unique(np.stack([ix, iy, iz], 1), axis=0):
                key = (int(c), int(k[0]), int(k[1]), int(k[2]))
                vox[key] = vox.get(key, 0) + 1
        wd.writerows(rows)
        t4 = time.perf_counter()
        wt.writerow([fr] + [round(1000 * x, 2) for x in (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)] + [len(cls)])
        fr += 1
        if fr % 100 == 0:
            print(f"{a.sesi}: frame {fr}/{n_svo}", flush=True)
        if a.maks and fr >= a.maks:
            break
    cam.close()
    fd.close(); ft.close()
    kv = np.array(list(vox.keys()), np.int32).reshape(-1, 4)
    np.savez_compressed(od / "hitung_grid.npz", grid=grid, vox_kunci=kv, vox_jumlah=np.array(list(vox.values()), np.int32),
                        n_frame=fr, names=np.array([names[i] for i in range(nc)]))
    json.dump({"sesi": a.sesi, "svo": a.svo, "kalibrasi": str(Path(a.kal).relative_to(TA)), "n_frame_diproses": fr,
               "n_frame_svo": n_svo, "selesai": time.strftime("%Y-%m-%d %H:%M:%S")}, open(od / "info.json", "w"), indent=1)
    print(f"selesai {a.sesi}: {fr} frame")


if __name__ == "__main__":
    main()
