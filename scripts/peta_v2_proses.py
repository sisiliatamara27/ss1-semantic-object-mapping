#!/usr/bin/env python3
"""Peta v2, tahap 1 (OFFLINE dari SVO): deteksi (sama dengan v1) + titik mask per deteksi + okupansi 3 keadaan (ray casting).

Parameter tetap: hasil/peta_semantik_v2_20261120/parameter_v2.json (ditulis sebelum dijalankan). Data mentah hanya dibaca.
Keluaran di hasil/peta_semantik_v2_20261120/<sesi>/:
  deteksi.csv          satu baris per deteksi per frame (kolom sama dengan v1 + det_id)
  titik_deteksi.npz    titik ruangan (maks 300/deteksi, float16) + offset per det_id
  okupansi_logodds.npy log-odds akhir (108 x 72, indeks [ix, iy])
  okupansi_hitung.npz  jumlah frame terisi / kosong per sel, voxel terisi 5 cm (jumlah frame)
  waktu.csv            ms per frame (baca, inferensi, proyeksi, okupansi, total)

  source ~/ta/venv_gpu/bin/activate
  python scripts/peta_v2_proses.py --sesi S04 --svo scan_20261117/S04/S04.svo2
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

TA = Path(__file__).resolve().parent.parent
OUT = TA / "hasil" / "peta_semantik_v2_20261120"
P1 = json.load(open(TA / "hasil" / "peta_semantik_20261120" / "parameter_ditetapkan.json"))
P2 = json.load(open(OUT / "parameter_v2.json"))
A = P2["A_okupansi"]
STATIS = set(P1["kelas_statis"])
SEL = A["sel_m"]
NX, NY = A["grid"]
HMIN, HMAX = A["h_min_m"], A["h_max_m"]
L_OCC, L_FREE, L_LIM = 0.85, -0.40, 4.0
FR_OKU = 10           # setiap 10 frame
PX = 4                # setiap 4 piksel
LANGKAH = 0.025       # langkah sampel sinar (m)
JEDA = 0.05           # berhenti 0.05 m sebelum titik
MAKS_TITIK = 300
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def okupansi_frame(G, cam):
    """G: titik ruangan (n,3) finite. Kembalikan (mask_terisi, mask_kosong) bool (NX, NY) untuk satu frame."""
    occ = np.zeros((NX, NY), bool)
    free = np.zeros((NX, NY), bool)
    z = G[:, 2]
    band = (z >= HMIN) & (z <= HMAX)
    ix = np.floor(G[:, 0] / SEL).astype(int); iy = np.floor(G[:, 1] / SEL).astype(int)
    din = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    occ[ix[band & din], iy[band & din]] = True
    lantai = (z < HMIN) & din
    free[ix[lantai], iy[lantai]] = True
    # sinar: bagian dengan z di [HMIN, HMAX], berhenti JEDA sebelum titik. Hanya titik dengan z <= HMAX (lainnya tak lewat pita).
    sel = z <= HMAX
    Q = G[sel]
    d = Q - cam
    L = np.linalg.norm(d, axis=1)
    dz = d[:, 2]
    # parameter s in [0,1] sepanjang sinar; z(s) = cam_z + s*dz (dz < 0 karena kamera di atas)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_in = np.clip((HMAX - cam[2]) / dz, 0, 1)            # masuk pita (z turun melewati HMAX)
        s_out = np.clip((HMIN - cam[2]) / dz, 0, 1)           # keluar pita (z melewati HMIN)
    s_end = np.minimum(s_out, 1 - JEDA / np.maximum(L, 1e-6))
    ok = (dz < 0) & (s_end > s_in)
    Q, d, L, s_in, s_end = Q[ok], d[ok], L[ok], s_in[ok], s_end[ok]
    seg = (s_end - s_in) * L
    nmax = int(np.ceil(seg.max() / LANGKAH)) + 1 if len(seg) else 0
    for k0 in range(0, nmax, 40):                          # potong agar memori kecil
        ks = np.arange(k0, min(nmax, k0 + 40)) * LANGKAH    # jarak dari titik masuk (m)
        ss = s_in[:, None] + ks[None, :] / L[:, None]
        valid = ss <= s_end[:, None]
        if not valid.any():
            break
        px = cam[0] + ss * d[:, 0:1]; py = cam[1] + ss * d[:, 1:2]
        jx = np.floor(px[valid] / SEL).astype(int); jy = np.floor(py[valid] / SEL).astype(int)
        dd = (jx >= 0) & (jx < NX) & (jy >= 0) & (jy < NY)
        free[jx[dd], jy[dd]] = True
    free &= ~occ
    return occ, free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sesi", required=True)
    ap.add_argument("--svo", required=True)
    ap.add_argument("--kal", default=str(TA / "seg_3d_map" / "kalibrasi_20261117.json"))
    ap.add_argument("--maks", type=int, default=0, help="0 = semua frame (uji cepat saja)")
    ap.add_argument("--out", default="", help="folder keluaran lain (uji)")
    a = ap.parse_args()

    import pyzed.sl as sl
    import torch
    from ultralytics import YOLO

    kal = json.load(open(a.kal))
    R, t = np.array(kal["R"]), np.array(kal["t"])
    model = YOLO(str(TA / P1["model"]))
    names = model.names
    od = Path(a.out) if a.out else OUT / a.sesi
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

    logodds = np.zeros((NX, NY), np.float32)
    n_occ = np.zeros((NX, NY), np.int32); n_free = np.zeros((NX, NY), np.int32)
    vox = {}
    titik, offset = [], [0]
    fd = open(od / "deteksi.csv", "w", newline="")
    wd = csv.writer(fd)
    wd.writerow(["det_id", "sesi", "frame", "instance", "kelas_id", "kelas", "statis", "confidence", "x", "y", "z", "d_hat_m",
                 "titik_valid", "titik_mask", "rasio_kedalaman_valid", "erosi_dipakai", "ukuran_x", "ukuran_y", "ukuran_z"])
    ft = open(od / "waktu.csv", "w", newline="")
    wt = csv.writer(ft)
    wt.writerow(["frame", "baca_zed_ms", "inferensi_ms", "proyeksi_ms", "okupansi_ms", "total_ms", "n_instance"])
    fr, det_id, n_oku = 0, 0, 0
    while True:
        t0 = time.perf_counter()
        if cam.grab() != sl.ERROR_CODE.SUCCESS:
            break
        cam.retrieve_image(img_m, sl.VIEW.LEFT)
        cam.retrieve_measure(xyz_m, sl.MEASURE.XYZ)
        bgr = np.ascontiguousarray(img_m.get_data()[:, :, :3])
        xyz = xyz_m.get_data()[:, :, :3]
        t1 = time.perf_counter()
        r = model.predict(bgr, conf=P1["conf"], iou=P1["iou"], imgsz=P1["imgsz"], retina_masks=P1["retina_masks"],
                          max_det=P1["max_det"], device=0, verbose=False)[0]
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
        else:
            masks, cls, confs = np.zeros((0,) + bgr.shape[:2], bool), np.zeros(0, int), np.zeros(0)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        rows = []
        for i, (m, c, cf) in enumerate(zip(masks, cls, confs)):
            me = cv2.erode(m.astype(np.uint8), KER, iterations=1).astype(bool)
            pts = xyz[me]; pts = pts[np.isfinite(pts).all(1)]
            erosi = True
            if len(pts) < 20:
                pts = xyz[m]; pts = pts[np.isfinite(pts).all(1)]; erosi = False
            n_mask = int((me if erosi else m).sum())
            if len(pts) == 0:
                continue                                    # tanpa titik: tidak bisa diposisikan (v1 juga tidak memakainya)
            pc = np.median(pts, 0)
            g = R @ pc + t
            sub = pts[::max(1, len(pts) // 5000)]
            G = sub @ R.T + t
            lo, hi = np.percentile(G, [5, 95], 0)
            idx = np.linspace(0, len(pts) - 1, min(MAKS_TITIK, len(pts))).astype(int)
            titik.append((pts[idx] @ R.T + t).astype(np.float16))
            offset.append(offset[-1] + len(idx))
            rows.append([det_id, a.sesi, fr, i, c, names[c], int(names[c] in STATIS), round(float(cf), 4),
                         round(g[0], 4), round(g[1], 4), round(g[2], 4), round(float(np.linalg.norm(pc)), 4),
                         len(pts), n_mask, round(len(pts) / max(1, n_mask), 4), int(erosi),
                         round(hi[0] - lo[0], 3), round(hi[1] - lo[1], 3), round(hi[2] - lo[2], 3)])
            det_id += 1
        wd.writerows(rows)
        t3 = time.perf_counter()
        if fr % FR_OKU == 0:
            q = xyz[::PX, ::PX].reshape(-1, 3)
            q = q[np.isfinite(q).all(1)]
            Gq = q @ R.T + t
            occ, free = okupansi_frame(Gq, t)
            n_occ += occ; n_free += free
            logodds += L_OCC * occ + L_FREE * free
            np.clip(logodds, -L_LIM, L_LIM, out=logodds)
            b = (Gq[:, 2] >= HMIN) & (Gq[:, 2] <= HMAX)
            kv = np.unique(np.floor(Gq[b] / SEL).astype(np.int32), axis=0)
            for k in map(tuple, kv):
                vox[k] = vox.get(k, 0) + 1
            n_oku += 1
        t4 = time.perf_counter()
        wt.writerow([fr] + [round(1000 * x, 2) for x in (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)] + [len(cls)])
        fr += 1
        if fr % 100 == 0:
            print(f"{a.sesi}: frame {fr}/{n_svo}", flush=True)
        if a.maks and fr >= a.maks:
            break
    cam.close(); fd.close(); ft.close()
    np.savez_compressed(od / "titik_deteksi.npz", titik=np.concatenate(titik) if titik else np.zeros((0, 3), np.float16),
                        offset=np.array(offset, np.int64))
    np.save(od / "okupansi_logodds.npy", logodds)
    kv = np.array(list(vox.keys()), np.int32).reshape(-1, 3)
    np.savez_compressed(od / "okupansi_hitung.npz", n_terisi=n_occ, n_kosong=n_free, n_frame_okupansi=n_oku,
                        vox_kunci=kv, vox_jumlah=np.array(list(vox.values()), np.int32))
    json.dump({"sesi": a.sesi, "svo": a.svo, "kalibrasi": str(Path(a.kal).resolve().relative_to(TA)), "n_frame_diproses": fr,
               "n_frame_svo": n_svo, "n_frame_okupansi": n_oku, "n_deteksi": det_id, "kamera_t": t.tolist(),
               "kamera_arah": (R @ np.array([0, 0, 1.0])).tolist(), "selesai": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(od / "info.json", "w"), indent=1)
    print(f"selesai {a.sesi}: {fr} frame, {det_id} deteksi, {n_oku} frame okupansi")


if __name__ == "__main__":
    main()
