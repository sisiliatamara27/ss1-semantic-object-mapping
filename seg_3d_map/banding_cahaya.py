#!/usr/bin/env python3
"""Bandingkan beberapa sesi (mis. s04 lampu normal vs s05 redup) pada frame yang sama:
kecerahan rata-rata, persen depth valid, dan galat titik K/V (piksel tetap dari kalibrasi.json).

Kecerahan = rata-rata abu-abu (0-255) gambar kiri. Depth valid = piksel dengan XYZ terhingga.
Galat K/V: e_3d = |R p + t - acuan| (acuan K4/K5 z = z45 di kalibrasi.json, lainnya z = 0),
e_xy = galat pada bidang lantai. K = titik kalibrasi (bukan ukuran akurasi), V = titik independen.

  python banding_cahaya.py --kal kalibrasi.json --frame 60 --frames 30 --out ~/ta/hasil/x.csv \
      ~/ta/scan_20261111/s01/s01.svo2 ~/ta/scan_20261111/s04/s04.svo2 ~/ta/scan_20261111/s05/s05.svo2
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analisis_galat import xyz_di, NAMA_K

ACUAN_XY = {"K1": (0, 0), "K2": (5.4, 0), "K3": (5.2, 2.7), "K4": (2.4, 1.8), "K5": (2.4, 0),
            "V1": (1.2, 1.8), "V2": (3.9, 2.7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("svo", nargs="+")
    ap.add_argument("--kal", required=True)
    ap.add_argument("--frame", type=int, default=60)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--out", required=True, help="CSV ringkasan (CSV per frame ditulis di sebelahnya)")
    a = ap.parse_args()
    import cv2
    import pyzed.sl as sl
    kal = json.load(open(a.kal))
    R, t = np.array(kal["R"]), np.array(kal["t"])
    acuan = {n: np.array([x, y, kal["z45"] if n in ("K4", "K5") else 0.0]) for n, (x, y) in ACUAN_XY.items()}
    px = dict(zip(NAMA_K, [tuple(p) for p in kal["piksel"]]))

    per, ring = [], []
    for svo in a.svo:
        sesi = os.path.basename(os.path.dirname(os.path.abspath(svo)))
        init = sl.InitParameters()
        init.set_from_svo_file(os.path.expanduser(svo))
        init.svo_real_time_mode = False
        init.depth_mode = sl.DEPTH_MODE.NEURAL
        init.coordinate_units = sl.UNIT.METER
        cam = sl.Camera()
        if cam.open(init) != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"Gagal buka {svo}")
        cam.set_svo_position(a.frame)
        img, pc = sl.Mat(), sl.Mat()
        cer, val, gal = [], [], {n: [] for n in NAMA_K}
        for k in range(a.frames):
            if cam.grab() != sl.ERROR_CODE.SUCCESS:
                break
            fr = cam.get_svo_position()
            cam.retrieve_image(img, sl.VIEW.LEFT)
            cam.retrieve_measure(pc, sl.MEASURE.XYZ)
            gray = cv2.cvtColor(img.get_data()[:, :, :3], cv2.COLOR_BGR2GRAY)
            xyz = pc.get_data()[:, :, :3]
            c = float(gray.mean()); v = 100 * float(np.isfinite(xyz).all(2).mean())
            cer.append(c); val.append(v)
            row = dict(sesi=sesi, frame=fr, kecerahan=round(c, 2), persen_depth_valid=round(v, 2))
            for n in NAMA_K:
                p = xyz_di(xyz, *px[n])
                if p is None:
                    row[f"{n}_e3d"] = ""; row[f"{n}_exy"] = ""; continue
                g = R @ p + t
                e3, exy = float(np.linalg.norm(g - acuan[n])), float(np.hypot(*(g - acuan[n])[:2]))
                gal[n].append((e3, exy))
                row[f"{n}_e3d"] = round(e3, 4); row[f"{n}_exy"] = round(exy, 4)
            per.append(row)
        cam.close()
        r = dict(sesi=sesi, n_frame=len(cer), frame_awal=a.frame,
                 kecerahan_rata=round(float(np.mean(cer)), 2), kecerahan_sd=round(float(np.std(cer, ddof=1)), 2),
                 persen_depth_valid_rata=round(float(np.mean(val)), 2),
                 persen_depth_valid_sd=round(float(np.std(val, ddof=1)), 2))
        for n in NAMA_K:
            e = np.array(gal[n]) if gal[n] else np.zeros((0, 2))
            r[f"{n}_n_valid"] = len(e)
            r[f"{n}_MAE_e3d"] = round(float(e[:, 0].mean()), 4) if len(e) else ""
            r[f"{n}_MAE_exy"] = round(float(e[:, 1].mean()), 4) if len(e) else ""
            r[f"{n}_sd_e3d"] = round(float(e[:, 0].std(ddof=1)), 4) if len(e) > 1 else ""
        ek = np.array([x for n in NAMA_K[:5] for x in gal[n]])
        ev = np.array([x for n in NAMA_K[5:] for x in gal[n]])
        r["K_RMSE_e3d"] = round(float(np.sqrt((ek[:, 0] ** 2).mean())), 4) if len(ek) else ""
        r["V_MAE_e3d"] = round(float(ev[:, 0].mean()), 4) if len(ev) else ""
        r["V_MAE_exy"] = round(float(ev[:, 1].mean()), 4) if len(ev) else ""
        ring.append(r)
        print({k: r[k] for k in ("sesi", "n_frame", "kecerahan_rata", "persen_depth_valid_rata",
                                 "K_RMSE_e3d", "V_MAE_e3d", "V_MAE_exy")})

    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(ring[0].keys())); w.writeheader(); w.writerows(ring)
    p2 = out.replace(".csv", "_perframe.csv")
    with open(p2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0].keys())); w.writeheader(); w.writerows(per)
    print("CSV:", out, p2)


if __name__ == "__main__":
    main()
