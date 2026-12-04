#!/usr/bin/env python3
"""Kalibrasi kamera ke koordinat ruangan (Kabsch) dan validasi posisi benda.

1) KALIBRASI dari s01 (klik 7 titik berurutan: K1 K2 K3 K4 K5 V1 V2)
   python kalibrasi_validasi.py kalibrasi --svo ~/ta/scan_20261111/s01/s01.svo2 --z45 0.90
   Untuk K4/K5 klik STIKER PINK di puncak botol. --z45 = tinggi stiker hasil ukuranmu (m).
2) VALIDASI dari s04 (klik titik sentuh benda di lantai, urut sesuai --manual)
   python kalibrasi_validasi.py validasi --svo ~/ta/scan_20261111/s04/s04.svo2 \
       --kal kalibrasi.json --manual boneka=1.6,2.4 piring=3.6,3.3 tuperware=3.6,1.2
Tombol: klik kiri = tandai | U = batal titik terakhir | ENTER = selesai | Q = keluar
"""
import argparse, json, sys, csv, os, datetime
import numpy as np

NAMA_K = ["K1", "K2", "K3", "K4", "K5", "V1", "V2"]

def maju_ke(cam, target):
    """Grab berurutan sampai frame yang terakhir di-grab = target. Tanpa seek."""
    import pyzed.sl as sl
    while cam.get_svo_position() < target:
        if cam.grab() != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"Gagal membaca berurutan sampai frame {target}")
    if cam.get_svo_position() != target:
        raise SystemExit(f"Posisi {cam.get_svo_position()} != target {target}")

def kabsch(P, Q):
    """Cari R,t sehingga Q ~= R P + t. P,Q: N x 3."""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = cq - R @ cp
    return R, t

def ambil_frame_dan_xyz(svo, frame):
    import pyzed.sl as sl
    init = sl.InitParameters()
    init.set_from_svo_file(svo)
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    cam = sl.Camera()
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"Gagal buka SVO: {err}")
    # Baca BERURUTAN dari frame 0 (seek/set_svo_position pada SVO H.264 tidak tepat, dicek 17 Nov 2026)
    if cam.grab() != sl.ERROR_CODE.SUCCESS or cam.get_svo_position() != 0:
        raise SystemExit("Gagal baca frame 0")
    ts0 = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
    maju_ke(cam, frame)
    ts = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
    off = (ts - ts0) / 1e9
    info = dict(frame=frame,
                waktu_rekam_utc=datetime.datetime.fromtimestamp(ts/1e9, datetime.timezone.utc).isoformat(timespec="seconds"),
                detik_dari_awal=round(off, 2),
                menit_dari_awal="%02d:%02d" % (off // 60, off % 60))
    img, pc = sl.Mat(), sl.Mat()
    cam.retrieve_image(img, sl.VIEW.LEFT)
    cam.retrieve_measure(pc, sl.MEASURE.XYZ)
    bgr = img.get_data()[:, :, :3].copy()
    xyz = pc.get_data()[:, :, :3].copy()
    cam.close()
    return bgr, xyz, info

def xyz_di(xyz, u, v, r=4):
    patch = xyz[max(v-r, 0):v+r+1, max(u-r, 0):u+r+1].reshape(-1, 3)
    patch = patch[np.isfinite(patch).all(1)]
    if len(patch) < 5:
        return None
    return np.median(patch, 0)

def klik_titik(bgr, nama):
    import cv2
    h, w = bgr.shape[:2]
    sk = 1280 / w
    pts = []
    win = "Klik titik"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 1280, int(h*sk))
    def cb(ev, x, y, fl, pr):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(nama):
            pts.append((int(x/sk), int(y/sk)))
    cv2.setMouseCallback(win, cb)
    while True:
        v = cv2.resize(bgr, (1280, int(h*sk)))
        for i, (px, py) in enumerate(pts):
            cv2.circle(v, (int(px*sk), int(py*sk)), 6, (0, 255, 255), 2)
            cv2.putText(v, nama[i], (int(px*sk)+8, int(py*sk)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        s = f"Klik: {nama[len(pts)]}" if len(pts) < len(nama) else "Semua titik terisi. ENTER = selesai"
        cv2.putText(v, s + "   (U=batal, Q=keluar)", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow(win, v)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("u"), ord("U")) and pts: pts.pop()
        elif k in (ord("q"), 27): raise SystemExit("Dibatalkan")
        elif k == 13 and len(pts) == len(nama): break
    cv2.destroyAllWindows()
    return pts

def tulis_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("CSV disimpan:", path)

def kepala(svo, info, jenis):
    now = datetime.datetime.now()
    return dict(tanggal_proses=now.strftime("%Y-%m-%d"), jam_proses=now.strftime("%H:%M:%S"),
                sesi=os.path.basename(os.path.dirname(os.path.abspath(svo))),
                file_svo=os.path.basename(svo), jenis=jenis, **info), now.strftime("%Y%m%d_%H%M%S")

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    k = sp.add_parser("kalibrasi"); k.add_argument("--svo", required=True)
    k.add_argument("--frame", type=int, default=60); k.add_argument("--z45", type=float, default=0.90)
    k.add_argument("--out", default="kalibrasi.json")
    v = sp.add_parser("validasi"); v.add_argument("--svo", required=True)
    v.add_argument("--kal", required=True); v.add_argument("--frame", type=int, default=60)
    v.add_argument("--manual", nargs="+", required=True, help="nama=x,y ...")
    a = ap.parse_args()

    if a.cmd == "kalibrasi":
        G = np.array([[0, 0, 0], [5.4, 0, 0], [5.2, 2.7, 0],
                      [2.4, 1.8, a.z45], [2.4, 0, a.z45],
                      [1.2, 1.8, 0], [3.9, 2.7, 0]], float)
        bgr, xyz, info = ambil_frame_dan_xyz(a.svo, a.frame)
        px = klik_titik(bgr, NAMA_K)
        P, ok = [], []
        for n, (u, vv) in zip(NAMA_K, px):
            p = xyz_di(xyz, u, vv)
            if p is None: print(f"{n}: depth tidak valid, ulangi / klik ulang"); ok.append(False); P.append([0,0,0])
            else: ok.append(True); P.append(p)
        P = np.array(P); ok = np.array(ok)
        idx = np.where(ok[:5])[0]
        if len(idx) < 4: raise SystemExit("Titik K valid kurang dari 4. Ulangi.")
        R, t = kabsch(P[idx], G[idx])
        pred = (R @ P.T).T + t
        err = np.linalg.norm(pred - G, axis=1)
        print("\nTitik   hasil(x;y;z)           target(x;y;z)        galat(m)")
        for i, n in enumerate(NAMA_K):
            tag = "(validasi)" if i >= 5 else "(kalibrasi)"
            if ok[i]: print(f"{n}  {pred[i].round(3)}  {G[i]}  {err[i]:.3f} {tag}")
        rmse = float(np.sqrt(np.mean(err[idx]**2)))
        print(f"\nRMSE kalibrasi K = {rmse:.3f} m")
        if ok[5:].any(): print(f"Galat validasi V = {[round(float(e),3) for e,o in zip(err[5:],ok[5:]) if o]} m")
        kp, stamp = kepala(a.svo, info, "kalibrasi")
        rows = []
        for i, n in enumerate(NAMA_K):
            rows.append(dict(**kp, titik=n, peran="kalibrasi" if i < 5 else "validasi",
                px_u=px[i][0], px_v=px[i][1], depth_valid=bool(ok[i]),
                hasil_x=round(float(pred[i][0]), 4), hasil_y=round(float(pred[i][1]), 4), hasil_z=round(float(pred[i][2]), 4),
                target_x=G[i][0], target_y=G[i][1], target_z=G[i][2],
                galat_m=round(float(err[i]), 4), rmse_kalibrasi_m=round(rmse, 4), z45_m=a.z45))
        tulis_csv(os.path.join(os.path.dirname(os.path.abspath(a.svo)), f"kalibrasi_{kp['sesi']}_{stamp}.csv"), rows)
        json.dump(dict(R=R.tolist(), t=t.tolist(), rmse=rmse, z45=a.z45,
                       galat={n: float(e) for n, e in zip(NAMA_K, err)}, piksel=px), open(a.out, "w"), indent=2)
        print("Disimpan:", a.out)
    else:
        cal = json.load(open(a.kal)); R = np.array(cal["R"]); t = np.array(cal["t"])
        man = {}
        for s in a.manual:
            n, xy = s.split("="); man[n] = [float(c) for c in xy.split(",")]
        nama = list(man)
        bgr, xyz, info = ambil_frame_dan_xyz(a.svo, a.frame)
        px = klik_titik(bgr, nama)
        print("\nBenda        sistem(x;y)     manual(x;y)    galat(m)")
        gal = []; rows = []
        kp, stamp = kepala(a.svo, info, "validasi")
        for n, (u, vv) in zip(nama, px):
            p = xyz_di(xyz, u, vv)
            if p is None: print(f"{n}: depth tidak valid"); continue
            g = R @ p + t
            e = float(np.hypot(g[0]-man[n][0], g[1]-man[n][1])); gal.append(e)
            rows.append(dict(**kp, benda=n, px_u=px[nama.index(n)][0], px_v=px[nama.index(n)][1],
                sistem_x=round(float(g[0]), 4), sistem_y=round(float(g[1]), 4),
                manual_x=man[n][0], manual_y=man[n][1],
                galat_x=round(float(g[0]-man[n][0]), 4), galat_y=round(float(g[1]-man[n][1]), 4), galat_xy_m=round(e, 4)))
            print(f"{n:12s} ({g[0]:.2f}; {g[1]:.2f})   ({man[n][0]}; {man[n][1]})   {e:.3f}")
        if rows:
            tulis_csv(os.path.join(os.path.dirname(os.path.abspath(a.svo)), f"validasi_{kp['sesi']}_{stamp}.csv"), rows)
        if gal: print(f"\nGalat rata-rata = {np.mean(gal):.3f} m, maks = {np.max(gal):.3f} m")

if __name__ == "__main__":
    main()
