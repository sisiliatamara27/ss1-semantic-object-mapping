#!/usr/bin/env python3
"""Galat jarak dan galat posisi dari banyak frame berurutan (proposal pers. 3.13 dan 3.14).

  e_d = | d_hat - d |                     (3.13)  d_hat = jarak kamera->titik dari depth ZED
  e_p = sqrt((x_hat-x)^2 + (y_hat-y)^2)   (3.14)  posisi pada bidang lantai, koordinat global

d (jarak acuan) = || q_manual - posisi_kamera ||, dengan q_manual = (x, y, 0) dan
posisi_kamera = t dari kalibrasi.json (kamera belum diukur dengan meteran, jadi d bergantung
pada kalibrasi). Orientasi (e_theta) belum dihitung karena belum ada acuan orientasi.

Contoh (klik sekali pada frame pertama, piksel dipakai untuk semua frame):
  python analisis_galat.py --svo ~/ta/scan_20261111/s04/s04.svo2 --kal kalibrasi.json \
      --frame 60 --frames 30 --manual boneka=1.6,2.4 piring=3.6,3.3 tuperware=3.6,1.2 V1=1.2,1.8 V2=3.9,2.7
Tanpa klik: tambahkan --piksel. Piksel V1/V2/K* diambil dari kalibrasi.json, piksel benda dari
CSV validasi_<sesi>_*.csv terbaru di folder sesi.
"""
import argparse, csv, datetime, glob, json, os
import numpy as np

NAMA_K = ["K1", "K2", "K3", "K4", "K5", "V1", "V2"]
BATAS = 0.15


def xyz_di(xyz, u, v, r=4):
    patch = xyz[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].reshape(-1, 3)
    patch = patch[np.isfinite(patch).all(1)]
    if len(patch) < 5:
        return None
    return np.median(patch, 0)


def piksel_otomatis(nama, kal, svo):
    folder = os.path.dirname(os.path.abspath(svo))
    sesi = os.path.basename(folder)
    csvs = sorted(glob.glob(os.path.join(folder, f"validasi_{sesi}_*.csv")))
    dari_csv = {}
    if csvs:
        with open(csvs[-1], encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                dari_csv[r["benda"]] = (int(r["px_u"]), int(r["px_v"]))
    hasil, sumber = [], []
    for n in nama:
        if n in NAMA_K:
            hasil.append(tuple(kal["piksel"][NAMA_K.index(n)])); sumber.append("kalibrasi.json")
        elif n in dari_csv:
            hasil.append(dari_csv[n]); sumber.append(os.path.basename(csvs[-1]))
        else:
            raise SystemExit(f"Piksel untuk '{n}' tidak ditemukan. Jalankan tanpa --piksel lalu klik.")
    return hasil, sumber


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svo", required=True)
    ap.add_argument("--kal", required=True)
    ap.add_argument("--frame", type=int, default=60)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--manual", nargs="+", required=True, help="nama=x,y (z dianggap 0, titik di lantai)")
    ap.add_argument("--piksel", action="store_true", help="pakai piksel tersimpan, tanpa klik")
    a = ap.parse_args()

    import pyzed.sl as sl
    kal = json.load(open(a.kal))
    R = np.array(kal["R"]); t = np.array(kal["t"])
    man = {}
    for s in a.manual:
        n, xy = s.split("=")
        man[n] = np.array([float(c) for c in xy.split(",")] + [0.0])
    nama = list(man)

    init = sl.InitParameters()
    init.set_from_svo_file(os.path.expanduser(a.svo))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    cam = sl.Camera()
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"Gagal buka SVO: {err}")
    # Baca BERURUTAN dari frame 0 (seek/set_svo_position pada SVO H.264 tidak tepat, dicek 17 Nov 2026)
    from kalibrasi_validasi import maju_ke
    if cam.grab() != sl.ERROR_CODE.SUCCESS or cam.get_svo_position() != 0:
        raise SystemExit("Gagal baca frame 0")
    ts0 = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
    maju_ke(cam, a.frame)   # frame a.frame sudah di-grab
    img, pc = sl.Mat(), sl.Mat()

    if a.piksel:
        px, sumber = piksel_otomatis(nama, kal, a.svo)
    else:
        cam.retrieve_image(img, sl.VIEW.LEFT)
        from kalibrasi_validasi import klik_titik
        px = klik_titik(img.get_data()[:, :, :3].copy(), nama)
        sumber = ["klik"] * len(nama)

    now = datetime.datetime.now()
    sesi = os.path.basename(os.path.dirname(os.path.abspath(a.svo)))
    rows = []
    for k in range(a.frames):
        if k > 0 and cam.grab() != sl.ERROR_CODE.SUCCESS:
            print(f"Frame ke-{k} gagal dibaca, berhenti."); break
        fr = cam.get_svo_position()  # indeks frame yang baru di-grab
        ts = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        cam.retrieve_measure(pc, sl.MEASURE.XYZ)
        xyz = pc.get_data()[:, :, :3]
        for n, (u, v), sb in zip(nama, px, sumber):
            p = xyz_di(xyz, u, v)
            row = dict(tanggal_proses=now.strftime("%Y-%m-%d"), jam_proses=now.strftime("%H:%M:%S"),
                       sesi=sesi, file_svo=os.path.basename(a.svo), frame=fr,
                       detik_dari_awal=round((ts - ts0) / 1e9, 3), titik=n,
                       peran="kalibrasi" if n in NAMA_K[:5] else "independen",
                       px_u=u, px_v=v, sumber_piksel=sb, manual_x=man[n][0], manual_y=man[n][1])
            if p is None:
                row.update(depth_valid=False); rows.append(row); continue
            g = R @ p + t
            d_hat = float(np.linalg.norm(p)); d = float(np.linalg.norm(man[n] - t))
            row.update(depth_valid=True, sistem_x=round(float(g[0]), 4), sistem_y=round(float(g[1]), 4),
                       sistem_z=round(float(g[2]), 4), selisih_x=round(float(g[0] - man[n][0]), 4),
                       selisih_y=round(float(g[1] - man[n][1]), 4),
                       jarak_sistem_m=round(d_hat, 4), jarak_acuan_m=round(d, 4),
                       e_d_m=round(abs(d_hat - d), 4),
                       e_p_m=round(float(np.hypot(g[0] - man[n][0], g[1] - man[n][1])), 4))
            rows.append(row)
    cam.close()
    if not rows:
        raise SystemExit("Tidak ada data.")

    stamp = now.strftime("%Y%m%d_%H%M%S")
    folder = os.path.dirname(os.path.abspath(a.svo))
    kolom = []
    for r in rows:
        for c in r:
            if c not in kolom: kolom.append(c)
    p1 = os.path.join(folder, f"galat_{sesi}_{stamp}_perframe.csv")
    with open(p1, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=kolom); w.writeheader(); w.writerows(rows)

    ring = []
    print(f"\n{'titik':10s} n  valid  rata_x  rata_y  sd_xy   MAE_ep  RMSE_ep  MAE_ed  RMSE_ed  %ep<=15  %ed<=15")
    for n in nama + ["SEMUA_INDEPENDEN"]:
        if n == "SEMUA_INDEPENDEN":
            sel = [r for r in rows if r["peran"] == "independen" and r["depth_valid"]]
            ntot = sum(r["peran"] == "independen" for r in rows)
        else:
            sel = [r for r in rows if r["titik"] == n and r["depth_valid"]]
            ntot = sum(r["titik"] == n for r in rows)
        if not sel: continue
        ep = np.array([r["e_p_m"] for r in sel]); ed = np.array([r["e_d_m"] for r in sel])
        sx = np.array([r["sistem_x"] for r in sel]); sy = np.array([r["sistem_y"] for r in sel])
        rr = dict(sesi=sesi, titik=n, n_frame=ntot, n_valid=len(sel),
                  rata_sistem_x=round(float(sx.mean()), 4), rata_sistem_y=round(float(sy.mean()), 4),
                  sd_sistem_x=round(float(sx.std(ddof=1)) if len(sx) > 1 else 0.0, 4),
                  sd_sistem_y=round(float(sy.std(ddof=1)) if len(sy) > 1 else 0.0, 4),
                  rata_selisih_x=round(float(np.mean([r["selisih_x"] for r in sel])), 4),
                  rata_selisih_y=round(float(np.mean([r["selisih_y"] for r in sel])), 4),
                  MAE_ep_m=round(float(ep.mean()), 4), RMSE_ep_m=round(float(np.sqrt((ep**2).mean())), 4),
                  maks_ep_m=round(float(ep.max()), 4),
                  MAE_ed_m=round(float(ed.mean()), 4), RMSE_ed_m=round(float(np.sqrt((ed**2).mean())), 4),
                  maks_ed_m=round(float(ed.max()), 4),
                  persen_ep_le_15cm=round(100 * float((ep <= BATAS).mean()), 1),
                  persen_ed_le_15cm=round(100 * float((ed <= BATAS).mean()), 1),
                  jarak_acuan_m=sel[0]["jarak_acuan_m"] if n != "SEMUA_INDEPENDEN" else "")
        if n == "SEMUA_INDEPENDEN":
            rr.update(rata_sistem_x="", rata_sistem_y="", sd_sistem_x="", sd_sistem_y="")
        ring.append(rr)
        if n == "SEMUA_INDEPENDEN":
            print(f"{n:10s} {ntot:2d} {len(sel):5d}  {'-':>6s}  {'-':>6s}  {'-':>6s}  {rr['MAE_ep_m']:.3f}   {rr['RMSE_ep_m']:.3f}    "
                  f"{rr['MAE_ed_m']:.3f}   {rr['RMSE_ed_m']:.3f}    {rr['persen_ep_le_15cm']:5.1f}    {rr['persen_ed_le_15cm']:5.1f}")
            continue
        print(f"{n:10s} {ntot:2d} {len(sel):5d}  {rr['rata_sistem_x']:6.3f}  {rr['rata_sistem_y']:6.3f}  "
              f"{max(rr['sd_sistem_x'], rr['sd_sistem_y']):.4f}  {rr['MAE_ep_m']:.3f}   {rr['RMSE_ep_m']:.3f}    "
              f"{rr['MAE_ed_m']:.3f}   {rr['RMSE_ed_m']:.3f}    {rr['persen_ep_le_15cm']:5.1f}    {rr['persen_ed_le_15cm']:5.1f}")
    p2 = os.path.join(folder, f"galat_{sesi}_{stamp}_ringkasan.csv")
    with open(p2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(ring[0].keys())); w.writeheader(); w.writerows(ring)
    print("\nCSV per frame :", p1)
    print("CSV ringkasan :", p2)
    print("Sumber piksel :", dict(zip(nama, sumber)))


if __name__ == "__main__":
    main()
