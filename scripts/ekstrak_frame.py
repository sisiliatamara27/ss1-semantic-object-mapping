#!/usr/bin/env python3
"""Ekstrak frame tertajam per jendela waktu dari rekaman ZED (.svo/.svo2) atau video biasa.

- Frame dibaca BERURUTAN (seek SVO H.264 tidak tepat).
- Jendela k = [k*jarak, (k+1)*jarak) detik dari timestamp frame pertama.
  Di tiap jendela dipilih frame dengan variance of Laplacian tertinggi.
  Jendela terakhir yang tidak penuh (< setengah jendela) dilewati.
- Disimpan PNG (lossless) resolusi penuh: <sesi>_t<detik>.png, detik = awal jendela.
- Folder keluaran tidak pernah ditimpa: bila sudah ada, dipakai akhiran _2, _3, ...
- Juga ditulis: frames_asli/daftar_frame.csv dan contact_sheet.png.

Contoh:
  source ~/ta/venv_ta/bin/activate
  python ~/ta/scripts/ekstrak_frame.py --video ~/ta/data_L01-L12/L13/L13d_terang/L13d_terang.svo2 --sesi L13d_terang --jarak 2
"""
import argparse, csv, os, sys
import cv2
import numpy as np


def baca_frame(path):
    """Generator (indeks, waktu_detik_relatif, gambar_BGR)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".svo", ".svo2"):
        import pyzed.sl as sl
        z = sl.Camera()
        ip = sl.InitParameters()
        ip.set_from_svo_file(path)
        ip.depth_mode = sl.DEPTH_MODE.NONE
        ip.svo_real_time_mode = False
        e = z.open(ip)
        if e != sl.ERROR_CODE.SUCCESS:
            sys.exit(f"Gagal membuka SVO: {e}")
        rt, mat, t0, i = sl.RuntimeParameters(), sl.Mat(), None, 0
        while z.grab(rt) == sl.ERROR_CODE.SUCCESS:
            ts = z.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds()
            t0 = ts if t0 is None else t0
            z.retrieve_image(mat, sl.VIEW.LEFT)
            yield i, (ts - t0) / 1000.0, cv2.cvtColor(mat.get_data(), cv2.COLOR_BGRA2BGR)
            i += 1
        z.close()
    else:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit("Gagal membuka video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield i, i / fps, img
            i += 1
        cap.release()


def folder_baru(dasar):
    if not os.path.exists(dasar):
        return dasar
    n = 2
    while os.path.exists(f"{dasar}_{n}"):
        n += 1
    return f"{dasar}_{n}"


def contact_sheet(daftar, out, kolom=5, lebar=320):
    kotak = []
    for path, label in daftar:
        img = cv2.imread(path)
        h = int(img.shape[0] * lebar / img.shape[1])
        kecil = cv2.resize(img, (lebar, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(kecil, (0, 0), (lebar, 22), (0, 0, 0), -1)
        cv2.putText(kecil, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        kotak.append(kecil)
    h = kotak[0].shape[0]
    while len(kotak) % kolom:
        kotak.append(np.full((h, lebar, 3), 255, np.uint8))
    baris = [cv2.hconcat(kotak[i:i + kolom]) for i in range(0, len(kotak), kolom)]
    cv2.imwrite(out, cv2.vconcat(baris))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--sesi", required=True)
    ap.add_argument("--jarak", type=float, default=2.0, help="panjang jendela (detik)")
    ap.add_argument("--akar", default=os.path.expanduser("~/ta/lingkungan_nyata"))
    a = ap.parse_args()

    sesi_dir = folder_baru(os.path.join(a.akar, a.sesi))
    out_dir = os.path.join(sesi_dir, "frames_asli")
    os.makedirs(out_dir)

    terbaik = {}  # jendela -> (skor, idx, t, img)
    jumlah = {}
    n_total, t_akhir = 0, 0.0
    for idx, t, img in baca_frame(os.path.expanduser(a.video)):
        n_total, t_akhir = idx + 1, t
        k = int(t // a.jarak)
        jumlah[k] = jumlah.get(k, 0) + 1
        skor = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if k not in terbaik or skor > terbaik[k][0]:
            terbaik[k] = (skor, idx, t, img.copy())

    fps_nyata = (n_total - 1) / t_akhir if t_akhir > 0 else 0
    per_jendela = a.jarak * fps_nyata
    baris, daftar, dilewati = [], [], []
    for k in sorted(terbaik):
        if jumlah[k] < 0.5 * per_jendela:
            dilewati.append((k, jumlah[k]))
            continue
        skor, idx, t, img = terbaik[k]
        detik = int(round(k * a.jarak))
        nama = f"{a.sesi}_t{detik:03d}.png"
        p = os.path.join(out_dir, nama)
        cv2.imwrite(p, img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        baris.append([nama, k * a.jarak, (k + 1) * a.jarak, idx, f"{t:.3f}", f"{skor:.2f}", jumlah[k]])
        daftar.append((p, f"t{detik:03d}  f{idx}  L={skor:.0f}"))

    with open(os.path.join(out_dir, "daftar_frame.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "jendela_mulai_s", "jendela_akhir_s", "indeks_frame", "waktu_s", "var_laplacian", "frame_di_jendela"])
        w.writerows(baris)
    contact_sheet(daftar, os.path.join(sesi_dir, "contact_sheet.png"))

    print(f"video: {a.video}")
    print(f"frame dibaca: {n_total}, durasi {t_akhir:.2f} dtk, fps nyata {fps_nyata:.2f}")
    print(f"frame disimpan: {len(baris)} -> {out_dir}")
    if dilewati:
        print("jendela tidak penuh dilewati:", ", ".join(f"jendela {k} ({n} frame)" for k, n in dilewati))
    print(f"contact sheet: {os.path.join(sesi_dir, 'contact_sheet.png')}")
    vals = [float(b[5]) for b in baris]
    print(f"var Laplacian terpilih: min {min(vals):.1f}, maks {max(vals):.1f}")


if __name__ == "__main__":
    main()
