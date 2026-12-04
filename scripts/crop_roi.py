#!/usr/bin/env python3
"""Crop semua frame satu sesi ke ruang uji (bounding box dari 4 titik sudut).

Isi gambar TIDAK diubah: hanya dipotong. Opsi --mask mengisi piksel di luar poligon dengan putih
(nama berakhiran _mask.png). frames_asli/ tidak pernah ditulis.

Cara memilih 4 titik:
  a) klik di jendela (butuh layar): klik kiri = tambah titik, u = batal titik terakhir,
     Enter/s = simpan (harus 4 titik), q/Esc = keluar tanpa simpan.
  b) tanpa layar: --titik "x1,y1 x2,y2 x3,y3 x4,y4"
  c) pakai roi.json yang sudah ada: --pakai-roi

Contoh:
  source ~/ta/venv_ta/bin/activate
  python ~/ta/scripts/crop_roi.py --sesi-dir ~/ta/lingkungan_nyata/L13d_terang --frame L13d_terang_t020.png
  python ~/ta/scripts/crop_roi.py --sesi-dir ~/ta/lingkungan_nyata/L13d_terang --titik "10,20 30,40 50,60 70,80"
  python ~/ta/scripts/crop_roi.py --sesi-dir ~/ta/lingkungan_nyata/L13d_terang --pakai-roi --mask
"""
import argparse, glob, json, os, sys
from datetime import datetime
import cv2
import numpy as np


def klik_titik(img, judul):
    titik = []
    skala = min(1.0, 1500 / img.shape[1])

    def gambar():
        v = img.copy()
        for i, (x, y) in enumerate(titik):
            cv2.circle(v, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(v, str(i + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if i > 0:
                cv2.line(v, titik[i - 1], (x, y), (0, 255, 255), 2)
        if len(titik) == 4:
            cv2.line(v, titik[3], titik[0], (0, 255, 255), 2)
            xs, ys = zip(*titik)
            cv2.rectangle(v, (min(xs), min(ys)), (max(xs), max(ys)), (0, 255, 0), 1)
        cv2.putText(v, f"{len(titik)}/4 titik | u=batal  Enter=simpan  q=keluar", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(v, f"{len(titik)}/4 titik | u=batal  Enter=simpan  q=keluar", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(judul, cv2.resize(v, None, fx=skala, fy=skala) if skala < 1 else v)

    def mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(titik) < 4:
            titik.append((int(round(x / skala)), int(round(y / skala))))
            gambar()

    cv2.namedWindow(judul, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(judul, mouse)
    gambar()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == ord("u") and titik:
            titik.pop(); gambar()
        elif k in (13, 10, ord("s")) and len(titik) == 4:
            break
        elif k in (ord("q"), 27):
            cv2.destroyAllWindows(); sys.exit("Keluar tanpa menyimpan.")
    cv2.destroyAllWindows()
    return titik


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sesi-dir", required=True, help="mis. ~/ta/lingkungan_nyata/L13d_terang")
    ap.add_argument("--frame", help="nama file di frames_asli/ untuk diklik (bawaan: frame pertama)")
    ap.add_argument("--titik", help='"x1,y1 x2,y2 x3,y3 x4,y4" (tanpa layar)')
    ap.add_argument("--pakai-roi", action="store_true", help="pakai roi.json yang sudah ada")
    ap.add_argument("--mask", action="store_true", help="isi luar poligon dengan putih (_mask.png)")
    ap.add_argument("--sisi", nargs="+", choices=["kiri", "kanan", "atas", "bawah"],
                    default=["kiri", "kanan", "atas", "bawah"],
                    help="sisi bbox yang dipotong; sisi lain dibiarkan sampai tepi gambar (mis. --sisi kiri)")
    ap.add_argument("--catatan", default="")
    a = ap.parse_args()

    sesi_dir = os.path.expanduser(a.sesi_dir).rstrip("/")
    asli = os.path.join(sesi_dir, "frames_asli")
    files = sorted(glob.glob(os.path.join(asli, "*.png")))
    if not files:
        sys.exit(f"Tidak ada PNG di {asli}")
    sesi = os.path.basename(sesi_dir)
    roi_path = os.path.join(sesi_dir, "roi.json")
    acuan = os.path.join(asli, a.frame) if a.frame else files[0]
    img0 = cv2.imread(acuan)
    H, W = img0.shape[:2]

    if a.pakai_roi:
        roi = json.load(open(roi_path))
        titik = [tuple(p) for p in roi["titik"]]
    else:
        if a.titik:
            titik = [tuple(int(round(float(v))) for v in p.split(",")) for p in a.titik.split()]
            if len(titik) != 4:
                sys.exit("--titik harus berisi tepat 4 titik")
            cara = "argumen --titik"
        else:
            if not os.environ.get("DISPLAY"):
                sys.exit("Tidak ada layar (DISPLAY kosong). Pakai --titik \"x1,y1 x2,y2 x3,y3 x4,y4\".")
            titik = klik_titik(img0, f"Klik 4 sudut ruang uji - {sesi}")
            cara = "klik mouse"
        for x, y in titik:
            if not (0 <= x < W and 0 <= y < H):
                sys.exit(f"Titik ({x},{y}) di luar gambar {W}x{H}")
        if os.path.exists(roi_path):  # jangan timpa: arsipkan roi lama
            cad = roi_path.replace(".json", f"_lama_{datetime.now():%Y%m%d_%H%M%S}.json")
            os.rename(roi_path, cad)
            print(f"roi.json lama disimpan sebagai {cad}")
        roi = {"sesi": sesi, "titik": [list(p) for p in titik], "ukuran_gambar": [W, H],
               "frame_acuan": os.path.basename(acuan), "cara": cara, "catatan": a.catatan,
               "dibuat": datetime.now().isoformat(timespec="seconds")}
    xs, ys = zip(*titik)
    x0, y0, x1, y1 = max(min(xs), 0), max(min(ys), 0), min(max(xs), W - 1), min(max(ys), H - 1)
    if "kiri" not in a.sisi: x0 = 0
    if "atas" not in a.sisi: y0 = 0
    if "kanan" not in a.sisi: x1 = W - 1
    if "bawah" not in a.sisi: y1 = H - 1
    roi["sisi_dipotong"] = a.sisi
    roi["bbox_xyxy"] = [x0, y0, x1, y1]
    roi["ukuran_crop"] = [x1 - x0 + 1, y1 - y0 + 1]
    json.dump(roi, open(roi_path, "w"), indent=2)

    out_dir = os.path.join(sesi_dir, "frames_crop")
    os.makedirs(out_dir, exist_ok=True)
    poli = np.array(titik, np.int32)
    akhiran = "_crop_mask.png" if a.mask else "_crop.png"
    n = 0
    for f in files:
        img = cv2.imread(f)
        if img.shape[:2] != (H, W):
            print(f"lewati {f}: ukuran beda"); continue
        if a.mask:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [poli], 255)
            img = img.copy()
            img[m == 0] = 255
        crop = img[y0:y1 + 1, x0:x1 + 1]
        cv2.imwrite(os.path.join(out_dir, os.path.basename(f)[:-4] + akhiran), crop,
                    [cv2.IMWRITE_PNG_COMPRESSION, 3])
        n += 1
    print(f"titik: {titik}")
    print(f"bbox (x0,y0,x1,y1): {roi['bbox_xyxy']}, ukuran crop {roi['ukuran_crop'][0]}x{roi['ukuran_crop'][1]}")
    print(f"{n} frame -> {out_dir} (akhiran {akhiran})")
    print(f"roi: {roi_path}")


if __name__ == "__main__":
    main()
