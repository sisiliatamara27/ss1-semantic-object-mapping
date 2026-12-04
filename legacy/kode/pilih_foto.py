#!/usr/bin/env python3
"""
pilih_foto.py -- Saring foto mentah satu sesi: buang yang buram dan yang hampir kembar, lalu beri nama berkode sesi
(s02_0001.jpg, dst.) sesuai syarat siapkan_dataset.py.

  python pilih_foto.py --src C:\\ta\\mentah_kos --out C:\\ta\\foto_s02 --sesi s02

  --beda   ambang perbedaan dengan foto terakhir yang dipertahankan (0-255, bawaan 6). Naikkan bila masih terlalu banyak
           foto mirip, turunkan bila terlalu sedikit yang tersisa.
  --buram  ambang ketajaman (varians Laplacian, bawaan 40). Foto di bawahnya dianggap buram.
  --maks   batas jumlah foto yang disimpan (bawaan tanpa batas).
Keluaran: folder --out + laporan_pilih.txt (berapa dibuang karena apa). Foto asli tidak diubah.
"""
import argparse, os, re, shutil, sys
import numpy as np

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def kecil(img):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.resize(g, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def ketajaman(img):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def pilih(daftar, baca, beda=6.0, buram=40.0, maks=None):
    """daftar: nama file terurut. baca(nama)->gambar BGR. Mengembalikan (terpilih, alasan_dibuang{nama: alasan})."""
    terpilih, dibuang, last = [], {}, None
    for f in daftar:
        im = baca(f)
        if im is None:
            dibuang[f] = "tidak terbaca"
            continue
        if ketajaman(im) < buram:
            dibuang[f] = "buram"
            continue
        k = kecil(im)
        if last is not None and float(np.abs(k - last).mean()) < beda:
            dibuang[f] = "hampir kembar"
            continue
        terpilih.append(f)
        last = k
        if maks and len(terpilih) >= maks:
            break
    return terpilih, dibuang


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sesi", required=True, help="kode sesi baru, mis. s02 (jangan memakai kode yang sudah dipakai)")
    ap.add_argument("--beda", type=float, default=6.0)
    ap.add_argument("--buram", type=float, default=40.0)
    ap.add_argument("--maks", type=int, default=None)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"s\d+", a.sesi.lower()):
        raise SystemExit("--sesi harus berbentuk s02, s03, dst.")
    import cv2
    files = sorted(f for f in os.listdir(a.src) if os.path.splitext(f)[1].lower() in IMG)
    terpilih, dibuang = pilih(files, lambda f: cv2.imread(os.path.join(a.src, f)), a.beda, a.buram, a.maks)
    os.makedirs(a.out, exist_ok=True)
    for i, f in enumerate(terpilih, 1):
        shutil.copy2(os.path.join(a.src, f), os.path.join(a.out, f"{a.sesi.lower()}_{i:04d}{os.path.splitext(f)[1].lower()}"))
    sebab = {}
    for v in dibuang.values():
        sebab[v] = sebab.get(v, 0) + 1
    L = [f"foto mentah={len(files)}  dipertahankan={len(terpilih)}  dibuang={len(dibuang)} {sebab}",
         "Bila dipertahankan < 40: turunkan --beda (mis. 3). Bila > 300: naikkan (mis. 10) atau pakai --maks."]
    open(os.path.join(a.out, "laporan_pilih.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
