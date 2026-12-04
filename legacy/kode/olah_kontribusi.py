#!/usr/bin/env python3
"""
olah_kontribusi.py -- Olah foto kiriman teman (satu subfolder per teman) menjadi sesi siap dilabeli.
Per teman: buang foto buram dan hampir kembar, perbaiki orientasi (EXIF), kecilkan sisi panjang ke 1280 px,
simpan ulang sebagai JPG tanpa EXIF (tanpa data lokasi/kamera), dan beri nama berkode sesi:  s11_0001.jpg, ...

Struktur masukan (hasil unduh folder Drive, tiap teman satu subfolder):
  kontribusi_mentah/
     Andi/  foto1.jpg ...
     Budi/  ...
Pemakaian:
  python3 olah_kontribusi.py --src ~/ta/kontribusi_mentah --out ~/ta/kontribusi_siap --mulai 11
Keluaran: <out>/s11/, <out>/s12/, ... dan pemetaan_sesi.csv (kode sesi <-> nama folder teman; SIMPAN, jangan dibagikan).
Foto berformat HEIC tidak terbaca; minta teman mengirim ulang sebagai JPG (atau ubah dulu di HP).
"""
import argparse, csv, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilih_foto as PF

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def kecilkan(im, sisi=1280):
    import cv2
    s = sisi / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im


def olah_folder(src, dst, kode, beda=6.0, buram=40.0, maks=None):
    import cv2
    files = sorted(f for f in os.listdir(src) if os.path.splitext(f)[1].lower() in IMG)
    heic = [f for f in os.listdir(src) if os.path.splitext(f)[1].lower() in (".heic", ".heif")]
    terpilih, dibuang = PF.pilih(files, lambda f: cv2.imread(os.path.join(src, f)), beda, buram, maks)
    os.makedirs(dst, exist_ok=True)
    for i, f in enumerate(terpilih, 1):
        im = kecilkan(cv2.imread(os.path.join(src, f)))
        cv2.imwrite(os.path.join(dst, f"{kode}_{i:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    sebab = {}
    for v in dibuang.values():
        sebab[v] = sebab.get(v, 0) + 1
    return {"mentah": len(files), "masuk": len(terpilih), "buram": sebab.get("buram", 0),
            "kembar": sebab.get("hampir kembar", 0), "tak_terbaca": sebab.get("tidak terbaca", 0), "heic": len(heic)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mulai", type=int, default=11, help="nomor sesi pertama (11 -> s11, s12, ...)")
    ap.add_argument("--beda", type=float, default=6.0)
    ap.add_argument("--buram", type=float, default=40.0)
    ap.add_argument("--maks", type=int, default=None)
    a = ap.parse_args(argv)
    src, out = os.path.expanduser(a.src), os.path.expanduser(a.out)
    teman = sorted(d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d)))
    rows = []
    for n, d in enumerate(teman):
        kode = f"s{a.mulai + n}"
        r = olah_folder(os.path.join(src, d), os.path.join(out, kode), kode, a.beda, a.buram, a.maks)
        rows.append({"kode_sesi": kode, "folder_teman": d, **r})
        print(f"{kode} <- {d}: mentah={r['mentah']} masuk={r['masuk']} buram={r['buram']} kembar={r['kembar']}"
              + (f"  PERINGATAN {r['heic']} file HEIC tidak terbaca" if r["heic"] else ""))
    with open(os.path.join(out, "pemetaan_sesi.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["kode_sesi", "folder_teman", "mentah", "masuk", "buram", "kembar", "tak_terbaca", "heic"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nTotal foto masuk: {sum(r['masuk'] for r in rows)}  | pemetaan: {os.path.join(out, 'pemetaan_sesi.csv')}")
    return rows


if __name__ == "__main__":
    main()
