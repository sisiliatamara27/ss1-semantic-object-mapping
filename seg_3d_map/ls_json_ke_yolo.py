#!/usr/bin/env python3
"""
ls_json_ke_yolo.py -- Ubah export JSON Label Studio (poligon) menjadi label YOLO-seg yang benar, tanpa bergantung
pada export "YOLO" bawaan (yang pada beberapa versi mengubah poligon menjadi KOTAK), dan beri kode sesi
(s01_, s02_, ...) pada nama foto dengan mencocokkan isi file ke folder foto per sesi.

Cara pakai (Label Studio: Export -> JSON, bukan JSON-MIN; simpan mis. ~/Downloads/project-3.json):
  python3 ls_json_ke_yolo.py --json ~/Downloads/project-3.json --images "~/Downloads/YOLO OBJEK/images" \\
      --out ~/ta/export_seg --sesi s01=~/TA_SS1 s02=~/TA_SS2 s03=~/TA_SS3

  --images  folder berisi foto yang diunggah ke Label Studio (mis. images/ dari export YOLO, atau folder asli)
  --sesi    pasangan KODE=FOLDER foto asli tiap sesi; foto dicocokkan lewat isi file (MD5), jadi nama boleh sama
            di beberapa folder. Tanpa --sesi, semua foto diberi kode --sesi-default (bawaan s01).
Keluaran <out>/: images/, labels/, classes.txt (urutan = kelas_aktif.py), laporan_konversi.txt
Aturan: ID kelas diambil dari NAMA label, bukan dari urutan di classes.txt export.
"""
import argparse, hashlib, os, shutil, sys, urllib.parse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def nama_dari_ref(ref):
    """data.image Label Studio -> nama berkas (tangani /data/upload/3/xxx.jpg dan /data/local-files/?d=folder/xxx.jpg)."""
    ref = urllib.parse.unquote(ref)
    if "?d=" in ref:
        ref = ref.split("?d=", 1)[1]
    return os.path.basename(ref.split("?")[0])


def cari_berkas(folder, nama):
    p = os.path.join(folder, nama)
    if os.path.exists(p):
        return p
    for f in os.listdir(folder):                   # Label Studio menambah awalan acak: abc123-foto_0001.jpg
        if f.endswith("-" + nama) or nama.endswith("-" + f) or f.endswith(nama):
            return os.path.join(folder, f)
    return None


def baris_dari_hasil(r):
    """satu item result Label Studio -> (nama_kelas, [x1,y1,...] 0..1, jenis) atau None."""
    v = r.get("value", {})
    if "polygonlabels" in v and v.get("points"):
        pts = [c for p in v["points"] for c in (p[0] / 100.0, p[1] / 100.0)]
        return v["polygonlabels"][0], pts, "poligon"
    if "rectanglelabels" in v:
        x, y, w, h = v["x"] / 100.0, v["y"] / 100.0, v["width"] / 100.0, v["height"] / 100.0
        return v["rectanglelabels"][0], [x, y, x + w, y, x + w, y + h, x, y + h], "kotak"
    return None


def pilih_anotasi(task):
    ann = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return ann[-1] if ann else None                 # anotasi terbaru


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sesi", nargs="*", default=[], help="KODE=FOLDER ...")
    ap.add_argument("--sesi-default", default="s01")
    a = ap.parse_args(argv)
    import json
    tasks = json.load(open(os.path.expanduser(a.json), encoding="utf-8"))
    imgdir = os.path.expanduser(a.images)
    peta = {}
    for s in a.sesi:
        kode, folder = s.split("=", 1)
        folder = os.path.expanduser(folder)
        for f in sorted(os.listdir(folder)):
            if os.path.splitext(f)[1].lower() in IMG:
                peta.setdefault(md5(os.path.join(folder, f)), (kode.lower(), f))
    out = os.path.expanduser(a.out)
    for d in ("images", "labels"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    n_ok = n_belum = n_tanpa_berkas = n_tanpa_sesi = 0
    jenis, obj, tdk_dikenal, nama_dipakai = Counter(), Counter(), Counter(), set()
    sesi_hitung = Counter()
    for t in tasks:
        ann = pilih_anotasi(t)
        if ann is None:
            n_belum += 1
            continue
        nama = nama_dari_ref(t["data"]["image"])
        src = cari_berkas(imgdir, nama)
        if src is None:
            n_tanpa_berkas += 1
            continue
        kode, asli = peta.get(md5(src), (None, None))
        if kode is None:
            kode = a.sesi_default.lower()
            asli = nama
            if a.sesi:
                n_tanpa_sesi += 1
        stem, ext = os.path.splitext(asli)
        baru = f"{kode}_{stem}"
        while baru in nama_dipakai:
            baru += "x"
        nama_dipakai.add(baru)
        baris = []
        for r in ann.get("result", []):
            h = baris_dari_hasil(r)
            if h is None:
                continue
            nm, pts, jn = h
            if nm not in K.ID_OF:
                tdk_dikenal[nm] += 1
                continue
            jenis[jn] += 1
            obj[nm] += 1
            baris.append(f"{K.ID_OF[nm]} " + " ".join(f"{min(max(c, 0.0), 1.0):.6f}" for c in pts))
        shutil.copy2(src, os.path.join(out, "images", baru + ext.lower()))
        open(os.path.join(out, "labels", baru + ".txt"), "w").write("\n".join(baris) + ("\n" if baris else ""))
        sesi_hitung[kode] += 1
        n_ok += 1
    open(os.path.join(out, "classes.txt"), "w").write("\n".join(K.NAMES) + "\n")
    L = ["LAPORAN KONVERSI", f"foto dikonversi={n_ok}  belum dilabeli (dilewati)={n_belum}  berkas foto tidak ditemukan={n_tanpa_berkas}"
         f"  tidak cocok ke folder sesi={n_tanpa_sesi}",
         "foto per sesi: " + ", ".join(f"{k}={v}" for k, v in sorted(sesi_hitung.items())),
         f"objek: poligon={jenis['poligon']} kotak={jenis['kotak']}"]
    if jenis["kotak"]:
        L.append("PERINGATAN: ada objek berupa KOTAK; di data latih diubah jadi poligon persegi (mask kasar). Labeli ulang dengan Polygon bila perlu mask rapat.")
    if tdk_dikenal:
        L.append("PERINGATAN nama kelas tidak dikenal (dilewati): " + ", ".join(f"{k}={v}" for k, v in tdk_dikenal.items()))
    L += ["", f"{'id':>3} {'kelas':<14}{'objek':>7}"] + [f"{i:>3} {n:<14}{obj[n]:>7}" for i, n in enumerate(K.NAMES)]
    open(os.path.join(out, "laporan_konversi.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
