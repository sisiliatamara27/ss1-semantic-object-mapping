#!/usr/bin/env python3
"""
siapkan_dataset.py -- Susun hasil export Label Studio (format YOLO) menjadi dataset siap training,
dibagi PER SESI FOTO (bukan acak) dan buat data.yaml + laporan jumlah objek per kelas.

Syarat nama file: awali dengan kode sesi, mis.  s01_0001.jpg  s02_0035.jpg
(Label Studio kadang menambah awalan acak: skrip ini mencari pola s<angka>_ di mana saja pada nama.)

Contoh:
  python siapkan_dataset.py --src C:\\ta\\export_ls --out C:\\ta\\dataset --val s05 --test s06
Sesi lain otomatis menjadi train.
"""
import argparse, os, re, shutil, sys
from collections import Counter, defaultdict

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def sesi_of(name):
    m = re.search(r"(s\d+)_", name.lower())
    return m.group(1) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder export YOLO Label Studio (berisi images/, labels/, classes.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", nargs="+", required=True, help="kode sesi untuk val, mis. s05")
    ap.add_argument("--test", nargs="+", default=[], help="kode sesi untuk test (disarankan)")
    a = ap.parse_args(argv)

    names = [l.strip() for l in open(os.path.join(a.src, "classes.txt"), encoding="utf-8") if l.strip()]
    imgs = [f for f in os.listdir(os.path.join(a.src, "images")) if os.path.splitext(f)[1].lower() in IMG]
    split_of = {}
    for s in a.val: split_of[s.lower()] = "val"
    for s in a.test: split_of[s.lower()] = "test"
    cnt_obj = {k: Counter() for k in ("train", "val", "test")}
    cnt_img = Counter(); tanpa_sesi, tanpa_label, box_saja, id_salah = [], [], [], []
    per_sesi = defaultdict(int)
    for f in imgs:
        s = sesi_of(f)
        if s is None: tanpa_sesi.append(f); continue
        sp = split_of.get(s, "train"); per_sesi[s] += 1
        lab = os.path.join(a.src, "labels", os.path.splitext(f)[0] + ".txt")
        lines = [l.split() for l in open(lab, encoding="utf-8")] if os.path.exists(lab) else None
        if lines is None: tanpa_label.append(f); lines = []
        lines = [p for p in lines if p]
        for p in lines:
            c = int(float(p[0]))
            if c >= len(names): id_salah.append(f); continue
            cnt_obj[sp][c] += 1
            if len(p) == 5: box_saja.append(f)
        for d in ("images", "labels"): os.makedirs(os.path.join(a.out, d, sp), exist_ok=True)
        shutil.copy2(os.path.join(a.src, "images", f), os.path.join(a.out, "images", sp, f))
        with open(os.path.join(a.out, "labels", sp, os.path.splitext(f)[0] + ".txt"), "w", encoding="utf-8") as w:
            w.write("\n".join(" ".join(p) for p in lines) + ("\n" if lines else ""))
        cnt_img[sp] += 1
    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8") as y:
        y.write(f"path: {os.path.abspath(a.out).replace(os.sep, '/')}\ntrain: images/train\nval: images/val\n")
        if cnt_img["test"]: y.write("test: images/test\n")
        y.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    L = ["LAPORAN DATASET", f"gambar: train={cnt_img['train']} val={cnt_img['val']} test={cnt_img['test']}",
         "sesi: " + ", ".join(f"{k}={v}->{split_of.get(k, 'train')}" for k, v in sorted(per_sesi.items())), "",
         f"{'id':>3} {'kelas':<16}{'train':>7}{'val':>6}{'test':>6}   catatan"]
    for i, n in enumerate(names):
        t, v, te = cnt_obj["train"][i], cnt_obj["val"][i], cnt_obj["test"][i]
        cat = "TIDAK ADA di train" if t == 0 else ("train < 50 objek: kurang" if t < 50 else ("tidak ada di val" if v == 0 else ""))
        L.append(f"{i:>3} {n:<16}{t:>7}{v:>6}{te:>6}   {cat}")
    if tanpa_sesi: L += ["", f"PERINGATAN {len(tanpa_sesi)} gambar tanpa kode sesi (dilewati): " + ", ".join(tanpa_sesi[:5])]
    if tanpa_label: L += ["", f"PERINGATAN {len(tanpa_label)} gambar tanpa file label (dianggap kosong; pastikan memang tidak ada objek): " + ", ".join(tanpa_label[:5])]
    if box_saja: L += ["", f"PERINGATAN {len(set(box_saja))} file berisi label KOTAK (bukan poligon). Export ulang dari Label Studio dengan poligon."]
    if id_salah: L += ["", f"PERINGATAN {len(set(id_salah))} file punya id kelas di luar classes.txt."]
    open(os.path.join(a.out, "laporan_dataset.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("\nSelesai ->", a.out)
    return cnt_img, cnt_obj, box_saja, tanpa_label


if __name__ == "__main__":
    main()
