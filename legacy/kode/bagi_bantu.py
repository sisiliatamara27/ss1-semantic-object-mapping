#!/usr/bin/env python3
"""
bagi_bantu.py -- Susun dataset SEMENTARA untuk melatih MODEL BANTU (pra-label) ketika baru ada satu sesi foto.
Setiap foto ke-N masuk val, sisanya train. Val berasal dari sesi yang sama, jadi angkanya bocor dan
TIDAK BOLEH dilaporkan sebagai hasil. Model bantu hanya dipakai untuk menebak label foto baru.
Untuk hasil resmi pakai siapkan_dataset.py (dibagi per sesi, minimal sesi train, val, dan test terpisah).

  python bagi_bantu.py --src C:\\ta\\export_ls --out C:\\ta\\dataset_bantu --tiap 6
Syarat: --src berisi images/, labels/, classes.txt dari export YOLO Label Studio; classes.txt harus sama dengan 20 kelas final.
"""
import argparse, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiap", type=int, default=6, help="foto ke-N menjadi val")
    a = ap.parse_args(argv)
    names = [l.strip() for l in open(os.path.join(a.src, "classes.txt"), encoding="utf-8") if l.strip()]
    K.cek_names(names, os.path.join(a.src, "classes.txt"))
    files = sorted(f for f in os.listdir(os.path.join(a.src, "images")) if os.path.splitext(f)[1].lower() in IMG)
    n_tr = n_va = n_kosong = 0
    for i, f in enumerate(files, 1):
        sp = "val" if i % a.tiap == 0 else "train"
        for d in ("images", "labels"):
            os.makedirs(os.path.join(a.out, d, sp), exist_ok=True)
        shutil.copy2(os.path.join(a.src, "images", f), os.path.join(a.out, "images", sp, f))
        lab = os.path.join(a.src, "labels", os.path.splitext(f)[0] + ".txt")
        if os.path.exists(lab):
            shutil.copy2(lab, os.path.join(a.out, "labels", sp, os.path.splitext(f)[0] + ".txt"))
        else:
            n_kosong += 1
            open(os.path.join(a.out, "labels", sp, os.path.splitext(f)[0] + ".txt"), "w").close()
        n_tr += sp == "train"
        n_va += sp == "val"
    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8") as y:
        y.write(f"path: {os.path.abspath(a.out).replace(os.sep, '/')}\ntrain: images/train\nval: images/val\nnames:\n"
                + "".join(f"  {i}: {n}\n" for i, n in enumerate(K.NAMES)))
    print(f"train={n_tr} val={n_va} (tanpa file label: {n_kosong}). Dataset SEMENTARA untuk model bantu; jangan dilaporkan.")


if __name__ == "__main__":
    main()
