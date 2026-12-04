#!/usr/bin/env python3
"""poligon.json (SAM, sudah dicek Tamara 20 Nov) -> dataset YOLO-seg L01-L13, pembagian dari split_data.csv.

Hanya L-seri (keputusan Tamara 20 Nov). Folder keluaran baru, tidak menimpa:
  data_L01-L12/yolo_seg_L01-L13_<tgl>/
    images/{train,val,test_terang,test_redup}/*.png   (salinan gambar asli)
    labels/{...}/*.txt                                (kelas x1 y1 x2 y2 ... ternormalisasi)
    data.yaml (train/val, test = uji terang), data_uji_redup.yaml (test = uji redup)
    rekap.csv, rekap.md
  + <folder>.zip untuk diunggah ke Google Drive

  python3 -I scripts/buat_dataset_L.py
"""
import argparse
import collections as C
import csv
import json
import runpy
import shutil
from pathlib import Path

TA = Path(__file__).resolve().parent.parent
RAW = TA / "data_L01-L12" / "raw" / "paket_laptop"
SUB = {"latih": "train", "validasi": "val", "uji terang": "test_terang", "uji redup": "test_redup"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poligon", default=str(TA / "data_L01-L12" / "sam_L01-L13_20261120" / "poligon.json"))
    ap.add_argument("--split", default=str(RAW / "split_data.csv"))
    ap.add_argument("--gambar", default=str(RAW / "gambar"))
    ap.add_argument("--tgl", default="20261120")
    a = ap.parse_args()

    names = runpy.run_path(str(TA / "seg_3d_map" / "kelas_19.py"))["NAMES"]
    pj = json.load(open(a.poligon, encoding="utf-8"))
    if pj["kelas"] != names:
        raise SystemExit("urutan kelas poligon.json != kelas_19.py")
    split = {}
    for r in csv.DictReader(open(a.split, encoding="utf-8")):
        if r["sumber"].startswith("frame label"):
            b = "uji " + r["cahaya"] if r["bagian"] == "uji" else r["bagian"]
            split[Path(r["file"]).name] = SUB[b]

    nama = f"yolo_seg_L01-L13_{a.tgl}"
    out = TA / "data_L01-L12" / nama
    if out.exists():
        raise SystemExit(f"{out} sudah ada; tidak ditimpa")
    for s in SUB.values():
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    rek = C.defaultdict(C.Counter)   # subset -> kelas -> n
    ngb = C.Counter()
    for f, g in sorted(pj["gambar"].items()):
        s = split.get(f)
        if s is None:
            raise SystemExit(f"{f} tidak ada di split_data.csv")
        W, H = g["lebar"], g["tinggi"]
        baris = []
        for o in g["objek"]:
            if len(o["poligon"]) < 3:
                raise SystemExit(f"{f} no {o['no']}: poligon < 3 titik")
            cid = names.index(o["kelas"])
            xy = " ".join(f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in o["poligon"])
            baris.append(f"{cid} {xy}")
            rek[s][o["kelas"]] += 1
        shutil.copy2(Path(a.gambar) / f, out / "images" / s / f)
        (out / "labels" / s / (Path(f).stem + ".txt")).write_text("\n".join(baris) + "\n")
        ngb[s] += 1

    def yaml(test):
        return (f"# dibuat scripts/buat_dataset_L.py ({a.tgl}); 19 kelas kelas_19.py; hanya L-seri\n"
                f"path: /content/{nama}\ntrain: images/train\nval: images/val\ntest: images/{test}\n"
                f"nc: {len(names)}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    (out / "data.yaml").write_text(yaml("test_terang"))
    (out / "data_uji_redup.yaml").write_text(yaml("test_redup"))

    subs = list(SUB.values())
    with open(out / "rekap.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["id", "kelas"] + subs + ["total"])
        for i, n in enumerate(names):
            v = [rek[s][n] for s in subs]
            w.writerow([i, n] + v + [sum(v)])
        w.writerow(["", "GAMBAR"] + [ngb[s] for s in subs] + [sum(ngb.values())])
        w.writerow(["", "OBJEK"] + [sum(rek[s].values()) for s in subs] + [sum(sum(rek[s].values()) for s in subs)])
    L = [f"# Dataset {nama}\n", f"Sumber: `{Path(a.poligon).relative_to(TA)}` + `{Path(a.split).relative_to(TA)}`\n",
         "| ID | Kelas | " + " | ".join(subs) + " | Total |", "|---:|---|" + "---:|" * (len(subs) + 1)]
    for i, n in enumerate(names):
        v = [rek[s][n] for s in subs]
        L.append(f"| {i} | {n} | " + " | ".join(str(x) for x in v) + f" | {sum(v)} |")
    L.append("| | **Gambar** | " + " | ".join(str(ngb[s]) for s in subs) + f" | {sum(ngb.values())} |")
    L.append("| | **Objek** | " + " | ".join(str(sum(rek[s].values())) for s in subs) + f" | {sum(sum(rek[s].values()) for s in subs)} |")
    (out / "rekap.md").write_text("\n".join(L) + "\n")
    shutil.make_archive(str(out), "zip", out.parent, nama)
    print(f"tulis {out} dan {out}.zip")
    print("\n".join(L[3:]))


if __name__ == "__main__":
    main()
