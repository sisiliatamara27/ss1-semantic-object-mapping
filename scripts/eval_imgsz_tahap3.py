#!/usr/bin/env python3
# Salinan eval_imgsz.py (28 Nov) dengan OUT baru untuk Tahap 3 ulang; isi lain sama.
"""Evaluasi satu model pada uji terang/redup (dengan dan tanpa L13d) pada imgsz tertentu, conf 0.001. TIDAK melatih.

  source ~/ta/venv_gpu/bin/activate
  python ~/ta/scripts/eval_imgsz.py --weights ~/ta/runs/L01-L13_seg_20261120/weights/best.pt --imgsz 640  --label lama_640
  python ~/ta/scripts/eval_imgsz.py --weights ~/ta/runs/L01-L13_seg_20261120/weights/best.pt --imgsz 1280 --label lama_1280

Keluaran: ~/ta/hasil/tahap3_ulang_1280_20261128/eval_<label>.csv (total + per kelas, 19 kelas) dan val_<label>_<subset>/
Data uji disalin (tidak diubah) ke hasil/tahap3_ulang_1280_20261128/ds/ supaya subset tanpa L13d bisa dibuat tanpa menyentuh dataset asli.
"""
import argparse, csv, glob, json, runpy, shutil, time
from pathlib import Path

TA = Path.home() / "ta"
DS = TA / "data_L01-L12" / "yolo_seg_L01-L13_20261120"
OUT = TA / "hasil" / "tahap3_ulang_1280_20261128"
NAMES = runpy.run_path(str(TA / "seg_3d_map" / "kelas_19.py"))["NAMES"]
SUBSET = {"uji_terang": ("test_terang", False), "uji_redup": ("test_redup", False),
          "uji_terang_tanpa_L13d": ("test_terang", True), "uji_redup_tanpa_L13d": ("test_redup", True)}


def siapkan_ds():
    d = OUT / "ds"
    for nama, (sub, buang) in SUBSET.items():
        for jenis in ("images", "labels"):
            tujuan = d / jenis / nama
            if tujuan.exists():
                continue
            tujuan.mkdir(parents=True)
            for f in sorted((DS / jenis / sub).glob("*")):
                if f.suffix not in (".png", ".txt") or (buang and f.name.startswith("L13d")):
                    continue
                shutil.copy2(f, tujuan / f.name)
    return d


def yaml(d, nama):
    p = OUT / f"data_{nama}.yaml"
    p.write_text(f"path: {d}\ntrain: images/{nama}\nval: images/{nama}\ntest: images/{nama}\nnc: {len(NAMES)}\nnames:\n"
                 + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    from ultralytics import YOLO
    import ultralytics, torch
    OUT.mkdir(parents=True, exist_ok=True)
    d = siapkan_ds()
    rows = []
    for nama in SUBSET:
        n_img = len(list((d / "images" / nama).glob("*.png")))
        m = YOLO(a.weights, task="segment")
        t0 = time.time()
        r = m.val(data=str(yaml(d, nama)), split="test", imgsz=a.imgsz, batch=1, conf=0.001, iou=0.7, device=a.device,
                  project=str(OUT), name=f"val_{a.label}_{nama}", exist_ok=True, plots=True, verbose=False)
        dasar = dict(label=a.label, weights=str(Path(a.weights).resolve().relative_to(TA)), imgsz=a.imgsz, conf=0.001,
                     subset=nama, n_gambar=n_img, ultralytics=ultralytics.__version__, torch=torch.__version__)
        rd = r.results_dict
        for jenis, s in (("kotak", "B"), ("mask", "M")):
            rows.append(dict(dasar, baris="total_19", kelas="semua", jenis=jenis,
                             presisi=round(rd[f"metrics/precision({s})"], 4), recall=round(rd[f"metrics/recall({s})"], 4),
                             AP50=round(rd[f"metrics/mAP50({s})"], 4), AP50_95=round(rd[f"metrics/mAP50-95({s})"], 4),
                             n_instance="", ms_praproses=round(r.speed["preprocess"], 2),
                             ms_inferensi=round(r.speed["inference"], 2), ms_pascaproses=round(r.speed["postprocess"], 2)))
        n_inst = {c: 0 for c in range(len(NAMES))}
        for f in (d / "labels" / nama).glob("*.txt"):
            for ln in open(f):
                if ln.strip():
                    n_inst[int(ln.split()[0])] += 1
        for jenis, met in (("kotak", r.box), ("mask", r.seg)):
            idx = {int(c): j for j, c in enumerate(met.ap_class_index)}
            for c, n in enumerate(NAMES):
                j = idx.get(c)
                rows.append(dict(dasar, baris="per_kelas", kelas=n, jenis=jenis, n_instance=n_inst[c],
                                 presisi="" if j is None else round(float(met.p[j]), 4),
                                 recall="" if j is None else round(float(met.r[j]), 4),
                                 AP50="" if j is None else round(float(met.ap50[j]), 4),
                                 AP50_95="" if j is None else round(float(met.ap[j]), 4)))
        print(nama, a.imgsz, {k: round(v, 4) for k, v in rd.items()}, f"{time.time()-t0:.1f} dtk")
    kol = []
    for x in rows:
        kol += [k for k in x if k not in kol]
    p = OUT / f"eval_{a.label}.csv"
    with open(p, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=kol); w.writeheader(); w.writerows(rows)
    print("tulis", p)


if __name__ == "__main__":
    main()
