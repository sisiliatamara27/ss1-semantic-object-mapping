#!/usr/bin/env python3
"""Diagnosa kelas knife (pisau), rice_ladle (senduk nasi), comb (sisir). TIDAK mengubah model/data.

  source ~/ta/venv_gpu/bin/activate && python ~/ta/scripts/diagnosa_kelas_kecil.py

Keluaran: ~/ta/hasil/diagnosa_kelas_kecil_20261127/diagnosa.csv (+ val_per_kelas/, ringkasan dicetak)
Bagian CSV:
 1_metrik   : AP50/recall/presisi per kelas (uji terang/redup dari per_kelas_*_gpu.csv yang sudah ada;
              validasi dihitung ulang dengan model.val split=val, setelan sama dengan eval_jetson.py)
 2_jumlah   : jumlah instance & gambar per subset (dari file label)
 3_prediksi : per gambar uji x kelas x conf (0.01, 0.25): jumlah deteksi kelas itu, skor maks,
              skor deteksi yang cocok GT (IoU kotak >= 0.5), dan kelas lain yang menebak lokasi GT
 4_ukuran   : ukuran kotak GT (piksel, gambar 1280x720) per kelas, semua subset
"""
import csv, glob, json, runpy
from pathlib import Path
import numpy as np

TA = Path.home() / "ta"
RUN = TA / "runs" / "L01-L13_seg_20261120"
J = RUN / "jetson_20261120"
DS = TA / "data_L01-L12" / "yolo_seg_L01-L13_20261120"
OUT = TA / "hasil" / "diagnosa_kelas_kecil_20261127"
NAMES = runpy.run_path(str(TA / "seg_3d_map" / "kelas_19.py"))["NAMES"]
FOKUS = {"knife": "pisau", "rice_ladle": "senduk nasi", "comb": "sisir"}
SUBS = ["train", "val", "test_terang", "test_redup"]
W, H = 1280, 720
rows = []


def baca_gt(f):
    out = []
    p = Path(str(f).replace("/images/", "/labels/")).with_suffix(".txt")
    for ln in open(p):
        v = ln.split()
        if not v:
            continue
        xy = np.array(v[1:], float).reshape(-1, 2) * [W, H]
        out.append((int(v[0]), [xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()]))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def r4(x):
    return "" if x is None or x == "" else round(float(x), 4)


def main():
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    w = RUN / "weights" / "best.pt"

    # ---- 1. metrik per kelas ----
    yml = OUT / "data_val_lokal.yaml"
    yml.write_text(f"path: {DS}\ntrain: images/train\nval: images/val\ntest: images/val\nnc: {len(NAMES)}\nnames:\n"
                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    r = YOLO(str(w), task="segment").val(data=str(yml), split="val", imgsz=640, batch=1, device="0",
                                         project=str(OUT), name="val_per_kelas", exist_ok=True, plots=False, verbose=False)
    for jenis, met in [("kotak", r.box), ("mask", r.seg)]:
        idx = {int(c): j for j, c in enumerate(met.ap_class_index)}
        for c, n in enumerate(NAMES):
            j = idx.get(c)
            rows.append(dict(bagian="1_metrik", subset="val", kelas=n, jenis=jenis,
                             presisi=r4(met.p[j]) if j is not None else "", recall=r4(met.r[j]) if j is not None else "",
                             AP50=r4(met.ap50[j]) if j is not None else "", AP50_95=r4(met.ap[j]) if j is not None else "",
                             catatan="dihitung ulang 27 Nov (GPU, model.val split=val)" if j is not None else "tidak ada di val"))
    for sub, f in [("test_terang", "per_kelas_uji_terang_gpu.csv"), ("test_redup", "per_kelas_uji_redup_gpu.csv")]:
        for d in csv.DictReader(open(J / f)):
            rows.append(dict(bagian="1_metrik", subset=sub, kelas=d["kelas"], jenis=d["jenis"], presisi=d["presisi"],
                             recall=d["recall"], AP50=d["mAP50"], AP50_95=d["mAP50-95"],
                             catatan=f"dari {f} (20 Nov)" + (f"; {d['catatan']}" if d["catatan"] else "")))

    # ---- 2. jumlah & 4. ukuran ----
    ukuran = {n: [] for n in NAMES}
    for sub in SUBS:
        ni, ng = {n: 0 for n in NAMES}, {n: 0 for n in NAMES}
        for f in sorted(glob.glob(str(DS / "images" / sub / "*.png"))):
            gt = baca_gt(f)
            for c, b in gt:
                ni[NAMES[c]] += 1
                ukuran[NAMES[c]].append((sub, b[2] - b[0], b[3] - b[1]))
            for c in {c for c, _ in gt}:
                ng[NAMES[c]] += 1
        for n in NAMES:
            rows.append(dict(bagian="2_jumlah", subset=sub, kelas=n, n_instance=ni[n], n_gambar=ng[n]))
    for n in NAMES:
        u = np.array([(a, b) for _, a, b in ukuran[n]])
        if len(u) == 0:
            continue
        luas = u[:, 0] * u[:, 1]
        rows.append(dict(bagian="4_ukuran", subset="semua", kelas=n, n_instance=len(u),
                         lebar_median_px=r4(np.median(u[:, 0])), tinggi_median_px=r4(np.median(u[:, 1])),
                         lebar_min_px=r4(u[:, 0].min()), lebar_maks_px=r4(u[:, 0].max()),
                         tinggi_min_px=r4(u[:, 1].min()), tinggi_maks_px=r4(u[:, 1].max()),
                         luas_median_px2=r4(np.median(luas)),
                         sisi_pendek_median_px_di_640=r4(np.median(u.min(1)) * 640 / W)))

    # ---- 3. prediksi per gambar ----
    m = YOLO(str(w), task="segment")
    for sub in ["test_terang", "test_redup"]:
        for f in sorted(glob.glob(str(DS / "images" / sub / "*.png"))):
            gt = baca_gt(f)
            p = m.predict(f, conf=0.01, iou=0.7, imgsz=640, device="0", verbose=False, max_det=300)[0]
            pb = p.boxes.xyxy.cpu().numpy(); pc = p.boxes.cls.cpu().numpy().astype(int); ps = p.boxes.conf.cpu().numpy()
            for conf in (0.01, 0.25):
                k = ps >= conf
                for n in FOKUS:
                    c = NAMES.index(n)
                    g = [b for cc, b in gt if cc == c]
                    sel = k & (pc == c)
                    cocok, lain = [], []
                    for b in g:
                        s = [ps[i] for i in np.where(sel)[0] if iou(pb[i], b) >= 0.5]
                        cocok.append(max(s) if s else None)
                        o = [(ps[i], NAMES[pc[i]]) for i in np.where(k & (pc != c))[0] if iou(pb[i], b) >= 0.5]
                        lain.append(f"{max(o)[1]}:{max(o)[0]:.3f}" if o else "-")
                    rows.append(dict(bagian="3_prediksi", subset=sub, gambar=Path(f).name, kelas=n, conf=conf,
                                     n_gt=len(g), n_deteksi=int(sel.sum()),
                                     skor_maks=r4(ps[sel].max()) if sel.any() else "",
                                     n_gt_terdeteksi_iou50=sum(x is not None for x in cocok),
                                     skor_cocok_gt=";".join("-" if x is None else f"{x:.3f}" for x in cocok),
                                     kelas_lain_di_lokasi_gt=";".join(lain),
                                     skor_semua=";".join(f"{x:.3f}" for x in sorted(ps[sel], reverse=True))))

    kol = []
    for d in rows:
        kol += [k for k in d if k not in kol]
    with open(OUT / "diagnosa.csv", "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=kol); wr.writeheader(); wr.writerows(rows)
    print("tulis", OUT / "diagnosa.csv", len(rows), "baris")


if __name__ == "__main__":
    main()
