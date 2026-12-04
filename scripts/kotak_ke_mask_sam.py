#!/usr/bin/env python3
"""Kotak (RectangleLabels 'kotak') dari ekspor Label Studio -> mask SAM 2.1 -> poligon + overlay untuk dicek.

Data asli hanya dibaca (data_L01-L12/raw/). Keluaran ke folder baru:
  data_L01-L12/sam_L01-L13_<tgl>/
    poligon.json          per gambar: daftar objek (kelas, kotak px, poligon px, ukuran mutu)
    laporan_objek.csv     satu baris per objek + tanda curiga
    overlay/<file>.jpg    gambar penuh: mask berwarna + kotak + nomor objek
    potongan/<file>.jpg   lembar potongan per objek (diperbesar) untuk benda kecil
    ringkasan.md

  source ~/ta/venv_ta/bin/activate
  nice -n 19 python scripts/kotak_ke_mask_sam.py --device cuda
"""
import argparse
import csv
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

TA = Path(__file__).resolve().parent.parent
RAW = TA / "data_L01-L12" / "raw"
PAKET = RAW / "paket_laptop"

# ambang tanda curiga (hanya menandai untuk dicek mata, tidak membuang objek)
MIN_RASIO_ISI = 0.03     # luas mask / luas kotak
MIN_IOU_KOTAK = 0.60     # IoU kotak pembungkus mask vs kotak label
MAX_BOCOR = 0.20         # bagian mask SAM di luar kotak (sebelum dipotong)
MAX_KOMP2 = 0.10         # luas komponen terbesar kedua / luas mask


def baca_kelas(p):
    root = ET.parse(p).getroot()
    for el in root.iter("RectangleLabels"):
        if el.get("name") == "kotak":
            return [lb.get("value") for lb in el.iter("Label")]
    raise SystemExit("blok 'kotak' tidak ada di config")


def nama_asli(path_ls):
    base = Path(path_ls).name
    m = re.match(r"^[0-9a-f]{8}-(.+)$", base)
    return m.group(1) if m else base


def warna(i):
    rng = np.random.default_rng(i * 7919 + 3)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(RAW / "project-4-at-2026-11-20-02-53-01919d53.json"))
    ap.add_argument("--config", default=str(PAKET / "label_config_19.xml"))
    ap.add_argument("--gambar", default=str(PAKET / "gambar"))
    ap.add_argument("--sam", default=str(TA / "bobot" / "sam2.1_b.pt"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tgl", default="20261120")
    a = ap.parse_args()

    from ultralytics import SAM
    import ultralytics
    import torch

    kelas = baca_kelas(a.config)
    out = TA / "data_L01-L12" / f"sam_L01-L13_{a.tgl}"
    if out.exists():
        raise SystemExit(f"{out} sudah ada; tidak ditimpa. Pakai --tgl lain.")
    (out / "overlay").mkdir(parents=True)
    (out / "potongan").mkdir()

    model = SAM(a.sam)
    tasks = json.load(open(a.json, encoding="utf-8"))
    hasil, baris = {}, []
    t0 = time.time()
    for t in sorted(tasks, key=lambda x: nama_asli(x["data"]["image"])):
        f = nama_asli(t["data"]["image"])
        img = cv2.imread(str(Path(a.gambar) / f))
        H, W = img.shape[:2]
        objs = []
        for an in t["annotations"]:
            if an.get("was_cancelled"):
                continue
            for r in an["result"]:
                if r.get("from_name") != "kotak":
                    continue
                v = r["value"]
                x1 = v["x"] / 100 * W
                y1 = v["y"] / 100 * H
                x2 = x1 + v["width"] / 100 * W
                y2 = y1 + v["height"] / 100 * H
                objs.append({"id_ls": r["id"], "kelas": v["rectanglelabels"][0],
                             "kotak": [max(0., x1), max(0., y1), min(W, x2), min(H, y2)]})
        if objs:
            res = model(img, bboxes=[o["kotak"] for o in objs], device=a.device, verbose=False)[0]
            masks = res.masks.data.cpu().numpy().astype(bool)
            if masks.shape[1:] != (H, W):
                masks = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
        else:
            masks = np.zeros((0, H, W), bool)

        ov = img.copy()
        isi = np.zeros_like(img)
        crops = []
        for i, (o, m) in enumerate(zip(objs, masks), 1):
            x1, y1, x2, y2 = o["kotak"]
            bx = np.zeros((H, W), bool)
            bx[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = True
            luas_sam = int(m.sum())
            bocor = float((m & ~bx).sum() / luas_sam) if luas_sam else 0.0
            m = m & bx                                   # mask dipotong ke kotak label
            luas = int(m.sum())
            luas_kotak = max(1.0, (x2 - x1) * (y2 - y1))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            kompon = sorted(st[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)
            komp2 = (kompon[1] / luas) if len(kompon) > 1 and luas else 0.0
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            poly = []
            if cs:
                c = max(cs, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 1.0, True)
                poly = c.reshape(-1, 2).astype(float).tolist()
            if luas:
                ys, xs = np.nonzero(m)
                mb = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
                iou_k = iou(mb, o["kotak"])
            else:
                iou_k = 0.0
            tanda = []
            if luas == 0 or len(poly) < 3:
                tanda.append("mask kosong")
            if luas / luas_kotak < MIN_RASIO_ISI:
                tanda.append("isi sangat kecil")
            if iou_k < MIN_IOU_KOTAK:
                tanda.append("mask tidak mengisi kotak")
            if bocor > MAX_BOCOR:
                tanda.append("SAM bocor keluar kotak")
            if komp2 > MAX_KOMP2:
                tanda.append("mask terpecah")
            o.update({"no": i, "poligon": poly, "luas_mask_px": luas, "rasio_isi": round(luas / luas_kotak, 4),
                      "iou_kotak": round(iou_k, 4), "bocor": round(bocor, 4), "komponen": len(kompon),
                      "komp2": round(komp2, 4), "tanda": tanda})
            col = warna(kelas.index(o["kelas"]) if o["kelas"] in kelas else 99)
            isi[m] = col
            pts = np.array(poly, np.int32).reshape(-1, 1, 2) if poly else None
            if pts is not None:
                cv2.polylines(ov, [pts], True, col, 1)
            kc = (0, 0, 255) if tanda else (255, 255, 255)
            cv2.rectangle(ov, (int(x1), int(y1)), (int(x2), int(y2)), kc, 1)
            cv2.putText(ov, str(i), (int(x1), max(10, int(y1) - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
            cv2.putText(ov, str(i), (int(x1), max(10, int(y1) - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, kc, 1)
            # potongan diperbesar
            mg = max(10, int(0.25 * max(x2 - x1, y2 - y1)))
            cx1, cy1 = max(0, int(x1) - mg), max(0, int(y1) - mg)
            cx2, cy2 = min(W, int(x2) + mg), min(H, int(y2) + mg)
            pc = img[cy1:cy2, cx1:cx2].copy()
            pm = m[cy1:cy2, cx1:cx2]
            lap = pc.copy(); lap[pm] = col
            pc = cv2.addWeighted(pc, 0.55, lap, 0.45, 0)
            if pts is not None:
                cv2.polylines(pc, [pts - [cx1, cy1]], True, col, 1)
            cv2.rectangle(pc, (int(x1) - cx1, int(y1) - cy1), (int(x2) - cx1, int(y2) - cy1), kc, 1)
            s = 200 / max(pc.shape[:2])
            pc = cv2.resize(pc, (max(1, int(pc.shape[1] * s)), max(1, int(pc.shape[0] * s))), interpolation=cv2.INTER_NEAREST)
            sel = np.full((230, 210, 3), 40, np.uint8)
            sel[25:25 + pc.shape[0], 5:5 + pc.shape[1]] = pc
            cv2.putText(sel, f"{i} {o['kelas']}", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, kc, 1)
            crops.append(sel)
            baris.append({"file": f, "no": i, "id_ls": o["id_ls"], "kelas": o["kelas"],
                          "kotak_px": " ".join(f"{z:.1f}" for z in o["kotak"]), "luas_mask_px": luas,
                          "rasio_isi": o["rasio_isi"], "iou_kotak": o["iou_kotak"], "bocor": o["bocor"],
                          "komponen": len(kompon), "titik_poligon": len(poly), "tanda": "; ".join(tanda)})
        ov = np.where(isi.any(2, keepdims=True), cv2.addWeighted(ov, 0.5, isi, 0.5, 0), ov)
        cv2.imwrite(str(out / "overlay" / (Path(f).stem + ".jpg")), ov, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if crops:
            kol = 8
            rows = [crops[k:k + kol] for k in range(0, len(crops), kol)]
            rows[-1] += [np.full_like(crops[0], 40)] * (kol - len(rows[-1]))
            cv2.imwrite(str(out / "potongan" / (Path(f).stem + ".jpg")), np.vstack([np.hstack(r) for r in rows]),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        hasil[f] = {"lebar": W, "tinggi": H, "objek": objs}
        nt = sum(1 for o in objs if o["tanda"])
        print(f"{f}: {len(objs)} objek, {nt} curiga ({time.time()-t0:.0f} dtk)", flush=True)

    dur = time.time() - t0
    json.dump({"sumber_json": str(Path(a.json).relative_to(TA)), "sam": Path(a.sam).name,
               "kelas": kelas, "gambar": hasil}, open(out / "poligon.json", "w"), indent=1)
    with open(out / "laporan_objek.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(baris[0].keys()))
        w.writeheader(); w.writerows(baris)
    cur = [b for b in baris if b["tanda"]]
    L = [f"# Kotak -> mask SAM ({a.tgl})\n",
         f"- JSON: `{Path(a.json).relative_to(TA)}`; bobot `{Path(a.sam).name}`; device `{a.device}`; "
         f"ultralytics {ultralytics.__version__}, torch {torch.__version__}",
         f"- Gambar {len(hasil)}, objek {len(baris)}, objek bertanda curiga {len(cur)}; waktu {dur:.0f} dtk",
         f"- Mask SAM dipotong ke kotak label; poligon = kontur luar terbesar (approxPolyDP 1 px).",
         f"- Ambang tanda: rasio isi < {MIN_RASIO_ISI}, IoU kotak-mask < {MIN_IOU_KOTAK}, bocor > {MAX_BOCOR}, "
         f"komponen kedua > {MAX_KOMP2} luas mask. Tanda hanya untuk dicek mata.\n",
         "## Objek bertanda curiga\n", "| File | No | Kelas | Rasio isi | IoU kotak | Bocor | Komponen | Tanda |",
         "|---|---:|---|---:|---:|---:|---:|---|"]
    for b in cur:
        L.append(f"| {b['file']} | {b['no']} | {b['kelas']} | {b['rasio_isi']} | {b['iou_kotak']} | {b['bocor']} | {b['komponen']} | {b['tanda']} |")
    (out / "ringkasan.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"selesai: {out} ({len(cur)} curiga dari {len(baris)})")


if __name__ == "__main__":
    main()
