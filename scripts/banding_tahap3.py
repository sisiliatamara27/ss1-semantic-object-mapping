#!/usr/bin/env python3
"""Gabungkan eval_A/B/C (Tahap 3 ulang) jadi tabel berdampingan. Hanya membaca CSV; tidak menjalankan model.
Keluaran (hasil/tahap3_ulang_1280_20261128/): banding_total.csv, banding_per_kelas.csv, banding_kelas_fokus.csv"""
import csv
from pathlib import Path
D = Path.home() / "ta/hasil/tahap3_ulang_1280_20261128"
KONF = ["A_lama_640", "B_lama_1280", "C_baru_1280"]
SUB = ["uji_terang", "uji_terang_tanpa_L13d", "uji_redup", "uji_redup_tanpa_L13d"]
FOKUS = ["knife", "rice_ladle", "comb", "bowl", "plate"]
R = {k: list(csv.DictReader(open(D / f"eval_{k}.csv"))) for k in KONF}
def get(k, s, b, kel, j):
    return next(r for r in R[k] if r["subset"] == s and r["baris"] == b and r["kelas"] == kel and r["jenis"] == j)
tot = []
for s in SUB:
    for j in ("kotak", "mask"):
        row = dict(subset=s, jenis=j, n_gambar=get("A_lama_640", s, "total_19", "semua", j)["n_gambar"],
                   n_instance=sum(int(get("A_lama_640", s, "per_kelas", r["kelas"], j)["n_instance"]) for r in R["A_lama_640"]
                                  if r["subset"] == s and r["baris"] == "per_kelas" and r["jenis"] == j))
        for k in KONF:
            x = get(k, s, "total_19", "semua", j)
            for m in ("AP50", "AP50_95", "presisi", "recall"):
                row[f"{k}_{'mAP50' if m=='AP50' else 'mAP50_95' if m=='AP50_95' else m}"] = x[m]
        tot.append(row)
pk = []
names = [r["kelas"] for r in R["A_lama_640"] if r["subset"] == "uji_terang" and r["baris"] == "per_kelas" and r["jenis"] == "kotak"]
for s in SUB:
    for j in ("kotak", "mask"):
        for n in names:
            row = dict(subset=s, jenis=j, kelas=n, n_instance=get("A_lama_640", s, "per_kelas", n, j)["n_instance"])
            for k in KONF:
                x = get(k, s, "per_kelas", n, j)
                row[f"{k}_AP50"] = x["AP50"]; row[f"{k}_recall"] = x["recall"]
            pk.append(row)
fok = [r for r in pk if r["kelas"] in FOKUS]
for nama, rows in (("banding_total", tot), ("banding_per_kelas", pk), ("banding_kelas_fokus", fok)):
    with open(D / f"{nama}.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(nama, len(rows))
