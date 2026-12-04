#!/usr/bin/env python3
"""Tabel ukuran kotak benda peta v2 S04 (panjang x lebar jejak minAreaRect, tinggi) dan kolom ukuran asli.

Ukuran asli P x L x T benda belum pernah diberikan -> [isi]. Satu-satunya ukuran asli yang ada: lembar 'Tinggi perabot' di
data_L01-L12/Susunan_L01-L12_18kelas_campuran_ukur.xlsx (tinggi PERMUKAAN dari lantai, diisi untuk susunan L 18 Nov):
meja kamar 0,75; meja dapur 0,8; meja ruang makan 0,8; rak piring 0,6; kasur 0,2 m. Dipasangkan ke kotak S04 hanya bila jelas:
table di zona kamar (x < 2,4, di dalam ruang) = meja kamar; table di zona x > 2,4 (di dalam ruang) = meja dapur atau
ruang makan (keduanya 0,8, jadi pasangan pastinya tidak memengaruhi angka); bed = kasur. dish_rack tidak dipasangkan (tidak jelas
apakah 0,6 m = tinggi rak atau tinggi tempat rak). Kotak di luar ruang tidak dipasangkan.
S04 direkam 17 Nov, lembar diisi untuk 18 Nov: perabot sama di ruangan yang sama, tetapi belum dikonfirmasi untuk S04.

  source ~/ta/venv_gpu/bin/activate && python scripts/ukuran_kotak_S04.py
Keluaran: hasil/peta_v2_tambahan_20261122/ukuran_kotak/ukuran_kotak_S04.csv
"""
import csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peta_v2_3d as G  # noqa: E402  (batas_z)

TA = Path(__file__).resolve().parent.parent
OUT = TA / "hasil/peta_v2_tambahan_20261122/ukuran_kotak"; OUT.mkdir(parents=True, exist_ok=True)
bj = json.load(open(TA / "hasil/peta_semantik_v2_20261120/S04/benda_v2.json"))
rows = []
for i, o in enumerate(bj["benda"], 1):
    z0, z1, tipis = G.batas_z(o)
    dalam = 0 <= o["x"] <= 5.4 and 0 <= o["y"] <= 3.6
    asli_t, ket = "[isi]", ""
    if dalam and o["kelas"] == "table" and o["x"] < 2.4:
        asli_t, ket = 0.75, "meja kamar (lembar Tinggi perabot)"
    elif dalam and o["kelas"] == "table":
        asli_t, ket = 0.80, "meja dapur / ruang makan (keduanya 0,8 di lembar Tinggi perabot)"
    elif o["kelas"] == "bed":
        asli_t, ket = 0.20, "kasur (lembar Tinggi perabot)"
    rows.append(dict(no=i, kelas=o["kelas"], jenis="statis" if o["statis"] else "dinamis", di_dalam_ruang=dalam,
                     x=round(o["x"], 3), y=round(o["y"], 3),
                     panjang_kotak_m=round(o["kotak_panjang"], 3), lebar_kotak_m=round(o["kotak_lebar"], 3),
                     tinggi_kotak_digambar_m=round(z1 - z0, 3), z_bawah_m=round(z0, 3), z_atas_p95_m=round(o["tinggi_p95"], 3),
                     dasar_p5_m=round(o["dasar_p5"], 3), setebal_minimum=tipis, status=o.get("status", ""),
                     panjang_asli_m="[isi]", lebar_asli_m="[isi]", tinggi_asli_m="[isi]",
                     tinggi_permukaan_diukur_m=asli_t,
                     selisih_p95_minus_permukaan_m=round(o["tinggi_p95"] - asli_t, 3) if asli_t != "[isi]" else "[isi]",
                     sumber_ukuran_asli=ket))
with open(OUT / "ukuran_kotak_S04.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r["no"], r["kelas"], r["di_dalam_ruang"], r["panjang_kotak_m"], r["lebar_kotak_m"], r["tinggi_kotak_digambar_m"],
          r["z_atas_p95_m"], r["tinggi_permukaan_diukur_m"], r["selisih_p95_minus_permukaan_m"])
