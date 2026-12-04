#!/usr/bin/env python3
"""Tulis bagian 10 docs/laporan_peta_semantik.md (di antara penanda PETA_TAMBAHAN_20261122) dari file keluaran nyata:
garis zona, pemilahan sel merah S04, skor bowl/plate S04, ukuran kotak S04. Salinan: hasil/2026-11-22_peta_v2_tambahan.md.

  source ~/ta/venv_gpu/bin/activate && python scripts/buat_laporan_tambahan_20261122.py
"""
import csv, json
from pathlib import Path
import numpy as np

TA = Path(__file__).resolve().parent.parent
T = TA / "hasil/peta_v2_tambahan_20261122"
LAP = TA / "docs/laporan_peta_semantik.md"
MULAI, SELESAI = "<!-- PETA_TAMBAHAN_20261122_MULAI -->", "<!-- PETA_TAMBAHAN_20261122_SELESAI -->"
f = lambda v, n=3: "[isi]" if v in ("[isi]", "", None) else f"{float(v):.{n}f}".replace(".", ",")

gz = json.load(open(T / "garis_zona/daftar_file.json"))
bz = list(csv.DictReader(open(TA / "hasil/peta_semantik_v2_20261120/3d/rapi/batas_zona/sel_merah_dekat_garis_ringkasan.csv")))
ps = json.load(open(T / "sel_merah/pilah_sel_merah_S04.json"))
bp = json.load(open(T / "bowl_plate/ringkasan_bowl_plate.json"))
bw = list(csv.DictReader(open(T / "bowl_plate/skor_bowl_plate_deteksi_bowl_S04.csv")))
uk = list(csv.DictReader(open(T / "ukuran_kotak/ukuran_kotak_S04.csv")))
cup = np.array([float(r["skor_ke2"]) for r in bw if r["kelas_skor_tertinggi_ke2"] == "cup"])

L = [MULAI, "## 10. Tambahan 22 Nov: garis batas zona, pemilahan sel merah, bowl/plate, ukuran kotak (S04)", "",
     "Semua angka di bawah diambil dari file keluaran di `hasil/peta_v2_tambahan_20261122/` dan "
     "`hasil/peta_semantik_v2_20261120/3d/rapi/batas_zona/`. Peta v2 lama tidak diubah. Hasil model best.pt L01-L13, belum final.", "",
     "### 10.1 Garis \"batas zona (manual, diukur)\"", "",
     f"- Solatip hitam di lantai, diukur Sisilia: A ({f(gz['garis']['A'][0], 2)}; {f(gz['garis']['A'][1], 2)}) sampai "
     f"B ({f(gz['garis']['B'][0], 2)}; {f(gz['garis']['B'][1], 2)}) m dari O = K1, panjang {f(gz['garis']['panjang_m'], 2)} m, x tetap. "
     "Arah B (y = 3,33) dikonfirmasi Tamara 22 Nov.",
     "- Cara menggambar: garis hitam putus-putus (tepi putih) pada z = 0,005 m. Gambar dibuat ulang dengan fungsi gambar yang sama "
     "(`peta_v2_3d_rapi.py`, `peta_v2_3d.py`, `peta_v2_analisis.py`) dari data yang sama, lalu garis ditambahkan sebelum disimpan "
     "(3D: titik A dan B diproyeksikan ke layar dengan proyeksi sumbu yang sama). HTML 2D = salinan file lama + garis SVG; "
     "HTML 3D = dibuat ulang + satu jejak garis. Legenda: \"batas zona (manual, diukur)\". Skrip `scripts/garis_zona_S04.py`.",
     f"- Garis tidak masuk hitungan sel terisi: sel terisi S04 sebelum {gz['sel_terisi_S04']}, sesudah {gz['sel_terisi_S04_setelah']} "
     "(okupansi hanya dibaca).",
     "- Peta L13d: **belum dibuat** (peta v1/v2 hanya untuk S04, L11, L12), jadi dilewati.", "",
     "Sel merah dalam 10 cm dari garis (jarak pusat sel ke ruas garis, `scripts/batas_zona_manual.py`):", "",
     "| Sesi | Sel merah | Dalam 10 cm dari garis |", "|---|---|---|"]
L += [f"| {r['sesi']} | {r['sel_merah_total']} | {r['sel_merah_dekat_garis']} ({f(r['persen_dari_merah'], 1)}%) |" for r in bz]
L += ["", "File gambar/HTML:", ""] + [f"- `{p}`" for p in gz["file"]]
L += ["", "### 10.2 Pemilahan 495 sel merah S04", "",
      "Sel merah = sel terisi di luar semua kotak benda. Kategori saling lepas, diperiksa berurutan a -> b -> c -> d; jarak dari pusat sel 5 cm.",
      "(a) jarak ke dinding/batas ruang <= 0,10 m; (b) jarak ke poligon kotak bed/table <= 0,10 m; (c) terpencil = tidak ada sel terisi lain "
      "di 8 tetangga; (d) lainnya. Skrip `scripts/pilah_sel_merah_S04.py`.", "",
      "| Kategori | Jumlah | Persen |", "|---|---|---|"]
L += [f"| {k['kategori']} | {k['jumlah']} | {f(k['persen'], 1)}% |" for k in ps["kategori"]]
L += [f"| total | {ps['n_sel_merah']} | 100% |", "",
      "Pola (jendela pusat sel ditetapkan dari gambar). Tinggi = pusat voxel 5 cm dari `okupansi_hitung.npz` (hanya titik pita 0,15-1,8 m; "
      "titik mentah tidak disimpan), jadi resolusi tinggi 5 cm:", "",
      "| Pola | Jendela x; y (m) | Sel merah | a/b/c/d | Voxel | Tinggi min / median / maks (m) | Median berbobot frame (m) | Jarak ke garis zona min-maks (m) |",
      "|---|---|---|---|---|---|---|---|"]
for p in ps["pola"]:
    z = p["tinggi_voxel_m"]; k = p["per_kategori"]; j = p["jarak_ke_garis_zona_m"]
    L.append(f"| {p['pola']} | {f(p['jendela_x'][0], 2)}-{f(p['jendela_x'][1], 2)}; {f(p['jendela_y'][0], 2)}-{f(p['jendela_y'][1], 2)} | "
             f"{p['sel_merah']} | {k['a']}/{k['b']}/{k['c']}/{k['d']} | {z['n']} | {f(z['min'])} / {f(z['median'])} / {f(z['maks'])} | "
             f"{f(z['median_bobot_frame'])} | {f(j['min'])}-{f(j['maks'])} |")
L += ["", "Penyebab kedua pola tidak disimpulkan. Gambar: `hasil/peta_v2_tambahan_20261122/sel_merah/pilah_sel_merah_S04.png`.", "",
      "### 10.3 Kotak bowl di dekat acuan piring (3,5; 3,04)", "",
      "deteksi.csv peta v2 hanya menyimpan kelas teratas, jadi model dijalankan ulang dengan model dan parameter yang sama "
      f"(GPU, torch {bp['versi']['torch']}, ultralytics {bp['versi']['ultralytics']}) pada {bp['frame_dibaca']} frame S04 berurutan, dan skor kelas "
      "disimpan untuk anchor yang dipertahankan NMS (`scripts/skor_bowl_plate_S04.py`). "
      f"Jalan ulang sama persis dengan peta v2: {bp['cocok_frame_instance_kelas']}/{bp['deteksi_peta_v2']} deteksi cocok (frame, urutan, kelas), "
      f"selisih confidence maks {f(bp['selisih_conf_maks'], 4)}.", "",
      "| Besaran | n | min | median | rata-rata | maks |", "|---|---|---|---|---|---|"]
for nm, k in (("jarak deteksi bowl ke acuan piring (m)", "bowl_jarak_ke_acuan_piring_m"), ("skor bowl", "skor_bowl_pada_deteksi_bowl"),
              ("skor plate", "skor_plate_pada_deteksi_bowl")):
    s = bp[k]; L.append(f"| {nm} | {s['n']} | {f(s['min'], 4)} | {f(s['median'], 4)} | {f(s['rata'], 4)} | {f(s['maks'], 4)} |")
L.append(f"| skor cup (kelas skor tertinggi ke-2) | {len(cup)} | {f(cup.min(), 4)} | {f(np.median(cup), 4)} | {f(cup.mean(), 4)} | {f(cup.max(), 4)} |")
L += ["", f"- Frame dengan deteksi bowl: {bp['bowl_frame_peta_v2']} dari {bp['frame_peta_v2']} ({bp['bowl_deteksi_peta_v2']} deteksi, semuanya kotak bowl ini).",
      f"- Frame dengan deteksi plate (kelas teratas, conf >= 0,25): {bp['plate_frame_peta_v2']}.",
      f"- Frame dengan skor plate >= 0,25 pada kotak bowl: {bp['frame_skor_plate_ge_0_25']}; skor plate > skor bowl: {bp['frame_skor_plate_gt_skor_bowl']}.",
      f"- Kelas skor tertinggi ke-2 pada kotak bowl: {', '.join(f'{k} {v} frame' for k, v in bp['kelas_ke2_pada_deteksi_bowl'].items())}.",
      "- Skor = sigmoid per kelas YOLOv8 (bukan softmax; jumlah antar kelas tidak harus 1). Tidak disimpulkan apakah benda itu piring.",
      "", "### 10.4 Ukuran kotak benda S04", "",
      "Ukuran asli P x L x T benda belum pernah diberikan: [isi]. Satu-satunya ukuran asli yang ada adalah tinggi PERMUKAAN perabot di lembar "
      "'Tinggi perabot' (`data_L01-L12/Susunan_L01-L12_18kelas_campuran_ukur.xlsx`, diisi untuk susunan L 18 Nov; S04 direkam 17 Nov, "
      "perabot sama tetapi belum dikonfirmasi untuk S04). Dipasangkan hanya bila jelas (lihat `scripts/ukuran_kotak_S04.py`).", "",
      "| No | Kelas | Di dalam ruang | P x L kotak (m) | Tinggi kotak digambar (m) | z atas p95 (m) | P x L x T asli | Tinggi permukaan diukur (m) | p95 - permukaan (m) |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in uk:
    L.append(f"| {r['no']} | {r['kelas']} | {'ya' if r['di_dalam_ruang'] == 'True' else 'tidak'} | {f(r['panjang_kotak_m'])} x {f(r['lebar_kotak_m'])} | "
             f"{f(r['tinggi_kotak_digambar_m'])} | {f(r['z_atas_p95_m'])} | [isi] | {f(r['tinggi_permukaan_diukur_m'], 2)} | {f(r['selisih_p95_minus_permukaan_m'])} |")
L += ["", "Tinggi kotak digambar = z atas p95 - z bawah (z bawah 0 untuk table/bed, selain itu dasar p5 bila > 0). CSV: "
      "`hasil/peta_v2_tambahan_20261122/ukuran_kotak/ukuran_kotak_S04.csv`.", "", SELESAI]
blok = "\n".join(L)
txt = LAP.read_text()
if MULAI in txt:
    a, b = txt.index(MULAI), txt.index(SELESAI) + len(SELESAI)
    txt = txt[:a] + blok + txt[b:]
else:
    txt = txt.rstrip("\n") + "\n\n" + blok + "\n"
LAP.write_text(txt)
(TA / "hasil/2026-11-22_peta_v2_tambahan.md").write_text("# Peta v2 tambahan S04 (22 Nov 2026)\n\nSalinan bagian 10 `docs/laporan_peta_semantik.md`.\n\n"
                                                        + blok.replace(MULAI, "").replace(SELESAI, "").strip() + "\n")
print(blok)
