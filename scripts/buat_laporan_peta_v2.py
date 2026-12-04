#!/usr/bin/env python3
"""Tulis bagian "Peta v2" dari berkas nyata di hasil/peta_semantik_v2_20261120/ (tidak mengarang angka).

- hasil/peta_semantik_v2_20261120/laporan_v2.md   (bagian v2 saja)
- hasil/2026-11-20_peta_semantik_v2.md            (salinan)
- docs/laporan_peta_semantik.md                   bagian di antara penanda PETA_V2 diganti/ditambahkan (bagian v1 tidak diubah)

  source ~/ta/venv_gpu/bin/activate && python scripts/buat_laporan_peta_v2.py
"""
import csv
import json
import math
import shutil
from pathlib import Path

TA = Path(__file__).resolve().parent.parent
OUT = TA / "hasil" / "peta_semantik_v2_20261120"
DOC = TA / "docs" / "laporan_peta_semantik.md"
MULAI, SELESAI = "<!-- PETA_V2_MULAI -->", "<!-- PETA_V2_SELESAI -->"
CATATAN = OUT / "catatan_pembacaan_v2.md"   # ditulis manual setelah membaca tabel (dugaan diberi tanda)


def f(x, n=3):
    if x in (None, "", "None"):
        return "-"
    x = float(x)
    return "-" if math.isnan(x) else f"{x:.{n}f}".replace(".", ",")


def main():
    P = json.load(open(OUT / "parameter_v2.json"))
    R = json.load(open(OUT / "ringkasan_v2.json"))
    L = []
    A = L.append
    A(MULAI)
    A("## 7. Peta v2 (lapisan okupansi + benda sebagai kotak)\n")
    A("Dibuat oleh `scripts/peta_v2_proses.py` (SVO -> deteksi, titik mask, okupansi) dan `scripts/peta_v2_analisis.py` "
      "(instance, konflik, gambar, HTML, ukur ulang); bagian ini ditulis `scripts/buat_laporan_peta_v2.py`. "
      "Keluaran di `hasil/peta_semantik_v2_20261120/`. Peta v1 (bagian 1-6, `hasil/peta_semantik_20261120/`) tidak diubah. "
      "**Hasil pendahuluan, belum final.**\n")
    A("### 7.1 Parameter (ditetapkan sebelum pipeline v2 dijalankan)\n")
    A(f"Berkas `parameter_v2.json`, {P['ditulis']}.\n")
    A("| Bagian | Parameter | Nilai |\n|---|---|---|")
    A(f"| deteksi | sama dengan v1 | {P['deteksi']} |")
    for k, v in P["A_okupansi"].items():
        if k == "warna":
            v = ", ".join(f"{a} {b}" for a, b in v.items())
        A(f"| A okupansi | {k} | {json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v} |")
    for k, v in P["B_instance"].items():
        A(f"| B instance | {k} | {v} |")
    for k, v in P["D_ukur_ulang"].items():
        A(f"| D ukur ulang | {k} | {v} |")
    A("\nTambahan saat menulis skrip analisis (sebelum hasil lengkap dilihat; hanya tampilan): voxel abu-abu di .ply = voxel terisi yang "
      "teramati di >= ceil(0,10 x frame okupansi) frame (aturan 10% yang sama dengan N); tampilan x -1,05..5,65 m, y -0,35..3,95 m agar "
      "kamera ikut terlihat. Pemeriksaan kode pada 31 frame pertama S04 (folder uji sementara, dibuang) menunjukkan deteksi v2 identik "
      "dengan v1 (434/434 deteksi sama).\n")

    A("### 7.2 Lapisan dasar (A) dan jumlah benda (B)\n")
    A("| Sesi | Frame | Frame okupansi | Sel kosong | Sel terisi | Sel belum diketahui | N (frame) | Instance sebelum konflik | Konflik | "
      "Benda di peta (statis / dinamis) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for s, r in R["peta"].items():
        A(f"| {s} | {r['n_frame']} | {r['n_frame_okupansi']} | {r['sel_kosong']} | {r['sel_terisi']} | {r['sel_belum']} | {r['N']} | "
          f"{r['instance_sebelum_konflik']} | {r['konflik']} | {r['instance']} ({r['statis']} / {r['dinamis']}) |")
    A(f"\nJumlah sel total {108 * 72} (108 x 72, 5 cm).\n")

    A("### 7.3 Daftar benda per sesi\n")
    A("Posisi = median pusat deteksi; ukuran = kotak miring (minAreaRect) dari titik mask persentil 5-95; tinggi = persentil 95 z.\n")
    A("| Sesi | Kelas | Jenis | x | y | Panjang x lebar (m) | Tinggi p95 (m) | Conf rata | Pengamatan | Status |\n"
      "|---|---|---|---:|---:|---|---:|---:|---:|---|")
    for s in R["peta"]:
        bj = json.load(open(OUT / s / "benda_v2.json"))
        for o in sorted(bj["benda"], key=lambda o: (not o["statis"], o["kelas"])):
            A(f"| {s} | {o['kelas']} | {'statis' if o['statis'] else 'dinamis'} | {f(o['x'], 2)} | {f(o['y'], 2)} | "
              f"{f(o['kotak_panjang'], 2)} x {f(o['kotak_lebar'], 2)} | {f(o['tinggi_p95'], 2)} | {f(o['conf_rata'])} | "
              f"{o['jumlah_pengamatan']} | {o.get('status', '-')} |")

    A("\n### 7.4 Konflik kelas (dua kelas berbeda, pusat 3D < 0,30 m)\n")
    if R["konflik"]:
        A("| Sesi | Dipertahankan (conf) | Dikeluarkan (conf) | Jarak pusat 3D (m) | x | y | Pengamatan yang dikeluarkan |\n"
          "|---|---|---|---:|---:|---:|---:|")
        for k in R["konflik"]:
            A(f"| {k['sesi']} | {k['kelas_dipertahankan']} ({f(k['conf_dipertahankan'])}) | {k['kelas_dikeluarkan']} "
              f"({f(k['conf_dikeluarkan'])}) | {f(k['jarak_pusat_3d_m'])} | {f(k['x'], 2)} | {f(k['y'], 2)} | {k['pengamatan_dikeluarkan']} |")
    else:
        A("Tidak ada konflik.")

    A("\n### 7.5 Ukur ulang (D): galat per acuan, dari pusat instance (satu nilai per benda)\n")
    A("e_p dan e_d memakai definisi lama (`analisis_galat.py`), tetapi dari SATU pusat instance per benda, bukan per frame seperti v1. "
      "Kolom 'e_d alas' = tambahan, z acuan = tinggi alas, BUKAN definisi resmi.\n")
    A("| Sesi | Benda | Kelas | z alas | Muncul (label benar <= 0,5 m) | x inst | y inst | e_p (m) | e_d (m) | e_d alas (tambahan) | Pengamatan |\n"
      "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in R["per_acuan"]:
        A(f"| {r['sesi']} | {r['benda']} | {r['kelas']} | {f(r['z_alas'], 2)} | {'ya' if r['muncul'] else 'tidak'} | {f(r.get('x_inst'), 2)} | "
          f"{f(r.get('y_inst'), 2)} | {f(r.get('e_p'))} | {f(r.get('e_d'))} | {f(r.get('e_d_alas_tambahan'))} | {r.get('pengamatan', '-')} |")
    A("\n### 7.6 Per kelas dan gabungan (terang dan redup terpisah)\n")
    A("n = jumlah benda acuan yang muncul (satu sampel per benda).\n")
    A("| Kelompok | Kelas | Muncul / acuan | n | MAE e_p | maks e_p | % e_p <= 15 cm | MAE e_d | % e_d <= 15 cm |\n"
      "|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in R["per_kelas"]:
        b = "**" if r["kelas"] == "SEMUA" else ""
        A(f"| {b}{r['kelompok']}{b} | {b}{r['kelas']}{b} | {r['muncul']}/{r['acuan']} | {r['n']} | {f(r.get('mae_ep'))} | "
          f"{f(r.get('maks_ep'))} | {f(r.get('pct_ep'), 1)} | {f(r.get('mae_ed'))} | {f(r.get('pct_ed'), 1)} |")
    A("\n### 7.7 Benda dinamis yang tidak cocok dengan acuan\n")
    if R["objek_tidak_cocok"]:
        A("| Sesi | Kelas | Kategori (aturan v1) | x | y | Pengamatan | Conf rata |\n|---|---|---|---:|---:|---:|---:|")
        for r in R["objek_tidak_cocok"]:
            A(f"| {r['sesi']} | {r['kelas']} | {r['status']} | {f(r['x'], 2)} | {f(r['y'], 2)} | {r['n']} | {f(r['conf_rata'])} |")
    else:
        A("Tidak ada.")

    A("\n### 7.8 Perbandingan v1 dan v2\n")
    A("Cara hitung berbeda: v1 e_p/e_d dihitung PER FRAME (gerbang 1,0 m, n = frame x benda); v2 dari SATU pusat instance per benda "
      "(gerbang 0,5 m). 'Muncul' memakai gerbang 0,5 m di keduanya; v1 tidak memakai pasangan satu-satu dan tidak menyelesaikan konflik.\n")
    A("| Kelompok | Acuan | Muncul v1 | Muncul v2 | MAE e_p v1 (n frame) | MAE e_p v2 (n benda) | % e_p <= 15 cm v1 / v2 | MAE e_d v1 / v2 | "
      "PALSU v1 / v2 | Tak cocok v1 / v2 | Konflik v2 |\n|---|---:|---:|---:|---|---|---|---|---|---|---:|")
    for b in R["banding"]:
        A(f"| {b['kelompok']} | {b['acuan']} | {b['muncul_v1']} | {b['muncul_v2']} | {f(b['mae_ep_v1'])} ({b['n_v1_sampel_frame']}) | "
          f"{f(b['mae_ep_v2'])} ({b['n_v2_instance']}) | {f(b['pct_ep_v1'], 1)} / {f(b['pct_ep_v2'], 1)} | {f(b['mae_ed_v1'])} / {f(b['mae_ed_v2'])} | "
          f"{b['palsu_v1']} / {b['palsu_v2']} | {b['tak_cocok_v1']} / {b['tak_cocok_v2']} | {b['konflik_v2']} |")
    if CATATAN.exists():
        A("\n" + CATATAN.read_text().strip() + "\n")

    A("\n### 7.9 Gambar dan berkas\n")
    A("Per sesi di `hasil/peta_semantik_v2_20261120/<sesi>/`: `peta_v2_atas.png`, `peta_v2_tinjauan.png` (+ ukuran manual), "
      "`peta_v2_<sesi>.html` (mandiri, tanpa internet), `benda_v2.json` (kotak, tinggi, confidence, pengamatan, konflik), "
      "`okupansi_keadaan.npy` (0 belum diketahui, 1 kosong, 2 terisi; indeks [ix, iy]), `okupansi_logodds.npy`, `okupansi_dasar.png`, "
      "`awan_titik_v2.ply` (titik benda berwarna per kelas + voxel terisi abu-abu), `deteksi.csv`, `titik_deteksi.npz`, `waktu.csv`. "
      "Tabel: `v2_galat_per_acuan.csv`, `v2_galat_per_kelas.csv`, `v2_objek_tidak_cocok.csv`, `v2_konflik.csv`, `v1_v2_banding.csv`.\n")
    for s in R["peta"]:
        A(f"![{s} v2](../hasil/peta_semantik_v2_20261120/{s}/peta_v2_tinjauan.png)\n")

    A("### 7.10 Keterbatasan v2 (apa adanya)\n")
    for s in [
        "Benda kecil (spoon, fork, knife, rice_ladle, comb, hair_clip) tetap lemah: v2 memakai deteksi yang sama persis dengan v1, jadi "
        "benda yang tidak terdeteksi di v1 juga tidak ada di v2. v2 hanya mengubah cara menggabung dan menggambar.",
        "Mask SAM (data latih/uji) belum diperiksa menyeluruh secara kuantitatif.",
        "Kamera diam di satu tempat (x -0,78 m, z 2,32 m): bagian di belakang/bawah perabot tidak pernah terlihat dan tetap 'belum diketahui'; "
        "sel di bawah meja tercatat 'terisi' karena tampak atas memproyeksikan permukaan meja ke lantai.",
        "Kotak benda dibuat dari titik permukaan yang terlihat kamera, bukan bentuk utuh; panjang/lebar benda yang tertutup sebagian lebih kecil "
        "dari aslinya. Ukuran benda tidak diukur manual, jadi ukuran kotak belum divalidasi: [isi].",
        f"h_min {P['A_okupansi']['h_min_m']} m dipilih dari pita lantai S00 (lantai terbaca ~6 cm di atas 0); benda setinggi < 15 cm "
        "tidak masuk lapisan terisi.",
        "Galat v2 hanya satu sampel per benda yang muncul; jumlah benda sedikit, jadi persentase sangat peka.",
        "Aturan konflik bisa mengeluarkan label yang benar bila label salah punya confidence lebih tinggi.",
        "Kecepatan pipeline v2 (dengan okupansi) belum dioptimalkan; diukur dari SVO, bukan kamera langsung.",
        "Satu susunan per sesi, 3 sesi terang dan 2 redup; hasil belum final.",
    ]:
        A(f"- {s}")
    A(SELESAI)
    txt = "\n".join(L) + "\n"
    (OUT / "laporan_v2.md").write_text("# Laporan peta semantik v2 (20 Nov 2026)\n\n" + txt.replace("](../hasil/peta_semantik_v2_20261120/", "]("))
    (TA / "hasil" / "2026-11-20_peta_semantik_v2.md").write_text("# Peta semantik v2 (20 Nov 2026)\n\n" + txt.replace("](../hasil/", "]("))
    doc = DOC.read_text()
    if MULAI in doc:
        doc = doc[:doc.index(MULAI)] + txt + doc[doc.index(SELESAI) + len(SELESAI) + 1:]
    else:
        doc = doc.rstrip("\n") + "\n\n" + txt
    DOC.write_text(doc)
    print("tulis", DOC)


if __name__ == "__main__":
    main()
