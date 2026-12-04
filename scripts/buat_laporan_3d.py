#!/usr/bin/env python3
"""Tulis bagian "Tampilan 3D" (bagian 8) di docs/laporan_peta_semantik.md dari berkas nyata di hasil/peta_semantik_v2_20261120/3d/.
Bagian ditulis di antara penanda PETA_3D (setelah bagian Peta v2); bagian lain tidak diubah. Salinan: 3d/laporan_3d.md.

  source ~/ta/venv_gpu/bin/activate && python scripts/buat_laporan_3d.py
"""
import csv
import json
from pathlib import Path

TA = Path(__file__).resolve().parent.parent
D3 = TA / "hasil" / "peta_semantik_v2_20261120" / "3d"
DOC = TA / "docs" / "laporan_peta_semantik.md"
MULAI, SELESAI = "<!-- PETA_3D_MULAI -->", "<!-- PETA_3D_SELESAI -->"
SESI = ["S04", "L11_terang", "L12_terang", "L11_redup", "L12_redup"]


def f(x, n=3):
    if x in ("", None):
        return "-"
    return f"{float(x):.{n}f}".replace(".", ",")


def main():
    P = json.load(open(D3 / "parameter_3d.json"))
    aw = list(csv.DictReader(open(D3 / "awan_titik_ringkasan.csv")))
    ck = list(csv.DictReader(open(D3 / "pemeriksaan_tinggi.csv")))
    L = [MULAI, "## 8. Tampilan 3D peta v2\n"]
    A = L.append
    A("Dibuat oleh `scripts/peta_v2_3d.py` (hanya membaca keluaran v2) -> `hasil/peta_semantik_v2_20261120/3d/`; bagian ini ditulis "
      "`scripts/buat_laporan_3d.py`. v1 dan v2 tidak diubah. **Hasil pendahuluan, belum final.**\n")
    A("### 8.1 Parameter (dikunci sebelum tampilan dibuat)\n")
    A(f"Berkas `3d/parameter_3d.json`, {P['ditulis']}.\n")
    A("| Parameter | Nilai |\n|---|---|")
    for k in ("pustaka", "lantai", "kotak_alas", "kotak_atas", "kotak_bawah", "gaya", "kamera"):
        A(f"| {k} | {P[k]} |")
    for k, v in P["awan_titik"].items():
        A(f"| awan_titik.{k} | {v} |")
    A(f"| png | dpi {P['png']['dpi']}; " + "; ".join(f"{a}: {b}" for a, b in P["png"]["sudut"].items()) + f"; gabungan: {P['png']['gabungan']} |")
    for k, v in P["pemeriksaan_tinggi"].items():
        A(f"| pemeriksaan_tinggi.{k} | {v} |")
    A("\nPerubahan setelah gambar dibuat (hanya tampilan, tidak ada angka yang berubah):\n")
    for s in P.get("perubahan_tampilan_setelah_render", []):
        A(f"- {s}")
    A("\n**Cara tinggi dihitung:** tinggi = persentil 95 koordinat z (ruangan, m) dari semua titik mask tererosi gabungan lintas frame "
      "(maks 300 titik per deteksi), dasar = persentil 5. Titik berasal dari kedalaman ZED NEURAL yang ditransformasikan dengan "
      "`kalibrasi_20261117.json`. Kotak 3D adalah ekstrusi tegak dari jejak lantai (kotak miring v2) dari z bawah ke z atas.\n")
    A("**Pustaka:** plotly 5.24.1 dipasang dengan `pip install --no-deps` ke `venv_gpu` (numpy tetap 1.26.4). HTML memuat plotly.js di dalam "
      "berkas (`include_plotlyjs=True`), sekitar 6,3 MB per sesi. Diuji tampil tanpa internet lewat WebKit2 GTK pada DISPLAY :1; di Firefox "
      "belum diuji: [isi]. Teks 'unpkg.com'/'cdn.plot.ly' yang ada di dalam berkas adalah bagian kode plotly.js untuk peta/rumus, tidak dipakai "
      "oleh grafik 3D ini. PNG statis memakai matplotlib (kaleido tidak terpasang).\n")

    A("### 8.2 Awan titik: sebelum dan sesudah pengurangan voxel\n")
    A("| Sesi | Titik di awan_titik_v2.ply | (titik benda) | Setelah voxel 5 cm | Di HTML (maks 40.000) | Ukuran HTML (MB) |\n"
      "|---|---:|---:|---:|---:|---:|")
    for r in aw:
        A(f"| {r['sesi']} | {r['titik_ply_sebelum']} | {r['titik_benda_sebelum']} | {r['titik_setelah_voxel']} | {r['titik_di_html']} | "
          f"{f(r['ukuran_html_mb'], 2)} |")
    A("\nSisanya titik abu-abu = voxel terisi okupansi (bukan benda). Nama berkas v2 adalah `awan_titik_v2.ply` "
      "(`awan_titik_kelas.ply` adalah berkas v1).\n")

    A("### 8.3 Pemeriksaan tinggi (jujur)\n")
    A("Data ukur manual (`posisi_ukur.csv`, `S04_posisi_ukur_koreksi.csv`) **tidak memuat tinggi benda**, jadi tinggi kotak belum bisa "
      "dibandingkan dengan tinggi asli: semua [isi]. Yang bisa dicek: dasar kotak (p5) terhadap tinggi alas acuan, dan nilai yang tidak wajar "
      "menurut aturan di 8.1. Benda statis tidak punya acuan.\n")
    A("| Sesi | Kelas | Jenis | Acuan | x | y | Dasar p5 | Tinggi p95 | Rentang z | Kotak digambar z | Tinggi alas acuan | Dasar - alas | "
      "Tinggi asli | Catatan |\n|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|")
    for r in ck:
        A(f"| {r['sesi']} | {r['kelas']} | {r['jenis']} | {r['acuan']} | {f(r['x'], 2)} | {f(r['y'], 2)} | {f(r['dasar_p5'])} | "
          f"{f(r['tinggi_p95'])} | {f(r['rentang_z'])} | {f(r['kotak_z0'], 2)} - {f(r['kotak_z1'], 2)} | {f(r['tinggi_alas_acuan'], 2)} | "
          f"{f(r['selisih_dasar_alas'])} | {r['tinggi_asli_benda']} | {r['catatan'] or '-'} |")
    n_l = sum("lantai" in r["catatan"] for r in ck)
    n_r = sum("rentang z" in r["catatan"] for r in ck)
    n_a = sum("alas" in r["catatan"] for r in ck)
    n_t = sum("minimum" in r["catatan"] for r in ck)
    A(f"\nJumlah tanda: setinggi/di bawah lantai {n_l}; rentang z > 0,50 m (benda dinamis) {n_r}; dasar tidak cocok alas (> 0,10 m) {n_a}; "
      f"kotak setebal minimum {n_t} (dari {len(ck)} benda di 5 sesi).\n")
    cat = D3 / "catatan_pembacaan_3d.md"
    if cat.exists():
        A(cat.read_text().strip() + "\n")

    A("### 8.4 Berkas\n")
    A("Per sesi di `hasil/peta_semantik_v2_20261120/3d/<sesi>/`: `peta3d_<sesi>.html` (interaktif, offline), `peta3d_<sesi>_miring.png`, "
      "`_depan.png`, `_atas.png` (220 dpi). Gabungan: `3d/peta3d_gabungan_terang_redup.png` (L11 dan L12, terang kiri, redup kanan). "
      "Tabel: `3d/awan_titik_ringkasan.csv`, `3d/pemeriksaan_tinggi.csv`, `3d/ringkasan_3d.json`.\n")
    A("![gabungan terang vs redup](../hasil/peta_semantik_v2_20261120/3d/peta3d_gabungan_terang_redup.png)\n")
    for s in SESI:
        A(f"![{s} miring](../hasil/peta_semantik_v2_20261120/3d/{s}/peta3d_{s}_miring.png)\n")

    A("### 8.5 Keterbatasan tampilan 3D\n")
    for s in [
        "Kotak adalah ekstrusi tegak dari jejak lantai (persegi panjang miring), bukan bentuk sebenarnya benda.",
        "Tinggi dan jejak berasal dari permukaan yang terlihat kamera; sisi belakang/bawah benda tidak terlihat dari kamera diam, sehingga ukuran "
        "bisa lebih kecil dan dasar meja/kasur tidak teramati (karena itu bawah table/bed ditetapkan 0).",
        "Tinggi asli benda tidak pernah diukur manual: kebenaran tinggi kotak belum divalidasi ([isi]).",
        "Beberapa benda di lantai punya titik di bawah z = 0 (lihat 8.3): kemungkinan bias kalibrasi yang berbeda di tiap bagian ruangan "
        "(RMSE titik K kalibrasi 0,122 m) atau titik lantai ikut masuk mask; belum dibuktikan.",
        "Benda kecil tetap lemah di model (spoon, fork, knife, rice_ladle, comb, hair_clip); tampilan 3D hanya menampilkan benda yang sudah ada di v2.",
        "Mask SAM (data latih/uji) belum diperiksa menyeluruh secara kuantitatif.",
        "Awan titik dikurangi (voxel 5 cm, maks 40.000 titik), jadi detail halus hilang.",
        "Hasil belum final.",
    ]:
        A(f"- {s}")
    A(SELESAI)
    txt = "\n".join(L) + "\n"
    (D3 / "laporan_3d.md").write_text("# Tampilan 3D peta v2 (20 Nov 2026)\n\n" + txt.replace("](../hasil/peta_semantik_v2_20261120/3d/", "]("))
    doc = DOC.read_text()
    if MULAI in doc:
        doc = doc[:doc.index(MULAI)] + txt + doc[doc.index(SELESAI) + len(SELESAI) + 1:]
    else:
        doc = doc.rstrip("\n") + "\n\n" + txt
    DOC.write_text(doc)
    print("tulis", DOC)


if __name__ == "__main__":
    main()
