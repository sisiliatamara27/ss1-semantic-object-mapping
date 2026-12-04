#!/usr/bin/env python3
"""Tulis bagian 9 (gambar 3D rapi + pemeriksaan isi 2a-2c) di docs/laporan_peta_semantik.md, di antara penanda PETA_3D_RAPI,
dari berkas nyata di hasil/peta_semantik_v2_20261120/3d/rapi/. Bagian lain tidak diubah. Salinan: 3d/rapi/laporan_rapi.md.

  source ~/ta/venv_gpu/bin/activate && python scripts/buat_laporan_3d_rapi.py
"""
import csv
import json
from pathlib import Path

TA = Path(__file__).resolve().parent.parent
R = TA / "hasil" / "peta_semantik_v2_20261120" / "3d" / "rapi"
DOC = TA / "docs" / "laporan_peta_semantik.md"
MULAI, SELESAI = "<!-- PETA_3D_RAPI_MULAI -->", "<!-- PETA_3D_RAPI_SELESAI -->"
SESI = ["S04", "L11_terang", "L12_terang", "L11_redup", "L12_redup"]


def f(x, n=3):
    return "-" if x in ("", None) else f"{float(x):.{n}f}".replace(".", ",")


def main():
    P = json.load(open(R / "parameter_rapi.json"))
    C = json.load(open(R / "pemeriksaan_isi.json"))
    aw = list(csv.DictReader(open(R / "awan_titik_rapi.csv")))
    sel = list(csv.DictReader(open(R / "sel_terisi_luar_kotak_ringkasan.csv")))
    L = [MULAI, "## 9. Gambar 3D versi rapi dan pemeriksaan isi\n"]
    A = L.append
    A("Dibuat `scripts/peta_v2_3d_rapi.py` -> `hasil/peta_semantik_v2_20261120/3d/rapi/`; bagian ini ditulis `scripts/buat_laporan_3d_rapi.py`. "
      "Deteksi, parameter, dan angka v2/3D tidak diubah; gambar 3D lama (`3d/<sesi>/`) tidak ditimpa. **Hasil belum final.**\n")
    A("### 9.1 Perubahan tampilan\n")
    A(f"Parameter tampilan `3d/rapi/parameter_rapi.json` ({P['ditulis']}).\n")
    for k in ("label", "versi", "awan_titik_benda", "awan_titik_terisi_abu", "tampak_depan", "tampak_atas", "acuan_S04"):
        A(f"- {k}: {P[k]}")
    A("- Setelah melihat gambar pertama (hanya tampilan): label digambar di tingkat figure agar tidak tertutup permukaan 3D, batas label = "
      "kotak layar kubus data (agar tidak menimpa tulisan sumbu), dan tahap cadangan penempatan label tanpa aturan titik benda lain.\n")
    A("| Sesi | Titik terisi di .ply | Setelah voxel 15 cm | Titik benda di .ply | Setelah voxel 5 cm | Maks titik benda di PNG |\n"
      "|---|---:|---:|---:|---:|---:|")
    for r in aw:
        A(f"| {r['sesi']} | {r['titik_terisi_ply']} | {r['titik_terisi_voxel_15cm']} | {r['titik_benda_ply']} | {r['titik_benda_voxel_5cm']} | "
          f"{r['maks_titik_benda_png']} |")
    A("\n### 9.2 Pemeriksaan 2a: apakah ada dua 'table' berdempetan di S04?\n")
    A("| x | y | z | Pengamatan (frame) | Deteksi | Jejak p x l (m) | Di dalam ruang |\n|---:|---:|---:|---:|---:|---|---|")
    for t in C["a_table"]:
        A(f"| {f(t['x'], 2)} | {f(t['y'], 2)} | {f(t['z'], 2)} | {t['pengamatan']} | {t['deteksi']} | {f(t['panjang'], 2)} x {f(t['lebar'], 2)} | "
          f"{'ya' if t['di_dalam_ruang'] else 'tidak'} |")
    A(f"\nJarak (x,y) terkecil antar instance table: **{f(C['a_jarak_min'])} m**, lebih besar dari ambang gabung {f(C['a_ambang_gabung'], 2)} m. "
      "Jadi **tidak ada dua instance table yang lebih dekat dari ambang gabung** di S04.\n")
    A("Yang ditemukan justru kebalikannya: dua deteksi table di frame yang SAMA digabung menjadi satu instance (karena jaraknya < 0,30 m):\n")
    A("| Instance (x; y) | Deteksi | Frame berbeda | Frame berisi 2 deteksi | Jarak antar 2 deteksi se-frame median (min-maks) m | "
      "Conf median deteksi 1 / 2 |\n|---|---:|---:|---:|---|---|")
    for d in C["a_satu_instance_dua_deteksi"]:
        A(f"| {f(d['x'], 2)}; {f(d['y'], 2)} | {d['deteksi']} | {d['frame_berbeda']} | {d['frame_dua_deteksi']} | {f(d['jarak_se_frame_median'])} "
          f"({f(d['jarak_se_frame_min'])}-{f(d['jarak_se_frame_maks'])}) | {f(d['conf_median_deteksi_1'])} / {f(d['conf_median_deteksi_2'])} |")
    A("\nKeduanya di luar ruang 5,4 x 3,6 m (y > 3,6). Penyebab dua deteksi per frame (dua meja nyata berdekatan atau satu meja dideteksi dua kali): [isi]. "
      "Di dalam ruang, setiap instance table berasal dari tepat satu deteksi per frame.\n")
    b = C["b_bowl"][0]; cb = C["b_conf_bowl_deteksi"]
    A("### 9.3 Pemeriksaan 2b: kotak 'bowl' S04 dan acuan piring\n")
    A(f"- Pusat instance bowl: ({f(b['x'], 3)}; {f(b['y'], 3)}), {b['pengamatan']} frame. Acuan piring: ({f(C['b_acuan_piring'][0], 2)}; "
      f"{f(C['b_acuan_piring'][1], 2)}). **Jarak = {f(b['jarak_ke_acuan_piring'])} m.**")
    A(f"- Confidence kelas bowl pada deteksi itu ({cb['n']} deteksi dari deteksi.csv): rata-rata {f(cb['rata'])}, median {f(cb['median'])}, "
      f"min {f(cb['min'])}, maks {f(cb['maks'])}.")
    A(f"- Deteksi kelas plate di seluruh S04: **{C['b_deteksi_plate_S04']}**.")
    A("- Confidence kelas plate untuk kotak yang sama: **[isi]**. deteksi.csv hanya menyimpan kelas teratas per kotak; skor kelas lain tidak "
      "disimpan. Untuk mendapatkannya, keluaran mentah model pada frame S04 harus dibaca ulang (belum dilakukan).")
    A("- Tidak ditarik kesimpulan penyebab.\n")
    A("### 9.4 Pemeriksaan 2c: sel 'terisi' yang tidak berada di bawah kotak benda\n")
    A("Hitungan utama: sel terisi yang pusatnya di luar semua jejak benda (benda_v2.json). Rincian (ditambahkan setelah melihat gambar, "
      "hanya deskriptif): 'menempel kotak' = <= 0,15 m dari jejak benda terdekat; 'tepi ruang' = <= 0,15 m dari batas ruang (dan tidak menempel kotak); "
      "'terpisah' = sisanya.\n")
    A("| Sesi | Sel terisi | Di luar kotak | % dari terisi | Menempel kotak | Tepi ruang | Terpisah | % terpisah dari terisi |\n"
      "|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sel:
        A(f"| {r['sesi']} | {r['sel_terisi']} | {r['sel_terisi_luar_kotak']} | {f(r['persen'], 1)} | {r['menempel_kotak']} | {r['tepi_ruang']} | "
          f"{r['terpisah']} | {f(r['persen_terpisah_dari_terisi'], 1)} |")
    A("\nDaftar sel lengkap: `3d/rapi/sel_terisi_luar_kotak.csv` (ix, iy, x, y, jarak ke kotak, kategori); gambar `3d/rapi/<sesi>/sel_terisi_luar_kotak_<sesi>.png` "
      "(merah). Uraian saling lepas untuk S04 ada di 9.4a; penyebab sel di luar kotak tidak ditebak. "
      "Mana yang benar-benar derau: [isi] (perlu dicek dengan mata pada gambar kamera).\n")
    U = R / "uraian_S04" / "uraian.json"
    if U.exists():
        u = json.load(open(U))
        kp = {int(r["id"]): r for r in csv.DictReader(open(R / "uraian_S04" / "komponen_c.csv"))}
        A("### 9.4a Uraian 495 sel S04 ke kategori saling lepas\n")
        A("Dari `sel_terisi_luar_kotak.csv` S04 (`scripts/uraian_sel_S04.py`). Urutan aturan: (a) jarak pusat sel ke jejak benda terdekat <= 0,15 m "
          "(bingkai); (b) bukan (a) dan y pusat < 0,10 m (tepi belakang); (c) sisanya. Hanya data, tanpa menebak benda.\n")
        A("| Kategori | Sel | % dari " + str(u["n"]) + " |\n|---|---:|---:|")
        for (k, v), pk in zip(u["kategori"].items(), "abc"):
            A(f"| {k.replace('_', ' ')} | {v} | {f(u['persen'][pk], 1)} |")
        A(f"\n(c) terdiri dari {u['c_jumlah_komponen']} komponen terhubung (8 tetangga): {u['c_terisolasi_sel']} sel terisolasi (komponen 1-2 sel) "
          f"dan {u['c_kelompok_sel']} sel dalam komponen >= 3 sel.\n")
        A("Dua pola di (c) (jendela pencarian dari permintaan: y 1,70-1,85 untuk garis horizontal; x 1,25-1,55 untuk garis lengkung; "
          "hanya komponen >= 3 sel):\n")
        A("| Pola | Komponen | Sel | x min - maks (m) | y min - maks (m) | x rata | y rata |\n|---|---|---:|---|---|---:|---:|")
        for p_ in u["pola"]:
            for k in p_["komponen"]:
                c = kp[k]
                A(f"| {p_['pola']} | {k} | {c['sel']} | {f(c['x_min'], 2)} - {f(c['x_maks'], 2)} | {f(c['y_min'], 2)} - {f(c['y_maks'], 2)} | "
                  f"{f(c['x_rata'], 2)} | {f(c['y_rata'], 2)} |")
            A(f"| **{p_['pola']} (gabungan)** | | **{p_['sel']}** | {f(p_['x_min'], 2)} - {f(p_['x_maks'], 2)} | {f(p_['y_min'], 2)} - {f(p_['y_maks'], 2)} | | |")
        A("\nGaris lengkung terdiri dari dua komponen yang bersambung secara visual: satu tegak (x 1,20-1,45; y 2,45-3,30) dan satu mendatar di dekat "
          "tepi bawah ruang (x 0,65-1,45; y 3,35-3,60). Batas nilai tepi = tepi sel (pusat +/- 0,025 m). Benda penyebabnya: [isi]. "
          "Data per sel: `3d/rapi/uraian_S04/sel_kategori.csv`, komponen: `komponen_c.csv`, gambar: `uraian_sel_S04.png`.\n")
        A("![uraian S04](../hasil/peta_semantik_v2_20261120/3d/rapi/uraian_S04/uraian_sel_S04.png)\n")
    A("### 9.5 Gambar versi rapi\n")
    A("Per sesi di `3d/rapi/<sesi>/`: `peta3d_<sesi>_{miring,depan,atas}_{dengan_titik,tanpa_titik}.png` (220 dpi). "
      "Gabungan: `3d/rapi/peta3d_gabungan_terang_redup_{dengan_titik,tanpa_titik}.png`. Tampak atas S04 memuat tanda x acuan.\n")
    A("Versi tambahan `3d/rapi/peta3d_gabungan_terang_redup_tanpa_titik_tegas.png` (versi tanpa_titik sebelumnya tidak ditimpa): kotak benda "
      "dinamis (doll, plate, tupperware, book, cup, hair_clip) diberi isi alfa 0,6 (sebelumnya 0,2) dan garis putus-putus 3,0 (sebelumnya 1,4), "
      "warna kelas sama. Karena benda dinamis rendah dan tertutup sel lantai pada penggambaran 3D matplotlib, tepi dan permukaan atasnya digambar "
      "ulang di lapisan atas dari proyeksi koordinat yang sama; akibatnya kotak dinamis selalu tampak di depan, juga bila sebenarnya tertutup "
      "benda lain (mis. cup di depan meja).\n")
    A("![gabungan tegas](../hasil/peta_semantik_v2_20261120/3d/rapi/peta3d_gabungan_terang_redup_tanpa_titik_tegas.png)\n")
    A("![S04 atas](../hasil/peta_semantik_v2_20261120/3d/rapi/S04/peta3d_S04_atas_tanpa_titik.png)\n")
    A("![S04 sel luar kotak](../hasil/peta_semantik_v2_20261120/3d/rapi/S04/sel_terisi_luar_kotak_S04.png)\n")
    A(SELESAI)
    txt = "\n".join(L) + "\n"
    (R / "laporan_rapi.md").write_text("# Gambar 3D rapi dan pemeriksaan isi (20 Nov 2026)\n\n" +
                                       txt.replace("](../hasil/peta_semantik_v2_20261120/3d/rapi/", "]("))
    doc = DOC.read_text()
    if MULAI in doc:
        doc = doc[:doc.index(MULAI)] + txt + doc[doc.index(SELESAI) + len(SELESAI) + 1:]
    else:
        doc = doc.rstrip("\n") + "\n\n" + txt
    DOC.write_text(doc)
    print("tulis", DOC)


if __name__ == "__main__":
    main()
