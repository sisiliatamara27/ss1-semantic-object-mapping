#!/usr/bin/env python3
"""Tulis docs/laporan_peta_semantik.md dari berkas hasil (tanpa angka dari ingatan).
  source ~/ta/venv_gpu/bin/activate && python scripts/buat_laporan_peta.py
"""
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

TA = Path(__file__).resolve().parent.parent
OUT = TA / "hasil" / "peta_semantik_20261120"
KB = TA / "runs/L01-L13_seg_20261120/jetson_20261120/kebocoran"
KEL = {"S04": "terang S04 lab", "L11_terang": "terang L11+L12", "L12_terang": "terang L11+L12",
       "L11_redup": "redup L11+L12", "L12_redup": "redup L11+L12"}


def f(x, n=3):
    if x in (None, "", "None"):
        return "-"
    return f"{float(x):.{n}f}".replace(".", ",")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main():
    P = json.load(open(OUT / "parameter_ditetapkan.json"))
    D = json.load(open(OUT / "kondisi_daya.json"))
    S = json.load(open(OUT / "ringkasan_analisis.json"))
    gb = rd(OUT / "galat_per_benda.csv"); gk = rd(OUT / "galat_per_kelas.csv")
    qa = rd(OUT / "kualitas_acuan.csv"); oc = rd(OUT / "objek_tidak_cocok.csv"); kc = rd(OUT / "kecepatan_pipeline.csv")
    kl_s04 = rd(TA / "scan_20261117/S04/galat_S04_20261118_000012_ringkasan.csv")
    kl_lama = rd(TA / "scan_20261111/s04/galat_s04_20261114_215453_ringkasan.csv")
    kb = json.load(open(KB / "hasil_kebocoran.json")); km = rd(KB / "kemiripan_uji_vs_latih.csv")
    L = []; A = L.append
    A("# Laporan peta semantik OFFLINE (20 Nov 2026)\n")
    A("Dibuat oleh `scripts/buat_laporan_peta.py` dari berkas di `hasil/peta_semantik_20261120/` dan "
      "`runs/L01-L13_seg_20261120/jetson_20261120/kebocoran/`. Semua dari rekaman SVO tersimpan (tidak ada mode live). "
      "Yang tidak diketahui ditulis [isi]. **Hasil pendahuluan, belum final.**\n")
    A("## 1. Parameter (ditetapkan SEBELUM deteksi dijalankan)\n")
    A(f"Berkas `parameter_ditetapkan.json` ditulis {P['ditulis']}.\n")
    A("| Parameter | Nilai |\n|---|---|")
    for k in ["model", "backend", "conf", "iou", "imgsz", "retina_masks", "max_det", "alasan_conf_iou", "depth", "erosi_mask",
              "titik_valid", "posisi_instance", "kelas_statis", "grid_titik", "N_statis", "lapisan_dinamis", "ukuran_benda",
              "pencocokan_galat", "e_p_e_d", "e_d_tambahan", "benda_di_peta", "objek_palsu", "kebocoran_ambang"]:
        A(f"| {k} | {json.dumps(P[k], ensure_ascii=False) if not isinstance(P[k], str) else P[k]} |")
    A(f"| kalibrasi | `seg_3d_map/kalibrasi_20261117.json` untuk S04, L11, L12 (kamera posisi baru) |")
    A(f"| ruang | x 0-5,4 m, y 0-3,6 m, O = K1, sel 5 cm (108 x 72) |\n")
    A("Sesi: terang = S04 lab (17 Nov, 600 frame), L11_terang, L12_terang; redup = L11_redup, L12_redup. "
      "Acuan: S04 `S04_posisi_ukur_koreksi.csv`; L11 benda zona Dapur (A) + Ruang makan (B) (10); L12 zona Ruang makan (B) (5).\n")
    A("N per sesi (= ceil(0,10 x frame)): " + ", ".join(f"{s} {v['N']} dari {v['N_frame']} frame" for s, v in S["peta"].items()) + ".\n")

    A("## 2. Langkah 3: galat posisi (hasil MODEL best.pt + depth ZED)\n")
    A("e_p dan e_d sesuai `seg_3d_map/analisis_galat.py`. n = jumlah sampel (frame x benda yang terdeteksi dan cocok <= 1,0 m). "
      "Kolom 'e_d alas (tambahan)' memakai z acuan = tinggi alas; BUKAN definisi resmi, hanya untuk menjelaskan benda di atas meja/rak.\n")
    A("### 2a. Per benda\n")
    A("| Sesi | Benda | Kelas | z alas (m) | Frame terdeteksi | MAE e_p (m) | % e_p <= 15 cm | MAE e_d (m) | % e_d <= 15 cm | MAE e_d alas (tambahan) |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in gb:
        A(f"| {r['sesi']} | {r['benda']} | {r['kelas']} | {f(r['z_alas'],2)} | {r['frame_terdeteksi']}/{r['n_frame']} | {f(r.get('mae_ep'))} | "
          f"{f(r.get('pct_ep'),1)} | {f(r.get('mae_ed'))} | {f(r.get('pct_ed'),1)} | {f(r.get('mae_ed_alas_tambahan'))} |")
    A("\n### 2b. Per kelas dan gabungan (terang dan redup terpisah)\n")
    A("| Kelompok | Kelas | n | MAE e_p | RMSE e_p | maks e_p | % e_p <= 15 cm | MAE e_d | RMSE e_d | % e_d <= 15 cm |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in gk:
        b = "**" if r["kelas"] == "SEMUA" else ""
        A(f"| {b}{r['kelompok']}{b} | {b}{r['kelas']}{b} | {r['n']} | {f(r.get('mae_ep'))} | {f(r.get('rmse_ep'))} | {f(r.get('maks_ep'))} | "
          f"{f(r.get('pct_ep'),1)} | {f(r.get('mae_ed'))} | {f(r.get('rmse_ed'))} | {f(r.get('pct_ed'),1)} |")
    A("\nCatatan pembacaan (dugaan dari gambar peta, belum dibuktikan):\n")
    A("- Gabungan hanya berisi benda yang TERDETEKSI. Banyak benda acuan tidak terdeteksi sama sekali (lihat 2a dan bagian 4), jadi galat gabungan "
      "tidak mewakili semua benda.")
    A("- L12 terang/redup 'piring' (plate) dicocokkan pada jarak sekitar 0,38-0,41 m; posisi deteksi itu lebih dekat ke hanger L12 (3,06; 2,41) "
      "daripada ke piring (3,05; 2,57), jadi kemungkinan salah cocok (hanger dibaca plate), bukan galat posisi murni.")
    A("- e_d resmi untuk benda di atas meja (z alas 0,8 m) besar karena d acuan dihitung ke titik lantai (x, y, 0); kolom tambahan menunjukkan "
      "selisih itu sebagian besar berasal dari tinggi alas.\n")
    A("### 2c. Pembanding TERPISAH: titik DIKLIK MANUAL (bukan hasil model)\n")
    A("Cara dan data berbeda: piksel titik dipilih manusia, depth ZED pada patch 9x9 di piksel itu; tidak ada deteksi model.\n")
    for judul, rows, ket in [("S04 lab, klik manual (kamera posisi baru, `kalibrasi_20261117.json`, acuan koreksi)", kl_s04,
                              "`scan_20261117/S04/galat_S04_20261118_000012_ringkasan.csv`"),
                             ("s04 lama, klik manual (kamera posisi LAMA 11 Nov, `kalibrasi.json`, acuan diukur dari O)", kl_lama,
                              "`scan_20261111/s04/galat_s04_20261114_215453_ringkasan.csv`")]:
        A(f"**{judul}** - sumber {ket}\n")
        A("| Titik | n | MAE e_p (m) | % e_p <= 15 cm | MAE e_d (m) | % e_d <= 15 cm |\n|---|---:|---:|---:|---:|---:|")
        for r in rows:
            A(f"| {r['titik']} | {r['n_valid']} | {f(r['MAE_ep_m'])} | {f(r['persen_ep_le_15cm'],1)} | {f(r['MAE_ed_m'])} | {f(r['persen_ed_le_15cm'],1)} |")
        A("")
    A("**Catatan model bantu (bukan model ini) di s04 lama** (`hasil/2026-11-15_peta_s04.md`): boneka terdeteksi 7 dari 30 frame, e_p 0,181 m; "
      "piring dan tuperware tidak terdeteksi.\n")

    A("## 3. Langkah 4: peta\n")
    A("Bentuk keluaran yang diminta dosen pembimbing: [isi]. Dibuat dua bentuk: (1) grid 2D tampak atas + daftar benda JSON, (2) awan titik 3D .ply.\n")
    A("| Sesi | Cahaya | N (frame) | Sel statis terisi | Benda dinamis di peta | Voxel di .ply |\n|---|---|---:|---:|---:|---:|")
    for s, v in S["peta"].items():
        A(f"| {s} | {KEL[s].split()[0]} | {v['N']} | {v['sel_statis']} | {v['n_dinamis']} | {v['voxel']} |")
    A("\nBerkas per sesi (`hasil/peta_semantik_20261120/<sesi>/`): `grid_label.npy` (indeks kelas, -1 kosong), `grid_jumlah.npy` "
      "(jumlah frame), `benda.json` (lapisan dinamis: kelas, x, y, z, ukuran, jumlah pengamatan, status; klaster statis), "
      "`awan_titik_kelas.ply` (voxel 5 cm berwarna per kelas, pengamatan >= N), `peta_atas.png`, `peta_tinjauan.png` (+ ukuran manual), "
      "`deteksi.csv`, `waktu.csv`.\n")
    for s in S["peta"]:
        A(f"![{s}](../hasil/peta_semantik_20261120/{s}/peta_tinjauan.png)\n")

    A("## 4. Langkah 5: kualitas peta\n")
    A("### 5a. Benda acuan yang muncul di peta dengan label benar (klaster kelas sama <= 0,5 m)\n")
    agg = defaultdict(lambda: [0, 0])
    for r in qa:
        k = (KEL[r["sesi"]], r["kelas"]); agg[k][1] += 1; agg[k][0] += r["muncul"] == "True"
    A("| Kelompok | Kelas | Muncul / acuan | % |\n|---|---|---:|---:|")
    for g in ["terang S04 lab", "terang L11+L12", "redup L11+L12"]:
        tot = [0, 0]
        for (gg, k), (m, n) in sorted(agg.items()):
            if gg == g:
                A(f"| {g} | {k} | {m}/{n} | {f(100*m/n,0)} |"); tot[0] += m; tot[1] += n
        A(f"| **{g}** | **SEMUA** | **{tot[0]}/{tot[1]}** | **{f(100*tot[0]/tot[1],0)}** |")
    A("\n### 5b. Klaster dinamis yang tidak cocok dengan acuan\n")
    A("| Sesi | Kelas | Kategori (aturan) | x | y | Pengamatan |\n|---|---|---|---:|---:|---:|")
    for r in oc:
        A(f"| {r['sesi']} | {r['kelas']} | {r['status']} | {f(r['x'],2)} | {f(r['y'],2)} | {r['n']} |")
    cnt = defaultdict(int)
    for r in oc:
        if r["status"] == "PALSU":
            cnt[(KEL[r["sesi"]], r["kelas"])] += 1
    A("\nJumlah PALSU per kelas: " + (", ".join(f"{g} {k}: {n}" for (g, k), n in sorted(cnt.items())) or "0") + ".\n")
    A("Dugaan dari gambar (belum dibuktikan): S04 'bowl' (3,39; 3,03) berada di posisi piring acuan (3,5; 3,04) -> piring kemungkinan dibaca bowl; "
      "S04 'pot' (1,62; 2,26) bertumpuk dengan boneka -> boneka kemungkinan diberi dua label; L12 'doll' (3,39; 3,03) dekat panci acuan (3,47; 3,07). "
      "Klaster statis (table, bed, dish_rack, water_gallon) tidak dinilai benar/palsu karena posisi perabot tidak diukur.\n")
    A("### 5c. Kecepatan pipeline LENGKAP (bukan hanya model)\n")
    A(f"Tahap: baca ZED (grab SVO + gambar kiri + XYZ NEURAL) + inferensi best.pt (PyTorch GPU FP32, retina_masks) + proyeksi (erosi mask, "
      f"median, R/t, ukuran) + pembaruan peta (grid + voxel + tulis CSV). 10 frame pertama dibuang. Mode daya: **{D['nvpmodel'].replace('NV Power Mode: ','')}**, "
      f"jetson_clocks: **{D['jetson_clocks']}**, GPU {D['gpu_min_hz']//1000000}-{D['gpu_max_hz']//1000000} MHz, {D['proses_lain']}. "
      "Sumber SVO dari disk, bukan kamera langsung.\n")
    A("| Sesi | Frame | Baca ZED ms | Inferensi ms | Proyeksi ms | Peta ms | Total ms (rata) | Total ms (median) | FPS |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in kc:
        A(f"| {r['sesi']} | {r['n']} | {f(r['baca'],1)} | {f(r['inf'],1)} | {f(r['proy'],1)} | {f(r['peta'],1)} | {f(r['total'],1)} | {f(r['total_med'],1)} | {f(r['fps'],2)} |")
    A("\nProyeksi adalah tahap paling lambat (median dan persentil pada puluhan ribu titik per mask, di CPU); belum dioptimalkan.\n")

    A("## 5. Langkah 6: koreksi kebocoran data (model, terpisah dari peta)\n")
    A(f"Ambang ditetapkan sebelum melihat hasil: {P['kebocoran_ambang']}. Pembanding: 10 gambar latih (train). best.pt, PyTorch GPU Jetson, batch 8, imgsz 640.\n")
    A("| Subset | Gambar uji | Korelasi maks ke latih | Paling mirip | Hampir kembar |\n|---|---|---:|---|---|")
    for r in km:
        A(f"| {r['subset']} | {r['gambar']} | {f(r['korelasi_maks_latih'],4)} | {r['paling_mirip']} | {'YA (dikeluarkan)' if r['hampir_kembar']=='True' else 'tidak'} |")
    A("\n| Versi | Gambar | Objek | Kotak P | Kotak R | Kotak mAP50 | Kotak mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for nm, m in kb["metrik"].items():
        A(f"| {nm} | {len(m['gambar'])} | {m['objek']} | " + " | ".join(f(m['metrics/' + k]) for k in
          ["precision(B)", "recall(B)", "mAP50(B)", "mAP50-95(B)", "precision(M)", "recall(M)", "mAP50(M)", "mAP50-95(M)"]) + " |")
    A("\nVersi 'semua' sama dengan angka Jetson GPU yang sudah dilaporkan (tidak diubah). Mengeluarkan L13d terang juga mengeluarkan "
      "satu-satunya contoh uji kelas chair di subset terang. Uji redup tidak punya gambar di atas ambang (L13d redup sama susunannya dengan L13c latih "
      "tetapi cahaya beda, korelasi di bawah ambang).\n")

    A("## 6. Keterbatasan (apa adanya)\n")
    for s in [
        "Benda kecil (spoon, fork, knife, rice_ladle, comb, hair_clip) lemah di model; di peta sebagian besar tidak terdeteksi sama sekali.",
        "Banyak benda acuan tidak muncul: hanya benda yang terdeteksi yang masuk hitungan galat, jadi MAE gabungan terlalu baik bila dibaca sendiri.",
        "Mask SAM (data latih/uji) belum diperiksa menyeluruh secara kuantitatif; nilai mask di Jetson sedikit di bawah Colab (penyebab belum dibuktikan).",
        "Kedalaman di cahaya redup kurang stabil (contoh lama: K4 di s05 lama); di sini banyak benda tidak terdeteksi pada redup.",
        "S04 lab mirip data latih (korelasi 0,857: ruangan, kamera, perabot sama), jadi hasil terang S04 mungkin terlalu optimis. "
        "L11/L12 adalah sesi uji (frame f0600-nya ada di subset uji, bukan latih).",
        "L13d terang hampir identik dengan L13c latih (0,998); uji terang yang sudah dilaporkan terpengaruh (lihat bagian 5).",
        "Cara ukur acuan dari titik O pernah meleset sampai 0,26 m di S04 lab; acuan S04 sudah dikoreksi ke garis solatip. "
        "L11: y 4 benda kamar tidak sah; L12: hanya 5 benda ruang makan sah.",
        "Pencocokan galat (<= 1,0 m kelas sama) bisa salah cocok bila benda lain dibaca kelas yang sama (dugaan pada piring L12).",
        "Kategori 'palsu' hanya untuk kelas yang tidak ada di susunan; label salah pada benda nyata ikut terhitung palsu (dugaan S04 bowl/pot).",
        "Kecepatan diukur dari SVO (bukan kamera langsung), jetson_clocks tidak aktif; proyeksi belum dioptimalkan.",
        "Jumlah contoh sedikit (3 sesi terang, 2 redup, satu susunan per sesi); hasil belum final.",
    ]:
        A(f"- {s}")
    out = TA / "docs" / "laporan_peta_semantik.md"
    v2 = ""
    if out.exists() and "<!-- PETA_V2_MULAI -->" in out.read_text():      # pertahankan bagian Peta v2 (buat_laporan_peta_v2.py)
        t = out.read_text(); v2 = "\n" + t[t.index("<!-- PETA_V2_MULAI -->"):]
    out.write_text("\n".join(L) + "\n" + v2)
    for salin in (OUT / "laporan_peta_semantik.md", TA / "hasil" / "2026-11-20_peta_semantik.md"):   # salinan v1 saja
        salin.write_text("\n".join(L) + "\n")
    print("tulis", out)


if __name__ == "__main__":
    main()
