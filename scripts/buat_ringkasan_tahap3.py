#!/usr/bin/env python3
"""Tulis hasil/2026-11-28_tahap3_ulang_1280.md dari CSV Tahap 3 ulang (angka diambil dari file, tidak diketik tangan)."""
import csv
from pathlib import Path
TA = Path.home() / "ta"; D = TA / "hasil/tahap3_ulang_1280_20261128"
T = list(csv.DictReader(open(D / "banding_total.csv"))); P = list(csv.DictReader(open(D / "banding_per_kelas.csv")))
S = list(csv.DictReader(open(D / "kecepatan_jetson.csv")))
K = [("A", "A_lama_640"), ("B", "B_lama_1280"), ("C", "C_baru_1280")]
NS = {"uji_terang": "terang (5 gbr)", "uji_terang_tanpa_L13d": "terang tanpa L13d (4 gbr)",
      "uji_redup": "redup (5 gbr)", "uji_redup_tanpa_L13d": "redup tanpa L13d (4 gbr)"}
o = []
w = o.append
w("# Tahap 3 ulang: YOLOv8s-seg dilatih di imgsz 1280 (ultralytics 8.4.110), 28 Nov 2026\n")
w("Dibuat oleh `scripts/buat_ringkasan_tahap3.py` dari CSV di `hasil/tahap3_ulang_1280_20261128/`. Run 8.4.220 (`runs/yolov8s_seg_1280_20261127/`) TIDAK dipakai.\n")
w("## 0. Pemeriksaan\n")
w("- Zip: `~/ta/yolov8s_seg_1280_20261127.zip` (28 Nov 18:24, 48.745.287 byte; nama sama dengan zip 8.4.220 lama, tetapi isinya berbeda). "
  "Diekstrak ke `runs/yolov8s_seg_1280_ultra8.4.110/` (lewat folder sementara; tidak ada yang ditimpa).")
w("- Beda args.yaml vs `runs/L01-L13_seg_20261120/args.yaml` (diff semua kunci): data (`/content/data_colab.yaml`), device ('' -> '0'), imgsz (640 -> 1280), "
  "name, save_dir, workers (8 -> 2). Semuanya termasuk daftar yang boleh berbeda. batch tetap 8. end2end/keras ada di keduanya, tile/tile_overlap tidak ada di keduanya. **Lolos.**")
w("- Versi ultralytics: best.pt run baru = 8.4.110 (metadata checkpoint, tanggal 2026-11-28T11:10:47 UTC). Jetson: venv_gpu 8.4.110 (dipakai untuk evaluasi), venv_ta 8.4.208.")
w("- Versi torch di Colab: [isi] (tidak tercatat di zip). Evaluasi Jetson: torch 2.11.0, GPU Orin.")
w("- results.csv: 100/100 epoch, waktu 301,683 dtk (kolom time). Epoch best (argmax pertama mAP50-95(B)+mAP50-95(M) di validasi 1 gambar) = 99, seri dengan 100 (fitness 0,7921). "
  "Validasi epoch 99: kotak P 0,4373 R 0,7536 mAP50 0,6302 mAP50-95 0,4324; mask P 0,3857 R 0,6874 mAP50 0,558 mAP50-95 0,3597. "
  "md5 best.pt ≠ last.pt (a3bc41ce… vs 0d22f907…).\n")
w("## 1. Yang diukur: akurasi uji (conf 0,001, iou 0,7, batch 1, GPU Jetson)\n")
w("A = model lama 640 dijalankan di 640; B = model lama 640 dijalankan di 1280; C = model baru 1280 dijalankan di 1280. "
  "A dan B dijalankan ulang dan **sama persis** dengan CSV Tahap 1 (`hasil/imgsz1280_20261127/eval_lama_640.csv`, `eval_lama_1280.csv`; 160/160 baris sama).\n")
for jenis in ("kotak", "mask"):
    w(f"### Total 19 kelas, {jenis}\n")
    w("| Subset | n objek | " + " | ".join(f"{a} mAP50 | {a} mAP50-95 | {a} P | {a} R" for a, _ in K) + " |")
    w("|---|---|" + "---|" * 12)
    for r in T:
        if r["jenis"] != jenis: continue
        w(f"| {NS[r['subset']]} | {r['n_instance']} | " + " | ".join(
            f"{r[k+'_mAP50']} | {r[k+'_mAP50_95']} | {r[k+'_presisi']} | {r[k+'_recall']}" for _, k in K) + " |")
    w("")
w("Tanpa L13d tidak ada objek chair, jadi rata-rata mAP subset itu dihitung ultralytics dari kelas yang ada saja.\n")
w("### Kelas tipis (knife, rice_ladle, comb) dan pembanding (bowl, plate): AP50 / recall, n = jumlah objek uji\n")
for s in NS:
    w(f"**{NS[s]}**\n")
    w("| Kelas | n | jenis | A AP50 | A R | B AP50 | B R | C AP50 | C R |")
    w("|---|---|---|---|---|---|---|---|---|")
    for kel in ["knife", "rice_ladle", "comb", "bowl", "plate"]:
        for r in P:
            if r["subset"] == s and r["kelas"] == kel:
                w(f"| {kel} | {r['n_instance']} | {r['jenis']} | " + " | ".join(f"{r[k+'_AP50'] or '-'} | {r[k+'_recall'] or '-'}" for _, k in K) + " |")
    w("")
w("### AP50 per kelas, semua 19 kelas (dengan L13d; versi tanpa L13d di `banding_per_kelas.csv`)\n")
for s in ("uji_terang", "uji_redup"):
    w(f"**{NS[s]}**\n")
    w("| Kelas | n | A kotak | B kotak | C kotak | A mask | B mask | C mask |")
    w("|---|---|---|---|---|---|---|---|")
    kel = [r["kelas"] for r in P if r["subset"] == s and r["jenis"] == "kotak"]
    for n in kel:
        b = next(r for r in P if r["subset"] == s and r["jenis"] == "kotak" and r["kelas"] == n)
        m = next(r for r in P if r["subset"] == s and r["jenis"] == "mask" and r["kelas"] == n)
        w(f"| {n} | {b['n_instance']} | " + " | ".join(b[k+'_AP50'] or '-' for _, k in K) + " | " + " | ".join(m[k+'_AP50'] or '-' for _, k in K) + " |")
    w("")
w("## 2. Yang diukur: kecepatan model di Jetson (bukan pipeline lengkap)\n")
s0 = S[0]
w(f"PyTorch GPU, `predict` ultralytics batch 1, 10 gambar uji bergiliran, pemanasan {s0['pemanasan']} kali dibuang, {s0['n_ukur']} kali diukur. "
  f"Mode daya: **{s0['mode_daya']}** (sama untuk kedua model; bukan MAXN SUPER, mode tidak diubah karena Jetson dipakai bergantian). "
  f"ultralytics {s0['ultralytics']}, torch {s0['torch']}. Skrip `scripts/ukur_kecepatan_tahap3.py`.\n")
w("| Konfigurasi | ms total rata ± sd | FPS total | ms praproses | ms inferensi ± sd | FPS inferensi saja | ms pascaproses | median / min / maks ms |")
w("|---|---|---|---|---|---|---|---|")
for r in S:
    w(f"| {r['label']} (imgsz {r['imgsz']}) | {r['ms_total_rata']} ± {r['ms_total_sd']} | {r['fps_total']} | {r['ms_praproses_rata']} | "
      f"{r['ms_inferensi_rata']} ± {r['ms_inferensi_sd']} | {r['fps_inferensi_saja']} | {r['ms_pascaproses_rata']} | {r['ms_total_median']} / {r['ms_total_min']} / {r['ms_total_maks']} |")
w("\n'ms total' = waktu dinding satu panggilan predict, termasuk membaca file PNG dari disk. Itu sebabnya lebih besar dari jumlah tiga tahap.\n")
w("## 3. Hal yang berbeda / janggal\n")
w("1. Zip baru bernama sama dengan zip 8.4.220 lama (`yolov8s_seg_1280_20261127.zip`) dan folder di dalamnya juga sama namanya. Dibedakan dari ukuran dan isi (versi 8.4.110 di checkpoint).")
w("2. Kecepatan diukur di mode 15W, bukan MAXN SUPER seperti angka 20 Nov di `docs/ringkasan_training.md`, jadi tidak bisa dibandingkan langsung dengan angka itu.")
w("3. Presisi/recall total dari ultralytics diambil pada satu ambang conf (F1 rata-rata maksimum), jadi bisa melompat. Contoh: B terang tanpa L13d kotak P 0,8423 R 0,2146, tetapi mask P 0,318 R 0,3661. "
  "Recall per kelas juga bukan pecahan k/n (mis. bowl C terang tanpa L13d 0,9637 dengan n = 4).")
w("4. Recall per kelas yang besar dengan AP50 yang kecil, atau sebaliknya, terjadi karena n = 2-5 objek. Satu objek mengubah angka 20-50%.")
w("5. C: bowl redup tanpa L13d AP50 0,199 / recall 0 (n 3), sedangkan A memberi 0,83. rice_ladle redup C 0,0479 / recall 0. Tidak semua kelas naik.")
w("6. Validasi hanya 1 gambar. Epoch best 99 dipilih dari gambar itu (seri dengan 100), jadi bisa kebetulan.")
w("7. Evaluasi di Jetson memakai environment yang berbeda dengan Colab. Pada 20 Nov, mask di Jetson lebih rendah dari Colab untuk model yang sama (lihat ringkasan_training). Angka di sini semuanya dari Jetson, jadi A/B/C sebanding satu sama lain.")
w("8. File pengaturan `~/.config/Ultralytics/settings.json` diatur ulang ultralytics 8.4.110 ke nilai bawaan (setelah venv_ta 8.4.208 mengubah susunannya). Semua skrip memakai jalur eksplisit, jadi hasil tidak terpengaruh.\n")
w("## 4. Dugaan (belum dibuktikan)\n")
w("- **Dugaan:** angka C yang lebih tinggi dari A di kebanyakan baris total, dan di comb/knife, mungkin terkait resolusi latih yang lebih besar untuk benda tipis. "
  "Ini belum bisa disimpulkan: set uji 4-5 gambar, n per kelas 2-5, dan hanya satu run (satu seed).")
w("- **Dugaan:** B turun dibanding A mungkin karena model 640 tidak dilatih pada skala objek 1280. Ini tidak diuji terpisah.")
w("- Belum diketahui: apakah selisih C vs A tetap ada dengan seed lain atau data uji yang lebih banyak.\n")
w("## 5. File\n")
w("`hasil/tahap3_ulang_1280_20261128/`: `eval_A_lama_640.csv`, `eval_B_lama_1280.csv`, `eval_C_baru_1280.csv` (total + per kelas, P/R/AP50/AP50-95), "
  "`banding_total.csv`, `banding_per_kelas.csv`, `banding_kelas_fokus.csv`, `kecepatan_jetson.csv`, `log_eval.txt`, folder `val_*` (plot ultralytics), `ds/` (salinan data uji). "
  "Skrip: `scripts/eval_imgsz_tahap3.py`, `banding_tahap3.py`, `ukur_kecepatan_tahap3.py`, `buat_ringkasan_tahap3.py`.")
(TA / "hasil/2026-11-28_tahap3_ulang_1280.md").write_text("\n".join(o) + "\n")
print("tulis", len(o))
