# Ringkasan training YOLOv8s-seg L01-L13 (run 20 Nov 2026)

Semua angka diambil oleh `scripts/buat_ringkasan_training.py` dari berkas di `runs/L01-L13_seg_20261120/` (dibuka dari `L01-L13_seg_20261120-20261120T111104Z-1-001.zip`, zip asli tidak diubah) dan `runs/L01-L13_seg_20261120/jetson_20261120/`. Angka Colab T4, Jetson CPU, dan Jetson GPU ditulis terpisah. Yang tidak diketahui ditulis [isi]. **Ini hasil pendahuluan, bukan hasil final.**

## a. Model dan lingkungan

| Hal | Colab (latih + uji) | Jetson venv_ta (CPU) | Jetson venv_gpu (GPU) |
|---|---|---|---|
| Arsitektur | YOLOv8s-seg (awal `yolov8s-seg.pt`, pralatih COCO) | best.pt yang sama | best.pt yang sama + TensorRT FP16 |
| Parameter / lapisan / GFLOPs | 11,786,953 / 86 / 40.0 (fused) | 11,786,953 / 86 / 40.0 (fused, log val) | sama |
| Jumlah kelas | 19 | 19 | 19 |
| ultralytics | 8.4.110 | 8.4.110 | 8.4.110 |
| torch | 2.14.1+cu130 | 2.11.0 (`~/.local`, wheel Jetson) | 2.11.0 (wheel jetson-ai-lab cu126, di venv_gpu) |
| CUDA (torch) | 13.0 | 12.6 | 12.6 |
| cuBLAS yang dimuat | [isi] | pip `nvidia-cublas-cu12` 12.9 di `~/.local` -> **gagal** | sistem `libcublas.so.12.6.1.4` -> jalan |
| OpenCV | [isi] | 5.0.0 | 4.11.0 |
| TensorRT | - | 10.3.0 | 10.3.0 |
| Perangkat | Tesla T4, Python 3.13.16 | Jetson Orin Nano CPU | Jetson Orin Nano GPU (Orin) |

Versi sebelum/sesudah (Jetson): sebelum = venv_ta: torch 2.11.0, torchvision 0.26.0, CUDA 12.6, cuDNN 9.3.0 (90300), tetapi memuat cuBLAS pip 12.9 (bukan untuk Jetson) sehingga GPU gagal. Sesudah = venv_gpu baru: torch 2.11.0, torchvision 0.26.0 (wheel jetson-ai-lab jp6/cu126, sha256 cocok indeks), CUDA 12.6, cuDNN 9.3.0 (90300), numpy 1.26.4, cuBLAS sistem 12.6.1.4. torch lama di `~/.local`, venv_ta, dan ZED SDK tidak diubah.

## b. Hyperparameter yang benar-benar dipakai (args.yaml)

| Argumen | args.yaml | Keputusan Tamara | Cocok |
|---|---|---|---|
| model | yolov8s-seg.pt | yolov8s-seg.pt | ya |
| epochs | 100 | 100 | ya |
| patience | 100 | 100 | ya |
| imgsz | 640 | 640 | ya |
| batch | 8 | 8 | ya |
| optimizer | AdamW | AdamW | ya |
| lr0 | 0.001 | 0.001 | ya |
| lrf | 0.01 | 0.01 | ya |
| weight_decay | 0.0005 | 0.0005 | ya |
| warmup_epochs | 3 | 3 | ya |
| seed | 0 | 0 | ya |
| deterministic | true | True | ya |

Semua cocok dengan keputusan.

Augmentasi (bawaan Ultralytics 8.4.110): hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, bgr=0.0, mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, copy_paste_mode=flip, auto_augment=randaugment, erasing=0.4, close_mosaic=10.

Lainnya: momentum=0.937, warmup_momentum=0.8, warmup_bias_lr=0.1, cos_lr=false, amp=true, nbs=64, box=7.5, cls=0.5, dfl=1.5, overlap_mask=true, mask_ratio=4, dropout=0.0, rect=false, multi_scale=0.0, workers=8, cache=false, pretrained=true, single_cls=false, freeze=null, iou=0.7, max_det=300, fraction=1.0, val=true, save_period=-1, time=null.

## c. Data (hanya L-seri, frame f0600, mask dari SAM 2.1 base atas kotak manual)

| ID | Kelas | Latih | Validasi | Uji terang | Uji redup | Total |
|---:|---|---:|---:|---:|---:|---:|
| 0 | bed | 10 | 2 | 5 | 5 | 22 |
| 1 | book | 10 | 1 | 5 | 3 | 19 |
| 2 | bowl | 10 | 1 | 5 | 4 | 20 |
| 3 | comb | 10 | 1 | 5 | 3 | 19 |
| 4 | cup | 10 | 1 | 5 | 5 | 21 |
| 5 | dish_rack | 9 | 1 | 5 | 5 | 20 |
| 6 | doll | 10 | 1 | 5 | 5 | 21 |
| 7 | fork | 2 | 0 | 2 | 2 | 6 |
| 8 | hair_clip | 5 | 1 | 4 | 3 | 13 |
| 9 | hanger | 8 | 1 | 3 | 4 | 16 |
| 10 | knife | 8 | 1 | 5 | 4 | 18 |
| 11 | plate | 10 | 1 | 5 | 4 | 20 |
| 12 | pot | 10 | 1 | 5 | 4 | 20 |
| 13 | rice_ladle | 6 | 1 | 4 | 3 | 14 |
| 14 | spoon | 5 | 0 | 4 | 2 | 11 |
| 15 | tupperware | 10 | 1 | 5 | 5 | 21 |
| 16 | water_gallon | 10 | 0 | 5 | 5 | 20 |
| 17 | table | 51 | 7 | 27 | 27 | 112 |
| 18 | chair | 9 | 0 | 3 | 3 | 15 |
|  | GAMBAR | 10 | 1 | 5 | 5 | 21 |
|  | OBJEK | 203 | 22 | 107 | 96 | 428 |

Latih: L01-L07, L13a-c (terang). Validasi: L08 (terang). Uji: L09-L12 + L13d, terang dan redup (susunan benda sama, rekaman terpisah, indeks frame sama f0600).

## d. Epoch best.pt

results.csv: 100 baris (epoch 1-100). Fitness = mAP50-95(B) + mAP50-95(M) pada validasi (L08, 1 gambar, 22 objek); best.pt = epoch pertama dengan fitness maksimum (best.pt yang di-strip menyimpan epoch = -1, jadi dihitung dari results.csv). Epoch dengan fitness maksimum yang sama: 85, 86, 87.

| Epoch | Fitness | precision(B) | recall(B) | mAP50(B) | mAP50-95(B) | precision(M) | recall(M) | mAP50(M) | mAP50-95(M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 85 (best.pt) | 0,6896 | 0,3803 | 0,4990 | 0,5516 | 0,3823 | 0,3786 | 0,4905 | 0,5212 | 0,3073 |
| 100 (last.pt) | 0,6663 | 0,3871 | 0,4905 | 0,5424 | 0,3685 | 0,3871 | 0,4905 | 0,5129 | 0,2978 |

## e. Hasil uji (imgsz 640, conf 0,001, IoU NMS 0,7)

PyTorch: best.pt FP32, batch 8. TensorRT: best.engine FP16, batch 1 (input persegi 640, beda dari batch 8 berbentuk persegi panjang).

### Total

| Subset | Perangkat | Kotak P | Kotak R | Kotak mAP50 | Kotak mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uji terang (5 gambar, 107 objek) | Colab T4 GPU (PyTorch FP32) | 0,565 | 0,488 | 0,485 | 0,374 | 0,559 | 0,478 | 0,470 | 0,299 |
| | Jetson CPU (PyTorch FP32, venv_ta) | 0,564 | 0,498 | 0,484 | 0,373 | 0,558 | 0,479 | 0,460 | 0,279 |
| | selisih thd Colab | -0,001 | 0,010 | -0,001 | -0,001 | -0,001 | 0,002 | -0,010 | -0,020 |
| | Jetson GPU (PyTorch FP32, venv_gpu) | 0,565 | 0,489 | 0,485 | 0,374 | 0,557 | 0,473 | 0,462 | 0,277 |
| | selisih thd Colab | 0,000 | 0,000 | 0,000 | 0,000 | -0,002 | -0,005 | -0,007 | -0,022 |
| | Jetson GPU (TensorRT FP16, batch 1) | 0,583 | 0,490 | 0,491 | 0,371 | 0,707 | 0,447 | 0,455 | 0,276 |
| | selisih thd Colab | 0,018 | 0,001 | 0,006 | -0,003 | 0,148 | -0,031 | -0,014 | -0,023 |
| Uji redup (5 gambar, 96 objek) | Colab T4 GPU (PyTorch FP32) | 0,469 | 0,451 | 0,437 | 0,312 | 0,492 | 0,452 | 0,447 | 0,235 |
| | Jetson CPU (PyTorch FP32, venv_ta) | 0,473 | 0,461 | 0,437 | 0,313 | 0,450 | 0,418 | 0,402 | 0,221 |
| | selisih thd Colab | 0,003 | 0,011 | 0,000 | 0,001 | -0,042 | -0,034 | -0,045 | -0,015 |
| | Jetson GPU (PyTorch FP32, venv_gpu) | 0,469 | 0,451 | 0,437 | 0,312 | 0,454 | 0,411 | 0,404 | 0,226 |
| | selisih thd Colab | -0,000 | 0,000 | 0,000 | 0,000 | -0,038 | -0,040 | -0,043 | -0,009 |
| | Jetson GPU (TensorRT FP16, batch 1) | 0,525 | 0,474 | 0,468 | 0,318 | 0,454 | 0,404 | 0,404 | 0,229 |
| | selisih thd Colab | 0,056 | 0,023 | 0,031 | 0,006 | -0,038 | -0,048 | -0,042 | -0,006 |

**Pembacaan:** kotak Jetson GPU PyTorch sama persis dengan Colab; Jetson CPU selisih <= 0,011. Mask di Jetson (CPU maupun GPU) lebih rendah dari Colab, terutama mask mAP50 uji redup (sekitar -0,04). Karena CPU dan GPU Jetson memberi angka mask yang hampir sama, dan OpenCV 5.0 (venv_ta) vs 4.11 (venv_gpu) hampir tidak mengubahnya, selisih ini bukan soal CPU/GPU atau FP16, melainkan perbedaan lingkungan Colab vs Jetson (torch 2.14.1 vs 2.11.0, Python 3.13 vs 3.10, numpy, OpenCV Colab [isi]). Penyebab pasti belum dibuktikan. Dengan 1-5 objek per kelas, satu objek yang melewati batas IoU sudah mengubah AP kelas itu banyak.

### Per kelas, uji terang (Jetson GPU PyTorch; kolom C = Colab T4)

| ID | Kelas | Objek | Kotak P | Kotak R | Kotak mAP50 | Kotak mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 | Kotak mAP50 C | Mask mAP50 C | Mask mAP50-95 C |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | bed | 5 | 0,859 | 1,000 | 0,995 | 0,995 | 0,860 | 1,000 | 0,995 | 0,925 | 0,995 | 0,995 | 0,925 |
| 1 | book | 5 | 0,260 | 0,200 | 0,115 | 0,087 | 0,265 | 0,200 | 0,103 | 0,056 | 0,115 | 0,103 | 0,054 |
| 2 | bowl | 5 | 0,459 | 0,600 | 0,618 | 0,380 | 0,469 | 0,600 | 0,553 | 0,080 | 0,618 | 0,618 | 0,123 |
| 3 | comb | 5 | 0,000 | 0,000 | 0,015 | 0,012 | 0,000 | 0,000 | 0,014 | 0,003 | 0,015 | 0,039 | 0,008 |
| 4 | cup | 5 | 0,364 | 0,400 | 0,264 | 0,054 | 0,382 | 0,400 | 0,212 | 0,070 | 0,264 | 0,264 | 0,089 |
| 5 | dish_rack | 5 | 0,550 | 0,982 | 0,866 | 0,784 | 0,548 | 0,974 | 0,866 | 0,527 | 0,866 | 0,866 | 0,589 |
| 6 | doll | 5 | 0,377 | 0,400 | 0,569 | 0,445 | 0,380 | 0,400 | 0,569 | 0,309 | 0,569 | 0,569 | 0,379 |
| 7 | fork | 2 | 1,000 | 0,000 | 0,165 | 0,132 | 1,000 | 0,000 | 0,165 | 0,116 | 0,165 | 0,165 | 0,116 |
| 8 | hair_clip | 4 | 0,329 | 0,250 | 0,233 | 0,070 | 0,340 | 0,250 | 0,233 | 0,060 | 0,233 | 0,233 | 0,057 |
| 9 | hanger | 3 | 0,719 | 0,667 | 0,665 | 0,615 | 0,725 | 0,667 | 0,665 | 0,540 | 0,665 | 0,665 | 0,540 |
| 10 | knife | 5 | 1,000 | 0,000 | 0,024 | 0,010 | 1,000 | 0,000 | 0,036 | 0,011 | 0,024 | 0,036 | 0,015 |
| 11 | plate | 5 | 0,423 | 0,800 | 0,667 | 0,291 | 0,320 | 0,600 | 0,400 | 0,215 | 0,667 | 0,400 | 0,282 |
| 12 | pot | 5 | 0,090 | 0,090 | 0,153 | 0,071 | 0,036 | 0,036 | 0,153 | 0,037 | 0,153 | 0,153 | 0,035 |
| 13 | rice_ladle | 4 | 1,000 | 0,000 | 0,020 | 0,004 | 1,000 | 0,000 | 0,016 | 0,013 | 0,020 | 0,016 | 0,016 |
| 14 | spoon | 4 | 0,188 | 0,094 | 0,178 | 0,092 | 0,137 | 0,068 | 0,132 | 0,090 | 0,178 | 0,130 | 0,090 |
| 15 | tupperware | 5 | 0,690 | 0,800 | 0,686 | 0,428 | 0,692 | 0,800 | 0,686 | 0,256 | 0,686 | 0,686 | 0,320 |
| 16 | water_gallon | 5 | 0,746 | 1,000 | 0,995 | 0,895 | 0,750 | 1,000 | 0,995 | 0,778 | 0,995 | 0,995 | 0,832 |
| 17 | table | 27 | 0,887 | 1,000 | 0,995 | 0,884 | 0,888 | 1,000 | 0,995 | 0,586 | 0,995 | 0,995 | 0,581 |
| 18 | chair | 3 | 0,796 | 1,000 | 0,995 | 0,863 | 0,798 | 1,000 | 0,995 | 0,598 | 0,995 | 0,995 | 0,630 |

CSV Jetson: `jetson_20261120/per_kelas_uji_terang_cpu.csv`, `_gpu.csv`, `_trt_fp16_gpu.csv`; Colab: `uji_terang/per_kelas.csv`.

### Per kelas, uji redup (Jetson GPU PyTorch; kolom C = Colab T4)

| ID | Kelas | Objek | Kotak P | Kotak R | Kotak mAP50 | Kotak mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 | Kotak mAP50 C | Mask mAP50 C | Mask mAP50-95 C |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | bed | 5 | 0,846 | 1,000 | 0,995 | 0,915 | 0,848 | 1,000 | 0,995 | 0,767 | 0,995 | 0,995 | 0,767 |
| 1 | book | 3 | 0,209 | 0,667 | 0,296 | 0,196 | 0,128 | 0,333 | 0,127 | 0,089 | 0,296 | 0,127 | 0,089 |
| 2 | bowl | 4 | 0,545 | 0,318 | 0,620 | 0,392 | 0,517 | 0,250 | 0,620 | 0,163 | 0,620 | 0,620 | 0,187 |
| 3 | comb | 3 | 0,000 | 0,000 | 0,015 | 0,009 | 0,000 | 0,000 | 0,000 | 0,000 | 0,015 | 0,000 | 0,000 |
| 4 | cup | 5 | 0,000 | 0,000 | 0,140 | 0,056 | 0,000 | 0,000 | 0,123 | 0,066 | 0,140 | 0,122 | 0,087 |
| 5 | dish_rack | 5 | 0,836 | 1,000 | 0,995 | 0,815 | 0,837 | 1,000 | 0,995 | 0,593 | 0,995 | 0,995 | 0,633 |
| 6 | doll | 5 | 0,255 | 0,349 | 0,155 | 0,095 | 0,152 | 0,200 | 0,098 | 0,078 | 0,155 | 0,105 | 0,069 |
| 7 | fork | 2 | 1,000 | 0,000 | 0,083 | 0,050 | 1,000 | 0,000 | 0,083 | 0,041 | 0,083 | 0,083 | 0,041 |
| 8 | hair_clip | 3 | 0,119 | 0,333 | 0,134 | 0,055 | 0,124 | 0,333 | 0,134 | 0,057 | 0,134 | 0,134 | 0,046 |
| 9 | hanger | 4 | 0,770 | 0,500 | 0,495 | 0,274 | 0,817 | 0,500 | 0,495 | 0,237 | 0,495 | 0,495 | 0,225 |
| 10 | knife | 4 | 0,000 | 0,000 | 0,082 | 0,057 | 0,000 | 0,000 | 0,028 | 0,013 | 0,082 | 0,114 | 0,043 |
| 11 | plate | 4 | 0,240 | 0,500 | 0,404 | 0,205 | 0,251 | 0,500 | 0,404 | 0,116 | 0,404 | 0,404 | 0,121 |
| 12 | pot | 4 | 0,372 | 0,500 | 0,589 | 0,210 | 0,385 | 0,500 | 0,512 | 0,223 | 0,589 | 0,512 | 0,198 |
| 13 | rice_ladle | 3 | 1,000 | 0,000 | 0,007 | 0,001 | 1,000 | 0,000 | 0,000 | 0,000 | 0,007 | 0,000 | 0,000 |
| 14 | spoon | 2 | 0,000 | 0,000 | 0,009 | 0,007 | 0,000 | 0,000 | 0,009 | 0,002 | 0,009 | 0,495 | 0,050 |
| 15 | tupperware | 5 | 0,423 | 0,400 | 0,301 | 0,083 | 0,225 | 0,200 | 0,070 | 0,028 | 0,301 | 0,301 | 0,050 |
| 16 | water_gallon | 5 | 0,846 | 1,000 | 0,995 | 0,971 | 0,848 | 1,000 | 0,995 | 0,796 | 0,995 | 0,995 | 0,826 |
| 17 | table | 27 | 0,788 | 1,000 | 0,995 | 0,702 | 0,819 | 1,000 | 0,995 | 0,431 | 0,995 | 0,995 | 0,445 |
| 18 | chair | 3 | 0,665 | 1,000 | 0,995 | 0,840 | 0,676 | 1,000 | 0,995 | 0,597 | 0,995 | 0,995 | 0,597 |

CSV Jetson: `jetson_20261120/per_kelas_uji_redup_cpu.csv`, `_gpu.csv`, `_trt_fp16_gpu.csv`; Colab: `uji_redup/per_kelas.csv`.

### Tambahan 20 Nov: uji DENGAN dan TANPA gambar hampir kembar (Jetson GPU, best.pt; angka di atas tidak diubah)

Ambang (ditetapkan sebelum melihat hasil): korelasi gambar abu-abu 160x90 ternormalisasi >= 0.99 terhadap gambar LATIH mana pun -> 'hampir kembar', dikeluarkan pada versi tanpa kembaran. Dikeluarkan: test_terang: L13d_terang_f0600.png; test_redup: tidak ada.

| Versi | Gambar | Objek | Kotak mAP50 | Kotak mAP50-95 | Mask mAP50 | Mask mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| test_terang_semua | 5 | 107 | 0,485 | 0,374 | 0,462 | 0,277 |
| test_terang_tanpa_kembar | 4 | 87 | 0,435 | 0,333 | 0,411 | 0,245 |
| test_redup_semua | 5 | 96 | 0,437 | 0,312 | 0,404 | 0,226 |
| test_redup_tanpa_kembar | 5 | 96 | 0,437 | 0,312 | 0,404 | 0,226 |

Tanpa L13d terang, subset uji terang tidak lagi memuat kelas chair. Rincian: `docs/laporan_peta_semantik.md` bagian 5.

## f. Waktu latih dan kecepatan (perangkat dipisah; angka CPU, GPU, T4 tidak digabung)

- **Waktu latih (Colab T4):** 281 dtk = 4,7 menit untuk `model.train()` (100 epoch + validasi akhir; mulai 2026-11-20T10:52:12.963657 UTC). Kolom `time` results.csv epoch 100: 242 dtk.

Cara ukur Jetson (`scripts/eval_jetson.py cepat`): `predict` pada 10 gambar uji (5 terang + 5 redup) x 5 putaran = 50 ukuran, pemanasan 10, imgsz 640, batch 1; praproses/inferensi/pascaproses dari `result.speed` (pascaproses termasuk NMS dan mask). FPS = 1000 / rata total 3 tahap. 'Waktu dinding' = seluruh panggilan `predict` termasuk membaca dan mendekode PNG 1280x720 dari disk.

| Perangkat | Mode daya | Model | Praproses ms | Inferensi ms | Pascaproses ms | Total ms | FPS (3 tahap) | Waktu dinding ms (FPS) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Colab Tesla T4 GPU | - | best.pt FP32, `val` uji_terang batch 8 (rata per gambar) | 0,30 | 12,37 | 2,72 | 15,39 | 65,0 | - |
| Colab Tesla T4 GPU | - | best.pt FP32, `val` uji_redup batch 8 (rata per gambar) | 0,35 | 12,06 | 2,61 | 15,03 | 66,6 | - |
| Colab Tesla T4 GPU | - | best.pt FP32, `predict` 1 gambar 50 kali (median dinding) | - | - | - | - | - | 37,44 (26,7) |
| Jetson **CPU** | 15W | best.pt FP32 (venv_ta) | 4,5 | 1609,6 | 22,9 | 1637,0 | 0,61 | 1668,5 (0,60) |
| Jetson **GPU** | 15W | best.pt FP32 (venv_gpu) | 3,9 | 39,5 | 8,7 | 52,1 | 19,18 | 84,7 (11,81) |
| Jetson **GPU** | 15W | best.engine TensorRT FP16 + pascaproses mask torch GPU | 5,5 | 24,3 | 15,3 | 45,1 | 22,18 | 77,2 (12,95) |
| Jetson **GPU** | MAXN_SUPER | best.pt FP32 (venv_gpu) | 3,1 | 31,2 | 7,3 | 41,6 | 24,03 | 67,9 (14,73) |
| Jetson **GPU** | MAXN_SUPER | best.engine TensorRT FP16 + pascaproses mask torch GPU | 4,6 | 24,4 | 14,5 | 43,6 | 22,95 | 80,8 (12,37) |
| Jetson **GPU** | 15W | best.engine FP16, `trtexec` input acak, 200 iterasi, **inferensi saja** | - | 12,24 GPU compute; 13,27 +H2D/D2H | - | - | 81,3 (throughput) | - |
| Jetson **GPU** | MAXN_SUPER | best.engine FP16, `trtexec` input acak, 200 iterasi, **inferensi saja** | - | 8,14 GPU compute; 8,81 +H2D/D2H | - | - | 121,9 (throughput) | - |

Kondisi pengukuran 15W: GPU maks 612 MHz, CPU maks 1.50 GHz, governor schedutil, jetson_clocks [isi] (perlu sudo untuk dicek). Bersamaan berjalan `langkah_tcn.py` milik TA_SS2 (~400-470% CPU) dan Firefox; variasi inferensi besar (lihat sd di JSON) dan praproses/pascaproses ikut melambat. Pengukuran MAXN SUPER: lihat baris MAXN_SUPER di atas.

Kondisi MAXN SUPER: GPU maks 1020 MHz, CPU maks 1.73 GHz, proses TA_SS2 sudah berhenti (beban lain hanya desktop/Firefox), jetson_clocks tidak dijalankan (frekuensi tetap diatur otomatis).

**Pembacaan kecepatan MAXN SUPER:** pipeline TensorRT FP16 lewat ultralytics (43,6 ms) tidak lebih cepat dari PyTorch (41,6 ms). Sebabnya: (1) inferensi TensorRT di ultralytics rata 24,4 ms tetapi minimum 11,2 ms dan sd 8,4 ms, sedangkan `trtexec` (GPU terus sibuk) 8,14 ms; dugaan: frekuensi GPU turun di antara gambar karena jetson_clocks tidak aktif (belum dibuktikan); (2) engine memakai input persegi 640x640 sedangkan PyTorch `predict` memakai letterbox persegi panjang (sekitar 640x384 untuk 1280x720), sehingga pascaproses engine lebih lama (14,5 vs 7,3 ms). Kemungkinan perbaikan (belum dicoba): engine dengan imgsz 384x640, dan `sudo jetson_clocks` saat mengukur (perlu izin).

Ekspor engine: 530 dtk, 25,8 MB, TensorRT 10.3.0, dari venv_ta (sebelum venv_gpu).

## g. Keterbatasan

- Latih hanya 10 gambar L-seri (203 objek); foto teman dan s01 belum dipakai.
- Validasi hanya 1 gambar (L08, 22 objek); 4 kelas tidak muncul di validasi: fork, spoon, water_gallon, chair.
- best.pt dipilih dari validasi sekecil itu; selisih fitness best (epoch 85) dengan epoch 100 hanya 0,0233, jadi pemilihan bisa kebetulan. Epoch 85, 86, 87 bernilai sama.
- Tiap subset uji hanya 5 gambar dengan 1-5 objek per kelas (kecuali table 27); AP per kelas tidak stabil. Uji terang dan uji redup memakai susunan benda yang sama (rekaman terpisah, hanya cahaya berbeda), jadi keduanya tidak independen.
- Mask latih dan uji berasal dari SAM 2.1 base atas kotak manual; overlay dicek visual oleh Tamara (20 Nov) tetapi kualitas mask belum diperiksa menyeluruh secara kuantitatif. Ini juga mempengaruhi angka mask uji.
- L13d terang (uji) hampir identik dengan L13c (latih), korelasi 0,998 (kursi sengaja sama): angka uji terang di atas terlalu optimis; versi tanpa L13d ada di tabel tambahan bagian e. S04 lab (dipakai untuk peta) mirip data latih (korelasi 0,857).
- Angka mask Jetson dan Colab berbeda (sekitar -0,01 s/d -0,04) dengan penyebab belum dibuktikan.
- Kecepatan Jetson diukur di mode 15W dengan beban proses lain; ada juga ukuran MAXN SUPER.
- Belum ada hasil final; kriteria proposal (mAP50 >= 90%) belum tercapai pada run ini.

## Berkas

`runs/L01-L13_seg_20261120/`: weights/best.pt, weights/last.pt, args.yaml, results.csv, results.png, confusion_matrix*.png, uji_terang/, uji_redup/, lingkungan.json, waktu_latih.json, epoch_best.json, hasil_uji.json. `jetson_20261120/`: hasil_uji_jetson_{cpu,gpu,trt_fp16_gpu}.json, per_kelas_uji_*_{cpu,gpu,trt_fp16_gpu}.csv, kecepatan_*.json, uji_*_{cpu,gpu,trt_fp16_gpu}/ (plot), trt/ (best.onnx, best.engine, trtexec_*.log).
