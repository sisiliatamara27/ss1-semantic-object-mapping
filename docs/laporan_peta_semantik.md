# Laporan peta semantik OFFLINE (20 Nov 2026)

Dibuat oleh `scripts/buat_laporan_peta.py` dari berkas di `hasil/peta_semantik_20261120/` dan `runs/L01-L13_seg_20261120/jetson_20261120/kebocoran/`. Semua dari rekaman SVO tersimpan (tidak ada mode live). Yang tidak diketahui ditulis [isi]. **Hasil pendahuluan, belum final.**

## 1. Parameter (ditetapkan SEBELUM deteksi dijalankan)

Berkas `parameter_ditetapkan.json` ditulis 2026-11-20 19:50:08 (SEBELUM deteksi dijalankan; tidak diubah setelah melihat hasil).

| Parameter | Nilai |
|---|---|
| model | runs/L01-L13_seg_20261120/weights/best.pt |
| backend | PyTorch GPU, ~/ta/venv_gpu, FP32 |
| conf | 0.25 |
| iou | 0.7 |
| imgsz | 640 |
| retina_masks | true |
| max_det | 300 |
| alasan_conf_iou | nilai bawaan predict Ultralytics 8.4.110 (conf 0.25, iou 0.7); tidak disetel |
| depth | ZED SDK 5.4.1, DEPTH_MODE.NEURAL, UNIT.METER, MEASURE.XYZ (sama dengan kalibrasi_validasi.py), dibaca berurutan |
| erosi_mask | kernel elips 5x5, 1 iterasi; bila titik valid setelah erosi < 20, pakai mask tanpa erosi (ditandai) |
| titik_valid | XYZ finite (buang NaN/inf) |
| posisi_instance | median XYZ titik valid -> ruangan g = R p + t |
| kelas_statis | ["table", "bed", "dish_rack", "water_gallon"] |
| grid_titik | titik mask statis (sampling tiap 4 piksel), z ruangan -0.2..2.5 m, di dalam ruang |
| N_statis | ceil(0.10 x jumlah frame sesi); alasan: buang deteksi sesaat, tetap toleran bila benda terlewat di sebagian besar frame |
| lapisan_dinamis | pusat instance per kelas digabung bila <= 0.30 m dari pusat klaster; klaster masuk peta bila pengamatan >= N (aturan sama dengan statis) |
| ukuran_benda | rentang persentil 5-95 titik (x,y,z) per instance, median antar pengamatan |
| pencocokan_galat | tiap frame: deteksi kelas sama terdekat (x,y) dari acuan, diterima bila <= 1.0 m; selain itu 'tidak terdeteksi' di frame itu |
| e_p_e_d | analisis_galat.py: e_p = hypot(x_hat-x, y_hat-y); e_d = | ||p_kamera|| - ||(x,y,0) - t|| |; batas 0.15 m |
| e_d_tambahan | kolom tambahan bertanda: d acuan memakai z = tinggi alas (meja/rak/kasur); BUKAN definisi resmi |
| benda_di_peta | acuan dianggap muncul bila ada klaster dinamis kelas sama dalam 0.5 m |
| objek_palsu | klaster dinamis tak cocok acuan: (1) di luar ruang -> tidak dinilai; (2) kelas ada di susunan sesi -> 'kelas ada di susunan, posisi tidak sah/tidak cocok'; (3) kelas tidak ada di susunan -> PALSU. Statis tidak dinilai (posisi perabot tidak diukur) |
| kebocoran_ambang | korelasi gambar abu-abu 160x90 ternormalisasi >= 0.99 terhadap gambar LATIH mana pun -> 'hampir kembar', dikeluarkan pada versi tanpa kembaran |
| kalibrasi | `seg_3d_map/kalibrasi_20261117.json` untuk S04, L11, L12 (kamera posisi baru) |
| ruang | x 0-5,4 m, y 0-3,6 m, O = K1, sel 5 cm (108 x 72) |

Sesi: terang = S04 lab (17 Nov, 600 frame), L11_terang, L12_terang; redup = L11_redup, L12_redup. Acuan: S04 `S04_posisi_ukur_koreksi.csv`; L11 benda zona Dapur (A) + Ruang makan (B) (10); L12 zona Ruang makan (B) (5).

N per sesi (= ceil(0,10 x frame)): S04 60 dari 600 frame, L11_terang 121 dari 1201 frame, L12_terang 120 dari 1200 frame, L11_redup 121 dari 1202 frame, L12_redup 121 dari 1201 frame.

## 2. Langkah 3: galat posisi (hasil MODEL best.pt + depth ZED)

e_p dan e_d sesuai `seg_3d_map/analisis_galat.py`. n = jumlah sampel (frame x benda yang terdeteksi dan cocok <= 1,0 m). Kolom 'e_d alas (tambahan)' memakai z acuan = tinggi alas; BUKAN definisi resmi, hanya untuk menjelaskan benda di atas meja/rak.

### 2a. Per benda

| Sesi | Benda | Kelas | z alas (m) | Frame terdeteksi | MAE e_p (m) | % e_p <= 15 cm | MAE e_d (m) | % e_d <= 15 cm | MAE e_d alas (tambahan) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| S04 | boneka | doll | 0,00 | 600/600 | 0,060 | 100,0 | 0,103 | 100,0 | 0,103 |
| S04 | taperwer | tupperware | 0,00 | 600/600 | 0,082 | 100,0 | 0,021 | 100,0 | 0,021 |
| S04 | piring | plate | 0,00 | 0/600 | - | - | - | - | - |
| L11_terang | boneka | doll | 0,00 | 1201/1201 | 0,081 | 100,0 | 0,010 | 100,0 | 0,010 |
| L11_terang | jepit rambut | hair_clip | 0,80 | 0/1201 | - | - | - | - | - |
| L11_terang | panci | pot | 0,00 | 0/1201 | - | - | - | - | - |
| L11_terang | taperwer | tupperware | 0,80 | 1201/1201 | 0,085 | 100,0 | 0,350 | 0,0 | 0,064 |
| L11_terang | mangkuk | bowl | 0,60 | 0/1201 | - | - | - | - | - |
| L11_terang | sendok | spoon | 0,00 | 0/1201 | - | - | - | - | - |
| L11_terang | piring | plate | 0,80 | 0/1201 | - | - | - | - | - |
| L11_terang | garpu | fork | 0,00 | 0/1201 | - | - | - | - | - |
| L11_terang | pisau | knife | 0,80 | 0/1201 | - | - | - | - | - |
| L11_terang | buku | book | 0,00 | 0/1201 | - | - | - | - | - |
| L12_terang | panci | pot | 0,00 | 0/1200 | - | - | - | - | - |
| L12_terang | sisir | comb | 0,80 | 0/1200 | - | - | - | - | - |
| L12_terang | taperwer | tupperware | 0,00 | 1200/1200 | 0,062 | 100,0 | 0,064 | 100,0 | 0,064 |
| L12_terang | gelas | cup | 0,80 | 34/1200 | 0,094 | 100,0 | 0,254 | 0,0 | 0,053 |
| L12_terang | piring | plate | 0,00 | 1200/1200 | 0,380 | 0,0 | 0,160 | 1,0 | 0,160 |
| L11_redup | boneka | doll | 0,00 | 1196/1202 | 0,076 | 100,0 | 0,034 | 100,0 | 0,034 |
| L11_redup | jepit rambut | hair_clip | 0,80 | 0/1202 | - | - | - | - | - |
| L11_redup | panci | pot | 0,00 | 0/1202 | - | - | - | - | - |
| L11_redup | taperwer | tupperware | 0,80 | 0/1202 | - | - | - | - | - |
| L11_redup | mangkuk | bowl | 0,60 | 0/1202 | - | - | - | - | - |
| L11_redup | sendok | spoon | 0,00 | 0/1202 | - | - | - | - | - |
| L11_redup | piring | plate | 0,80 | 0/1202 | - | - | - | - | - |
| L11_redup | garpu | fork | 0,00 | 0/1202 | - | - | - | - | - |
| L11_redup | pisau | knife | 0,80 | 0/1202 | - | - | - | - | - |
| L11_redup | buku | book | 0,00 | 0/1202 | - | - | - | - | - |
| L12_redup | panci | pot | 0,00 | 0/1201 | - | - | - | - | - |
| L12_redup | sisir | comb | 0,80 | 0/1201 | - | - | - | - | - |
| L12_redup | taperwer | tupperware | 0,00 | 0/1201 | - | - | - | - | - |
| L12_redup | gelas | cup | 0,80 | 0/1201 | - | - | - | - | - |
| L12_redup | piring | plate | 0,00 | 1164/1201 | 0,408 | 0,0 | 0,143 | 78,0 | 0,143 |

### 2b. Per kelas dan gabungan (terang dan redup terpisah)

| Kelompok | Kelas | n | MAE e_p | RMSE e_p | maks e_p | % e_p <= 15 cm | MAE e_d | RMSE e_d | % e_d <= 15 cm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| terang S04 lab | doll | 600 | 0,060 | 0,060 | 0,061 | 100,0 | 0,103 | 0,103 | 100,0 |
| terang S04 lab | plate | 0 | - | - | - | - | - | - | - |
| terang S04 lab | tupperware | 600 | 0,082 | 0,083 | 0,118 | 100,0 | 0,021 | 0,026 | 100,0 |
| **terang S04 lab** | **SEMUA** | 1200 | 0,071 | 0,072 | 0,118 | 100,0 | 0,062 | 0,075 | 100,0 |
| terang L11+L12 | book | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | bowl | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | comb | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | cup | 34 | 0,094 | 0,094 | 0,097 | 100,0 | 0,254 | 0,254 | 0,0 |
| terang L11+L12 | doll | 1201 | 0,081 | 0,081 | 0,088 | 100,0 | 0,010 | 0,012 | 100,0 |
| terang L11+L12 | fork | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | hair_clip | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | knife | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | plate | 1200 | 0,380 | 0,380 | 0,386 | 0,0 | 0,160 | 0,160 | 1,0 |
| terang L11+L12 | pot | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | spoon | 0 | - | - | - | - | - | - | - |
| terang L11+L12 | tupperware | 2401 | 0,074 | 0,076 | 0,110 | 100,0 | 0,207 | 0,253 | 50,0 |
| **terang L11+L12** | **SEMUA** | 4836 | 0,152 | 0,201 | 0,386 | 75,2 | 0,147 | 0,196 | 49,9 |
| redup L11+L12 | book | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | bowl | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | comb | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | cup | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | doll | 1196 | 0,076 | 0,076 | 0,082 | 100,0 | 0,034 | 0,036 | 100,0 |
| redup L11+L12 | fork | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | hair_clip | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | knife | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | plate | 1164 | 0,408 | 0,408 | 0,426 | 0,0 | 0,143 | 0,143 | 78,0 |
| redup L11+L12 | pot | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | spoon | 0 | - | - | - | - | - | - | - |
| redup L11+L12 | tupperware | 0 | - | - | - | - | - | - | - |
| **redup L11+L12** | **SEMUA** | 2360 | 0,240 | 0,292 | 0,426 | 50,7 | 0,088 | 0,104 | 89,2 |

Catatan pembacaan (dugaan dari gambar peta, belum dibuktikan):

- Gabungan hanya berisi benda yang TERDETEKSI. Banyak benda acuan tidak terdeteksi sama sekali (lihat 2a dan bagian 4), jadi galat gabungan tidak mewakili semua benda.
- L12 terang/redup 'piring' (plate) dicocokkan pada jarak sekitar 0,38-0,41 m; posisi deteksi itu lebih dekat ke hanger L12 (3,06; 2,41) daripada ke piring (3,05; 2,57), jadi kemungkinan salah cocok (hanger dibaca plate), bukan galat posisi murni.
- e_d resmi untuk benda di atas meja (z alas 0,8 m) besar karena d acuan dihitung ke titik lantai (x, y, 0); kolom tambahan menunjukkan selisih itu sebagian besar berasal dari tinggi alas.

### 2c. Pembanding TERPISAH: titik DIKLIK MANUAL (bukan hasil model)

Cara dan data berbeda: piksel titik dipilih manusia, depth ZED pada patch 9x9 di piksel itu; tidak ada deteksi model.

**S04 lab, klik manual (kamera posisi baru, `kalibrasi_20261117.json`, acuan koreksi)** - sumber `scan_20261117/S04/galat_S04_20261118_000012_ringkasan.csv`

| Titik | n | MAE e_p (m) | % e_p <= 15 cm | MAE e_d (m) | % e_d <= 15 cm |
|---|---:|---:|---:|---:|---:|
| boneka | 30 | 0,028 | 100,0 | 0,092 | 100,0 |
| taperwer | 30 | 0,059 | 100,0 | 0,073 | 100,0 |
| piring | 30 | 0,070 | 100,0 | 0,077 | 100,0 |
| V1 | 30 | 0,068 | 100,0 | 0,039 | 100,0 |
| V2 | 30 | 0,082 | 100,0 | 0,083 | 100,0 |
| SEMUA_INDEPENDEN | 150 | 0,061 | 100,0 | 0,073 | 100,0 |

**s04 lama, klik manual (kamera posisi LAMA 11 Nov, `kalibrasi.json`, acuan diukur dari O)** - sumber `scan_20261111/s04/galat_s04_20261114_215453_ringkasan.csv`

| Titik | n | MAE e_p (m) | % e_p <= 15 cm | MAE e_d (m) | % e_d <= 15 cm |
|---|---:|---:|---:|---:|---:|
| boneka | 30 | 0,153 | 53,3 | 0,177 | 0,0 |
| piring | 30 | 0,417 | 0,0 | 0,380 | 0,0 |
| tuperware | 30 | 0,138 | 83,3 | 0,111 | 100,0 |
| V1 | 30 | 0,157 | 0,0 | 0,125 | 100,0 |
| V2 | 30 | 0,211 | 6,7 | 0,210 | 13,3 |
| SEMUA_INDEPENDEN | 150 | 0,215 | 28,7 | 0,201 | 42,7 |

**Catatan model bantu (bukan model ini) di s04 lama** (`hasil/2026-11-15_peta_s04.md`): boneka terdeteksi 7 dari 30 frame, e_p 0,181 m; piring dan tuperware tidak terdeteksi.

## 3. Langkah 4: peta

Bentuk keluaran yang diminta dosen pembimbing: [isi]. Dibuat dua bentuk: (1) grid 2D tampak atas + daftar benda JSON, (2) awan titik 3D .ply.

| Sesi | Cahaya | N (frame) | Sel statis terisi | Benda dinamis di peta | Voxel di .ply |
|---|---|---:|---:|---:|---:|
| S04 | terang | 60 | 1949 | 4 | 5920 |
| L11_terang | terang | 121 | 1803 | 4 | 6246 |
| L12_terang | terang | 120 | 1748 | 6 | 6121 |
| L11_redup | redup | 121 | 2135 | 1 | 7006 |
| L12_redup | redup | 121 | 1988 | 5 | 7041 |

Berkas per sesi (`hasil/peta_semantik_20261120/<sesi>/`): `grid_label.npy` (indeks kelas, -1 kosong), `grid_jumlah.npy` (jumlah frame), `benda.json` (lapisan dinamis: kelas, x, y, z, ukuran, jumlah pengamatan, status; klaster statis), `awan_titik_kelas.ply` (voxel 5 cm berwarna per kelas, pengamatan >= N), `peta_atas.png`, `peta_tinjauan.png` (+ ukuran manual), `deteksi.csv`, `waktu.csv`.

![S04](../hasil/peta_semantik_20261120/S04/peta_tinjauan.png)

![L11_terang](../hasil/peta_semantik_20261120/L11_terang/peta_tinjauan.png)

![L12_terang](../hasil/peta_semantik_20261120/L12_terang/peta_tinjauan.png)

![L11_redup](../hasil/peta_semantik_20261120/L11_redup/peta_tinjauan.png)

![L12_redup](../hasil/peta_semantik_20261120/L12_redup/peta_tinjauan.png)

## 4. Langkah 5: kualitas peta

### 5a. Benda acuan yang muncul di peta dengan label benar (klaster kelas sama <= 0,5 m)

| Kelompok | Kelas | Muncul / acuan | % |
|---|---|---:|---:|
| terang S04 lab | doll | 1/1 | 100 |
| terang S04 lab | plate | 0/1 | 0 |
| terang S04 lab | tupperware | 1/1 | 100 |
| **terang S04 lab** | **SEMUA** | **2/3** | **67** |
| terang L11+L12 | book | 0/1 | 0 |
| terang L11+L12 | bowl | 0/1 | 0 |
| terang L11+L12 | comb | 0/1 | 0 |
| terang L11+L12 | cup | 0/1 | 0 |
| terang L11+L12 | doll | 1/1 | 100 |
| terang L11+L12 | fork | 0/1 | 0 |
| terang L11+L12 | hair_clip | 0/1 | 0 |
| terang L11+L12 | knife | 0/1 | 0 |
| terang L11+L12 | plate | 1/2 | 50 |
| terang L11+L12 | pot | 0/2 | 0 |
| terang L11+L12 | spoon | 0/1 | 0 |
| terang L11+L12 | tupperware | 2/2 | 100 |
| **terang L11+L12** | **SEMUA** | **4/15** | **27** |
| redup L11+L12 | book | 0/1 | 0 |
| redup L11+L12 | bowl | 0/1 | 0 |
| redup L11+L12 | comb | 0/1 | 0 |
| redup L11+L12 | cup | 0/1 | 0 |
| redup L11+L12 | doll | 1/1 | 100 |
| redup L11+L12 | fork | 0/1 | 0 |
| redup L11+L12 | hair_clip | 0/1 | 0 |
| redup L11+L12 | knife | 0/1 | 0 |
| redup L11+L12 | plate | 1/2 | 50 |
| redup L11+L12 | pot | 0/2 | 0 |
| redup L11+L12 | spoon | 0/1 | 0 |
| redup L11+L12 | tupperware | 0/2 | 0 |
| **redup L11+L12** | **SEMUA** | **2/15** | **13** |

### 5b. Klaster dinamis yang tidak cocok dengan acuan

| Sesi | Kelas | Kategori (aturan) | x | y | Pengamatan |
|---|---|---|---:|---:|---:|
| S04 | bowl | PALSU | 3,39 | 3,03 | 600 |
| S04 | pot | PALSU | 1,62 | 2,26 | 600 |
| L11_terang | hanger | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,01 | 1,09 | 1201 |
| L11_terang | cup | kelas ada di susunan, posisi tidak sah/tidak cocok | 0,57 | 2,51 | 1201 |
| L12_terang | plate | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,57 | 2,26 | 1200 |
| L12_terang | doll | kelas ada di susunan, posisi tidak sah/tidak cocok | 3,39 | 3,04 | 1200 |
| L12_terang | book | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,82 | 1,13 | 1200 |
| L12_terang | book | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,04 | 1,23 | 1200 |
| L12_redup | doll | kelas ada di susunan, posisi tidak sah/tidak cocok | 3,37 | 2,99 | 1201 |
| L12_redup | hair_clip | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,07 | 1,22 | 1201 |
| L12_redup | plate | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,56 | 2,25 | 1201 |
| L12_redup | book | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,82 | 1,13 | 429 |

Jumlah PALSU per kelas: terang S04 lab bowl: 1, terang S04 lab pot: 1.

Dugaan dari gambar (belum dibuktikan): S04 'bowl' (3,39; 3,03) berada di posisi piring acuan (3,5; 3,04) -> piring kemungkinan dibaca bowl; S04 'pot' (1,62; 2,26) bertumpuk dengan boneka -> boneka kemungkinan diberi dua label; L12 'doll' (3,39; 3,03) dekat panci acuan (3,47; 3,07). Klaster statis (table, bed, dish_rack, water_gallon) tidak dinilai benar/palsu karena posisi perabot tidak diukur.

### 5c. Kecepatan pipeline LENGKAP (bukan hanya model)

Tahap: baca ZED (grab SVO + gambar kiri + XYZ NEURAL) + inferensi best.pt (PyTorch GPU FP32, retina_masks) + proyeksi (erosi mask, median, R/t, ukuran) + pembaruan peta (grid + voxel + tulis CSV). 10 frame pertama dibuang. Mode daya: **MAXN_SUPER**, jetson_clocks: **tidak aktif (gpu min_freq != max_freq; jetson_clocks menyamakan keduanya)**, GPU 306-1020 MHz, langkah_tcn.py (TA_SS2) tidak berjalan. Sumber SVO dari disk, bukan kamera langsung.

| Sesi | Frame | Baca ZED ms | Inferensi ms | Proyeksi ms | Peta ms | Total ms (rata) | Total ms (median) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S04 | 590 | 100,4 | 91,1 | 154,3 | 27,2 | 373,0 | 372,4 | 2,68 |
| L11_terang | 1191 | 72,7 | 77,1 | 159,2 | 26,7 | 335,7 | 332,2 | 2,98 |
| L12_terang | 1190 | 99,4 | 96,9 | 168,9 | 26,5 | 391,7 | 390,7 | 2,55 |
| L11_redup | 1192 | 78,3 | 65,9 | 114,0 | 26,5 | 284,8 | 269,4 | 3,51 |
| L12_redup | 1191 | 99,8 | 94,8 | 149,4 | 27,4 | 371,4 | 375,1 | 2,69 |

Proyeksi adalah tahap paling lambat (median dan persentil pada puluhan ribu titik per mask, di CPU); belum dioptimalkan.

## 5. Langkah 6: koreksi kebocoran data (model, terpisah dari peta)

Ambang ditetapkan sebelum melihat hasil: korelasi gambar abu-abu 160x90 ternormalisasi >= 0.99 terhadap gambar LATIH mana pun -> 'hampir kembar', dikeluarkan pada versi tanpa kembaran. Pembanding: 10 gambar latih (train). best.pt, PyTorch GPU Jetson, batch 8, imgsz 640.

| Subset | Gambar uji | Korelasi maks ke latih | Paling mirip | Hampir kembar |
|---|---|---:|---|---|
| test_terang | L09_terang_f0600.png | 0,9677 | L07_terang_f0600.png | tidak |
| test_terang | L10_terang_f0600.png | 0,9662 | L07_terang_f0600.png | tidak |
| test_terang | L11_terang_f0600.png | 0,9630 | L05_terang_f0600.png | tidak |
| test_terang | L12_terang_f0600.png | 0,9653 | L03_terang_f0600.png | tidak |
| test_terang | L13d_terang_f0600.png | 0,9977 | L13c_terang_f0600.png | YA (dikeluarkan) |
| test_redup | L09_redup_f0600.png | 0,7234 | L07_terang_f0600.png | tidak |
| test_redup | L10_redup_f0600.png | 0,7234 | L07_terang_f0600.png | tidak |
| test_redup | L11_redup_f0600.png | 0,7185 | L03_terang_f0600.png | tidak |
| test_redup | L12_redup_f0600.png | 0,7157 | L03_terang_f0600.png | tidak |
| test_redup | L13d_redup_f0600.png | 0,7576 | L13c_terang_f0600.png | tidak |

| Versi | Gambar | Objek | Kotak P | Kotak R | Kotak mAP50 | Kotak mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test_terang_semua | 5 | 107 | 0,565 | 0,489 | 0,485 | 0,374 | 0,557 | 0,473 | 0,462 | 0,277 |
| test_terang_tanpa_kembar | 4 | 87 | 0,680 | 0,389 | 0,435 | 0,333 | 0,672 | 0,375 | 0,411 | 0,245 |
| test_redup_semua | 5 | 96 | 0,469 | 0,451 | 0,437 | 0,312 | 0,454 | 0,411 | 0,404 | 0,226 |
| test_redup_tanpa_kembar | 5 | 96 | 0,469 | 0,451 | 0,437 | 0,312 | 0,454 | 0,411 | 0,404 | 0,226 |

Versi 'semua' sama dengan angka Jetson GPU yang sudah dilaporkan (tidak diubah). Mengeluarkan L13d terang juga mengeluarkan satu-satunya contoh uji kelas chair di subset terang. Uji redup tidak punya gambar di atas ambang (L13d redup sama susunannya dengan L13c latih tetapi cahaya beda, korelasi di bawah ambang).

## 6. Keterbatasan (apa adanya)

- Benda kecil (spoon, fork, knife, rice_ladle, comb, hair_clip) lemah di model; di peta sebagian besar tidak terdeteksi sama sekali.
- Banyak benda acuan tidak muncul: hanya benda yang terdeteksi yang masuk hitungan galat, jadi MAE gabungan terlalu baik bila dibaca sendiri.
- Mask SAM (data latih/uji) belum diperiksa menyeluruh secara kuantitatif; nilai mask di Jetson sedikit di bawah Colab (penyebab belum dibuktikan).
- Kedalaman di cahaya redup kurang stabil (contoh lama: K4 di s05 lama); di sini banyak benda tidak terdeteksi pada redup.
- S04 lab mirip data latih (korelasi 0,857: ruangan, kamera, perabot sama), jadi hasil terang S04 mungkin terlalu optimis. L11/L12 adalah sesi uji (frame f0600-nya ada di subset uji, bukan latih).
- L13d terang hampir identik dengan L13c latih (0,998); uji terang yang sudah dilaporkan terpengaruh (lihat bagian 5).
- Cara ukur acuan dari titik O pernah meleset sampai 0,26 m di S04 lab; acuan S04 sudah dikoreksi ke garis solatip. L11: y 4 benda kamar tidak sah; L12: hanya 5 benda ruang makan sah.
- Pencocokan galat (<= 1,0 m kelas sama) bisa salah cocok bila benda lain dibaca kelas yang sama (dugaan pada piring L12).
- Kategori 'palsu' hanya untuk kelas yang tidak ada di susunan; label salah pada benda nyata ikut terhitung palsu (dugaan S04 bowl/pot).
- Kecepatan diukur dari SVO (bukan kamera langsung), jetson_clocks tidak aktif; proyeksi belum dioptimalkan.
- Jumlah contoh sedikit (3 sesi terang, 2 redup, satu susunan per sesi); hasil belum final.

<!-- PETA_V2_MULAI -->
## 7. Peta v2 (lapisan okupansi + benda sebagai kotak)

Dibuat oleh `scripts/peta_v2_proses.py` (SVO -> deteksi, titik mask, okupansi) dan `scripts/peta_v2_analisis.py` (instance, konflik, gambar, HTML, ukur ulang); bagian ini ditulis `scripts/buat_laporan_peta_v2.py`. Keluaran di `hasil/peta_semantik_v2_20261120/`. Peta v1 (bagian 1-6, `hasil/peta_semantik_20261120/`) tidak diubah. **Hasil pendahuluan, belum final.**

### 7.1 Parameter (ditetapkan sebelum pipeline v2 dijalankan)

Berkas `parameter_v2.json`, 2026-11-20 20:58:42 (SEBELUM pipeline v2 dijalankan pada sesi mana pun; tidak diubah setelah melihat hasil).

| Bagian | Parameter | Nilai |
|---|---|---|
| deteksi | sama dengan v1 | SAMA dengan v1 (parameter_ditetapkan.json): best.pt, PyTorch GPU venv_gpu FP32, conf 0.25, iou 0.7, imgsz 640, retina_masks, max_det 300, erosi elips 5x5 (fallback tanpa erosi bila < 20 titik), XYZ NEURAL, kalibrasi_20261117.json, SETIAP frame dibaca berurutan |
| A okupansi | sel_m | 0.05 |
| A okupansi | grid | [108, 72] |
| A okupansi | ruang_x | [0, 5.4] |
| A okupansi | ruang_y | [0, 3.6] |
| A okupansi | h_min_m | 0.15 |
| A okupansi | alasan_h_min | diukur pada S00 (ruangan kosong 17 Nov, BUKAN sesi uji/evaluasi), frame 30/45/60, titik di dalam ruang dengan |z|<0.3: lantai terbaca z median 0.061, p95 0.095, p99 0.233 (histogram turun ke latar sekitar 0.10-0.125). h_min 0.05 akan menandai lantai sebagai terisi (bias kalibrasi ~+6 cm di lantai). 0.15 di atas pita lantai; akibatnya benda pipih di lantai (<15 cm) tidak masuk lapisan terisi (tetap muncul sebagai kotak benda B) |
| A okupansi | h_max_m | 1.8 |
| A okupansi | alasan_h_max | rintangan yang relevan bagi pejalan kaki sampai setinggi badan; kamera di z 2.32 sehingga titik di atas 1.8 (dinding atas) tidak dihitung |
| A okupansi | frame_dipakai | setiap 10 frame (0, 10, 20, ...) |
| A okupansi | piksel | setiap 4 piksel (320 x 180 sinar per frame), XYZ finite |
| A okupansi | terisi_per_frame | sel berisi >= 1 titik dengan h_min <= z <= h_max (di dalam grid) |
| A okupansi | kosong_per_frame | sel yang dilewati bagian sinar (pusat kamera t -> titik) yang berada pada h_min <= z <= h_max, langkah sampel 0.025 m, berhenti 0.05 m sebelum titik; titik lantai (z < h_min) juga menandai sel titik itu kosong (lantai terlihat). Titik di atas h_max tidak memberi informasi |
| A okupansi | prioritas | dalam satu frame, terisi mengalahkan kosong |
| A okupansi | akumulasi | log-odds: terisi +0.85 (p 0.7), kosong -0.40 (p 0.4), batas [-4, 4], awal 0 |
| A okupansi | keadaan_akhir | terisi bila l >= 0.85; kosong bila l <= -0.85; selain itu (termasuk tidak pernah teramati) belum diketahui |
| A okupansi | warna | kosong #f2f2f2, terisi #111111, belum_diketahui #6e6e6e |
| B instance | titik_per_deteksi | maks 300 titik ruangan per deteksi (diambil merata dari mask tererosi), disimpan float16 |
| B instance | penggabungan | SAMA dengan lapisan dinamis v1: greedy per kelas urut frame, gabung bila jarak (x,y) ke rata-rata pusat klaster <= 0.30 m; berlaku untuk kelas statis dan dinamis |
| B instance | N_min | ceil(0.10 x jumlah frame sesi) frame berbeda (sama dengan v1) |
| B instance | pusat | median pusat deteksi (x, y, z) |
| B instance | jejak | gabung titik semua deteksi anggota; sumbu utama PCA (x,y); simpan titik di dalam persentil 5-95 pada kedua sumbu; cv2.minAreaRect |
| B instance | tinggi | persentil 95 z titik gabungan (puncak); persentil 5 dicatat sebagai dasar |
| B instance | confidence | rata-rata confidence deteksi anggota |
| B instance | konflik | dua instance BEDA kelas dengan jarak pusat 3D < 0.30 m: yang confidence rata-rata lebih tinggi dipertahankan, yang lain dikeluarkan dari peta dan dicatat di daftar konflik |
| B instance | gaya | kelas statis (table, bed, dish_rack, water_gallon) garis penuh, lainnya (dinamis) garis putus-putus |
| D ukur ulang | muncul | acuan muncul bila ada instance kelas sama (setelah konflik) dengan pusat (x,y) <= 0.5 m; pasangan satu-satu, jarak terkecil dulu (sama gerbang dengan v1 benda_di_peta) |
| D ukur ulang | e_p | hypot(x_inst - x_acuan, y_inst - y_acuan) dari instance yang muncul (satu nilai per acuan) |
| D ukur ulang | e_d | | ||g_inst - t|| - ||(x_acuan, y_acuan, 0) - t|| | (definisi analisis_galat.py); kolom tambahan bertanda memakai z alas |
| D ukur ulang | batas_m | 0.15 |
| D ukur ulang | objek_palsu | instance dinamis tak cocok acuan, kategori SAMA dengan v1 (di luar ruang / kelas ada di susunan / PALSU); statis tidak dinilai; instance yang kalah konflik dicatat terpisah |
| D ukur ulang | acuan | SAMA dengan v1 (S04 koreksi; L11 zona A+B; L12 zona B) |

Tambahan saat menulis skrip analisis (sebelum hasil lengkap dilihat; hanya tampilan): voxel abu-abu di .ply = voxel terisi yang teramati di >= ceil(0,10 x frame okupansi) frame (aturan 10% yang sama dengan N); tampilan x -1,05..5,65 m, y -0,35..3,95 m agar kamera ikut terlihat. Pemeriksaan kode pada 31 frame pertama S04 (folder uji sementara, dibuang) menunjukkan deteksi v2 identik dengan v1 (434/434 deteksi sama).

### 7.2 Lapisan dasar (A) dan jumlah benda (B)

| Sesi | Frame | Frame okupansi | Sel kosong | Sel terisi | Sel belum diketahui | N (frame) | Instance sebelum konflik | Konflik | Benda di peta (statis / dinamis) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S04 | 601 | 61 | 5751 | 1916 | 109 | 61 | 13 | 1 | 12 (9 / 3) |
| L11_terang | 1200 | 120 | 5915 | 1783 | 78 | 120 | 14 | 2 | 12 (9 / 3) |
| L12_terang | 1200 | 120 | 5882 | 1811 | 83 | 120 | 15 | 0 | 15 (9 / 6) |
| L11_redup | 1201 | 121 | 5944 | 1705 | 127 | 121 | 10 | 0 | 10 (9 / 1) |
| L12_redup | 1201 | 121 | 6010 | 1671 | 95 | 121 | 14 | 0 | 14 (9 / 5) |

Jumlah sel total 7776 (108 x 72, 5 cm).

### 7.3 Daftar benda per sesi

Posisi = median pusat deteksi; ukuran = kotak miring (minAreaRect) dari titik mask persentil 5-95; tinggi = persentil 95 z.

| Sesi | Kelas | Jenis | x | y | Panjang x lebar (m) | Tinggi p95 (m) | Conf rata | Pengamatan | Status |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| S04 | bed | statis | 0,74 | 0,99 | 1,41 x 0,81 | 0,25 | 0,981 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | dish_rack | statis | 4,47 | 0,24 | 0,46 x 0,28 | 1,30 | 0,946 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | table | statis | 0,25 | 2,70 | 1,23 x 0,68 | 0,82 | 0,994 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | table | statis | 3,94 | 2,16 | 1,14 x 0,70 | 0,84 | 0,994 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | table | statis | 3,79 | 0,37 | 1,42 x 0,66 | 0,73 | 0,984 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | table | statis | 3,10 | 4,12 | 0,63 x 0,47 | 0,80 | 0,821 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | table | statis | 4,14 | 6,62 | 1,32 x 0,88 | 1,01 | 0,677 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | table | statis | 1,83 | 4,06 | 1,06 x 0,45 | 0,88 | 0,457 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | water_gallon | statis | 3,40 | 0,09 | 0,30 x 0,18 | 1,11 | 0,995 | 601 | statis (tidak dinilai: posisi perabot tidak diukur) |
| S04 | bowl | dinamis | 3,39 | 3,03 | 0,23 x 0,19 | 0,05 | 0,429 | 601 | PALSU |
| S04 | doll | dinamis | 1,62 | 2,26 | 0,37 x 0,20 | 0,16 | 0,717 | 601 | cocok acuan boneka |
| S04 | tupperware | dinamis | 3,62 | 1,05 | 0,43 x 0,21 | 0,18 | 0,970 | 601 | cocok acuan taperwer |
| L11_terang | bed | statis | 0,80 | 0,94 | 1,35 x 0,83 | 0,23 | 0,989 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | dish_rack | statis | 4,40 | 0,34 | 0,36 x 0,24 | 1,24 | 0,671 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | table | statis | 3,92 | 2,15 | 1,55 x 0,64 | 0,80 | 0,994 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | table | statis | 1,89 | 4,12 | 1,14 x 0,51 | 0,80 | 0,990 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | table | statis | 0,23 | 2,71 | 1,24 x 0,68 | 0,80 | 0,987 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | table | statis | 3,73 | 0,37 | 1,50 x 0,66 | 0,69 | 0,987 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | table | statis | 3,04 | 4,41 | 1,32 x 0,41 | 0,76 | 0,910 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | table | statis | 4,19 | 6,39 | 1,15 x 0,91 | 0,81 | 0,848 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | water_gallon | statis | 3,36 | 0,08 | 0,51 x 0,16 | 1,09 | 0,939 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_terang | cup | dinamis | 0,57 | 2,51 | 0,17 x 0,11 | 0,85 | 0,330 | 1200 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L11_terang | doll | dinamis | 3,35 | 0,95 | 0,42 x 0,23 | 0,13 | 0,640 | 1200 | cocok acuan boneka |
| L11_terang | tupperware | dinamis | 3,90 | 0,24 | 0,37 x 0,17 | 0,92 | 0,548 | 1200 | cocok acuan taperwer |
| L12_terang | bed | statis | 0,84 | 0,95 | 1,33 x 0,83 | 0,23 | 0,984 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | dish_rack | statis | 4,41 | 0,26 | 0,41 x 0,29 | 1,25 | 0,879 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | table | statis | 3,70 | 0,38 | 1,55 x 0,68 | 0,67 | 0,991 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | table | statis | 3,87 | 2,15 | 1,55 x 0,70 | 0,81 | 0,988 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | table | statis | 0,23 | 2,71 | 1,24 x 0,68 | 0,81 | 0,987 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | table | statis | 1,90 | 4,15 | 1,14 x 0,50 | 0,81 | 0,985 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | table | statis | 2,99 | 4,40 | 1,29 x 0,42 | 0,76 | 0,881 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | table | statis | 4,21 | 6,42 | 1,28 x 0,90 | 0,82 | 0,852 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | water_gallon | statis | 3,35 | 0,09 | 0,28 x 0,16 | 1,09 | 0,993 | 1200 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_terang | book | dinamis | 1,82 | 1,13 | 0,18 x 0,14 | 0,24 | 0,497 | 1200 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_terang | book | dinamis | 1,04 | 1,23 | 0,10 x 0,08 | 0,24 | 0,394 | 1200 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_terang | doll | dinamis | 3,39 | 3,04 | 0,27 x 0,22 | 0,01 | 0,584 | 1200 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_terang | plate | dinamis | 1,57 | 2,26 | 0,43 x 0,15 | 0,31 | 0,935 | 1200 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_terang | plate | dinamis | 2,93 | 2,21 | 0,24 x 0,21 | 0,03 | 0,740 | 1200 | cocok acuan piring |
| L12_terang | tupperware | dinamis | 4,56 | 3,11 | 0,65 x 0,20 | -0,01 | 0,950 | 1200 | cocok acuan taperwer |
| L11_redup | bed | statis | 0,81 | 0,95 | 1,44 x 0,82 | 0,23 | 0,976 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | dish_rack | statis | 4,39 | 0,25 | 0,55 x 0,33 | 1,26 | 0,968 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | table | statis | 3,75 | 0,39 | 1,48 x 0,67 | 0,72 | 0,986 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | table | statis | 1,83 | 4,06 | 1,09 x 0,49 | 0,81 | 0,950 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | table | statis | 2,95 | 4,35 | 1,22 x 0,39 | 0,75 | 0,885 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | table | statis | 4,14 | 6,31 | 1,15 x 0,86 | 0,81 | 0,868 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | table | statis | 4,09 | 2,16 | 2,43 x 0,69 | 0,73 | 0,857 | 1196 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | table | statis | 0,24 | 2,76 | 1,64 x 0,64 | 0,82 | 0,825 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | water_gallon | statis | 3,39 | 0,07 | 0,32 x 0,12 | 1,08 | 0,983 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L11_redup | doll | dinamis | 3,33 | 0,96 | 0,42 x 0,24 | 0,15 | 0,356 | 1195 | cocok acuan boneka |
| L12_redup | bed | statis | 0,87 | 0,95 | 1,30 x 0,82 | 0,25 | 0,944 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | dish_rack | statis | 4,34 | 0,26 | 0,62 x 0,31 | 1,27 | 0,968 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | table | statis | 3,77 | 0,37 | 1,27 x 0,60 | 0,72 | 0,985 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | table | statis | 1,81 | 4,12 | 0,99 x 0,54 | 0,81 | 0,926 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | table | statis | 4,12 | 6,32 | 1,27 x 0,89 | 0,81 | 0,884 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | table | statis | 2,93 | 4,33 | 1,22 x 0,41 | 0,76 | 0,793 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | table | statis | 0,25 | 2,77 | 1,60 x 0,67 | 0,81 | 0,784 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | table | statis | 4,09 | 2,17 | 2,63 x 0,71 | 0,76 | 0,474 | 1166 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | water_gallon | statis | 3,39 | 0,07 | 0,31 x 0,10 | 1,09 | 0,980 | 1201 | statis (tidak dinilai: posisi perabot tidak diukur) |
| L12_redup | book | dinamis | 1,82 | 1,13 | 0,20 x 0,12 | 0,26 | 0,268 | 429 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_redup | doll | dinamis | 3,37 | 2,99 | 0,32 x 0,23 | 0,01 | 0,781 | 1201 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_redup | hair_clip | dinamis | 1,07 | 1,22 | 0,10 x 0,07 | 0,22 | 0,499 | 1201 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_redup | plate | dinamis | 1,56 | 2,25 | 0,75 x 0,17 | 0,60 | 0,457 | 1201 | kelas ada di susunan, posisi tidak sah/tidak cocok |
| L12_redup | plate | dinamis | 2,94 | 2,18 | 0,25 x 0,22 | 0,02 | 0,316 | 1164 | cocok acuan piring |

### 7.4 Konflik kelas (dua kelas berbeda, pusat 3D < 0,30 m)

| Sesi | Dipertahankan (conf) | Dikeluarkan (conf) | Jarak pusat 3D (m) | x | y | Pengamatan yang dikeluarkan |
|---|---|---|---:|---:|---:|---:|
| S04 | doll (0,717) | pot (0,294) | 0,003 | 1,62 | 2,26 | 601 |
| L11_terang | bed (0,989) | hanger (0,625) | 0,257 | 1,01 | 1,09 | 1200 |
| L11_terang | tupperware (0,548) | water_gallon (0,266) | 0,136 | 3,78 | 0,20 | 400 |

### 7.5 Ukur ulang (D): galat per acuan, dari pusat instance (satu nilai per benda)

e_p dan e_d memakai definisi lama (`analisis_galat.py`), tetapi dari SATU pusat instance per benda, bukan per frame seperti v1. Kolom 'e_d alas' = tambahan, z acuan = tinggi alas, BUKAN definisi resmi.

| Sesi | Benda | Kelas | z alas | Muncul (label benar <= 0,5 m) | x inst | y inst | e_p (m) | e_d (m) | e_d alas (tambahan) | Pengamatan |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| S04 | boneka | doll | 0,00 | ya | 1,62 | 2,26 | 0,060 | 0,103 | 0,103 | 601 |
| S04 | taperwer | tupperware | 0,00 | ya | 3,62 | 1,05 | 0,079 | 0,010 | 0,010 | 601 |
| S04 | piring | plate | 0,00 | tidak | - | - | - | - | - | - |
| L11_terang | boneka | doll | 0,00 | ya | 3,35 | 0,95 | 0,080 | 0,008 | 0,008 | 1200 |
| L11_terang | jepit rambut | hair_clip | 0,80 | tidak | - | - | - | - | - | - |
| L11_terang | panci | pot | 0,00 | tidak | - | - | - | - | - | - |
| L11_terang | taperwer | tupperware | 0,80 | ya | 3,90 | 0,24 | 0,085 | 0,351 | 0,064 | 1200 |
| L11_terang | mangkuk | bowl | 0,60 | tidak | - | - | - | - | - | - |
| L11_terang | sendok | spoon | 0,00 | tidak | - | - | - | - | - | - |
| L11_terang | piring | plate | 0,80 | tidak | - | - | - | - | - | - |
| L11_terang | garpu | fork | 0,00 | tidak | - | - | - | - | - | - |
| L11_terang | pisau | knife | 0,80 | tidak | - | - | - | - | - | - |
| L11_terang | buku | book | 0,00 | tidak | - | - | - | - | - | - |
| L12_terang | panci | pot | 0,00 | tidak | - | - | - | - | - | - |
| L12_terang | sisir | comb | 0,80 | tidak | - | - | - | - | - | - |
| L12_terang | taperwer | tupperware | 0,00 | ya | 4,56 | 3,11 | 0,061 | 0,064 | 0,064 | 1200 |
| L12_terang | gelas | cup | 0,80 | tidak | - | - | - | - | - | - |
| L12_terang | piring | plate | 0,00 | ya | 2,93 | 2,21 | 0,382 | 0,160 | 0,160 | 1200 |
| L11_redup | boneka | doll | 0,00 | ya | 3,33 | 0,96 | 0,076 | 0,035 | 0,035 | 1195 |
| L11_redup | jepit rambut | hair_clip | 0,80 | tidak | - | - | - | - | - | - |
| L11_redup | panci | pot | 0,00 | tidak | - | - | - | - | - | - |
| L11_redup | taperwer | tupperware | 0,80 | tidak | - | - | - | - | - | - |
| L11_redup | mangkuk | bowl | 0,60 | tidak | - | - | - | - | - | - |
| L11_redup | sendok | spoon | 0,00 | tidak | - | - | - | - | - | - |
| L11_redup | piring | plate | 0,80 | tidak | - | - | - | - | - | - |
| L11_redup | garpu | fork | 0,00 | tidak | - | - | - | - | - | - |
| L11_redup | pisau | knife | 0,80 | tidak | - | - | - | - | - | - |
| L11_redup | buku | book | 0,00 | tidak | - | - | - | - | - | - |
| L12_redup | panci | pot | 0,00 | tidak | - | - | - | - | - | - |
| L12_redup | sisir | comb | 0,80 | tidak | - | - | - | - | - | - |
| L12_redup | taperwer | tupperware | 0,00 | tidak | - | - | - | - | - | - |
| L12_redup | gelas | cup | 0,80 | tidak | - | - | - | - | - | - |
| L12_redup | piring | plate | 0,00 | ya | 2,94 | 2,18 | 0,408 | 0,143 | 0,143 | 1164 |

### 7.6 Per kelas dan gabungan (terang dan redup terpisah)

n = jumlah benda acuan yang muncul (satu sampel per benda).

| Kelompok | Kelas | Muncul / acuan | n | MAE e_p | maks e_p | % e_p <= 15 cm | MAE e_d | % e_d <= 15 cm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| terang S04 lab | doll | 1/1 | 1 | 0,060 | 0,060 | 100,0 | 0,103 | 100,0 |
| terang S04 lab | plate | 0/1 | 0 | - | - | - | - | - |
| terang S04 lab | tupperware | 1/1 | 1 | 0,079 | 0,079 | 100,0 | 0,010 | 100,0 |
| **terang S04 lab** | **SEMUA** | 2/3 | 2 | 0,070 | 0,079 | 100,0 | 0,056 | 100,0 |
| terang L11+L12 | book | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | bowl | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | comb | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | cup | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | doll | 1/1 | 1 | 0,080 | 0,080 | 100,0 | 0,008 | 100,0 |
| terang L11+L12 | fork | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | hair_clip | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | knife | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | plate | 1/2 | 1 | 0,382 | 0,382 | 0,0 | 0,160 | 0,0 |
| terang L11+L12 | pot | 0/2 | 0 | - | - | - | - | - |
| terang L11+L12 | spoon | 0/1 | 0 | - | - | - | - | - |
| terang L11+L12 | tupperware | 2/2 | 2 | 0,073 | 0,085 | 100,0 | 0,207 | 50,0 |
| **terang L11+L12** | **SEMUA** | 4/15 | 4 | 0,152 | 0,382 | 75,0 | 0,146 | 50,0 |
| redup L11+L12 | book | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | bowl | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | comb | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | cup | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | doll | 1/1 | 1 | 0,076 | 0,076 | 100,0 | 0,035 | 100,0 |
| redup L11+L12 | fork | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | hair_clip | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | knife | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | plate | 1/2 | 1 | 0,408 | 0,408 | 0,0 | 0,143 | 100,0 |
| redup L11+L12 | pot | 0/2 | 0 | - | - | - | - | - |
| redup L11+L12 | spoon | 0/1 | 0 | - | - | - | - | - |
| redup L11+L12 | tupperware | 0/2 | 0 | - | - | - | - | - |
| **redup L11+L12** | **SEMUA** | 2/15 | 2 | 0,242 | 0,408 | 50,0 | 0,089 | 100,0 |

### 7.7 Benda dinamis yang tidak cocok dengan acuan

| Sesi | Kelas | Kategori (aturan v1) | x | y | Pengamatan | Conf rata |
|---|---|---|---:|---:|---:|---:|
| S04 | bowl | PALSU | 3,39 | 3,03 | 601 | 0,429 |
| L11_terang | cup | kelas ada di susunan, posisi tidak sah/tidak cocok | 0,57 | 2,51 | 1200 | 0,330 |
| L12_terang | plate | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,57 | 2,26 | 1200 | 0,935 |
| L12_terang | doll | kelas ada di susunan, posisi tidak sah/tidak cocok | 3,39 | 3,04 | 1200 | 0,584 |
| L12_terang | book | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,82 | 1,13 | 1200 | 0,497 |
| L12_terang | book | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,04 | 1,23 | 1200 | 0,394 |
| L12_redup | doll | kelas ada di susunan, posisi tidak sah/tidak cocok | 3,37 | 2,99 | 1201 | 0,781 |
| L12_redup | hair_clip | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,07 | 1,22 | 1201 | 0,499 |
| L12_redup | plate | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,56 | 2,25 | 1201 | 0,457 |
| L12_redup | book | kelas ada di susunan, posisi tidak sah/tidak cocok | 1,82 | 1,13 | 429 | 0,268 |

### 7.8 Perbandingan v1 dan v2

Cara hitung berbeda: v1 e_p/e_d dihitung PER FRAME (gerbang 1,0 m, n = frame x benda); v2 dari SATU pusat instance per benda (gerbang 0,5 m). 'Muncul' memakai gerbang 0,5 m di keduanya; v1 tidak memakai pasangan satu-satu dan tidak menyelesaikan konflik.

| Kelompok | Acuan | Muncul v1 | Muncul v2 | MAE e_p v1 (n frame) | MAE e_p v2 (n benda) | % e_p <= 15 cm v1 / v2 | MAE e_d v1 / v2 | PALSU v1 / v2 | Tak cocok v1 / v2 | Konflik v2 |
|---|---:|---:|---:|---|---|---|---|---|---|---:|
| terang S04 lab | 3 | 2 | 2 | 0,071 (1200) | 0,070 (2) | 100,0 / 100,0 | 0,062 / 0,056 | 2 / 1 | 0 / 0 | 1 |
| terang L11+L12 | 15 | 4 | 4 | 0,152 (4836) | 0,152 (4) | 75,2 / 75,0 | 0,147 / 0,146 | 0 / 0 | 6 / 5 | 2 |
| redup L11+L12 | 15 | 2 | 2 | 0,240 (2360) | 0,242 (2) | 50,7 / 50,0 | 0,088 / 0,089 | 0 / 0 | 4 / 4 | 0 |

**Catatan pembacaan (ditulis setelah membaca tabel; yang bertanda "dugaan" belum dibuktikan):**

- **v2 tidak lebih akurat daripada v1.** Benda acuan yang muncul sama persis (S04 2/3, L terang 4/15, L redup 2/15) dan MAE e_p hampir sama
  (S04 0,070 vs 0,071; L terang 0,152 vs 0,152; L redup 0,242 vs 0,240 m). Ini wajar: v2 memakai deteksi yang sama (diperiksa: S04 8.420/8.420
  deteksi v1 identik di v2). Yang berubah adalah bentuk peta (lapisan kosong/terisi/belum diketahui, satu kotak per benda, tinggi, HTML), bukan ketepatan.
- PALSU S04 turun dari 2 (v1) ke 1 (v2) hanya karena aturan konflik: 'pot' (conf rata 0,294) di posisi yang sama dengan 'doll' (0,717, jarak pusat
  0,003 m) dikeluarkan. 'bowl' di posisi piring tetap PALSU.
- L11_terang: aturan konflik mengeluarkan 'hanger' (1,01; 1,09) karena dekat pusat 'bed' (0,26 m), dan 'water_gallon' (3,78; 0,20; 400 frame)
  karena dekat 'tupperware' yang cocok acuan. Dugaan: water_gallon adalah label ganda pada taperwer; hanger mungkin benda nyata di kasur
  (y benda kamar L11 tidak sah, jadi tidak bisa dinilai). Aturan pusat 0,30 m terlalu kasar untuk benda di atas perabot besar.
- L12 'plate' tetap dicocokkan pada 0,38 m (terang) dan 0,41 m (redup); dugaan sama dengan v1: hanger dibaca plate.
- Lapisan dasar: lantai terlihat hampir di seluruh ruangan, sehingga sel 'belum diketahui' hanya 78-127 dari 7.776 sel (1,0-1,6%). Sel di bawah meja
  tercatat 'terisi' (proyeksi permukaan meja), bukan 'belum diketahui'.
- Jumlah frame yang terbaca dari SVO berbeda 1 frame dengan v1 di tiga sesi (S04 601 vs 600, L11_terang 1200 vs 1201, L11_redup 1201 vs 1202);
  N ikut berubah paling banyak 1 frame. Penyebab belum pasti (akhir pembacaan SVO).
- Kecepatan pipeline v2 dari SVO (MAXN SUPER, jetson_clocks tidak aktif, 10 frame pertama dibuang): 317-380 ms/frame rata-rata (2,6-3,2 FPS);
  pembaruan okupansi ~580-640 ms, dijalankan tiap 10 frame. Tidak dibandingkan resmi dengan v1 (v1 2,6-3,5 FPS) karena isi kerja berbeda.


### 7.9 Gambar dan berkas

Per sesi di `hasil/peta_semantik_v2_20261120/<sesi>/`: `peta_v2_atas.png`, `peta_v2_tinjauan.png` (+ ukuran manual), `peta_v2_<sesi>.html` (mandiri, tanpa internet), `benda_v2.json` (kotak, tinggi, confidence, pengamatan, konflik), `okupansi_keadaan.npy` (0 belum diketahui, 1 kosong, 2 terisi; indeks [ix, iy]), `okupansi_logodds.npy`, `okupansi_dasar.png`, `awan_titik_v2.ply` (titik benda berwarna per kelas + voxel terisi abu-abu), `deteksi.csv`, `titik_deteksi.npz`, `waktu.csv`. Tabel: `v2_galat_per_acuan.csv`, `v2_galat_per_kelas.csv`, `v2_objek_tidak_cocok.csv`, `v2_konflik.csv`, `v1_v2_banding.csv`.

![S04 v2](../hasil/peta_semantik_v2_20261120/S04/peta_v2_tinjauan.png)

![L11_terang v2](../hasil/peta_semantik_v2_20261120/L11_terang/peta_v2_tinjauan.png)

![L12_terang v2](../hasil/peta_semantik_v2_20261120/L12_terang/peta_v2_tinjauan.png)

![L11_redup v2](../hasil/peta_semantik_v2_20261120/L11_redup/peta_v2_tinjauan.png)

![L12_redup v2](../hasil/peta_semantik_v2_20261120/L12_redup/peta_v2_tinjauan.png)

### 7.10 Keterbatasan v2 (apa adanya)

- Benda kecil (spoon, fork, knife, rice_ladle, comb, hair_clip) tetap lemah: v2 memakai deteksi yang sama persis dengan v1, jadi benda yang tidak terdeteksi di v1 juga tidak ada di v2. v2 hanya mengubah cara menggabung dan menggambar.
- Mask SAM (data latih/uji) belum diperiksa menyeluruh secara kuantitatif.
- Kamera diam di satu tempat (x -0,78 m, z 2,32 m): bagian di belakang/bawah perabot tidak pernah terlihat dan tetap 'belum diketahui'; sel di bawah meja tercatat 'terisi' karena tampak atas memproyeksikan permukaan meja ke lantai.
- Kotak benda dibuat dari titik permukaan yang terlihat kamera, bukan bentuk utuh; panjang/lebar benda yang tertutup sebagian lebih kecil dari aslinya. Ukuran benda tidak diukur manual, jadi ukuran kotak belum divalidasi: [isi].
- h_min 0.15 m dipilih dari pita lantai S00 (lantai terbaca ~6 cm di atas 0); benda setinggi < 15 cm tidak masuk lapisan terisi.
- Galat v2 hanya satu sampel per benda yang muncul; jumlah benda sedikit, jadi persentase sangat peka.
- Aturan konflik bisa mengeluarkan label yang benar bila label salah punya confidence lebih tinggi.
- Kecepatan pipeline v2 (dengan okupansi) belum dioptimalkan; diukur dari SVO, bukan kamera langsung.
- Satu susunan per sesi, 3 sesi terang dan 2 redup; hasil belum final.
<!-- PETA_V2_SELESAI -->

<!-- PETA_3D_MULAI -->
## 8. Tampilan 3D peta v2

Dibuat oleh `scripts/peta_v2_3d.py` (hanya membaca keluaran v2) -> `hasil/peta_semantik_v2_20261120/3d/`; bagian ini ditulis `scripts/buat_laporan_3d.py`. v1 dan v2 tidak diubah. **Hasil pendahuluan, belum final.**

### 8.1 Parameter (dikunci sebelum tampilan dibuat)

Berkas `3d/parameter_3d.json`, 2026-11-20 21:43:43 (SEBELUM tampilan 3D dibuat; tidak diubah setelah melihat hasil).

| Parameter | Nilai |
|---|---|
| pustaka | plotly 5.24.1 (pip --no-deps ke venv_gpu, 20 Nov), to_html(include_plotlyjs=True) -> mandiri/offline; PNG statis dengan matplotlib 3.5 mplot3d (kaleido tidak terpasang) |
| lantai | lapisan dasar v2 di z = 0, satu persegi per sel 5 cm (Mesh3d warna per sel; warna sama dengan v2) |
| kotak_alas | 4 sudut kotak miring v2 (kotak_sudut) |
| kotak_atas | tinggi_p95 (persentil 95 z titik mask gabungan, dari benda_v2.json) |
| kotak_bawah | dasar_p5 (persentil 5 z), dipotong >= 0; KECUALI table dan bed: bawah = 0 karena berdiri di lantai dan bagian bawahnya tertutup dari kamera sehingga p5 tidak mewakili dasar. Bila atas - bawah < 0.02 m, kotak digambar setebal 0.02 m dan ditandai |
| gaya | statis (table, bed, dish_rack, water_gallon): opasitas 0.45, garis tepi penuh; dinamis: opasitas 0.18, garis tepi putus-putus |
| kamera | titik di t kalibrasi, kerucut + garis 0.8 m searah sumbu optik (R[:,2]) |
| awan_titik.voxel_m | 0.05 |
| awan_titik.cara | satu titik per (voxel, warna) = rata-rata titik di voxel itu |
| awan_titik.maks_titik | 40000 |
| awan_titik.bila_lebih | diambil merata (langkah tetap) sampai <= 40000 |
| awan_titik.abu_abu | voxel terisi okupansi (bukan benda) = jejak terpisah, bisa dimatikan |
| png | dpi 220; miring: elev 28, azim -125 (perspektif); depan: dari sisi kamera: elev 8, azim 180 (ortografik); atas: elev 90, azim -90, y ke bawah seperti peta 2D (ortografik); gabungan: L11 dan L12, terang vs redup, sudut miring |
| pemeriksaan_tinggi.tinggi_asli | kolom tinggi benda TIDAK ada di posisi_ukur.csv / S04_posisi_ukur_koreksi.csv -> [isi] |
| pemeriksaan_tinggi.alas | untuk benda yang cocok acuan: bandingkan dasar_p5 dengan tinggi_alas_m (S04: 0, lantai). Tandai bila selisih > 0.10 m |
| pemeriksaan_tinggi.tidak_wajar_1 | benda dinamis dengan atas - bawah > 0.50 m (kemungkinan titik latar/perabot ikut terambil) |
| pemeriksaan_tinggi.tidak_wajar_2 | tinggi_p95 < 0.02 m atau dasar_p5 < -0.03 m (titik setinggi/di bawah lantai: kemungkinan titik lantai atau bias kalibrasi) |

Perubahan setelah gambar dibuat (hanya tampilan, tidak ada angka yang berubah):

- 21:5x: PNG 'depan' elev 8 -> 0 (ortografik). Alasan: pada elev 8 lantai sedalam 6,7 m ikut terproyeksi vertikal sehingga skala z di gambar menyesatkan (cacat gambar, bukan angka). Tidak ada angka hasil yang berubah.
- PNG saja: benda dengan pusat di luar x -1,0..5,7 / y -0,3..3,9 dan titik di luar jangkauan itu tidak digambar (matplotlib 3.5 tidak memotong otomatis); semuanya tetap ada di HTML.
- PNG disimpan dengan bbox_inches='tight' (memangkas tepi kosong).

**Cara tinggi dihitung:** tinggi = persentil 95 koordinat z (ruangan, m) dari semua titik mask tererosi gabungan lintas frame (maks 300 titik per deteksi), dasar = persentil 5. Titik berasal dari kedalaman ZED NEURAL yang ditransformasikan dengan `kalibrasi_20261117.json`. Kotak 3D adalah ekstrusi tegak dari jejak lantai (kotak miring v2) dari z bawah ke z atas.

**Pustaka:** plotly 5.24.1 dipasang dengan `pip install --no-deps` ke `venv_gpu` (numpy tetap 1.26.4). HTML memuat plotly.js di dalam berkas (`include_plotlyjs=True`), sekitar 6,3 MB per sesi. Diuji tampil tanpa internet lewat WebKit2 GTK pada DISPLAY :1; di Firefox belum diuji: [isi]. Teks 'unpkg.com'/'cdn.plot.ly' yang ada di dalam berkas adalah bagian kode plotly.js untuk peta/rumus, tidak dipakai oleh grafik 3D ini. PNG statis memakai matplotlib (kaleido tidak terpasang).

### 8.2 Awan titik: sebelum dan sesudah pengurangan voxel

| Sesi | Titik di awan_titik_v2.ply | (titik benda) | Setelah voxel 5 cm | Di HTML (maks 40.000) | Ukuran HTML (MB) |
|---|---:|---:|---:|---:|---:|
| S04 | 67376 | 36000 | 37680 | 37680 | 6,32 |
| L11_terang | 69659 | 36000 | 39847 | 39847 | 6,35 |
| L12_terang | 79641 | 45000 | 40832 | 40000 | 6,36 |
| L11_redup | 64844 | 30000 | 42164 | 40000 | 6,35 |
| L12_redup | 76204 | 42000 | 41788 | 40000 | 6,37 |

Sisanya titik abu-abu = voxel terisi okupansi (bukan benda). Nama berkas v2 adalah `awan_titik_v2.ply` (`awan_titik_kelas.ply` adalah berkas v1).

### 8.3 Pemeriksaan tinggi (jujur)

Data ukur manual (`posisi_ukur.csv`, `S04_posisi_ukur_koreksi.csv`) **tidak memuat tinggi benda**, jadi tinggi kotak belum bisa dibandingkan dengan tinggi asli: semua [isi]. Yang bisa dicek: dasar kotak (p5) terhadap tinggi alas acuan, dan nilai yang tidak wajar menurut aturan di 8.1. Benda statis tidak punya acuan.

| Sesi | Kelas | Jenis | Acuan | x | y | Dasar p5 | Tinggi p95 | Rentang z | Kotak digambar z | Tinggi alas acuan | Dasar - alas | Tinggi asli | Catatan |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| S04 | water_gallon | statis | - | 3,40 | 0,09 | 0,737 | 1,114 | 0,377 | 0,74 - 1,11 | - | - | [isi] | - |
| S04 | table | statis | - | 0,25 | 2,70 | 0,203 | 0,822 | 0,619 | 0,00 - 0,82 | - | - | [isi] | - |
| S04 | table | statis | - | 3,94 | 2,16 | 0,018 | 0,844 | 0,826 | 0,00 - 0,84 | - | - | [isi] | - |
| S04 | table | statis | - | 3,79 | 0,37 | -0,015 | 0,732 | 0,747 | 0,00 - 0,73 | - | - | [isi] | - |
| S04 | bed | statis | - | 0,74 | 0,99 | 0,100 | 0,253 | 0,153 | 0,00 - 0,25 | - | - | [isi] | - |
| S04 | tupperware | dinamis | taperwer | 3,62 | 1,05 | -0,047 | 0,179 | 0,226 | 0,00 - 0,18 | 0,00 | -0,047 | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| S04 | dish_rack | statis | - | 4,47 | 0,24 | 0,781 | 1,299 | 0,518 | 0,78 - 1,30 | - | - | [isi] | - |
| S04 | table | statis | - | 3,10 | 4,12 | 0,124 | 0,802 | 0,677 | 0,00 - 0,80 | - | - | [isi] | - |
| S04 | doll | dinamis | boneka | 1,62 | 2,26 | 0,059 | 0,162 | 0,103 | 0,06 - 0,16 | 0,00 | 0,059 | [isi] | - |
| S04 | table | statis | - | 4,13 | 6,62 | 0,604 | 1,015 | 0,411 | 0,00 - 1,01 | - | - | [isi] | - |
| S04 | table | statis | - | 1,83 | 4,06 | 0,133 | 0,882 | 0,749 | 0,00 - 0,88 | - | - | [isi] | - |
| S04 | bowl | dinamis | - | 3,39 | 3,03 | 0,029 | 0,050 | 0,021 | 0,03 - 0,05 | - | - | [isi] | - |
| L11_terang | table | statis | - | 3,92 | 2,15 | -0,042 | 0,803 | 0,846 | 0,00 - 0,80 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| L11_terang | table | statis | - | 1,89 | 4,12 | 0,124 | 0,799 | 0,675 | 0,00 - 0,80 | - | - | [isi] | - |
| L11_terang | bed | statis | - | 0,80 | 0,94 | 0,086 | 0,225 | 0,139 | 0,00 - 0,23 | - | - | [isi] | - |
| L11_terang | table | statis | - | 0,23 | 2,71 | 0,179 | 0,801 | 0,622 | 0,00 - 0,80 | - | - | [isi] | - |
| L11_terang | table | statis | - | 3,73 | 0,37 | -0,044 | 0,688 | 0,732 | 0,00 - 0,69 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| L11_terang | water_gallon | statis | - | 3,36 | 0,08 | 0,713 | 1,087 | 0,374 | 0,71 - 1,09 | - | - | [isi] | - |
| L11_terang | table | statis | - | 3,04 | 4,41 | 0,162 | 0,756 | 0,594 | 0,00 - 0,76 | - | - | [isi] | - |
| L11_terang | table | statis | - | 4,19 | 6,39 | 0,428 | 0,808 | 0,379 | 0,00 - 0,81 | - | - | [isi] | - |
| L11_terang | dish_rack | statis | - | 4,40 | 0,34 | 0,774 | 1,235 | 0,461 | 0,77 - 1,24 | - | - | [isi] | - |
| L11_terang | doll | dinamis | boneka | 3,35 | 0,95 | -0,014 | 0,126 | 0,140 | 0,00 - 0,13 | 0,00 | -0,014 | [isi] | - |
| L11_terang | tupperware | dinamis | taperwer | 3,90 | 0,24 | 0,722 | 0,924 | 0,202 | 0,72 - 0,92 | 0,80 | -0,078 | [isi] | - |
| L11_terang | cup | dinamis | - | 0,57 | 2,51 | 0,770 | 0,850 | 0,080 | 0,77 - 0,85 | - | - | [isi] | - |
| L12_terang | water_gallon | statis | - | 3,35 | 0,09 | 0,714 | 1,091 | 0,376 | 0,71 - 1,09 | - | - | [isi] | - |
| L12_terang | table | statis | - | 3,70 | 0,38 | -0,064 | 0,674 | 0,738 | 0,00 - 0,67 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| L12_terang | table | statis | - | 3,87 | 2,15 | -0,047 | 0,811 | 0,857 | 0,00 - 0,81 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| L12_terang | table | statis | - | 0,23 | 2,71 | 0,165 | 0,806 | 0,641 | 0,00 - 0,81 | - | - | [isi] | - |
| L12_terang | table | statis | - | 1,90 | 4,15 | 0,138 | 0,808 | 0,670 | 0,00 - 0,81 | - | - | [isi] | - |
| L12_terang | bed | statis | - | 0,84 | 0,95 | 0,103 | 0,231 | 0,128 | 0,00 - 0,23 | - | - | [isi] | - |
| L12_terang | tupperware | dinamis | taperwer | 4,56 | 3,11 | -0,048 | -0,009 | 0,039 | 0,00 - 0,02 | 0,00 | -0,048 | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?); kotak digambar setebal minimum 0,02 m |
| L12_terang | plate | dinamis | - | 1,57 | 2,26 | 0,031 | 0,307 | 0,277 | 0,03 - 0,31 | - | - | [isi] | - |
| L12_terang | table | statis | - | 2,99 | 4,40 | 0,146 | 0,765 | 0,618 | 0,00 - 0,77 | - | - | [isi] | - |
| L12_terang | dish_rack | statis | - | 4,41 | 0,26 | 0,825 | 1,252 | 0,427 | 0,82 - 1,25 | - | - | [isi] | - |
| L12_terang | table | statis | - | 4,21 | 6,42 | 0,397 | 0,817 | 0,420 | 0,00 - 0,82 | - | - | [isi] | - |
| L12_terang | plate | dinamis | piring | 2,92 | 2,21 | 0,001 | 0,029 | 0,028 | 0,00 - 0,03 | 0,00 | 0,001 | [isi] | - |
| L12_terang | doll | dinamis | - | 3,40 | 3,04 | -0,024 | 0,012 | 0,036 | 0,00 - 0,02 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?); kotak digambar setebal minimum 0,02 m |
| L12_terang | book | dinamis | - | 1,82 | 1,13 | 0,207 | 0,236 | 0,029 | 0,21 - 0,24 | - | - | [isi] | - |
| L12_terang | book | dinamis | - | 1,04 | 1,23 | 0,206 | 0,241 | 0,035 | 0,21 - 0,24 | - | - | [isi] | - |
| L11_redup | table | statis | - | 3,75 | 0,40 | -0,015 | 0,722 | 0,737 | 0,00 - 0,72 | - | - | [isi] | - |
| L11_redup | water_gallon | statis | - | 3,39 | 0,07 | 0,707 | 1,084 | 0,377 | 0,71 - 1,08 | - | - | [isi] | - |
| L11_redup | bed | statis | - | 0,81 | 0,95 | 0,057 | 0,225 | 0,168 | 0,00 - 0,23 | - | - | [isi] | - |
| L11_redup | dish_rack | statis | - | 4,39 | 0,25 | 0,806 | 1,256 | 0,450 | 0,81 - 1,26 | - | - | [isi] | - |
| L11_redup | table | statis | - | 1,83 | 4,06 | 0,177 | 0,807 | 0,630 | 0,00 - 0,81 | - | - | [isi] | - |
| L11_redup | table | statis | - | 2,95 | 4,35 | 0,087 | 0,752 | 0,664 | 0,00 - 0,75 | - | - | [isi] | - |
| L11_redup | table | statis | - | 4,13 | 6,31 | 0,448 | 0,815 | 0,366 | 0,00 - 0,81 | - | - | [isi] | - |
| L11_redup | table | statis | - | 4,09 | 2,16 | -0,033 | 0,726 | 0,758 | 0,00 - 0,73 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| L11_redup | table | statis | - | 0,24 | 2,76 | 0,110 | 0,817 | 0,707 | 0,00 - 0,82 | - | - | [isi] | - |
| L11_redup | doll | dinamis | boneka | 3,33 | 0,96 | -0,014 | 0,146 | 0,160 | 0,00 - 0,15 | 0,00 | -0,014 | [isi] | - |
| L12_redup | table | statis | - | 3,77 | 0,37 | -0,037 | 0,716 | 0,753 | 0,00 - 0,72 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| L12_redup | water_gallon | statis | - | 3,38 | 0,07 | 0,707 | 1,087 | 0,380 | 0,71 - 1,09 | - | - | [isi] | - |
| L12_redup | dish_rack | statis | - | 4,34 | 0,26 | 0,805 | 1,267 | 0,462 | 0,81 - 1,27 | - | - | [isi] | - |
| L12_redup | bed | statis | - | 0,87 | 0,95 | 0,055 | 0,246 | 0,191 | 0,00 - 0,25 | - | - | [isi] | - |
| L12_redup | table | statis | - | 1,81 | 4,12 | 0,184 | 0,808 | 0,624 | 0,00 - 0,81 | - | - | [isi] | - |
| L12_redup | table | statis | - | 4,12 | 6,32 | 0,458 | 0,810 | 0,352 | 0,00 - 0,81 | - | - | [isi] | - |
| L12_redup | table | statis | - | 2,93 | 4,33 | 0,086 | 0,758 | 0,673 | 0,00 - 0,76 | - | - | [isi] | - |
| L12_redup | table | statis | - | 0,25 | 2,77 | 0,116 | 0,810 | 0,694 | 0,00 - 0,81 | - | - | [isi] | - |
| L12_redup | doll | dinamis | - | 3,37 | 2,99 | -0,036 | 0,005 | 0,041 | 0,00 - 0,02 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?); kotak digambar setebal minimum 0,02 m |
| L12_redup | hair_clip | dinamis | - | 1,07 | 1,22 | 0,181 | 0,221 | 0,040 | 0,18 - 0,22 | - | - | [isi] | - |
| L12_redup | table | statis | - | 4,09 | 2,17 | -0,067 | 0,760 | 0,826 | 0,00 - 0,76 | - | - | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?) |
| L12_redup | plate | dinamis | - | 1,56 | 2,25 | 0,035 | 0,604 | 0,569 | 0,04 - 0,60 | - | - | [isi] | TIDAK WAJAR: rentang z > 0,50 m (titik latar ikut?) |
| L12_redup | plate | dinamis | piring | 2,94 | 2,18 | -0,012 | 0,020 | 0,032 | 0,00 - 0,02 | 0,00 | -0,012 | [isi] | TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?); kotak digambar setebal minimum 0,02 m |
| L12_redup | book | dinamis | - | 1,81 | 1,13 | 0,209 | 0,255 | 0,046 | 0,21 - 0,26 | - | - | [isi] | - |

Jumlah tanda: setinggi/di bawah lantai 12; rentang z > 0,50 m (benda dinamis) 1; dasar tidak cocok alas (> 0,10 m) 0; kotak setebal minimum 4 (dari 63 benda di 5 sesi).

**Catatan pembacaan (ditulis setelah membaca tabel; "dugaan" = belum dibuktikan):**

- Tidak ada benda yang dasarnya meleset > 0,10 m dari tinggi alas acuan. Taperwer L11 (di atas meja, alas 0,80) dasarnya 0,722 (selisih -0,078 m).
- Benda di lantai dengan titik setinggi/di bawah lantai: taperwer S04 (dasar -0,047), taperwer L12 terang (puncak p95 -0,009 m, jadi kotak hanya
  digambar setebal 0,02 m), 'doll' L12 terang dan redup (posisi panci acuan; puncak 0,012 dan 0,005 m), 'plate' piring L12 redup (puncak 0,020 m).
  Dugaan: permukaan benda rendah terbaca terlalu rendah di bagian ruangan itu (bias kalibrasi berbeda tempat; di S00 lantai di area lain terbaca
  +0,06 m). Tinggi kotak benda-benda ini jelas tidak mewakili tinggi benda.
- Meja (table) hampir di semua sesi punya dasar p5 di bawah -0,03 m (titik lantai di sekitar kaki meja ikut terambil mask, dugaan); kotak meja
  tetap digambar dari z = 0 sesuai aturan.
- Satu rentang z berlebihan: 'plate' L12 redup di (1,56; 2,25), rentang 0,57 m (0,035 sampai 0,604). Dugaan: titik meja/latar ikut terambil;
  benda ini juga bukan piring acuan (kategori 'kelas ada di susunan, tidak cocok').
- Tinggi buku/jepit rambut di kasur (dasar 0,18-0,21, puncak 0,22-0,26 m) cocok dengan puncak kasur (bed p95 0,225-0,246 m), jadi letak tingginya
  masuk akal, tetapi tinggi bendanya sendiri belum bisa dinilai ([isi]).

### 8.4 Berkas

Per sesi di `hasil/peta_semantik_v2_20261120/3d/<sesi>/`: `peta3d_<sesi>.html` (interaktif, offline), `peta3d_<sesi>_miring.png`, `_depan.png`, `_atas.png` (220 dpi). Gabungan: `3d/peta3d_gabungan_terang_redup.png` (L11 dan L12, terang kiri, redup kanan). Tabel: `3d/awan_titik_ringkasan.csv`, `3d/pemeriksaan_tinggi.csv`, `3d/ringkasan_3d.json`.

![gabungan terang vs redup](../hasil/peta_semantik_v2_20261120/3d/peta3d_gabungan_terang_redup.png)

![S04 miring](../hasil/peta_semantik_v2_20261120/3d/S04/peta3d_S04_miring.png)

![L11_terang miring](../hasil/peta_semantik_v2_20261120/3d/L11_terang/peta3d_L11_terang_miring.png)

![L12_terang miring](../hasil/peta_semantik_v2_20261120/3d/L12_terang/peta3d_L12_terang_miring.png)

![L11_redup miring](../hasil/peta_semantik_v2_20261120/3d/L11_redup/peta3d_L11_redup_miring.png)

![L12_redup miring](../hasil/peta_semantik_v2_20261120/3d/L12_redup/peta3d_L12_redup_miring.png)

### 8.5 Keterbatasan tampilan 3D

- Kotak adalah ekstrusi tegak dari jejak lantai (persegi panjang miring), bukan bentuk sebenarnya benda.
- Tinggi dan jejak berasal dari permukaan yang terlihat kamera; sisi belakang/bawah benda tidak terlihat dari kamera diam, sehingga ukuran bisa lebih kecil dan dasar meja/kasur tidak teramati (karena itu bawah table/bed ditetapkan 0).
- Tinggi asli benda tidak pernah diukur manual: kebenaran tinggi kotak belum divalidasi ([isi]).
- Beberapa benda di lantai punya titik di bawah z = 0 (lihat 8.3): kemungkinan bias kalibrasi yang berbeda di tiap bagian ruangan (RMSE titik K kalibrasi 0,122 m) atau titik lantai ikut masuk mask; belum dibuktikan.
- Benda kecil tetap lemah di model (spoon, fork, knife, rice_ladle, comb, hair_clip); tampilan 3D hanya menampilkan benda yang sudah ada di v2.
- Mask SAM (data latih/uji) belum diperiksa menyeluruh secara kuantitatif.
- Awan titik dikurangi (voxel 5 cm, maks 40.000 titik), jadi detail halus hilang.
- Hasil belum final.
<!-- PETA_3D_SELESAI -->

<!-- PETA_3D_RAPI_MULAI -->
## 9. Gambar 3D versi rapi dan pemeriksaan isi

Dibuat `scripts/peta_v2_3d_rapi.py` -> `hasil/peta_semantik_v2_20261120/3d/rapi/`; bagian ini ditulis `scripts/buat_laporan_3d_rapi.py`. Deteksi, parameter, dan angka v2/3D tidak diubah; gambar 3D lama (`3d/<sesi>/`) tidak ditimpa. **Hasil belum final.**

### 9.1 Perubahan tampilan

Parameter tampilan `3d/rapi/parameter_rapi.json` (2026-11-20 22:04:03 (sebelum gambar rapi dibuat; hanya tampilan, deteksi/parameter/angka v2 dan 3D tidak diubah)).

- label: font 9, latar putih alfa 0.8; posisi dicari di layar (2D) secara greedy dari daftar geseran tetap (atas, kanan-atas, kiri-atas, kanan, kiri, bawah, lebih jauh) sampai tidak menimpa label lain, tidak menutupi titik pusat-atas benda lain, dan tetap di dalam sumbu; garis penunjuk bila digeser. Urutan penempatan: benda statis besar dulu, lalu yang lain menurut luas jejak menurun
- versi: dua versi per gambar: dengan_titik dan tanpa_titik
- awan_titik_benda: voxel 0.05 m (sama dengan 3d), maks 12000 titik di PNG
- awan_titik_terisi_abu: voxel 0.15 m (lebih jarang dari 0.05 m), satu titik per voxel = rata-rata
- tampak_depan: elev 0, azim 180, ortografik; sumbu x (arah pandang/kedalaman) disembunyikan karena tidak terbaca pada pandangan ini
- tampak_atas: elev 90, azim -90, ortografik; sumbu z disembunyikan
- acuan_S04: tanda x ukuran manual S04_posisi_ukur_koreksi.csv di tampak atas S04 (z = 0)
- Setelah melihat gambar pertama (hanya tampilan): label digambar di tingkat figure agar tidak tertutup permukaan 3D, batas label = kotak layar kubus data (agar tidak menimpa tulisan sumbu), dan tahap cadangan penempatan label tanpa aturan titik benda lain.

| Sesi | Titik terisi di .ply | Setelah voxel 15 cm | Titik benda di .ply | Setelah voxel 5 cm | Maks titik benda di PNG |
|---|---:|---:|---:|---:|---:|
| S04 | 31376 | 3796 | 36000 | 6304 | 12000 |
| L11_terang | 33659 | 3924 | 36000 | 6188 | 12000 |
| L12_terang | 34641 | 4073 | 45000 | 6191 | 12000 |
| L11_redup | 34844 | 3974 | 30000 | 7320 | 12000 |
| L12_redup | 34204 | 3925 | 42000 | 7584 | 12000 |

### 9.2 Pemeriksaan 2a: apakah ada dua 'table' berdempetan di S04?

| x | y | z | Pengamatan (frame) | Deteksi | Jejak p x l (m) | Di dalam ruang |
|---:|---:|---:|---:|---:|---|---|
| 0,25 | 2,70 | 0,78 | 601 | 601 | 1,23 x 0,68 | ya |
| 3,94 | 2,16 | 0,67 | 601 | 601 | 1,14 x 0,70 | ya |
| 3,79 | 0,37 | 0,59 | 601 | 601 | 1,42 x 0,66 | ya |
| 3,10 | 4,12 | 0,57 | 601 | 609 | 0,63 x 0,47 | tidak |
| 4,14 | 6,62 | 0,80 | 601 | 1202 | 1,32 x 0,88 | tidak |
| 1,83 | 4,06 | 0,64 | 601 | 601 | 1,06 x 0,45 | tidak |

Jarak (x,y) terkecil antar instance table: **1,267 m**, lebih besar dari ambang gabung 0,30 m. Jadi **tidak ada dua instance table yang lebih dekat dari ambang gabung** di S04.

Yang ditemukan justru kebalikannya: dua deteksi table di frame yang SAMA digabung menjadi satu instance (karena jaraknya < 0,30 m):

| Instance (x; y) | Deteksi | Frame berbeda | Frame berisi 2 deteksi | Jarak antar 2 deteksi se-frame median (min-maks) m | Conf median deteksi 1 / 2 |
|---|---:|---:|---:|---|---|
| 3,09; 4,12 | 609 | 601 | 8 | 0,010 (0,008-0,011) | 0,858 / 0,301 |
| 4,14; 6,63 | 1202 | 601 | 601 | 0,155 (0,127-0,185) | 0,809 / 0,546 |

Keduanya di luar ruang 5,4 x 3,6 m (y > 3,6). Penyebab dua deteksi per frame (dua meja nyata berdekatan atau satu meja dideteksi dua kali): [isi]. Di dalam ruang, setiap instance table berasal dari tepat satu deteksi per frame.

### 9.3 Pemeriksaan 2b: kotak 'bowl' S04 dan acuan piring

- Pusat instance bowl: (3,389; 3,031), 601 frame. Acuan piring: (3,50; 3,04). **Jarak = 0,111 m.**
- Confidence kelas bowl pada deteksi itu (601 deteksi dari deteksi.csv): rata-rata 0,429, median 0,431, min 0,380, maks 0,461.
- Deteksi kelas plate di seluruh S04: **0**.
- Confidence kelas plate untuk kotak yang sama: **[isi]**. deteksi.csv hanya menyimpan kelas teratas per kotak; skor kelas lain tidak disimpan. Untuk mendapatkannya, keluaran mentah model pada frame S04 harus dibaca ulang (belum dilakukan).
- Tidak ditarik kesimpulan penyebab.

### 9.4 Pemeriksaan 2c: sel 'terisi' yang tidak berada di bawah kotak benda

Hitungan utama: sel terisi yang pusatnya di luar semua jejak benda (benda_v2.json). Rincian (ditambahkan setelah melihat gambar, hanya deskriptif): 'menempel kotak' = <= 0,15 m dari jejak benda terdekat; 'tepi ruang' = <= 0,15 m dari batas ruang (dan tidak menempel kotak); 'terpisah' = sisanya.

| Sesi | Sel terisi | Di luar kotak | % dari terisi | Menempel kotak | Tepi ruang | Terpisah | % terpisah dari terisi |
|---|---:|---:|---:|---:|---:|---:|---:|
| S04 | 1916 | 495 | 25,8 | 288 | 111 | 96 | 5,0 |
| L11_terang | 1783 | 437 | 24,5 | 251 | 101 | 85 | 4,8 |
| L12_terang | 1811 | 388 | 21,4 | 237 | 98 | 53 | 2,9 |
| L11_redup | 1705 | 373 | 21,9 | 229 | 89 | 55 | 3,2 |
| L12_redup | 1671 | 412 | 24,7 | 250 | 100 | 62 | 3,7 |

Daftar sel lengkap: `3d/rapi/sel_terisi_luar_kotak.csv` (ix, iy, x, y, jarak ke kotak, kategori); gambar `3d/rapi/<sesi>/sel_terisi_luar_kotak_<sesi>.png` (merah). Uraian saling lepas untuk S04 ada di 9.4a; penyebab sel di luar kotak tidak ditebak. Mana yang benar-benar derau: [isi] (perlu dicek dengan mata pada gambar kamera).

### 9.4a Uraian 495 sel S04 ke kategori saling lepas

Dari `sel_terisi_luar_kotak.csv` S04 (`scripts/uraian_sel_S04.py`). Urutan aturan: (a) jarak pusat sel ke jejak benda terdekat <= 0,15 m (bingkai); (b) bukan (a) dan y pusat < 0,10 m (tepi belakang); (c) sisanya. Hanya data, tanpa menebak benda.

| Kategori | Sel | % dari 495 |
|---|---:|---:|
| a bingkai <=0,15m | 288 | 58,2 |
| b tepi belakang y<0,10 | 71 | 14,3 |
| c sisanya | 136 | 27,5 |

(c) terdiri dari 27 komponen terhubung (8 tetangga): 19 sel terisolasi (komponen 1-2 sel) dan 117 sel dalam komponen >= 3 sel.

Dua pola di (c) (jendela pencarian dari permintaan: y 1,70-1,85 untuk garis horizontal; x 1,25-1,55 untuk garis lengkung; hanya komponen >= 3 sel):

| Pola | Komponen | Sel | x min - maks (m) | y min - maks (m) | x rata | y rata |
|---|---|---:|---|---|---:|---:|
| garis horizontal y ~1,75-1,8 | 9 | 13 | 2,30 - 2,90 | 1,70 - 1,80 | 2,58 | 1,75 |
| garis horizontal y ~1,75-1,8 | 10 | 4 | 2,95 - 3,15 | 1,70 - 1,75 | 3,05 | 1,73 |
| **garis horizontal y ~1,75-1,8 (gabungan)** | | **17** | 2,30 - 3,15 | 1,70 - 1,80 | | |
| garis lengkung x ~1,3-1,5 | 17 | 30 | 1,20 - 1,45 | 2,45 - 3,30 | 1,34 | 2,88 |
| garis lengkung x ~1,3-1,5 | 25 | 22 | 0,65 - 1,45 | 3,35 - 3,60 | 1,10 | 3,49 |
| **garis lengkung x ~1,3-1,5 (gabungan)** | | **52** | 0,65 - 1,45 | 2,45 - 3,60 | | |

Garis lengkung terdiri dari dua komponen yang bersambung secara visual: satu tegak (x 1,20-1,45; y 2,45-3,30) dan satu mendatar di dekat tepi bawah ruang (x 0,65-1,45; y 3,35-3,60). Batas nilai tepi = tepi sel (pusat +/- 0,025 m). Benda penyebabnya: [isi]. Data per sel: `3d/rapi/uraian_S04/sel_kategori.csv`, komponen: `komponen_c.csv`, gambar: `uraian_sel_S04.png`.

![uraian S04](../hasil/peta_semantik_v2_20261120/3d/rapi/uraian_S04/uraian_sel_S04.png)

### 9.5 Gambar versi rapi

Per sesi di `3d/rapi/<sesi>/`: `peta3d_<sesi>_{miring,depan,atas}_{dengan_titik,tanpa_titik}.png` (220 dpi). Gabungan: `3d/rapi/peta3d_gabungan_terang_redup_{dengan_titik,tanpa_titik}.png`. Tampak atas S04 memuat tanda x acuan.

Versi tambahan `3d/rapi/peta3d_gabungan_terang_redup_tanpa_titik_tegas.png` (versi tanpa_titik sebelumnya tidak ditimpa): kotak benda dinamis (doll, plate, tupperware, book, cup, hair_clip) diberi isi alfa 0,6 (sebelumnya 0,2) dan garis putus-putus 3,0 (sebelumnya 1,4), warna kelas sama. Karena benda dinamis rendah dan tertutup sel lantai pada penggambaran 3D matplotlib, tepi dan permukaan atasnya digambar ulang di lapisan atas dari proyeksi koordinat yang sama; akibatnya kotak dinamis selalu tampak di depan, juga bila sebenarnya tertutup benda lain (mis. cup di depan meja).

![gabungan tegas](../hasil/peta_semantik_v2_20261120/3d/rapi/peta3d_gabungan_terang_redup_tanpa_titik_tegas.png)

![S04 atas](../hasil/peta_semantik_v2_20261120/3d/rapi/S04/peta3d_S04_atas_tanpa_titik.png)

![S04 sel luar kotak](../hasil/peta_semantik_v2_20261120/3d/rapi/S04/sel_terisi_luar_kotak_S04.png)

<!-- PETA_3D_RAPI_SELESAI -->

<!-- PETA_TAMBAHAN_20261122_MULAI -->
## 10. Tambahan 22 Nov: garis batas zona, pemilahan sel merah, bowl/plate, ukuran kotak (S04)

Semua angka di bawah diambil dari file keluaran di `hasil/peta_v2_tambahan_20261122/` dan `hasil/peta_semantik_v2_20261120/3d/rapi/batas_zona/`. Peta v2 lama tidak diubah. Hasil model best.pt L01-L13, belum final.

### 10.1 Garis "batas zona (manual, diukur)"

- Solatip hitam di lantai, diukur Sisilia: A (1,72; 2,43) sampai B (1,72; 3,33) m dari O = K1, panjang 0,90 m, x tetap. Arah B (y = 3,33) dikonfirmasi Tamara 22 Nov.
- Cara menggambar: garis hitam putus-putus (tepi putih) pada z = 0,005 m. Gambar dibuat ulang dengan fungsi gambar yang sama (`peta_v2_3d_rapi.py`, `peta_v2_3d.py`, `peta_v2_analisis.py`) dari data yang sama, lalu garis ditambahkan sebelum disimpan (3D: titik A dan B diproyeksikan ke layar dengan proyeksi sumbu yang sama). HTML 2D = salinan file lama + garis SVG; HTML 3D = dibuat ulang + satu jejak garis. Legenda: "batas zona (manual, diukur)". Skrip `scripts/garis_zona_S04.py`.
- Garis tidak masuk hitungan sel terisi: sel terisi S04 sebelum 1916, sesudah 1916 (okupansi hanya dibaca).
- Peta L13d: **belum dibuat** (peta v1/v2 hanya untuk S04, L11, L12), jadi dilewati.

Sel merah dalam 10 cm dari garis (jarak pusat sel ke ruas garis, `scripts/batas_zona_manual.py`):

| Sesi | Sel merah | Dalam 10 cm dari garis |
|---|---|---|
| S04 | 495 | 0 (0,0%) |
| L11_terang | 437 | 0 (0,0%) |
| L11_redup | 373 | 0 (0,0%) |
| L12_terang | 388 | 0 (0,0%) |
| L12_redup | 412 | 0 (0,0%) |

File gambar/HTML:

- `hasil/peta_v2_tambahan_20261122/garis_zona/rapi/peta3d_S04_miring_dengan_titik_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/rapi/peta3d_S04_depan_dengan_titik_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/rapi/peta3d_S04_atas_dengan_titik_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/rapi/peta3d_S04_miring_tanpa_titik_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/rapi/peta3d_S04_depan_tanpa_titik_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/rapi/peta3d_S04_atas_tanpa_titik_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/3d/S04/peta3d_S04_miring_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/3d/S04/peta3d_S04_depan_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/3d/S04/peta3d_S04_atas_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/html/peta3d_S04_garis_zona.html`
- `hasil/peta_v2_tambahan_20261122/garis_zona/2d/peta_v2_atas_S04_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/2d/peta_v2_tinjauan_S04_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/2d/sel_terisi_luar_kotak_S04_garis_zona.png`
- `hasil/peta_v2_tambahan_20261122/garis_zona/html/peta_v2_S04_garis_zona.html`

### 10.2 Pemilahan 495 sel merah S04

Sel merah = sel terisi di luar semua kotak benda. Kategori saling lepas, diperiksa berurutan a -> b -> c -> d; jarak dari pusat sel 5 cm.
(a) jarak ke dinding/batas ruang <= 0,10 m; (b) jarak ke poligon kotak bed/table <= 0,10 m; (c) terpencil = tidak ada sel terisi lain di 8 tetangga; (d) lainnya. Skrip `scripts/pilah_sel_merah_S04.py`.

| Kategori | Jumlah | Persen |
|---|---|---|
| (a) <= 10 cm dari dinding/tepi ruang | 108 | 21,8% |
| (b) <= 10 cm dari tepi kotak bed/table | 180 | 36,4% |
| (c) terpencil | 17 | 3,4% |
| (d) lainnya | 190 | 38,4% |
| total | 495 | 100% |

Pola (jendela pusat sel ditetapkan dari gambar). Tinggi = pusat voxel 5 cm dari `okupansi_hitung.npz` (hanya titik pita 0,15-1,8 m; titik mentah tidak disimpan), jadi resolusi tinggi 5 cm:

| Pola | Jendela x; y (m) | Sel merah | a/b/c/d | Voxel | Tinggi min / median / maks (m) | Median berbobot frame (m) | Jarak ke garis zona min-maks (m) |
|---|---|---|---|---|---|---|---|
| lengkung x 1,25-1,55 | 1,25-1,55; 2,30-3,60 | 38 | 2/0/0/36 | 72 | 0,175 / 0,225 / 0,325 | 0,225 | 0,295-0,486 |
| mendatar y 1,70-1,85 | 2,30-3,20; 1,70-1,85 | 19 | 0/0/2/17 | 73 | 0,175 / 0,475 / 0,875 | 0,325 | 0,926-1,572 |

Penyebab kedua pola tidak disimpulkan. Gambar: `hasil/peta_v2_tambahan_20261122/sel_merah/pilah_sel_merah_S04.png`.

### 10.3 Kotak bowl di dekat acuan piring (3,5; 3,04)

deteksi.csv peta v2 hanya menyimpan kelas teratas, jadi model dijalankan ulang dengan model dan parameter yang sama (GPU, torch 2.11.0, ultralytics 8.4.110) pada 601 frame S04 berurutan, dan skor kelas disimpan untuk anchor yang dipertahankan NMS (`scripts/skor_bowl_plate_S04.py`). Jalan ulang sama persis dengan peta v2: 8434/8434 deteksi cocok (frame, urutan, kelas), selisih confidence maks 0,0000.

| Besaran | n | min | median | rata-rata | maks |
|---|---|---|---|---|---|
| jarak deteksi bowl ke acuan piring (m) | 601 | 0,1028 | 0,1109 | 0,1126 | 0,1253 |
| skor bowl | 601 | 0,3802 | 0,4315 | 0,4285 | 0,4610 |
| skor plate | 601 | 0,1474 | 0,1686 | 0,1699 | 0,1993 |
| skor cup (kelas skor tertinggi ke-2) | 601 | 0,1719 | 0,2178 | 0,2130 | 0,2431 |

- Frame dengan deteksi bowl: 601 dari 601 (601 deteksi, semuanya kotak bowl ini).
- Frame dengan deteksi plate (kelas teratas, conf >= 0,25): 0.
- Frame dengan skor plate >= 0,25 pada kotak bowl: 0; skor plate > skor bowl: 0.
- Kelas skor tertinggi ke-2 pada kotak bowl: cup 601 frame.
- Skor = sigmoid per kelas YOLOv8 (bukan softmax; jumlah antar kelas tidak harus 1). Tidak disimpulkan apakah benda itu piring.

### 10.4 Ukuran kotak benda S04

Ukuran asli P x L x T benda belum pernah diberikan: [isi]. Satu-satunya ukuran asli yang ada adalah tinggi PERMUKAAN perabot di lembar 'Tinggi perabot' (`data_L01-L12/Susunan_L01-L12_18kelas_campuran_ukur.xlsx`, diisi untuk susunan L 18 Nov; S04 direkam 17 Nov, perabot sama tetapi belum dikonfirmasi untuk S04). Dipasangkan hanya bila jelas (lihat `scripts/ukuran_kotak_S04.py`).

| No | Kelas | Di dalam ruang | P x L kotak (m) | Tinggi kotak digambar (m) | z atas p95 (m) | P x L x T asli | Tinggi permukaan diukur (m) | p95 - permukaan (m) |
|---|---|---|---|---|---|---|---|---|
| 1 | water_gallon | ya | 0,304 x 0,178 | 0,377 | 1,114 | [isi] | [isi] | [isi] |
| 2 | table | ya | 1,233 x 0,682 | 0,822 | 0,822 | [isi] | 0,75 | 0,072 |
| 3 | table | ya | 1,136 x 0,698 | 0,844 | 0,844 | [isi] | 0,80 | 0,044 |
| 4 | table | ya | 1,423 x 0,658 | 0,732 | 0,732 | [isi] | 0,80 | -0,068 |
| 5 | bed | ya | 1,405 x 0,810 | 0,253 | 0,253 | [isi] | 0,20 | 0,053 |
| 6 | tupperware | ya | 0,434 x 0,209 | 0,179 | 0,179 | [isi] | [isi] | [isi] |
| 7 | dish_rack | ya | 0,460 x 0,284 | 0,518 | 1,299 | [isi] | [isi] | [isi] |
| 8 | table | tidak | 0,629 x 0,465 | 0,802 | 0,802 | [isi] | [isi] | [isi] |
| 9 | doll | ya | 0,374 x 0,204 | 0,103 | 0,162 | [isi] | [isi] | [isi] |
| 10 | table | tidak | 1,325 x 0,878 | 1,015 | 1,015 | [isi] | [isi] | [isi] |
| 11 | table | tidak | 1,057 x 0,445 | 0,882 | 0,882 | [isi] | [isi] | [isi] |
| 12 | bowl | ya | 0,232 x 0,191 | 0,021 | 0,050 | [isi] | [isi] | [isi] |

Tinggi kotak digambar = z atas p95 - z bawah (z bawah 0 untuk table/bed, selain itu dasar p5 bila > 0). CSV: `hasil/peta_v2_tambahan_20261122/ukuran_kotak/ukuran_kotak_S04.csv`.

<!-- PETA_TAMBAHAN_20261122_SELESAI -->
