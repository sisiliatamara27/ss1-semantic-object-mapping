# Panduan: dari foto mentah kos -> label -> latih model awal -> pra-label

Jawaban singkat: **ya, label dan latih dulu, tetapi jangan melabeli semua foto mentah.**
Dari foto yang terlihat di Drive (foto_0001 sampai 0018 hampir identik), sebagian besar adalah foto kembar:
melabeli semuanya membuang tenaga dan membuat model hanya hafal satu adegan.

Urutan kerja: **A. rencana sesi -> B. saring foto -> C. pasang Label Studio -> D. label 60-100 foto -> E. latih model bantu -> F. pra-label sisanya -> G. latih resmi.**

## A. Rencana sesi (menentukan nilai mAP yang jujur)
Satu "sesi" = satu kali pengambilan foto dengan tata letak benda tertentu. Pembagian dilakukan per sesi.
| Peran | Syarat |
|---|---|
| Train | minimal 2 sesi |
| Val | 1 sesi sendiri |
| Test | 1 sesi sendiri |
Folder yang kamu kirim = **satu sesi**. Kamu butuh sesi lain dengan tata letak benda diubah, waktu berbeda (siang/malam),
ada/tanpa orang, dan foto jarak dekat (0,5-2 m) untuk benda kecil (sendok, garpu, sisir). Target total 800-1000 foto
(dokumen kelas), tetapi mulailah dengan sesi ini.
Pakai kode sesi yang belum dipakai (mis. s02 bila s01 sudah ada; cek daftar sesi di BAB IV).

## B. Saring foto mentah (tidak membuang foto asli)
```
python pilih_foto.py --src C:\ta\mentah_kos --out C:\ta\foto_s02 --sesi s02
```
Skrip membuang yang buram dan yang hampir kembar, lalu menamai `s02_0001.jpg`, dst. (nama berkode sesi wajib untuk
`siapkan_dataset.py`). Baca `laporan_pilih.txt`: idealnya tersisa 60-200 foto untuk sesi ini.
Terlalu sedikit -> `--beda 3`; terlalu banyak -> `--beda 10` atau `--maks 150`.

## C. Pasang Label Studio (Windows, PowerShell)
```
pip install label-studio
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="C:\ta"
label-studio start
```
Buka http://localhost:8080 lalu buat akun.
1. **Create Project** -> nama `objek19_s02`.
2. Settings -> **Labeling Interface** -> Code -> tempel isi `label_config.xml`
   (buat dengan `python buat_config_ls.py`; berisi 20 kelas berurutan sesuai ID). Save.
3. Settings -> **Cloud Storage** -> Add Source Storage -> **Local files** -> Absolute path `C:\ta\foto_s02`
   (harus di bawah `C:\ta`) -> centang "Treat every bucket object as a source file" -> Add -> **Sync Storage**.
4. Foto muncul sebagai tugas. Awalan gambar akan berbentuk `/data/local-files/?d=foto_s02/` (dipakai nanti di prelabel).

## D. Label ronde 0 (60-100 foto saja)
- Pilih foto yang paling beragam (bukan 100 foto berurutan). Pakai alat **Polygon** dan klik titik-titik tepi benda.
- Aturan ringkas (lengkap di dokumen "Daftar Objek ... Kelas Training" dan BAB IV 4.2):
  1. Label semua benda dari 20 kelas yang terlihat, termasuk kecil dan terpotong tepi; yang terlihat kurang dari ~30% dilewati.
  2. Mask rapat; benda di atas perabot dilabeli sendiri (piring di atas kasur: mask piring dan mask kasur boleh tumpang tindih).
  3. Pakaian yang sedang dipakai tidak dilabeli. Gambar di poster/layar tidak dilabeli.
  4. Ragu antara dua kelas (plate vs bowl, spoon vs ladle): ikuti aturan pembeda BAB IV 4.1.4; catat yang ragu.
  5. Benda di luar 20 kelas dibiarkan.
- Pada foto sesi ini terlihat piring, mangkuk, gelas, sendok di atas kain merah di kasur, serta bantal; pastikan
  tiap benda mendapat kelas yang konsisten (piring datar = plate, wadah cekung = bowl).
- Tiap foto: klik **Submit**. Targetkan minimal 60 foto; semakin beragam semakin baik.
- Catat waktu yang dipakai per foto (untuk BAB IV dan perkiraan sisa kerja).

## E. Latih model bantu (sementara)
1. Label Studio -> Export -> **YOLO** (pastikan format segmentasi/polygon) -> unzip ke `C:\ta\export_ls`.
   Cek `classes.txt`: 19 baris, dimulai `bed`, berakhir `hair_clip`.
2. Susun dataset sementara:
   ```
   python bagi_bantu.py --src C:\ta\export_ls --out C:\ta\dataset_bantu --tiap 6
   ```
   Val di sini dari sesi yang sama, jadi **angkanya tidak boleh dilaporkan**. Tujuannya hanya model penebak label.
3. Unggah `dataset_bantu` dan folder kode ke Drive, buka Colab (GPU T4), lalu:
   ```
   !pip -q install ultralytics fiftyone opencv-python-headless
   !python gabung_publik.py --ds /content/dataset_bantu --per-kelas 150
   !python latih_objek.py --tahap 1 --data /content/dataset_bantu/data.yaml --name bantu_v1 --epochs 60
   ```
   Salin `ta_runs/bantu_v1/weights/best.pt` ke Drive.

## F. Pra-label sisa foto
```
python prelabel.py --model best.pt --images C:\ta\foto_s02 --skip-labeled C:\ta\export_ls\labels --out C:\ta\prelabel --conf 0.30 --url-prefix "/data/local-files/?d=foto_s02/"
```
Buat proyek Label Studio **baru** (`objek19_s02_pra`) dengan konfigurasi yang sama, hubungkan storage yang sama, lalu
Import `tasks_prelabel.json`. Tiap foto sudah berisi tebakan: perbaiki bentuk, hapus yang salah, tambahkan yang terlewat,
Submit. Export YOLO lagi dan gabungkan dengan label ronde 0.

## G. Latih resmi (setelah sesi val dan test ada)
1. Ambil sesi baru (A), saring (B), label (D/F), kumpulkan semua export YOLO ke satu folder `images/`, `labels/`, `classes.txt`.
2. `python siapkan_dataset.py --src C:\ta\export_semua --out C:\ta\dataset --val s05 --test s06`
3. Lanjutkan dengan `PANDUAN_LATIH_OBJEK.md` (data publik, tahap 1 dan 2, eval, rekap).

## Pemeriksaan sebelum lanjut
- `classes.txt` selalu 20 kelas berurutan; jangan ubah urutan di Label Studio.
- Jangan campur foto sesi yang sama ke train dan val/test.
- Simpan cadangan export Label Studio di Drive setiap selesai melabeli.
