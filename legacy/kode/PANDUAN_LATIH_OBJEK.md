# Panduan: latih ulang 20 kelas (pra-label + data publik) sebelum scanning ruangan

Alur: **latih model awal -> model melabeli foto baru -> kamu perbaiki -> latih ulang -> rekap daftar kelas**.
Semua dikerjakan di Google Colab (GPU T4) dengan akun sendiri. Jangan ubah urutan ID kelas (Tabel 4.3).

## 0. Persiapan (sekali)
1. Colab -> Runtime -> Change runtime type -> **T4 GPU**.
2. Unggah `update_v14.zip` lalu jalankan:
   ```
   !unzip -o update_v14.zip -d /content/kode
   %cd /content/kode
   !pip -q install ultralytics fiftyone opencv-python-headless
   ```
3. Salin dataset sendiri (hasil `siapkan_dataset.py`) ke `/content/dataset` (dari Drive).

## 1. Cek kondisi data sekarang
```
!python rekap_kelas.py --ds /content/dataset --out /content/rekap_awal
```
Lihat kolom **Status**. `BELUM ADA` dan `KURANG` adalah kelas yang harus ditambah (foto sendiri atau publik).

## 2. Tambah data publik (hanya masuk train)
```
!python gabung_publik.py --ds /content/dataset --per-kelas 250
```
- Membaca `laporan_publik.txt`: kelas yang `TIDAK ADA di data publik` (hair_clip, bolster/bantal guling, water_gallon/galon, dish_rack/rak piring) wajib dari foto sendiri.
- Val dan test tetap foto kamarmu. Jangan pernah memindahkan gambar publik ke val/test.
- Kredit sumber ada di `ATRIBUSI_PUBLIK.txt` (masukkan ke daftar pustaka BAB IV).

## 2b. Tambah LVIS (melengkapi COCO untuk kelas yang tidak ada di COCO)
Unduh `lvis_v1_val.json.zip` dari https://www.lvisdataset.org/dataset (unduh manual, simpan di Drive), lalu:
```
!python gabung_lvis.py --ds /content/dataset --json /content/drive/MyDrive/lvis_v1_val.json.zip --per-kelas 20
```
Mencakup frying_pan, rice_ladle, pot, plate, pillow, hanger, hair_clip (hairpin/barrette), dan water_jug (periksa visual: mungkin bukan galon).
Laporan di `laporan_lvis.txt`. Gambar publik berawalan `pub_lvis_` dan hanya masuk train.

## 3. Latih model awal (tahap 1)
```
!python latih_objek.py --tahap 1 --data /content/dataset/data.yaml --name objek19_v1
```
Hasil: `ta_runs/objek19_v1/weights/best.pt`. Salin ke Drive.

## 4. Biarkan model melabeli foto baru
1. Taruh foto yang belum dilabeli di `/content/foto_baru` (nama tetap berkode sesi, mis. `s04_0001.jpg`).
2. Jalankan:
   ```
   !python prelabel.py --model ta_runs/objek19_v1/weights/best.pt --images /content/foto_baru --out /content/prelabel --conf 0.30 --url-prefix "/data/local-files/?d=foto_baru/"
   ```
   (`--url-prefix`: samakan dengan isi `image` pada tugas Label Studio-mu; cek lewat Export -> JSON.)
3. Di Label Studio buat **proyek baru** dengan konfigurasi PolygonLabels 20 kelas yang sama, lalu Import `tasks_prelabel.json`.
4. Tiap foto: periksa, perbaiki mask yang salah, hapus yang keliru, tambahkan yang terlewat, lalu Submit. Pra-label bukan label final.
5. Export YOLO, lalu gabungkan dengan data lama dan jalankan lagi `siapkan_dataset.py` (sesi baru dapat kode baru; tetapkan sesi val dan test dari foto sendiri).

## 5. Latih ulang dengan data penuh
```
!python gabung_publik.py --ds /content/dataset --per-kelas 250        # ulangi setelah dataset dibangun ulang
!python latih_objek.py --tahap 1 --data /content/dataset/data.yaml --name objek19_v2
!python latih_objek.py --tahap 2 --data /content/dataset/data_own.yaml --model ta_runs/objek19_v2/weights/best.pt --name objek19_v2_ft
```
Bandingkan hasil `v2` dan `v2_ft` pada **val**; pilih yang lebih baik, lalu ukur sekali pada **test** (angka laporan).

## 6. Evaluasi dan daftar akhir
```
!python eval_map.py --model ta_runs/objek19_v2_ft/weights/best.pt --data /content/dataset/data.yaml --split val  --out ta_runs/bukti --note "objek19 val"
!python eval_map.py --model ta_runs/objek19_v2_ft/weights/best.pt --data /content/dataset/data.yaml --split test --out ta_runs/bukti --note "objek19 test"
!python rekap_kelas.py --ds /content/dataset --val-csv <hasil_per_kelas.csv val> --test-csv <hasil_per_kelas.csv test> --out rekap_akhir
```
`rekap_akhir.md` berisi daftar seluruh 20 kelas: jumlah label sendiri/publik, val, test, status dilatih, dan mAP50 mask per kelas.

## 7. Syarat sebelum scanning ruangan (sesuai arahan dospem)
- Catat semua objek yang ada di ruangan, cocokkan dengan 20 kelas. Objek di luar daftar tidak akan terdeteksi.
- Kelas baru: tambahkan di **akhir** daftar (ID 20, dst.) di `kelas_aktif.py` dan konfigurasi Label Studio, jangan menyisipkan di tengah. Foto lama tidak berisi label kelas baru itu, jadi lengkapi dulu bila banyak.
- Kelas dengan status `BELUM ADA`, `PUBLIK SAJA`, atau `KURANG` atau mAP50 rendah: tambah foto sendiri sebelum scanning.
- Pasang model akhir ke Jetson, ekspor TensorRT, ganti daftar kelas di kode pipeline (`DEFAULT_STATIC` di `seg_pipeline.py` masih memakai nama COCO).

## Batasan yang perlu dicatat di BAB IV
- Data publik hanya melabeli kelas yang dipetakan; objek lain di gambar itu dianggap latar. Karena itu jumlahnya dibatasi dan val/test hanya foto sendiri.
- Bagian unduhan COCO/Open Images pada `gabung_publik.py` baru berjalan saat kamu menjalankannya di Colab (membutuhkan internet); nama kelas Open Images dicek otomatis dan dilaporkan.
- Nilai mAP dihitung pada subset val/test dari kamar sendiri, jadi berlaku untuk kamar dan kamera tersebut.
