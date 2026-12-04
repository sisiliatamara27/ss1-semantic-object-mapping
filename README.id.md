# Peta semantik objek 3D dengan satu kamera stereo tetap: kode sumber

Kode lengkap Subsistem 1 (deteksi objek dan peta semantik 3D) dari tugas akhir sistem pemandu objek indoor untuk
tunanetra. Kamera ZED 2 yang dipasang tetap dan YOLOv8s-seg menghasilkan posisi objek pada koordinat global ruangan,
occupancy grid 5 cm, status statis/dinamis, dan lapisan objek untuk Unified Map (ROS 2).
Halaman proyek berisi hasil dan video: https://sisiliatamara27.github.io/semantic-object-mapping/

## Isi folder

`seg_3d_map/` (rekam, kalibrasi, validasi, alat label), `scripts/` (peta live, penerbit ROS 2, peta offline, latih dan
evaluasi, gambar dan tabel paper, notebook Colab), `ukur_20261130/` (ukur benda dari depth, konfigurasi data 25 kelas),
`gambar_peta_rapi/`, `ros2_unified_map/` (paket ROS 2), `docs/` (catatan), `legacy/` (versi lama, tidak dipakai).

## Tidak disertakan

Bobot model, rekaman SVO, foto dan label, serta keluaran kalibrasi/rekaman tidak ada di repo ini (ukuran dan privasi).
Skrip membaca dari jalur seperti `~/ta/...` di Jetson; sesuaikan jalur dan berkas kalibrasi sebelum menjalankan.

## Lisensi

MIT, lihat [LICENSE](LICENSE).
