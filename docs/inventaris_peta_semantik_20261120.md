# Inventaris untuk peta semantik offline (Langkah 1, 20 Nov 2026)

Semua isi diperiksa dari berkas; tidak ada data yang diubah.

## a. Kalibrasi (R, t)

| Berkas | Berlaku untuk | Asal | Angka (dari berkas) |
|---|---|---|---|
| `seg_3d_map/kalibrasi.json` | rekaman 11 Nov (`scan_20261111/s01-s05`), kamera posisi LAMA | s01 frame 60, HD1080 | RMSE K 0,0596 m (CSV 12 Nov); catatan 15 Nov: s04 bergeser 11-12 px terhadap s01, K2/K3 tertutup meja di s04/s05 |
| `seg_3d_map/kalibrasi_20261117.json` | rekaman lab sejak 17 Nov (S00-S04, L01-L13), kamera posisi BARU | S00 frame 60, HD720 | RMSE K 0,1215 m; dicek tetap berlaku untuk L01 (+0,4-2,3 cm) dan L13 |

Skrip pemakai: `kalibrasi_validasi.py`, `analisis_galat.py`, `peta_semantik.py`, `peta_3d.py`, `peta_semantik_2d.py`,
`posisi_piksel.py`, `banding_cahaya.py`, `cek_*`. Depth dihitung saat playback, `DEPTH_MODE.NEURAL`.

## b. Data sesi

| Sesi | Tanggal | Bentuk | Frame (meta.json) | Resolusi | Kamera / kalibrasi | 3 benda ada? |
|---|---|---|---:|---|---|---|
| `scan_20261111/s04` | 11 Nov 23:10 | SVO2 (H.264, depth saat playback) + .avi/.mp4 | 1702 | HD1080 | lama / `kalibrasi.json` | ya |
| `scan_20261111/s05` (redup) | 11 Nov 23:17 | SVO2 + .avi/.mp4 | 1650 | HD1080 | lama / `kalibrasi.json` | **TIDAK** (frame awal dan akhir dicek pada piksel ketiga benda: kosong) |
| `scan_20261117/S04` | 17 Nov 23:30 | SVO2 | 600 | HD720 | baru / `kalibrasi_20261117.json` | ya (acuan dikoreksi) |
| `data_L01-L12/L11`, `L12` (terang + redup) | 18-19 Nov | SVO2 | [lihat meta] | HD720 | baru | 14 benda; hanya sebagian ukuran sah |

"150 sampel" di s04 = 5 titik (boneka, piring, tuperware, V1, V2) x 30 frame (frame 60-89), dari
`scan_20261111/s04/galat_s04_20261114_215453_*.csv`.

## c. Ukuran manual dan definisi galat

- s04 lama (dari O): boneka (1,6; 2,4), piring (3,6; 3,3), tuperware (3,6; 1,2); V1 (1,2; 1,8), V2 (3,9; 2,7).
- S04 lab (diukur ke garis solatip, `scan_20261117/S04/S04_posisi_ukur_koreksi.csv`): boneka (1,64; 2,32), taperwer (3,59; 1,12), piring (3,5; 3,04).
- L12: 5 benda ruang makan sah (panci, sisir, taperwer, gelas, piring); L11: benda dapur/ruang makan sah, y 4 benda kamar tidak sah (CLAUDE.md).
- Definisi (`seg_3d_map/analisis_galat.py`, proposal pers. 3.13-3.14):
  `e_d = |d_hat - d|`, d_hat = ||p_kamera|| dari depth ZED, d = ||(x, y, 0) - t||;
  `e_p = sqrt((x_hat - x)^2 + (y_hat - y)^2)` di bidang lantai. Batas 0,15 m.
- **Angka lama 0,215 / 0,201 / 28,7% / 42,7% berasal dari piksel yang DIKLIK manual pada s04 lama, bukan dari model bantu.**
  Angka model bantu pada s04 lama (`hasil/2026-11-15_peta_s04/`): hanya boneka terdeteksi 7/30 frame, e_p 0,181 m.
- Angka klik S04 lab (CSV 18 Nov 00:00): e_p MAE 0,061 m, e_d MAE 0,073 m, 100% <= 15 cm.

## d. Kebocoran data (korelasi gambar abu-abu 160x90 terhadap 11 gambar latih+validasi L-seri)

| Gambar | Korelasi maks | Paling mirip |
|---|---:|---|
| S04 lab (awal/akhir) | 0,857 | L08 (validasi) |
| s04 lama | 0,317 | L13c |
| s05 lama | 0,355 | L13c |
| pembanding: uji L09-L12 terang | 0,967-0,977 | L08 |
| pembanding: **uji L13d terang** | **0,998** | **L13c (latih)** |

S04 lab: ruangan, kamera, dan perabot statis sama dengan data latih (bukan frame yang sama). s04/s05 lama: sudut kamera lain.
L13d terang hampir identik dengan L13c (kursi disengaja sama) -> angka uji terang yang sudah dilaporkan ikut terpengaruh.
