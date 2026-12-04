# Antarmuka ROS 2 Subsistem 1 (peta semantik) -> Subsistem 3
Diterbitkan oleh `scripts/peta_skenario_live.py` (peluncur: `scripts/jalankan_skenario_live.sh`; ROS 2 Humble). Frame: `room`, O = K1, x sepanjang dinding 5,4 m, y sepanjang 3,6 m, z ke atas, meter.
QoS semua topik di bawah: RELIABLE, TRANSIENT_LOCAL, depth 1 (subscriber yang bergabung belakangan langsung menerima pesan terakhir). Laju terbit ~1-1,5 Hz.

| Topik | Tipe | Isi |
|---|---|---|
| /unified_map | std_msgs/String (JSON) | objek di dalam ruang uji (lihat bawah) |
| /occupancy_map | std_msgs/String (JSON) | grid 5 cm, 108 x 72, data[iy*width+ix], 0 unknown / 1 free / 2 occupied |
| /occupancy_grid | nav_msgs/OccupancyGrid | grid yang sama (-1 / 0 / 100), frame room |
| /unified_map/classes | std_msgs/String (JSON) | 25 kelas: id -> nama (juga ikut di tiap pesan /unified_map, field `classes`) |

Field /unified_map: timestamp, frame_id, frame_index, t_s, scenario, count (per kelas), n_objects, rule_lost_s (5 dtk), camera, camera_shift_px, classes[25], objects[].
Field objects[]: id, name ("Table 1", "Table 2", "Table 3", "Chair 1", "Bed 1", "Water gallon 1": nomor tetap per objek), class, class_id, confidence (skor frame saat ini), confidence_mean, status (present/moving), moved, position{x,y,z (z = tengah tinggi)}, yaw (rad), dimensions{l,w,h}, z_base, z_top, polygon (4 titik alas).
Aturan: hanya objek yang pusatnya di dalam 0<=x<=5,4 dan 0<=y<=3,6; objek dihapus dari daftar bila keluar ruang atau tidak terlihat > 5 dtk; kembali otomatis dengan nama yang sama.
Skenario saat ini menampilkan 4 kelas (table, chair, bed, water_gallon); kelas lain dideteksi tetapi tidak diterbitkan. Subscribe: `ros2 topic echo /unified_map std_msgs/msg/String`.

25 kelas (id: nama): 0 table, 1 bed, 2 chair, 3 dish_rack, 4 water_gallon, 5 bowl, 6 plate, 7 doll, 8 tupperware, 9 pot, 10 book, 11 laptop, 12 bag, 13 slippers, 14 knife, 15 spoon, 16 fork, 17 rice_ladle, 18 comb, 19 hair_clip, 20 hanger, 21 stick, 22 bottle, 23 shirt, 24 cup.

## Mode topik (SS1 membaca gambar dari SS2, tidak membuka kamera)
Jalankan: `source /opt/ros/humble/setup.bash; source ~/ta/venv_gpu/bin/activate; python ~/ta/scripts/peta_skenario_live.py --sumber topik --tampil --durasi 900 --baseline 8`
Masukan (nama bisa diganti: --topik-img, --topik-depth, --topik-info): /zed/left/image (sensor_msgs/Image bgr8), /zed/depth (Image 32FC1 meter; 16UC1 mm juga diterima), /zed/camera_info (K dipakai: fx, fy, cx, cy).
Syarat: stempel header gambar dan kedalaman sama (toleransi 0,05 dtk), resolusi sama dengan gambar (1280x720), kamera tidak digeser dari pose kalibrasi U2. Langganan QoS BEST_EFFORT depth 6 (cocok dengan publisher reliable maupun best effort). Frame yang telat diproses dibuang.
Tidak ada rekaman SVO pada mode ini. Uji tanpa kamera: `python ~/ta/scripts/uji_pub_zed_topik.py <file.svo2> 60 3` meniru penerbit SS2 (3 Hz).
