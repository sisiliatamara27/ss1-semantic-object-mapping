#!/usr/bin/env python3
"""Bandingkan keluaran node ROS (simpan_dir) dengan peta v2 offline 20 Nov untuk sesi yang sama. Hanya membaca.
  python -I ~/ta/ros2_unified_map/uji/banding_offline.py --ros ~/ta/hasil/ros2_terbaru_20261128/S04_ros --sesi S04
Keluaran: <ros>/banding_offline.csv (per benda) + banding_offline.json (ringkasan) + cetak."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np

TA = Path.home() / "ta"
ap = argparse.ArgumentParser(); ap.add_argument("--ros", required=True); ap.add_argument("--sesi", required=True)
a = ap.parse_args()
R = Path(a.ros).expanduser(); O = TA / "hasil/peta_semantik_v2_20261120" / a.sesi
hasil = {}
# 1. deteksi.csv baris per baris (string persis)
dr, do = list(csv.reader(open(R / "deteksi.csv"))), list(csv.reader(open(O / "deteksi.csv")))
beda = [i for i, (x, y) in enumerate(zip(dr, do)) if x != y]
hasil["deteksi_baris_ros_offline"] = [len(dr) - 1, len(do) - 1]
hasil["deteksi_baris_beda"] = len(beda) + abs(len(dr) - len(do))
hasil["deteksi_contoh_beda"] = [[dr[i], do[i]] for i in beda[:3]]
# 2. titik, okupansi
zr, zo = np.load(R / "titik_deteksi.npz"), np.load(O / "titik_deteksi.npz")
hasil["titik_sama_persis"] = bool(np.array_equal(zr["titik"], zo["titik"]) and np.array_equal(zr["offset"], zo["offset"]))
lr, lo = np.load(R / "okupansi_logodds.npy"), np.load(O / "okupansi_logodds.npy")
hasil["logodds_sama_persis"] = bool(np.array_equal(lr, lo)); hasil["logodds_beda_maks"] = float(np.abs(lr - lo).max())
hr, ho = np.load(R / "okupansi_hitung.npz"), np.load(O / "okupansi_hitung.npz")
hasil["hitung_okupansi_sama"] = bool(np.array_equal(hr["n_terisi"], ho["n_terisi"]) and np.array_equal(hr["n_kosong"], ho["n_kosong"])
                                     and int(hr["n_frame_okupansi"]) == int(ho["n_frame_okupansi"]))
vr = dict(zip(map(tuple, hr["vox_kunci"].tolist()), hr["vox_jumlah"].tolist()))
vo = dict(zip(map(tuple, ho["vox_kunci"].tolist()), ho["vox_jumlah"].tolist()))
hasil["voxel_sama"] = vr == vo
# 3. keadaan sel dari pesan /occupancy_map akhir vs okupansi_keadaan.npy offline
occ = json.load(open(R / "occupancy_map_akhir.json"))
st_r = np.array(list(occ["data"]), int).reshape(occ["height"], occ["width"]).T       # data[iy*W+ix] -> [ix, iy]
st_o = np.load(O / "okupansi_keadaan.npy")
hasil["keadaan_sel_sama"] = bool(np.array_equal(st_r, st_o))
hasil["sel_ros_kosong_terisi_belum"] = [int((st_r == 1).sum()), int((st_r == 2).sum()), int((st_r == 0).sum())]
hasil["sel_offline_kosong_terisi_belum"] = [int((st_o == 1).sum()), int((st_o == 2).sum()), int((st_o == 0).sum())]
# 4. benda
um = json.load(open(R / "unified_map_akhir.json")); bo = json.load(open(O / "benda_v2.json"))
br, bof = um["objects"], bo["benda"]
hasil["benda_ros_offline"] = [len(br), len(bof)]; hasil["N_ros_offline"] = [um["N_min_frame"], bo["N_ambang"]]
hasil["konflik_ros_offline"] = [[(k["kelas_dikeluarkan"], k["kelas_dipertahankan"]) for k in um["konflik"]],
                                [(k["kelas_dikeluarkan"], k["kelas_dipertahankan"]) for k in bo["konflik"]]]
rows, pakai = [], set()
for o in bof:
    cand = [(math.dist((o["x"], o["y"], o["z"]), (r["position"]["x"], r["position"]["y"], r["position"]["z"])), j)
            for j, r in enumerate(br) if r["class"] == o["kelas"] and j not in pakai]
    if not cand:
        rows.append(dict(kelas=o["kelas"], status="TIDAK ADA di ROS")); continue
    d, j = min(cand); pakai.add(j); r = br[j]
    rows.append(dict(kelas=o["kelas"], status="cocok", id_ros=r["id"], lapisan_ros=r["layer"], statis_offline=o["statis"],
                     x_off=o["x"], y_off=o["y"], z_off=o["z"], x_ros=r["position"]["x"], y_ros=r["position"]["y"],
                     z_ros=r["position"]["z"], dx=r["position"]["x"] - o["x"], dy=r["position"]["y"] - o["y"],
                     dz=r["position"]["z"] - o["z"], d_kotak_pusat=math.dist(o["kotak_pusat"], r["kotak_pusat"]),
                     d_panjang=r["dimensions"]["l"] - o["kotak_panjang"], d_lebar=r["dimensions"]["w"] - o["kotak_lebar"],
                     d_sudut_deg=r["kotak_sudut_deg"] - o["kotak_sudut_deg"], d_tinggi_p95=r["tinggi_p95"] - o["tinggi_p95"],
                     d_conf=r["confidence"] - o["conf_rata"], pengamatan_ros=r["jumlah_pengamatan"],
                     pengamatan_off=o["jumlah_pengamatan"]))
for j, r in enumerate(br):
    if j not in pakai:
        rows.append(dict(kelas=r["class"], status="hanya di ROS"))
kol = []
for x in rows:
    kol += [k for k in x if k not in kol]
with open(R / "banding_offline.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=kol); w.writeheader(); w.writerows(rows)
num = [r for r in rows if r["status"] == "cocok"]
for k in ("dx", "dy", "dz", "d_kotak_pusat", "d_panjang", "d_lebar", "d_sudut_deg", "d_tinggi_p95", "d_conf"):
    hasil[f"maks_abs_{k}"] = max((abs(r[k]) for r in num), default=None)
hasil["pengamatan_sama"] = all(r["pengamatan_ros"] == r["pengamatan_off"] for r in num)
hasil["lapisan_sama"] = all((r["lapisan_ros"] == "statis") == r["statis_offline"] for r in num)
hasil["benda_tidak_cocok"] = [r for r in rows if r["status"] != "cocok"]
json.dump(hasil, open(R / "banding_offline.json", "w"), indent=1, default=str)
print(json.dumps(hasil, indent=1, default=str))
