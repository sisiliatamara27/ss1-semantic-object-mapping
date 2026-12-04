#!/usr/bin/env python3
"""Node ROS 2 Humble: peta semantik v2 (jalur 20 Nov) -> /unified_map dan /occupancy_map dalam kerangka ruangan ("room").

Hitungan peta TIDAK ditulis ulang:
  * diimpor dari ~/ta/scripts/peta_v2_proses.py   : okupansi_frame, konstanta (SEL, NX, NY, HMIN, HMAX, L_OCC, L_FREE, L_LIM,
                                                    FR_OKU, PX, MAKS_TITIK, KER, STATIS, P1 = parameter_ditetapkan.json)
  * diimpor dari ~/ta/scripts/peta_v2_analisis.py : klaster (0,30 m, kelas sama), instance (N = ceil(0,10 x frame)),
                                                    selesaikan_konflik (beda kelas < 0,30 m 3D), keadaan (log-odds -> 3 keadaan)
  * DISALIN PERSIS dari peta_v2_proses.py main() baris 131-181 (loop per frame tidak berbentuk fungsi di sana, jadi tidak bisa
    diimpor): lihat proses_frame() di bawah; setiap blok diberi nomor baris sumber.
Yang ditambahkan di sini hanya: pembungkus ROS, penerbitan, pilihan sumber (SVO / kamera), dan penyimpanan untuk pembanding.

Kerangka: koordinat ruangan (m), O = K1, dari kalibrasi (R, t) -> frame_id "room".
"""
import csv
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from std_msgs.msg import String
from nav_msgs.msg import OccupancyGrid

TA = Path.home() / "ta"


class PetaNode(Node):
    def __init__(self):
        super().__init__("unified_map_ros2")
        P = self.declare_parameter
        P("scripts_dir", str(TA / "scripts"))
        P("weights", str(TA / "runs/L01-L13_seg_20261120/weights/best.pt"))
        P("kalibrasi", str(TA / "seg_3d_map/kalibrasi_20261117.json"))
        P("sumber", "svo")                  # "svo" atau "kamera"
        P("svo", "")
        P("izinkan_kamera", False)          # kamera ZED dipakai bergantian: harus diizinkan eksplisit
        P("sesi", "ros")
        P("instance_tiap", 10)              # hitung ulang benda + terbitkan /unified_map tiap N frame (dan di frame terakhir)
        P("frame_id", "room")
        P("simpan_dir", "")                 # kosong = tidak menyimpan; isi = folder BARU untuk CSV/NPY pembanding
        P("maks_frame", 0)                  # 0 = semua
        P("ulang_detik", 1.0)               # setelah SVO habis: terbitkan ulang peta terakhir tiap N detik (0 = tidak)
        P("keluar_saat_selesai", False)
        g = lambda k: self.get_parameter(k).value
        self.prm = {k: g(k) for k in ("scripts_dir", "weights", "kalibrasi", "sumber", "svo", "izinkan_kamera", "sesi",
                                      "instance_tiap", "frame_id", "simpan_dir", "maks_frame", "ulang_detik",
                                      "keluar_saat_selesai")}

        sys.path.insert(0, os.path.expanduser(self.prm["scripts_dir"]))
        import peta_v2_proses as vp       # noqa: E402
        import peta_v2_analisis as va     # noqa: E402
        self.vp, self.va = vp, va

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_map = self.create_publisher(String, "unified_map", qos)
        self.pub_occ = self.create_publisher(String, "occupancy_map", qos)
        self.pub_grid = self.create_publisher(OccupancyGrid, "occupancy_grid", qos)
        self.selesai = False
        self._msg_terakhir = None
        self._th = threading.Thread(target=self.jalan, daemon=True)
        self._th.start()
        if self.prm["ulang_detik"] > 0:
            self.create_timer(float(self.prm["ulang_detik"]), self.ulang)

    # ------------------------------------------------------------------ sumber
    def buka(self, sl):
        init = sl.InitParameters()
        if self.prm["sumber"] == "svo":
            svo = os.path.expanduser(self.prm["svo"])
            if not os.path.isfile(svo):
                raise RuntimeError(f"SVO tidak ada: {svo}")
            init.set_from_svo_file(svo)                 # = peta_v2_proses.py baris 103-104
            init.svo_real_time_mode = False
        elif self.prm["sumber"] == "kamera":
            if not self.prm["izinkan_kamera"]:
                raise RuntimeError("sumber=kamera butuh izinkan_kamera:=true (kamera ZED dipakai bergantian)")
            init.camera_resolution = sl.RESOLUTION.HD720  # rekaman lab (S00-L13) direkam HD720
            init.camera_fps = 30
        else:
            raise RuntimeError("sumber harus 'svo' atau 'kamera'")
        init.depth_mode = sl.DEPTH_MODE.NEURAL           # = peta_v2_proses.py baris 105-106
        init.coordinate_units = sl.UNIT.METER
        cam = sl.Camera()
        st = cam.open(init)
        if st != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"gagal membuka sumber ZED: {st}")
        return cam

    # ------------------------------------------------------------------ inti (salinan persis)
    def proses_frame(self, fr, bgr, xyz):
        """Isi = peta_v2_proses.py baris 134-181 (tanpa penulisan CSV; baris dikumpulkan di self.rows)."""
        vp, P1, R, t, names = self.vp, self.vp.P1, self.R, self.t, self.names
        import cv2
        import torch
        t1 = time.perf_counter()
        # --- baris 134-142
        r = self.model.predict(bgr, conf=P1["conf"], iou=P1["iou"], imgsz=P1["imgsz"], retina_masks=P1["retina_masks"],
                               max_det=P1["max_det"], device=0, verbose=False)[0]
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
        else:
            masks, cls, confs = np.zeros((0,) + bgr.shape[:2], bool), np.zeros(0, int), np.zeros(0)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        # --- baris 144-166
        rows = []
        for i, (m, c, cf) in enumerate(zip(masks, cls, confs)):
            me = cv2.erode(m.astype(np.uint8), vp.KER, iterations=1).astype(bool)
            pts = xyz[me]; pts = pts[np.isfinite(pts).all(1)]
            erosi = True
            if len(pts) < 20:
                pts = xyz[m]; pts = pts[np.isfinite(pts).all(1)]; erosi = False
            n_mask = int((me if erosi else m).sum())
            if len(pts) == 0:
                continue
            pc = np.median(pts, 0)
            g = R @ pc + t
            sub = pts[::max(1, len(pts) // 5000)]
            G = sub @ R.T + t
            lo, hi = np.percentile(G, [5, 95], 0)
            idx = np.linspace(0, len(pts) - 1, min(vp.MAKS_TITIK, len(pts))).astype(int)
            self.tambah_titik((pts[idx] @ R.T + t).astype(np.float16))
            rows.append([self.det_id, self.prm["sesi"], fr, i, c, names[c], int(names[c] in vp.STATIS), round(float(cf), 4),
                         round(g[0], 4), round(g[1], 4), round(g[2], 4), round(float(np.linalg.norm(pc)), 4),
                         len(pts), n_mask, round(len(pts) / max(1, n_mask), 4), int(erosi),
                         round(hi[0] - lo[0], 3), round(hi[1] - lo[1], 3), round(hi[2] - lo[2], 3)])
            self.det_id += 1
        self.rows += rows
        # baris deteksi dalam bentuk yang sama dengan peta_v2_analisis.baca() (nilai CSV dibaca ulang sebagai float)
        for rw in rows:
            self.det.append({"det_id": rw[0], "frame": rw[2], "kelas": rw[5], "confidence": float(str(rw[7])),
                             "x": float(str(rw[8])), "y": float(str(rw[9])), "z": float(str(rw[10]))})
        t3 = time.perf_counter()
        # --- baris 169-181
        if fr % vp.FR_OKU == 0:
            q = xyz[::vp.PX, ::vp.PX].reshape(-1, 3)
            q = q[np.isfinite(q).all(1)]
            Gq = q @ R.T + t
            occ, free = vp.okupansi_frame(Gq, t)
            self.n_occ += occ; self.n_free += free
            self.logodds += vp.L_OCC * occ + vp.L_FREE * free
            np.clip(self.logodds, -vp.L_LIM, vp.L_LIM, out=self.logodds)
            b = (Gq[:, 2] >= vp.HMIN) & (Gq[:, 2] <= vp.HMAX)
            kv = np.unique(np.floor(Gq[b] / vp.SEL).astype(np.int32), axis=0)
            for k in map(tuple, kv):
                self.vox[k] = self.vox.get(k, 0) + 1
            self.n_oku += 1
        t4 = time.perf_counter()
        return len(cls), t1, t2, t3, t4

    def tambah_titik(self, a):
        n = len(a)
        if self.n_titik + n > len(self.buf):
            nb = np.zeros((max(2 * len(self.buf), self.n_titik + n), 3), np.float16)
            nb[:self.n_titik] = self.buf[:self.n_titik]
            self.buf = nb
        self.buf[self.n_titik:self.n_titik + n] = a
        self.n_titik += n
        self.offset.append(self.offset[-1] + n)

    # ------------------------------------------------------------------ benda (fungsi offline, diimpor)
    def hitung_benda(self, n_frame):
        va = self.va
        N = math.ceil(0.10 * n_frame)                                   # = peta_v2_analisis.py baris 332
        titik = self.buf[:self.n_titik]
        cl = va.klaster(self.det)                                       # baris 338
        ins_all = []
        for kid, c in enumerate(cl):                                    # instance() memproses tiap klaster terpisah;
            for o in va.instance([c], titik, self.offset, N):           # dipanggil per klaster hanya untuk mencatat id klaster
                o["id"] = kid
                ins_all.append(o)
        ins, konf = va.selesaikan_konflik(ins_all)                      # baris 339
        return N, ins_all, ins, konf

    # ------------------------------------------------------------------ pesan
    def pesan(self, fr, N, ins, konf, now):
        fid = self.prm["frame_id"]
        objs = []
        for o in sorted(ins, key=lambda o: o["id"]):
            (cx, cy), ang = o["kotak_pusat"], o["kotak_sudut_deg"]
            # yaw sisi panjang kotak (turunan dari kotak minAreaRect; nilai asli kotak_* tetap disertakan)
            sudut = np.array(o["kotak_sudut"])
            e = [sudut[(k + 1) % 4] - sudut[k] for k in range(2)]
            ep = max(e, key=lambda v: float(np.hypot(*v)))
            yaw = float(math.atan2(ep[1], ep[0]))
            objs.append({
                "id": int(o["id"]), "class": o["kelas"], "layer": "statis" if o["statis"] else "dinamis",
                "state": "statis" if o["statis"] else "dinamis",
                "confidence": round(o["conf_rata"], 4),
                "position": {"x": round(o["x"], 4), "y": round(o["y"], 4), "z": round(o["z"], 4)},
                "yaw": round(yaw, 4),
                "dimensions": {"l": round(o["kotak_panjang"], 4), "w": round(o["kotak_lebar"], 4),
                               "h": round(o["tinggi_p95"] - o["dasar_p5"], 4)},
                "kotak_pusat": [round(cx, 4), round(cy, 4)], "kotak_sudut_deg": round(ang, 4),
                "kotak_sudut": o["kotak_sudut"], "tinggi_p95": round(o["tinggi_p95"], 4), "dasar_p5": round(o["dasar_p5"], 4),
                "jumlah_pengamatan": o["jumlah_pengamatan"], "jumlah_deteksi": o["jumlah_deteksi"], "visible": True})
        st = self.va.keadaan(self.logodds)                              # 0 belum diketahui, 1 kosong, 2 terisi; [ix, iy]
        meta = {"resolution": self.vp.SEL, "origin": [0.0, 0.0], "width": self.vp.NX, "height": self.vp.NY, "frame": fid}
        peta = {"timestamp": round(now, 3), "frame_id": fid, "frame_index": fr, "n_frame": fr + 1, "N_min_frame": N,
                "sumber": self.prm["sumber"], "weights": self.prm["weights"], "kalibrasi": self.prm["kalibrasi"],
                "objects": objs, "konflik": konf, "occupancy_grid": meta,
                "catatan": "koordinat ruangan (m), O = K1, x sepanjang 5,4 m, y sepanjang 3,6 m, z ke atas; "
                           "position = median pusat deteksi; dimensions l/w = kotak minAreaRect, h = tinggi_p95 - dasar_p5"}
        occ = dict(meta, timestamp=round(now, 3), frame_id=fid, frame_index=fr, n_frame_okupansi=self.n_oku,
                   kode="0=belum diketahui,1=kosong,2=terisi", urutan="data[iy*width + ix]; ix sepanjang x, iy sepanjang y",
                   data="".join(map(str, st.T.ravel().tolist())))
        gm = OccupancyGrid()
        gm.header.frame_id = fid
        gm.header.stamp = self.get_clock().now().to_msg()
        gm.info.resolution = float(self.vp.SEL)
        gm.info.width, gm.info.height = int(self.vp.NX), int(self.vp.NY)
        gm.info.origin.orientation.w = 1.0
        lut = np.array([-1, 0, 100], np.int8)
        gm.data = lut[st.T].ravel().tolist()
        return peta, occ, gm, st

    def terbit(self, m):
        peta, occ, gm, _ = m
        self.pub_map.publish(String(data=json.dumps(peta)))
        self.pub_occ.publish(String(data=json.dumps(occ)))
        self.pub_grid.publish(gm)

    def ulang(self):
        if self.selesai and self._msg_terakhir is not None:
            self.terbit(self._msg_terakhir)

    # ------------------------------------------------------------------ loop
    def jalan(self):
        try:
            self._jalan()
        except Exception as e:                       # laporkan, jangan mati diam-diam
            self.get_logger().error(f"berhenti karena kesalahan: {e!r}")
            self.selesai = True
            if self.prm["keluar_saat_selesai"]:
                rclpy.try_shutdown()

    def _jalan(self):
        import pyzed.sl as sl
        from ultralytics import YOLO
        vp = self.vp
        kal = json.load(open(os.path.expanduser(self.prm["kalibrasi"])))
        self.R, self.t = np.array(kal["R"]), np.array(kal["t"])                 # baris 95-96
        self.model = YOLO(os.path.expanduser(self.prm["weights"]))               # baris 97 (bobot lewat parameter)
        self.names = self.model.names
        self.get_logger().info(f"bobot {self.prm['weights']} ({len(self.names)} kelas), kalibrasi {self.prm['kalibrasi']}")
        # WARMUP_GPU: pesan memori GPU (cuBLAS + YOLO) sebelum ZED NEURAL mengambil memori
        import torch
        torch.zeros(8, 8, device='cuda') @ torch.zeros(8, 8, device='cuda')
        self.model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=vp.P1['imgsz'], device=0, verbose=False)
        torch.cuda.synchronize()
        self.get_logger().info('pemanasan GPU selesai')
        cam = self.buka(sl)
        n_svo = cam.get_svo_number_of_frames() if self.prm["sumber"] == "svo" else -1
        img_m, xyz_m = sl.Mat(), sl.Mat()
        self.logodds = np.zeros((vp.NX, vp.NY), np.float32)
        self.n_occ = np.zeros((vp.NX, vp.NY), np.int32); self.n_free = np.zeros((vp.NX, vp.NY), np.int32)
        self.vox, self.rows, self.det = {}, [], []
        self.buf = np.zeros((1 << 20, 3), np.float16); self.n_titik = 0; self.offset = [0]
        self.det_id, self.n_oku = 0, 0
        waktu = []
        fr = 0
        sd = Path(os.path.expanduser(self.prm["simpan_dir"])) if self.prm["simpan_dir"] else None
        if sd:
            sd.mkdir(parents=True, exist_ok=False)
        tiap = int(self.prm["instance_tiap"])
        maks = int(self.prm["maks_frame"])
        m = None
        while rclpy.ok():
            t0 = time.perf_counter()
            if cam.grab() != sl.ERROR_CODE.SUCCESS:                             # baris 127-133
                break
            cam.retrieve_image(img_m, sl.VIEW.LEFT)
            cam.retrieve_measure(xyz_m, sl.MEASURE.XYZ)
            bgr = np.ascontiguousarray(img_m.get_data()[:, :, :3])
            xyz = xyz_m.get_data()[:, :, :3]
            n_inst, t1, t2, t3, t4 = self.proses_frame(fr, bgr, xyz)
            akhir = (n_svo > 0 and fr == n_svo - 1) or (maks and fr == maks - 1)
            t5 = t6 = t4
            if fr % tiap == tiap - 1 or akhir:
                N, ins_all, ins, konf = self.hitung_benda(fr + 1)
                t5 = time.perf_counter()
                m = self.pesan(fr, N, ins, konf, time.time())
                self.terbit(m)
                self._msg_terakhir = m
                t6 = time.perf_counter()
            waktu.append([fr] + [round(1000 * x, 2) for x in (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t6 - t0)]
                         + [n_inst])
            fr += 1
            if fr % 100 == 0:
                self.get_logger().info(f"frame {fr}/{n_svo}, deteksi {self.det_id}, benda {len(m[0]['objects']) if m else 0}")
            if akhir:
                break
        cam.close()
        if m is None or m[0]["n_frame"] != fr:                                  # pastikan peta akhir mencakup semua frame
            N, ins_all, ins, konf = self.hitung_benda(fr)
            m = self.pesan(fr - 1, N, ins, konf, time.time())
            self.terbit(m)
            self._msg_terakhir = m
        self.get_logger().info(f"SELESAI: {fr} frame, {self.det_id} deteksi, {len(m[0]['objects'])} benda, "
                               f"{self.n_oku} frame okupansi")
        if sd:
            self.simpan(sd, fr, n_svo, waktu, m)
        self.selesai = True
        if self.prm["keluar_saat_selesai"]:
            rclpy.try_shutdown()

    def simpan(self, sd, fr, n_svo, waktu, m):
        vp = self.vp
        with open(sd / "deteksi.csv", "w", newline="") as f:                   # kolom = peta_v2_proses.py baris 119-120
            w = csv.writer(f)
            w.writerow(["det_id", "sesi", "frame", "instance", "kelas_id", "kelas", "statis", "confidence", "x", "y", "z", "d_hat_m",
                        "titik_valid", "titik_mask", "rasio_kedalaman_valid", "erosi_dipakai", "ukuran_x", "ukuran_y", "ukuran_z"])
            w.writerows(self.rows)
        with open(sd / "waktu.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "baca_zed_ms", "inferensi_ms", "proyeksi_ms", "okupansi_ms", "benda_ms", "terbit_ms", "total_ms",
                        "n_instance"])
            w.writerows(waktu)
        np.savez_compressed(sd / "titik_deteksi.npz", titik=self.buf[:self.n_titik], offset=np.array(self.offset, np.int64))
        np.save(sd / "okupansi_logodds.npy", self.logodds)
        kv = np.array(list(self.vox.keys()), np.int32).reshape(-1, 3)
        np.savez_compressed(sd / "okupansi_hitung.npz", n_terisi=self.n_occ, n_kosong=self.n_free, n_frame_okupansi=self.n_oku,
                            vox_kunci=kv, vox_jumlah=np.array(list(self.vox.values()), np.int32))
        json.dump(m[0], open(sd / "unified_map_akhir.json", "w"), indent=1)
        json.dump(m[1], open(sd / "occupancy_map_akhir.json", "w"))
        json.dump({"sesi": self.prm["sesi"], "parameter": self.prm, "n_frame_diproses": fr, "n_frame_svo": n_svo,
                   "n_frame_okupansi": self.n_oku, "n_deteksi": self.det_id, "kamera_t": self.t.tolist(),
                   "kamera_arah": (self.R @ np.array([0, 0, 1.0])).tolist(), "selesai": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(sd / "info.json", "w"), indent=1)
        self.get_logger().info(f"disimpan di {sd}")


def main(args=None):
    rclpy.init(args=args)
    node = PetaNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
