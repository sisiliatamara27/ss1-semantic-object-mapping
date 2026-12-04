"""
seg_pipeline.py
Pipeline segmentation -> Unified Map. Dipakai bersama oleh seg_node.py (ROS 2) dan seg_fps_test.py.

Alur per frame:
  kamera ZED (gambar + point cloud) -> YOLOv8-seg (kelas, confidence, kontur mask)
  -> titik 3D di dalam mask -> pose (posisi, yaw, dimensi) -> tracker (id, statis/dinamis)
  -> occupancy grid -> payload JSON Unified Map

Bagian yang menyentuh perangkat keras (ZedSource, YoloSegModel) sengaja dipisah supaya
logika sisanya bisa diuji tanpa kamera.
"""

import csv
import json
import os
import time
import numpy as np
import cv2

try:
    from unified_map_publisher import semantic_utils as su
except ImportError:                      # dijalankan langsung dari folder (tanpa ROS)
    import semantic_utils as su

# Kelas COCO yang relevan untuk kamar (sementara, sebelum model custom). 'person' sengaja tidak ada:
# posisi manusia adalah ranah Pertiwi.
DEFAULT_ALLOWED = {"person", "bed", "chair", "couch", "dining table", "tv", "laptop", "bottle", "cup",
                   "book", "cell phone", "backpack", "remote", "keyboard", "mouse", "potted plant",
                   "suitcase", "umbrella", "clock", "vase"}
# Ambang keyakinan lebih rendah untuk benda kecil / tipis (botol, gelas, ...) yang sulit dikenali dari jauh.
# Deteksi sesaat yang salah tetap disaring tracker (harus muncul 3 frame berturut-turut).
DEFAULT_CLASS_CONF = {"bottle": 0.15, "cup": 0.20, "remote": 0.20, "cell phone": 0.20,
                      "mouse": 0.20, "book": 0.20, "keyboard": 0.25}
# STATIS = perabot yang praktis tidak dipindah. Kursi SENGAJA tidak termasuk (bisa dipindah) -> dinamis.
DEFAULT_STATIC = {"bed", "couch", "dining table", "tv", "potted plant"}
# kelas yang dibiarkan lama di peta walau sesaat tertutup (kursi dinamis, tetapi besar & jarang hilang)
DEFAULT_PERSIST = DEFAULT_STATIC | {"chair"}

COL_STATIC, COL_DYNAMIC = (200, 120, 0), (0, 0, 255)


# ----------------------------------------------------------------------
# Perangkat keras (TIDAK diuji di sandbox; diuji di Jetson)
# ----------------------------------------------------------------------
class ZedSource:
    def __init__(self, fps=30, resolution="HD720", svo=None, loop=False):
        import pyzed.sl as sl
        self.sl = sl
        svo = svo or os.environ.get("ZED_SVO") or None      # None = kamera langsung
        self.svo, self.loop = svo, loop
        self.cam = sl.Camera()
        p = sl.InitParameters()
        p.camera_resolution = getattr(sl.RESOLUTION, resolution)
        p.camera_fps = fps
        p.depth_mode = getattr(sl.DEPTH_MODE, os.environ.get("ZED_DEPTH", "ULTRA"))
        p.coordinate_units = sl.UNIT.METER
        p.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE    # x kanan, y bawah, z depan
        if svo:                                             # putar ulang rekaman: SEMUA frame diproses (bukan real-time)
            p.set_from_svo_file(os.path.expanduser(svo))
            p.svo_real_time_mode = False
        st = self.cam.open(p)
        if st != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Kamera ZED gagal dibuka: {st}")
        self.rt = sl.RuntimeParameters()
        self.img, self.xyz = sl.Mat(), sl.Mat()

    def read(self):
        sl = self.sl
        st = self.cam.grab(self.rt)
        if st == sl.ERROR_CODE.END_OF_SVOFILE_REACHED and self.loop:
            self.cam.set_svo_position(0)
            st = self.cam.grab(self.rt)
        if st != sl.ERROR_CODE.SUCCESS:
            return None
        self.cam.retrieve_image(self.img, sl.VIEW.LEFT)
        self.cam.retrieve_measure(self.xyz, sl.MEASURE.XYZ)
        frame = cv2.cvtColor(self.img.get_data(), cv2.COLOR_BGRA2BGR)
        return frame, self.xyz.get_data()                   # (H,W,3) BGR, (H,W,4) XYZ

    def close(self):
        self.cam.close()


def _install_cpu_masks():
    """Hitung mask segmentasi di CPU (menghindari cublasCreate GPU yang gagal di Jetson)."""
    from ultralytics.utils import ops
    if getattr(ops, "_cpu_masks_patched", False):
        return
    orig = ops.process_mask

    def process_mask_cpu(protos, masks_in, bboxes, shape, upsample=False):
        return orig(protos.cpu(), masks_in.cpu(), bboxes.cpu(), shape, upsample)
    ops.process_mask = process_mask_cpu
    ops._cpu_masks_patched = True


class YoloSegModel:
    def __init__(self, path, conf=0.4, imgsz=640, allowed=None, class_conf=None):
        from ultralytics import YOLO
        self.model = YOLO(path, task="segment")
        cpu_masks = os.environ.get("SEG_CPU_MASKS") == "1"
        try:  # uji cuBLAS GPU; jika gagal (masalah CUDA di Jetson) mask dihitung di CPU
            import torch
            a = torch.randn(16, 16, device="cuda"); float((a @ a).sum())
        except Exception as e:
            print("PERINGATAN: cuBLAS GPU gagal (%s) -> mask dihitung di CPU" % str(e)[:70])
            cpu_masks = True
        if cpu_masks:
            _install_cpu_masks()
        self.conf, self.imgsz = conf, imgsz            # imgsz: angka (persegi) atau [tinggi, lebar]; HARUS sama dengan engine
        self.class_conf = dict(class_conf or {})
        self.allowed = set(allowed) if allowed else None

    def infer(self, frame):
        """-> list {cls, conf, polygon(N,2 piksel gambar penuh)}"""
        low = min([self.conf] + list(self.class_conf.values()))
        r = self.model.predict(frame, conf=low, imgsz=self.imgsz, verbose=False)[0]
        out = []
        if r.masks is None:
            return out
        names = r.names
        for i, poly in enumerate(r.masks.xy):
            cls = names[int(r.boxes.cls[i])]
            if (self.allowed and cls not in self.allowed) or len(poly) < 3:
                continue
            cf = float(r.boxes.conf[i])
            if cf < self.class_conf.get(cls, self.conf):
                continue
            out.append({"cls": cls, "conf": cf, "polygon": np.asarray(poly)})
        return out


# ----------------------------------------------------------------------
# Glue yang bisa diuji
# ----------------------------------------------------------------------
def draw_overlay(frame, instances, tracks_by_key=None):
    """Gambar kontur mask + label (kelas, jarak, status) di atas frame."""
    out = frame.copy()
    layer = out.copy()
    for ins in instances:
        col = COL_STATIC if ins.get("state") == "statis" else COL_DYNAMIC
        poly = np.round(ins["polygon"]).astype(np.int32)
        cv2.fillPoly(layer, [poly], col)
    out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
    for ins in instances:
        col = COL_STATIC if ins.get("state") == "statis" else COL_DYNAMIC
        poly = np.round(ins["polygon"]).astype(np.int32)
        cv2.polylines(out, [poly], True, col, 2, cv2.LINE_AA)
        x, y = poly[:, 0].min(), poly[:, 1].min()
        if ins.get("pos") is not None:
            d = float(np.linalg.norm(ins["pos"]))
            txt = f'{ins["cls"]} {ins["conf"]:.2f}  {d:.2f} m  {ins.get("state", "")}'
        else:
            txt = f'{ins["cls"]} {ins["conf"]:.2f}  depth tidak valid'
            col = (110, 110, 110)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x0, y0 = int(x), max(th + 8, int(y))
        cv2.rectangle(out, (x0, y0 - th - 8), (x0 + tw + 8, y0), col, -1)
        cv2.putText(out, txt, (x0 + 4, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class SegPipeline:
    def __init__(self, source, model, static_classes=None, grid=None, tracker=None, clock=time.time):
        self.source, self.model, self.clock = source, model, clock
        stat = set(static_classes) if static_classes is not None else DEFAULT_STATIC
        self.tracker = tracker or su.ObjectTracker(stat, persist_classes=stat | {"chair"})
        self.grid = grid or su.OccupancyGrid()
        self.frame_index = 0

    def step(self):
        t0 = time.perf_counter()
        got = self.source.read()
        if got is None:
            return None
        frame, pc = got
        return self.process(frame, pc, t_grab_ms=(time.perf_counter() - t0) * 1e3)

    def process(self, frame, pc, t_grab_ms=0.0):
        """Olah SATU pasang (gambar BGR, titik 3D XYZ) yang diberikan dari luar
        (mis. dari program pemilik kamera). step() memakai ini juga."""
        t0 = time.perf_counter() - t_grab_ms / 1e3
        t1 = time.perf_counter()
        instances = self.model.infer(frame)
        t2 = time.perf_counter()

        dets = []
        for ins in instances:
            pts = su.mask_points(pc, ins["polygon"])
            pose = su.estimate_pose(pts) if pts is not None else None
            ins["pos"] = None if pose is None else np.array(pose["center"])
            if pose is not None:
                dets.append({"cls": ins["cls"], "conf": ins["conf"], "pose": pose, "_ins": ins})
        now = self.clock()
        tracks = self.tracker.update(dets, now, self.frame_index)
        self.grid.update(tracks)
        # status statis/dinamis dari tracker dipakai untuk mewarnai overlay
        by_cls = {}
        for t in tracks:
            by_cls.setdefault(t["cls"], []).append(t)
        for ins in instances:
            if ins["pos"] is None:
                continue
            c = by_cls.get(ins["cls"], [])
            if c:
                ins["state"] = min(c, key=lambda t: np.linalg.norm(t["pos"] - ins["pos"]))["state"]
        t3 = time.perf_counter()

        payload = su.build_payload(tracks, self.frame_index, now, self.grid.meta())
        res = {"frame": frame, "instances": instances, "tracks": tracks, "payload": payload,
               "events": list(self.tracker.events), "frame_index": self.frame_index,
               "t_grab_ms": (t1 - t0) * 1e3, "t_infer_ms": (t2 - t1) * 1e3,
               "t_3d_ms": (t3 - t2) * 1e3, "t_total_ms": (t3 - t0) * 1e3}
        self.frame_index += 1
        return res

    def close(self):
        if hasattr(self.source, "close"):
            self.source.close()


# ----------------------------------------------------------------------
# Perekam bukti (satu folder per sesi)
# ----------------------------------------------------------------------
class Recorder:
    """Menyimpan bukti progres: gambar deteksi, JSON Unified Map, peta hunian, log per frame,
    daftar peristiwa, dan ringkasan FPS/latensi. Folder: <root>/sesi_YYYYmmdd_HHMMSS/"""

    def __init__(self, root="~/ros2_ws/bukti", every=10, note=""):
        self.dir = os.path.join(os.path.expanduser(root), "sesi_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.every = every
        self.note = " ".join(str(note).split())
        self.t_start = time.time()
        self._csv_f = open(os.path.join(self.dir, "log_frame.csv"), "w", newline="")
        self._csv = csv.writer(self._csv_f)
        self._csv.writerow(["frame", "waktu", "fps", "t_grab_ms", "t_infer_ms", "t_3d_ms",
                            "t_total_ms", "n_deteksi", "n_objek_terkonfirmasi", "n_statis", "n_dinamis"])
        self._ev_f = open(os.path.join(self.dir, "peristiwa.jsonl"), "w")
        self.rows, self.n_events, self.classes = [], 0, set()
        with open(os.path.join(self.dir, "catatan.txt"), "w") as f:
            f.write(f"Mulai: {time.strftime('%Y-%m-%d %H:%M:%S')}\n{note}\n")

    def record(self, res, fps, grid, overlay):
        idx, tracks = res["frame_index"], res["tracks"]
        n_s = sum(1 for t in tracks if t["state"] == "statis")
        row = [idx, round(time.time() - self.t_start, 3), round(fps, 2), round(res["t_grab_ms"], 1),
               round(res["t_infer_ms"], 1), round(res["t_3d_ms"], 1), round(res["t_total_ms"], 1),
               len(res["instances"]), len(tracks), n_s, len(tracks) - n_s]
        self._csv.writerow(row)
        self.rows.append(row)
        for e in res["events"]:
            self._ev_f.write(json.dumps(e, ensure_ascii=False) + "\n")
            self.n_events += 1
        self.classes |= {t["cls"] for t in tracks}
        if idx % self.every == 0:
            n = f"{idx:06d}"
            if overlay is not None:
                cv2.imwrite(os.path.join(self.dir, f"deteksi_{n}.jpg"), overlay)
            cv2.imwrite(os.path.join(self.dir, f"peta_hunian_{n}.png"),
                        su.render_topdown(grid.states(), grid.meta(), tracks))
            with open(os.path.join(self.dir, f"unified_map_{n}.json"), "w") as f:
                json.dump(res["payload"], f, indent=2, ensure_ascii=False)

    def close(self):
        self._csv_f.close()
        self._ev_f.close()
        if not self.rows:
            return
        a = np.array(self.rows, dtype=float)
        lines = [
            f"Durasi sesi        : {a[-1, 1]:.1f} detik, {len(a)} frame",
            f"FPS rata-rata      : {len(a) / max(a[-1, 1], 1e-6):.1f}  (frame diproses / durasi)",
            f"FPS median         : {np.median(a[:, 2]):.1f}",
            f"Latensi total/frame: median {np.median(a[:, 6]):.1f} ms | p95 {np.percentile(a[:, 6], 95):.1f} ms",
            f"  - ambil frame ZED: median {np.median(a[:, 3]):.1f} ms",
            f"  - inferensi seg  : median {np.median(a[:, 4]):.1f} ms",
            f"  - 3D+pose+tracker: median {np.median(a[:, 5]):.1f} ms",
            f"Objek terkonfirmasi: rata-rata {a[:, 8].mean():.1f} per frame",
            f"Peristiwa tercatat : {self.n_events} (objek_baru, berpindah, diam_kembali, objek_hilang)",
            f"Kelas yang terlihat: {', '.join(sorted(self.classes)) or '-'}",
        ]
        with open(os.path.join(self.dir, "ringkasan.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("Bukti tersimpan di:", self.dir)
        self._append_log(a)

    def _append_log(self, a):
        """Tambahkan SATU baris ke <root>/log_percobaan.csv (otomatis tiap sesi selesai).
        File ini dibaca rekap_ke_xlsx.py untuk mengisi sheet 'Uji Kecepatan' di spreadsheet."""
        path = os.path.join(os.path.dirname(self.dir), "log_percobaan.csv")
        new = not os.path.exists(path)
        mulai = time.localtime(self.t_start)
        row = [time.strftime("%Y-%m-%d", mulai), time.strftime("%H:%M:%S", mulai), os.path.basename(self.dir),
               round(float(a[-1, 1]), 1), len(a), round(len(a) / max(float(a[-1, 1]), 1e-6), 1),
               round(float(np.median(a[:, 2])), 1), round(float(np.median(a[:, 6])), 1),
               round(float(np.percentile(a[:, 6], 95)), 1), round(float(np.median(a[:, 3])), 1),
               round(float(np.median(a[:, 4])), 1), round(float(np.median(a[:, 5])), 1),
               round(float(a[:, 8].mean()), 1), self.n_events, ", ".join(sorted(self.classes)), self.note]
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["tanggal", "jam_mulai", "folder", "durasi_dtk", "frame", "fps_rata2", "fps_median",
                            "lat_median_ms", "lat_p95_ms", "grab_ms", "infer_ms", "hitung3d_ms", "objek_rata2",
                            "peristiwa", "kelas", "catatan"])
            w.writerow(row)
