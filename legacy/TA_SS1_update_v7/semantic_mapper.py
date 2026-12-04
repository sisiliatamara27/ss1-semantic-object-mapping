"""
semantic_mapper.py  --  Pemakaian Subsistem 1 (Tamara) DARI DALAM program lain.
Dipakai oleh pemilik kamera ZED (Tiwi): kamera dibuka SATU kali di programnya, lalu gambar + titik 3D
dioper ke sini. Pemrosesan berjalan di thread sendiri dan hanya mengambil frame terbaru, jadi
loop kamera/body tracking Tiwi tidak melambat.

Contoh (di program Tiwi):

    from unified_map_publisher.semantic_mapper import SemanticMapper
    from unified_map_publisher.semantic_utils import distances_to_objects

    mapper = SemanticMapper("/home/labros/yolov8n-seg.engine")   # BUAT SEBELUM membuka kamera
    mapper.attach_ros(node)            # node = rclpy Node milik Tiwi; menerbitkan /unified_map dan /occupancy_map
    ... buka kamera ZED (HD720@30, METER, COORDINATE_SYSTEM.IMAGE) ...
    while True:
        zed.grab(rt)
        ... body tracking, HOI, dst ...
        if mapper.wants_frame():                                  # hanya saat pengolah sedang menganggur
            zed.retrieve_image(img, sl.VIEW.LEFT)
            zed.retrieve_measure(xyz, sl.MEASURE.XYZ)
            mapper.submit(img.get_data(), xyz.get_data())         # tidak menunggu; langsung kembali
        payload = mapper.latest()                                 # dict terbaru (atau None)
        if payload:
            dekat = distances_to_objects(titik_ujung_jari_xyz, payload["objects"])   # jarak ke tepi objek (m)
    mapper.close()
"""
import json
import threading
import time

import numpy as np
import cv2

try:
    from unified_map_publisher import seg_pipeline as sp
except ImportError:
    import seg_pipeline as sp


class _NoSource:
    def read(self):
        return None


class SemanticMapper:
    def __init__(self, engine=None, conf=0.3, imgsz=640, static_classes=None, allowed=None,
                 publish_hz=10.0, occ_hz=2.0, model=None):
        # model=... hanya untuk pengujian (model palsu); pemakaian biasa cukup engine=...
        if model is None:
            allowed = set(allowed) if allowed else set(sp.DEFAULT_ALLOWED)
            model = sp.YoloSegModel(engine, conf=conf, imgsz=imgsz, allowed=allowed,
                                    class_conf=sp.DEFAULT_CLASS_CONF)
        self.pipe = sp.SegPipeline(_NoSource(), model, static_classes=static_classes)
        self._lock = threading.Lock()
        self._pending = None
        self._busy = False
        self._latest = None
        self._latest_occ = None
        self._wake = threading.Event()
        self._stop = False
        self._pub = None
        self._pub_dt, self._occ_dt = 1.0 / publish_hz, 1.0 / occ_hz
        self._last_pub = self._last_occ = 0.0
        self.n_processed = 0
        self.last_ms = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True, name="semantic_mapper")
        self._thread.start()

    # ------------------------------------------------------------ untuk pemilik kamera
    def wants_frame(self):
        """True bila pengolah menganggur: baru saat itu retrieve gambar/titik 3D dan panggil submit()."""
        with self._lock:
            return (not self._busy) and self._pending is None

    def submit(self, frame, pc):
        """Titipkan satu pasang (gambar BGR atau BGRA, titik XYZ (H,W,4) atau (H,W,3)). Tidak menunggu.
        Data DISALIN, jadi buffer ZED boleh langsung dipakai ulang. Mengembalikan False bila ditolak (sedang sibuk)."""
        with self._lock:
            if self._busy or self._pending is not None:
                return False
        f = np.array(frame, copy=True)
        if f.ndim == 3 and f.shape[2] == 4:
            f = cv2.cvtColor(f, cv2.COLOR_BGRA2BGR)
        p = np.array(pc, copy=True)
        with self._lock:
            self._pending = (f, p)
        self._wake.set()
        return True

    def latest(self):
        """Dict Unified Map terbaru (sama dengan isi /unified_map) atau None bila belum ada."""
        with self._lock:
            return self._latest

    def latest_occupancy(self):
        with self._lock:
            return self._latest_occ

    def attach_ros(self, node):
        """Terbitkan hasil lewat node ROS 2 milik pemanggil: /unified_map (<=publish_hz) dan /occupancy_map (~2 Hz)."""
        from std_msgs.msg import String
        self._pub = (String, node.create_publisher(String, "unified_map", 10),
                     node.create_publisher(String, "occupancy_map", 10))

    def close(self):
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=3.0)

    # ------------------------------------------------------------ internal
    def _run(self):
        while not self._stop:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            with self._lock:
                job, self._pending = self._pending, None
                if job is not None:
                    self._busy = True
            if job is None:
                continue
            try:
                t0 = time.perf_counter()
                res = self.pipe.process(*job)
                payload = res["payload"]
                occ = self.pipe.grid.to_message()
                with self._lock:
                    self._latest, self._latest_occ = payload, occ
                self.n_processed += 1
                self.last_ms = (time.perf_counter() - t0) * 1e3
                self._publish(payload, occ)
            except Exception as e:                           # jangan sampai thread mati diam-diam
                print("SemanticMapper: kesalahan pengolahan:", repr(e))
            finally:
                with self._lock:
                    self._busy = False

    def _publish(self, payload, occ):
        if self._pub is None:
            return
        String, p_map, p_occ = self._pub
        now = time.time()
        if now - self._last_pub >= self._pub_dt:
            p_map.publish(String(data=json.dumps(payload)))
            self._last_pub = now
        if now - self._last_occ >= self._occ_dt:
            p_occ.publish(String(data=json.dumps(occ)))
            self._last_occ = now
