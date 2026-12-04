"""
semantic_utils.py
Inti Unified Map (numpy + OpenCV saja, TANPA ZED / ROS / YOLO sehingga bisa diuji di mana saja):
  - mask_points   : ambil titik 3D hanya dari dalam siluet (mask) objek
  - estimate_pose : posisi, yaw (PCA) dan dimensi objek          (proposal 3.10.4)
  - ObjectTracker : pelacakan + status statis/dinamis + peristiwa (proposal 3.11)
  - OccupancyGrid : peta hunian 2D pandangan atas, log-odds       (proposal 3.12)
  - build_payload : keluaran Unified Map                          (proposal 3.14, Tabel 3.8)

Kerangka koordinat (sementara, BELUM global): kamera ZED, COORDINATE_SYSTEM.IMAGE, meter
    x = kanan, y = bawah, z = depan.
yaw = sudut sumbu utama objek pada bidang x-z, diukur dari +x menuju +z, berperiode 180 derajat.
"""

import math
import numpy as np
import cv2


# ======================================================================
# 1. Titik 3D dari dalam mask
# ======================================================================
def mask_points(pc, polygon, erode_px=3, max_points=3000, zmin=0.2, zmax=5.0,
                z_band=0.8, min_points=30):
    """pc: array (H, W, >=3) point cloud (x, y, z) per piksel.
    polygon: (N, 2) koordinat piksel kontur mask pada gambar penuh.
    Mengembalikan (N, 3) titik valid di dalam mask, atau None kalau tidak cukup."""
    h, w = pc.shape[:2]
    poly = np.round(np.asarray(polygon, dtype=float)).astype(np.int32)
    if poly.ndim != 2 or len(poly) < 3:
        return None
    x1, y1 = poly.min(axis=0)
    x2, y2 = poly.max(axis=0)
    x1, y1 = max(0, int(x1) - 1), max(0, int(y1) - 1)
    x2, y2 = min(w, int(x2) + 2), min(h, int(y2) + 2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    m = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.fillPoly(m, [poly - np.array([x1, y1], dtype=np.int32)], 1)
    if erode_px > 0:                                   # kikis tepi: titik tepi sering "bocor" ke latar
        er = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
        if int(er.sum()) >= 50:
            m = er
    patch = pc[y1:y2, x1:x2, :3][m.astype(bool)]
    if len(patch) == 0:
        return None
    patch = patch[:: max(1, len(patch) // max_points)]
    ok = np.isfinite(patch).all(axis=1) & (patch[:, 2] >= zmin) & (patch[:, 2] <= zmax)
    patch = patch[ok]
    if len(patch) < min_points:
        return None
    z_med = np.median(patch[:, 2])
    patch = patch[np.abs(patch[:, 2] - z_med) <= z_band]   # buang sisa titik latar yang jauh
    return patch if len(patch) >= min_points else None


# ======================================================================
# 2. Estimasi pose objek (posisi, yaw, dimensi)
# ======================================================================
def estimate_pose(pts):
    """pts: (N, 3) titik [x, y, z]. yaw = 0.5 * atan2(2*Cxz, Cxx - Czz)  (persamaan 3.10)."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 30:
        return None
    med = np.median(pts, axis=0)
    mad = np.median(np.abs(pts - med), axis=0) * 1.4826
    lim = 3.0 * np.maximum(mad, 0.03)
    p = pts[(np.abs(pts - med) <= lim).all(axis=1)]          # saring pencilan
    if len(p) < 30:
        return None
    xz = p[:, [0, 2]]
    mean = xz.mean(axis=0)
    cov = np.cov((xz - mean).T)
    theta = 0.5 * math.atan2(2.0 * cov[0, 1], cov[0, 0] - cov[1, 1])
    a = np.array([math.cos(theta), math.sin(theta)])
    b = np.array([-math.sin(theta), math.cos(theta)])
    u, v = (xz - mean) @ a, (xz - mean) @ b
    u_lo, u_hi = np.percentile(u, [2, 98])
    v_lo, v_hi = np.percentile(v, [2, 98])
    length, width = float(u_hi - u_lo), float(v_hi - v_lo)
    c_xz = mean + 0.5 * (u_lo + u_hi) * a + 0.5 * (v_lo + v_hi) * b
    y_lo, y_hi = np.percentile(p[:, 1], [2, 98])
    elong = max(length, width) / max(min(length, width), 1e-3)
    return {"center": (float(c_xz[0]), float(0.5 * (y_lo + y_hi)), float(c_xz[1])),
            "yaw": theta % math.pi, "l": length, "w": width, "h": float(y_hi - y_lo),
            "yaw_ok": bool(elong >= 1.3),       # bentuk hampir persegi -> arah tidak bermakna
            "n": int(len(p))}


def smooth_yaw(prev, new, alpha):
    """Penghalusan sudut berperiode pi (lewat sudut ganda supaya 179 deg dan 1 deg tidak dirata-rata jadi 90)."""
    pv = np.array([math.cos(2 * prev), math.sin(2 * prev)])
    nv = np.array([math.cos(2 * new), math.sin(2 * new)])
    m = alpha * nv + (1 - alpha) * pv
    return (0.5 * math.atan2(m[1], m[0])) % math.pi


# ======================================================================
# 3. Pelacakan + klasifikasi statis/dinamis
# ======================================================================
class ObjectTracker:
    def __init__(self, static_classes, gating=0.5, alpha=0.3, move_thr=0.15, move_window=10,
                 move_frames=3, stable_frames=15, confirm_hits=3,
                 static_timeout=20.0, dynamic_timeout=5.0, persist_classes=None):
        """move_thr: perpindahan (m) dalam move_window frame terakhir yang dianggap 'bergerak'.
        Batas waktu hilang ditentukan jenis kelas: kelas statis 20 dtk, kelas lain 5 dtk."""
        self.static_classes = set(static_classes)
        # kelas yang lama bertahan di peta walau sesaat tak terlihat (mis. kursi: dinamis tapi besar & jarang hilang)
        self.persist_classes = set(persist_classes) if persist_classes is not None else set(static_classes)
        self.gating, self.alpha = gating, alpha
        self.move_thr, self.move_window = move_thr, move_window
        self.move_frames, self.stable_frames = move_frames, stable_frames
        self.confirm_hits = confirm_hits
        self.static_timeout, self.dynamic_timeout = static_timeout, dynamic_timeout
        self.tracks, self.events = {}, []
        self._uid, self._next_id = 0, 1

    def _event(self, jenis, t, now):
        x, y, z = (round(float(v), 3) for v in t["pos"])
        return {"waktu": round(now, 3), "peristiwa": jenis, "id": t["id"], "class": t["cls"],
                "state": t["state"], "position": [x, y, z]}

    def _new(self, det, now, fi):
        p = det["pose"]
        pos = np.array(p["center"], dtype=float)
        self._uid += 1
        self.tracks[self._uid] = {
            "uid": self._uid, "id": None, "confirmed": False, "hits": 1,
            "cls": det["cls"], "conf": det["conf"], "pos": pos, "hist": [pos.copy()],
            "yaw": p["yaw"], "yaw_ok": p["yaw_ok"],
            "dims": np.array([p["l"], p["w"], p["h"]], dtype=float),
            "state": "statis" if det["cls"] in self.static_classes else "dinamis",
            "moving": False, "move_count": 0, "stable_count": 0, "visible": True, "last_seen": now, "last_frame": fi}
        return self._uid

    def _update(self, t, det, now, fi):
        p, a = det["pose"], self.alpha
        t["pos"] = a * np.array(p["center"], dtype=float) + (1 - a) * t["pos"]
        if p["yaw_ok"]:
            t["yaw"] = smooth_yaw(t["yaw"], p["yaw"], a)
        t["yaw_ok"] = p["yaw_ok"]
        t["dims"] = a * np.array([p["l"], p["w"], p["h"]], dtype=float) + (1 - a) * t["dims"]
        t["conf"], t["hits"], t["visible"] = det["conf"], t["hits"] + 1, True
        t["last_seen"], t["last_frame"] = now, fi
        if not t["confirmed"] and t["hits"] >= self.confirm_hits:
            t["confirmed"], t["id"] = True, self._next_id
            self._next_id += 1
            self.events.append(self._event("objek_baru", t, now))
        # Gerak = perpindahan posisi (sudah dihaluskan) dibanding move_window frame yang lalu
        t["hist"].append(t["pos"].copy())
        if len(t["hist"]) > self.move_window + 1:
            t["hist"].pop(0)
        moved = (len(t["hist"]) > self.move_window and
                 float(np.linalg.norm(t["pos"] - t["hist"][0])) > self.move_thr)
        # JENIS (state) ditentukan kelas: perabot = statis, benda bergerak (botol, orang, ...) = dinamis.
        # Perabot yang dipindah sementara menjadi dinamis; 'moving' = sedang bergerak saat ini.
        is_static_cls = t["cls"] in self.static_classes
        if moved:
            t["move_count"] += 1
            t["stable_count"] = 0
            if t["move_count"] >= self.move_frames and not t["moving"]:
                t["moving"] = True
                if is_static_cls:
                    t["state"] = "dinamis"
                if t["confirmed"]:
                    self.events.append(self._event("berpindah", t, now))
        else:
            t["stable_count"] += 1
            t["move_count"] = 0
            if t["stable_count"] >= self.stable_frames and t["moving"]:
                t["moving"] = False
                if is_static_cls:
                    t["state"] = "statis"
                if t["confirmed"]:
                    self.events.append(self._event("diam_kembali", t, now))

    def update(self, detections, now, frame_index):
        """detections: list {cls, conf, pose}. Satu track hanya boleh dipakai satu deteksi per frame."""
        self.events = []
        matched = set()
        for det in sorted(detections, key=lambda d: -d["conf"]):
            c = np.array(det["pose"]["center"], dtype=float)
            best, best_d = None, self.gating
            for uid, t in self.tracks.items():
                if uid in matched or t["cls"] != det["cls"]:
                    continue
                d = float(np.linalg.norm(c - t["pos"]))
                if d < best_d:
                    best, best_d = uid, d
            if best is None:
                best = self._new(det, now, frame_index)
            else:
                self._update(self.tracks[best], det, now, frame_index)
            matched.add(best)
        for uid in list(self.tracks):
            if uid in matched:
                continue
            t = self.tracks[uid]
            t["visible"] = False
            if not t["confirmed"]:
                del self.tracks[uid]                 # deteksi sesaat yang belum terkonfirmasi dibuang
                continue
            timeout = self.static_timeout if t["cls"] in self.persist_classes else self.dynamic_timeout
            if now - t["last_seen"] > timeout:       # objek pindah / hilang dari peta
                self.events.append(self._event("objek_hilang", t, now))
                del self.tracks[uid]
        return self.confirmed()

    def confirmed(self):
        return sorted((t for t in self.tracks.values() if t["confirmed"]), key=lambda t: t["id"])


# ======================================================================
# 4. Occupancy grid (pandangan atas, log-odds)
# ======================================================================
class OccupancyGrid:
    """kolom = x (kiri-kanan), baris = z (baris 0 = paling dekat kamera).
    Kode: 0 tidak diketahui, 1 bebas, 2 terisi statis, 3 terisi dinamis."""

    def __init__(self, res=0.05, x_range=(-3.5, 3.5), z_range=(0.0, 5.0), hfov_deg=100.0,
                 ray_step_deg=0.4, free_range=4.5, l_occ=0.85, l_free=-0.4, l_clip=4.0, thr=0.5):
        self.res, self.x0, self.z0 = res, x_range[0], z_range[0]
        self.W = int(round((x_range[1] - x_range[0]) / res))
        self.H = int(round((z_range[1] - z_range[0]) / res))
        self.l_occ, self.l_free, self.l_clip, self.thr = l_occ, l_free, l_clip, thr
        self.L = np.zeros((self.H, self.W), np.float32)
        self.seen = np.zeros((self.H, self.W), bool)
        self.kind = np.zeros((self.H, self.W), np.uint8)
        self._rays = self._build_rays(hfov_deg, ray_step_deg, free_range)

    def _build_rays(self, hfov, step, free_range):
        rays, r = [], np.arange(0.1, free_range, self.res * 0.9)
        for ang in np.arange(-hfov / 2, hfov / 2 + 1e-6, step):
            phi = math.radians(ang)
            ix = np.floor((r * math.sin(phi) - self.x0) / self.res).astype(int)
            iz = np.floor((r * math.cos(phi) - self.z0) / self.res).astype(int)
            ok = (ix >= 0) & (ix < self.W) & (iz >= 0) & (iz < self.H)
            ix, iz = ix[ok], iz[ok]
            if len(ix) == 0:
                continue
            code = iz * self.W + ix
            keep = np.concatenate(([True], code[1:] != code[:-1]))
            rays.append((iz[keep], ix[keep]))
        return rays

    def _rasterize(self, cx, cz, yaw, l, w):
        r = 0.5 * math.hypot(l, w)
        ix0 = max(0, int(math.floor((cx - r - self.x0) / self.res)))
        ix1 = min(self.W - 1, int(math.floor((cx + r - self.x0) / self.res)))
        iz0 = max(0, int(math.floor((cz - r - self.z0) / self.res)))
        iz1 = min(self.H - 1, int(math.floor((cz + r - self.z0) / self.res)))
        if ix1 < ix0 or iz1 < iz0:
            return None
        xs = self.x0 + (np.arange(ix0, ix1 + 1) + 0.5) * self.res
        zs = self.z0 + (np.arange(iz0, iz1 + 1) + 0.5) * self.res
        X, Z = np.meshgrid(xs, zs)
        dx, dz = X - cx, Z - cz
        c, s = math.cos(yaw), math.sin(yaw)
        u, v = dx * c + dz * s, -dx * s + dz * c
        return iz0, ix0, (np.abs(u) <= l / 2) & (np.abs(v) <= w / 2)

    def update(self, tracks):
        occ_now = np.zeros((self.H, self.W), bool)     # footprint semua objek (terlihat / tertutup)
        vis_occ = np.zeros_like(occ_now)               # footprint objek yang sedang terlihat
        kind_now = np.zeros((self.H, self.W), np.uint8)
        # statis digambar lebih dulu, dinamis terakhir: benda di atas perabot (botol di meja) tetap tampak dinamis
        for t in sorted(tracks, key=lambda t: t["state"] != "statis"):
            x, _, z = t["pos"]
            l, w = max(float(t["dims"][0]), 2 * self.res), max(float(t["dims"][1]), 2 * self.res)
            r = self._rasterize(float(x), float(z), float(t["yaw"]), l, w)
            if r is None:
                continue
            iz0, ix0, m = r
            sl = (slice(iz0, iz0 + m.shape[0]), slice(ix0, ix0 + m.shape[1]))
            occ_now[sl] |= m
            if t["visible"]:
                vis_occ[sl] |= m
                kind_now[sl][m] = 1 if t["state"] == "statis" else 2
        free = np.zeros_like(occ_now)                  # sel di depan objek pada sinar pandang = bebas
        for iz, ix in self._rays:
            hit = occ_now[iz, ix]
            if hit.any():
                free[iz[:int(hit.argmax())], ix[:int(hit.argmax())]] = True
            else:
                free[iz, ix] = True
        upd_free = free & ~occ_now
        self.L[upd_free] += self.l_free
        self.L[vis_occ] += self.l_occ
        np.clip(self.L, -self.l_clip, self.l_clip, out=self.L)
        self.seen |= upd_free | vis_occ
        self.kind[vis_occ] = kind_now[vis_occ]
        self.kind[self.L < self.thr] = 0

    def states(self):
        s = np.zeros(self.L.shape, np.uint8)
        s[self.seen & (self.L <= -self.thr)] = 1
        occ = self.L >= self.thr
        s[occ & (self.kind != 2)] = 2
        s[occ & (self.kind == 2)] = 3
        return s

    def meta(self):
        return {"resolution": self.res, "origin": [self.x0, self.z0],
                "width": self.W, "height": self.H, "frame": "camera"}

    def to_message(self):
        d = self.meta()
        d["kode"] = "0=tidak diketahui,1=bebas,2=terisi statis,3=terisi dinamis; baris 0 = z terdekat"
        d["data"] = "".join(map(str, self.states().ravel().tolist()))
        return d


def decode_grid(msg):
    """Kebalikan OccupancyGrid.to_message -> (states HxW uint8, meta)."""
    s = np.frombuffer(msg["data"].encode(), dtype=np.uint8) - 48
    return s.reshape(msg["height"], msg["width"]), msg


def render_topdown(states, meta, tracks=None, px_per_cell=4):
    """Gambar peta hunian pandangan atas (kamera di tengah-bawah)."""
    H, W = states.shape
    pal = np.array([[236, 236, 236], [222, 245, 222], [200, 120, 0], [0, 0, 255]], np.uint8)
    img = pal[states][::-1]                                   # baris 0 (dekat kamera) di bawah
    img = cv2.resize(img, (W * px_per_cell, H * px_per_cell), interpolation=cv2.INTER_NEAREST)
    res, x0, z0 = meta["resolution"], meta["origin"][0], meta["origin"][1]

    def to_px(x, z):
        return int((x - x0) / res * px_per_cell), int(img.shape[0] - (z - z0) / res * px_per_cell)

    cam = to_px(0.0, 0.0)
    cv2.circle(img, cam, 6, (0, 0, 0), -1)
    for z in range(1, int(H * res) + 1):
        p = to_px(x0, z)
        cv2.line(img, (0, p[1]), (img.shape[1], p[1]), (190, 190, 190), 1)
        cv2.putText(img, f"{z}m", (4, p[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)
    for t in tracks or []:
        x, _, z = t["pos"]
        l, w, yaw = float(t["dims"][0]), float(t["dims"][1]), float(t["yaw"])
        c, s = math.cos(yaw), math.sin(yaw)
        corners = []
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            u, v = su * l / 2, sv * w / 2
            corners.append(to_px(x + u * c - v * s, z + u * s + v * c))
        col = (200, 120, 0) if t["state"] == "statis" else (0, 0, 255)
        cv2.polylines(img, [np.array(corners, np.int32)], True, col, 2, cv2.LINE_AA)
        px = to_px(x, z)
        cv2.putText(img, f'{t["id"]}:{t["cls"]}', (px[0] + 6, px[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return img


# ======================================================================
# 5. Keluaran Unified Map (Tabel 3.8)
# ======================================================================
def build_payload(tracks, frame_index, now, grid_meta, frame="camera"):
    objs = []
    for t in tracks:
        x, y, z = (float(v) for v in t["pos"])
        l, w, h = (float(v) for v in t["dims"])
        objs.append({
            "id": int(t["id"]), "class": t["cls"], "confidence": round(float(t["conf"]), 3),
            "position": {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)},
            "yaw": round(float(t["yaw"]), 3), "yaw_reliable": bool(t["yaw_ok"]),
            "dimensions": {"l": round(l, 3), "w": round(w, 3), "h": round(h, 3)},
            "state": t["state"], "type": t["state"], "moving": bool(t["moving"]),     # 'type' = nama lama dari kesepakatan awal dengan Pertiwi
            "zone": None,                                # diisi setelah denah kamar final
            "visible": bool(t["visible"]), "last_seen": round(float(t["last_seen"]), 3)})
    return {"timestamp": round(float(now), 3), "frame_id": frame, "frame_index": int(frame_index),
            "objects": objs, "occupancy_grid": grid_meta}


# ======================================================================
# 6. Jarak titik 3D ke objek (untuk HOI: ujung jari -> tepi objek)
# ======================================================================
def point_to_box_distance(point, pos, dims, yaw):
    """Jarak (meter) dari satu titik 3D ke permukaan kotak berorientasi sebuah objek; 0 bila di dalam.
    point, pos: (x, y, z) sistem IMAGE (x kanan, y bawah, z depan); dims = (l, w, h);
    yaw (radian) memutar kotak di bidang x-z. PERKIRAAN: kotak dibangun dari sisi objek yang
    terlihat kamera, jadi sisi belakang objek bisa kurang akurat (kedalaman diremehkan)."""
    px, py, pz = (float(v) for v in point)
    cx, cy, cz = (float(v) for v in pos)
    l, w, h = (float(v) for v in dims)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    dx, dz = px - cx, pz - cz
    u, v = dx * c + dz * s, -dx * s + dz * c
    ou = max(abs(u) - l / 2, 0.0)
    ov = max(abs(v) - w / 2, 0.0)
    oy = max(abs(py - cy) - h / 2, 0.0)
    return math.sqrt(ou * ou + ov * ov + oy * oy)


def distances_to_objects(point, objects):
    """objects = isi 'objects' dari pesan /unified_map. -> list {id, class, jarak_m} terurut terdekat."""
    out = []
    for o in objects:
        p, d = o["position"], o["dimensions"]
        out.append({"id": o["id"], "class": o["class"],
                    "jarak_m": round(point_to_box_distance(point, (p["x"], p["y"], p["z"]),
                                                           (d["l"], d["w"], d["h"]), o["yaw"]), 3)})
    return sorted(out, key=lambda r: r["jarak_m"])
