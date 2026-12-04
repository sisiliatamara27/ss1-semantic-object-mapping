#!/usr/bin/env python3
"""Peta semantik LANGSUNG (permintaan dosen): kamera ZED -> deteksi objek (YOLO-seg) -> posisi ruangan -> pelacak objek -> peta di layar.
Tujuan: melihat apakah objek ikut BERPINDAH saat benda dipindah. Peta memakai pelacak (bukan akumulasi semua frame), jadi benda yang pindah
tidak meninggalkan "hantu" selamanya.

  source ~/ta/venv_gpu/bin/activate
  python ~/ta/scripts/peta_live.py --sumber kamera --tampil --durasi 150            # langsung di monitor
  python ~/ta/scripts/peta_live.py --sumber svo --svo <file.svo2> --durasi 15       # uji dari rekaman (tanpa monitor)

Keluaran: ~/ta/rekam_peta_live/<waktu>/  rekam.svo2 (bahan mentah), video_komposit.mp4, snap_*.png, kejadian.csv, jejak_objek.csv, peta_terakhir.json, ringkasan.md.
Aturan pelacak (dicatat apa adanya di ringkasan): asosiasi kelas sama <= 0,30 m; objek 'ada' setelah 4 deteksi; 'hilang' bila tidak terlihat 4 dtk
(furnitur 20 dtk); PINDAH bila posisi bergeser > 0,15 m lalu diam 1,5 dtk, atau objek hilang di A dan muncul di B (kelas sama) dalam 12 dtk.
Kalibrasi pose = U2 (kamera tidak boleh bergeser dari rekaman U2; dicek dengan ORB di awal).
"""
import os, sys, json, time, math, csv, argparse, datetime
sys.path.insert(0, '/home/labros/ta/scripts')
import numpy as np, cv2

TA = '/home/labros/ta'
ap = argparse.ArgumentParser()
ap.add_argument('--sumber', default='kamera', choices=['kamera', 'svo', 'topik']); ap.add_argument('--topik-img', default='/zed/left/image'); ap.add_argument('--topik-depth', default='/zed/depth'); ap.add_argument('--topik-info', default='/zed/camera_info'); ap.add_argument('--topik-diam', type=float, default=60.0, help='dtk tanpa frame sebelum berhenti'); ap.add_argument('--svo', default='')
ap.add_argument('--durasi', type=float, default=150); ap.add_argument('--tampil', action='store_true'); ap.add_argument('--rekam-svo', action='store_true')
ap.add_argument('--kal', default=f'{TA}/ukur_20261130/sesi/U2_terang_kalibrasi.json'); ap.add_argument('--bobot', default=f'{TA}/runs/T1T2_seg25_B/weights/best.pt')
ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--baseline', type=float, default=8.0); ap.add_argument('--fps-kamera', type=int, default=15)
ap.add_argument('--orang-bobot', default=f'{TA}/yolov8n-seg.pt'); ap.add_argument('--tunggu-enter', action='store_true', help='kamera BARU dinyalakan setelah ENTER di jendela SIAP'); ap.add_argument('--orang-di-peta', action='store_true'); ap.add_argument('--tanpa-ros', action='store_true'); ap.add_argument('--topik-skenario-saja', action='store_true', help='/unified_map hanya 4 kelas skenario (bawaan: SEMUA kelas yang terdeteksi di dalam ruang)'); ap.add_argument('--tampil-semua', action='store_true', help='tampilkan juga kelas di luar skenario'); ap.add_argument('--sim-luar', default='', help='uji: t0,x,y[,t1] meja dekat (x,y) keluar ruang'); ap.add_argument('--sim-sembunyi', default='', help='uji: t0,x,y[,t1] meja dekat (x,y) tidak terlihat'); ap.add_argument('--salto', type=int, default=1, help='svo: proses 1 dari N frame'); ap.add_argument('--bag', action='store_true', help='rekam topik ROS ke rosbag2'); ap.add_argument('--tanpa-preview', action='store_true'); ap.add_argument('--keluar', default=''); a = ap.parse_args()

import torch
import peta_v2_proses as vp
import peta_v2_analisis as va
from ultralytics import YOLO
import pyzed.sl as sl
from PIL import Image, ImageDraw, ImageFont
_FP = next((f for f in ['/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'] if os.path.exists(f)), None); _FC = {}
def _font(px):
    if px not in _FC: _FC[px] = ImageFont.truetype(_FP, px) if _FP else ImageFont.load_default()
    return _FC[px]
def _tw(txt, px): b = _font(px).getbbox(txt); return b[2] - b[0], b[3] - b[1]

PAL = json.load(open(f'{TA}/gambar_peta_rapi/palet_kelas25.json')); hexbgr = lambda h: (int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16))
WARNA = {k: hexbgr(v) for k, v in PAL.items()}
STAT = {'table', 'bed', 'dish_rack', 'water_gallon'}; LX, LY = 5.4, 3.6
R_ASOC, N_KONF, T_HILANG, T_HILANG_STAT, T_PASANG, GESER_MIN, T_DIAM = 0.30, 5, 8.0, 20.0, 12.0, 0.25, 3.0
LW_KURSI = 0.42

# ------------------------------------------------------------------ keluaran
out = a.keluar or f'{TA}/rekam_peta_live/skenario_{datetime.datetime.now():%Y%m%d_%H%M%S}'; os.makedirs(out, exist_ok=False)
kal = json.load(open(a.kal)); R = np.array(kal['R']); T = np.array(kal['t']); ARAH = R @ np.array([0, 0, 1.0])
f_kej = open(f'{out}/kejadian.csv', 'w', newline=''); w_kej = csv.writer(f_kej); w_kej.writerow(['t_s', 'event', 'class', 'from_x', 'from_y', 'to_x', 'to_y', 'distance_m', 'object_id', 'name'])
f_ora = open(f'{out}/posisi_orang.csv', 'w', newline=''); w_ora = csv.writer(f_ora); w_ora.writerow(['t_s', 'x', 'y', 'score'])
f_ms = open(f'{out}/ms_per_frame.csv', 'w', newline=''); w_ms = csv.writer(f_ms); w_ms.writerow(['frame', 't_s', 'ms_total_iteration', 'ms_grab_frame', 'ms_detection', 'ms_tracker', 'ms_draw_record_show', 'map_objects', 'persons_detected', 'ms_pointcloud_render', 'ms_ros_publish', 'cloud_points'])
MS_LAST = MS_AVG = MS_MAX = 0.0; MS_LIST = []
f_jej = open(f'{out}/jejak_objek.csv', 'w', newline=''); w_jej = csv.writer(f_jej); w_jej.writerow(['t_s', 'object_id', 'class', 'status', 'x', 'y', 'score', 'name'])

# ------------------------------------------------------------------ model + kamera (urutan seperti node: torch dulu, baru ZED)
torch.zeros(8, 8, device='cuda') @ torch.zeros(8, 8, device='cuda')
pmodel = YOLO(a.orang_bobot); pmodel.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, device=0, verbose=False)
model = YOLO(a.bobot); names = model.names; model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=vp.P1['imgsz'], device=0, verbose=False); torch.cuda.synchronize()
init = sl.InitParameters(); init.depth_mode = sl.DEPTH_MODE.NEURAL; init.coordinate_units = sl.UNIT.METER
if a.sumber == 'svo': init.set_from_svo_file(a.svo); init.svo_real_time_mode = False
else: init.camera_resolution = sl.RESOLUTION.HD720; init.camera_fps = a.fps_kamera

class TopikCam:
    """Pengganti kamera ZED untuk --sumber topik: berlangganan gambar kiri (bgr8), kedalaman (32FC1, meter) dan camera_info dari SS2. TIDAK membuka kamera, TIDAK merekam SVO.
    Gambar dan kedalaman dipasangkan lewat stempel waktu header yang sama (cadangan: selisih <= 0,05 dtk); frame yang terlambat diproses dibuang (diambil yang terbaru).
    XYZ di bingkai kamera kiri (x kanan, y bawah, z depan) = ((u-cx)z/fx, (v-cy)z/fy, z), sama dengan keluaran ZED SDK. Waktu t = waktu terima (jam dinding)."""
    def __init__(s, t_img, t_depth, t_info, diam):
        import threading, types, rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Image as RImage, CameraInfo
        s.types = types; s.th = threading; s.diam = diam; s.cv = threading.Condition(); s.imgs = {}; s.deps = {}; s.info = None; s.seq = 0; s.used = 0; s.cur = None; s.n_in = 0; s.n_pair = 0; s.n_drop = 0; s.ts = 0; s.first_info = None
        rclpy.init(); s.node = rclpy.create_node('peta_zed_topik'); q = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=6, reliability=ReliabilityPolicy.BEST_EFFORT)
        s.node.create_subscription(RImage, t_img, s._on_img, q); s.node.create_subscription(RImage, t_depth, s._on_dep, q); s.node.create_subscription(CameraInfo, t_info, s._on_info, q)
        s.rclpy = rclpy; s.run = True; s.thr = threading.Thread(target=s._spin, daemon=True); s.thr.start()
    def _spin(s):
        while s.run: s.rclpy.spin_once(s.node, timeout_sec=0.2)
    @staticmethod
    def _stamp(m): return m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
    @staticmethod
    def _arr(m, dt, ch):
        a = np.frombuffer(bytes(m.data), dtype=dt); w = m.width; row = m.step // np.dtype(dt).itemsize
        a = a.reshape(m.height, row)[:, :w * ch]; return a.reshape(m.height, w, ch) if ch > 1 else a
    def _on_info(s, m):
        with s.cv:
            s.info = m
            if s.first_info is None: s.first_info = (m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height)
    def _on_img(s, m):
        with s.cv: s.n_in += 1; s.imgs[s._stamp(m)] = m; [s.imgs.pop(k) for k in sorted(s.imgs)[:-6]]; s._cocok()
    def _on_dep(s, m):
        with s.cv: s.deps[s._stamp(m)] = m; [s.deps.pop(k) for k in sorted(s.deps)[:-6]]; s._cocok()
    def _cocok(s):
        for k in sorted(s.imgs, reverse=True):
            kd = k if k in s.deps else (min(s.deps, key=lambda d: abs(d - k)) if s.deps and min(abs(d - k) for d in s.deps) <= 50_000_000 else None)
            if kd is None: continue
            mi, md = s.imgs.pop(k), s.deps.pop(kd); enc = mi.encoding
            if enc == 'bgr8': bgr = s._arr(mi, np.uint8, 3).copy()
            elif enc == 'rgb8': bgr = s._arr(mi, np.uint8, 3)[:, :, ::-1].copy()
            elif enc in ('bgra8', 'rgba8'): a4 = s._arr(mi, np.uint8, 4); bgr = (a4[:, :, :3] if enc == 'bgra8' else a4[:, :, 2::-1]).copy()
            else: s.n_drop += 1; return
            if md.encoding == '32FC1': dep = s._arr(md, np.float32, 1).copy()
            elif md.encoding == '16UC1': dep = s._arr(md, np.uint16, 1).astype(np.float32) / 1000.0
            else: s.n_drop += 1; return
            if dep.shape != bgr.shape[:2]: dep = cv2.resize(dep, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            if s.cur is not None and s.used < s.seq: s.n_drop += 1
            s.cur = (bgr, dep, time.time_ns()); s.seq += 1; s.n_pair += 1; s.cv.notify_all(); return
    def grab(s, rt=None):
        t0 = time.time()
        with s.cv:
            while s.used >= s.seq:
                if time.time() - t0 > s.diam: return 'TIMEOUT'
                s.cv.wait(timeout=0.5)
            s.used = s.seq; s.ts = s.cur[2]
        return sl.ERROR_CODE.SUCCESS
    def get_timestamp(s, ref):
        o = s.types.SimpleNamespace(); o.get_nanoseconds = lambda: s.ts; return o
    def get_camera_information(s):
        k = s.first_info or (522.0, 522.0, 639.3, 357.9, 1280, 720); L = s.types.SimpleNamespace(fx=k[0], fy=k[1], cx=k[2], cy=k[3]); cc = s.types.SimpleNamespace(calibration_parameters=s.types.SimpleNamespace(left_cam=L), fps=3)
        return s.types.SimpleNamespace(camera_configuration=cc)
    def retrieve_image(s, mat, view=None): mat.data = s.cur[0]
    def retrieve_measure(s, mat, kind=None):
        bgr, z, _ = s.cur; H, W = z.shape; fx, fy, cx, cy = (s.info.k[0], s.info.k[4], s.info.k[2], s.info.k[5]) if s.info is not None else (522.0, 522.0, 639.3, 357.9)
        if (W, H) != (s.info.width, s.info.height) and s.info is not None and s.info.width: sc = W / s.info.width; fx, fy, cx, cy = fx * sc, fy * sc, cx * sc, cy * sc
        u = np.arange(W, dtype=np.float32)[None, :]; v = np.arange(H, dtype=np.float32)[:, None]; zz = z.copy(); zz[~np.isfinite(zz) | (zz <= 0)] = np.nan
        out = np.empty((H, W, 4), np.float32); out[:, :, 0] = (u - cx) * zz / fx; out[:, :, 1] = (v - cy) * zz / fy; out[:, :, 2] = zz
        rgba = np.empty((H, W, 4), np.uint8); rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3] = bgr[:, :, 2], bgr[:, :, 1], bgr[:, :, 0], 255; out[:, :, 3] = rgba.view(np.float32).reshape(H, W); mat.data = out
    def enable_recording(s, *a_, **k_): return 'tidak ada rekaman SVO pada mode topik'
    def disable_recording(s): pass
    def close(s):
        s.run = False
        try: s.node.destroy_node(); s.rclpy.shutdown()
        except Exception: pass
class MatShim:
    data = None
    def get_data(s): return s.data
WIN = 'Live semantic map - U2 (q = quit, s = save image)'
if a.sumber == 'kamera' and a.tampil and a.tunggu_enter:
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1360, 700); cv2.moveWindow(WIN, 0, 0)
    def layar_ready(pesan=None):
        im_ = Image.new('RGB', (1360, 700), (235, 235, 235)); d_ = ImageDraw.Draw(im_); d_.rectangle((0, 0, 1360, 84), fill=(0, 120, 0)); d_.text((30, 14), 'READY', font=_font(54), fill=(255, 255, 255))
        for i_, (tx, px, col) in enumerate([('Camera is still OFF and NOT recording.', 34, (20, 20, 20)), ('Detection models are loaded. Jetson power mode is unchanged (15 W).', 26, (60, 60, 60)), ('', 26, (60, 60, 60)),
                                           ('Press ENTER to turn the camera on, show the 2 panels and start recording.', 34, (0, 90, 0)), ('After ENTER: short BASELINE (do not move objects), then move objects one by one.', 26, (60, 60, 60)), ('Key q = stop and save all files.', 26, (60, 60, 60))]):
            d_.text((40, 140 + i_ * 70), tx, font=_font(px), fill=col)
        if pesan: d_.text((40, 580), pesan, font=_font(40), fill=(190, 0, 0))
        return cv2.cvtColor(np.array(im_), cv2.COLOR_RGB2BGR)
    sc = layar_ready()
    print('SIAP: menunggu ENTER di jendela monitor. Kamera belum menyala.', flush=True)
    while True:
        cv2.imshow(WIN, sc); k_ = cv2.waitKey(50) & 0xFF
        if k_ in (13, 10): break
        if k_ == ord('q'): print('dibatalkan sebelum ENTER'); sys.exit(0)
    cv2.imshow(WIN, layar_ready('Turning the camera on... (a few seconds)')); cv2.waitKey(1); print('ENTER diterima: menyalakan kamera', flush=True)
if a.sumber == 'topik': cam = TopikCam(a.topik_img, a.topik_depth, a.topik_info, a.topik_diam); st = sl.ERROR_CODE.SUCCESS; print(f'MODE TOPIK: berlangganan {a.topik_img}, {a.topik_depth}, {a.topik_info}. Kamera TIDAK dibuka oleh program ini.', flush=True)
else: cam = sl.Camera(); st = cam.open(init)
if st != sl.ERROR_CODE.SUCCESS: sys.exit(f'GAGAL membuka {a.sumber}: {st} (kamera dipakai proses lain?)')
if False:      # perekaman SVO dimulai setelah ENTER (lihat mulai_rekam)
    try:
        r_ = cam.enable_recording(sl.RecordingParameters(f'{out}/rekam.svo2', sl.SVO_COMPRESSION_MODE.H264)); print('rekam SVO:', r_)
    except Exception as e: print('rekam SVO gagal:', e)
XMIN, YMIN = -0.95, -0.12
img_m, xyz_m = (MatShim(), MatShim()) if a.sumber == 'topik' else (sl.Mat(), sl.Mat())
def hitung_fov():
    """Jejak lantai (z=0) dari tepi gambar kamera, dipotong ke bidang peta. Hanya tampilan."""
    cp_ = cam.get_camera_information().camera_configuration.calibration_parameters.left_cam; pts = []
    ed = [(u, 0) for u in range(0, 1280, 64)] + [(1279, v) for v in range(0, 720, 60)] + [(u, 719) for u in range(1279, -1, -64)] + [(0, v) for v in range(719, -1, -60)]
    for u, v in ed:
        d = R @ np.array([(u - cp_.cx) / cp_.fx, (v - cp_.cy) / cp_.fy, 1.0]); d /= np.linalg.norm(d)
        s_ = -T[2] / d[2] if d[2] < -0.02 else 12.0 / max(np.hypot(d[0], d[1]), 1e-3); s_ = min(s_, 12.0 / max(np.hypot(d[0], d[1]), 1e-3)); q = T + s_ * d
        pts.append((float(np.clip(q[0], XMIN, 5.85)), float(np.clip(q[1], YMIN, 3.88))))
    return pts
FOV = []      # luas pandang tidak digambar (fokus ruang uji)

# ------------------------------------------------------------------ skenario + pelacak
# Skenario dosen: isi ruang uji = 3 table, 1 chair, 1 bed, 1 water gallon. Tiap objek punya SLOT bernomor tetap (Table 1..3, Chair 1, Bed 1, Water gallon 1).
# Hanya objek yang PUSATNYA di dalam garis ruang uji (0..5,4 x 0..3,6 m) dihitung. Kelas lain tetap dilacak dan dicatat di log, tetapi disembunyikan dari tampilan.
ESKEN = {'table': 3, 'chair': 1, 'bed': 1, 'water_gallon': 1}
NAMA = {'table': 'Table', 'chair': 'Chair', 'bed': 'Bed', 'water_gallon': 'Water gallon'}
TAMPIL = set(ESKEN)
N_HILANG = 5.0          # dtk: objek tidak terlihat lebih lama dari ini -> hilang dari peta dan grafik (tertulis di layar)
FURNITUR = {'table', 'bed', 'water_gallon', 'dish_rack'}
SNAP_R = 0.30           # m: posisi furnitur dalam radius ini dari tempat terdaftar dianggap tidak berpindah
LAPIS_STATIS = f'{TA}/gambar_peta_rapi/peta_U2_ukuran_nyata/final_rapi/data/unified_map_rapi_U2_terang.json'      # peta dasar U2: ukuran dan sudut jejak furnitur terdaftar
DEADBAND, R_REVIVE, SKOR_TAMPIL = 0.06, 0.50, 0.30

def potong_ruang(Pp, x0=0.0, x1=LX, y0=0.0, y1=LY):
    out = [tuple(q) for q in Pp]
    for ins, itr in [(lambda p: p[0] >= x0, lambda a_, b_: (x0, a_[1] + (b_[1] - a_[1]) * (x0 - a_[0]) / (b_[0] - a_[0]))), (lambda p: p[0] <= x1, lambda a_, b_: (x1, a_[1] + (b_[1] - a_[1]) * (x1 - a_[0]) / (b_[0] - a_[0]))),
                     (lambda p: p[1] >= y0, lambda a_, b_: (a_[0] + (b_[0] - a_[0]) * (y0 - a_[1]) / (b_[1] - a_[1]), y0)), (lambda p: p[1] <= y1, lambda a_, b_: (a_[0] + (b_[0] - a_[0]) * (y1 - a_[1]) / (b_[1] - a_[1]), y1))]:
        inp, out = out, []
        for k_ in range(len(inp)):
            a_, b_ = inp[k_ - 1], inp[k_]
            if ins(b_):
                if not ins(a_): out.append(itr(a_, b_))
                out.append(b_)
            elif ins(a_): out.append(itr(a_, b_))
    return np.array(out)

def _muat_home():
    h = {c: [] for c in ESKEN}
    try:
        for o in json.load(open(LAPIS_STATIS))['objects']:
            c = o['class']
            if c in ('table', 'bed', 'water_gallon'):
                P_ = np.array(o['kotak_sudut'], np.float32); (cx_, cy_), (rw, rh), ang = cv2.minAreaRect(P_)
                h[c].append(dict(x=float(o['kotak_pusat'][0]), y=float(o['kotak_pusat'][1]), w=float(max(rw, rh)), h=float(min(rw, rh)), ang=float(ang if rw >= rh else ang + 90.0), poly=P_.astype(float)))
    except Exception as e_: print('jejak furnitur terdaftar tidak terbaca:', e_)
    for c in h: h[c].sort(key=lambda d: (round(d['x'] / 0.5), d['y']))
    return h
HOME = _muat_home()
SLOTS = {c: [dict(nama=f'{NAMA[c]} {i + 1}', home=(HOME[c][i] if i < len(HOME[c]) else None), track=None) for i in range(n_)] for c, n_ in ESKEN.items()}
print('slot skenario:', {q['nama']: (None if q['home'] is None else (round(q['home']['x'], 2), round(q['home']['y'], 2))) for c in SLOTS for q in SLOTS[c]}, flush=True)

class Track:
    def __init__(s, i, c, d, t):
        s.id, s.cls = i, c; s.obs = [(t, d['x'], d['y'], d['w'], d['h'], d['ang'])]; s.confs = [d['conf']]; s.conf = d['conf']; s.skor_now = d['conf']; s.z = d['z']; s.z0, s.z1 = d['z0'], d['z1']
        s.x, s.y, s.w, s.h, s.ang = d['x'], d['y'], d['w'], d['h'], d['ang']; s.first = s.last = t; s.hits = 1; s.status = 'tentatif'
        s.path = [(t, s.x, s.y)]; s.anchor = None; s.diam_sejak = None; s.pernah_pindah = False; s.t_hilang = None; s.slot = None; s.nama = ''; s.home = None; s.snapped = False
    def terapkan_home(s):
        if s.home is None: return
        mx = float(np.median([q[1] for q in s.obs])); my = float(np.median([q[2] for q in s.obs])); s.w, s.h, s.ang = s.home['w'], s.home['h'], s.home['ang']
        if math.hypot(mx - s.home['x'], my - s.home['y']) <= SNAP_R: s.x, s.y, s.snapped = s.home['x'], s.home['y'], True
        else:
            s.snapped = False
            if math.hypot(mx - s.x, my - s.y) > DEADBAND: s.x, s.y = mx, my
    def terbaru(s, d, t):
        s.obs = (s.obs + [(t, d['x'], d['y'], d['w'], d['h'], d['ang'])])[-9:]; s.confs = (s.confs + [d['conf']])[-10:]; s.conf = float(np.mean(s.confs)); s.skor_now = d['conf']; s.z = d['z']
        s.z0 = 0.7 * s.z0 + 0.3 * d['z0']; s.z1 = 0.7 * s.z1 + 0.3 * d['z1']; s.last = t; s.hits += 1
        if s.home is not None: s.terapkan_home()
        else:
            mx = float(np.median([q[1] for q in s.obs])); my = float(np.median([q[2] for q in s.obs]))
            if math.hypot(mx - s.x, my - s.y) > DEADBAND: s.x, s.y = mx, my          # posisi tampilan hanya berubah bila geser nyata
            if s.hits <= 12 or s.status == 'bergerak':                                # ukuran dan sudut dikunci setelah terkonfirmasi
                s.w = float(np.median([q[3] for q in s.obs])); s.h = float(np.median([q[4] for q in s.obs])); a2 = np.radians(2 * np.array([q[5] for q in s.obs])); s.ang = math.degrees(math.atan2(np.sin(a2).mean(), np.cos(a2).mean()) / 2)
        s.path.append((t, s.x, s.y))
    def poly(s):
        if s.home is not None and s.snapped: return s.home['poly']
        P_ = cv2.boxPoints(((s.x, s.y), (max(s.w, 0.04), max(s.h, 0.04)), s.ang)); C_ = potong_ruang(P_); return C_ if len(C_) >= 3 else P_

class Pelacak:
    def __init__(s): s.tr = []; s.n = 0; s.events = []; s.hilang_p = []; s.muncul_p = []; s.baseline = True; s.luar_base = []
    def log(s, t, jenis, c, dari=None, ke=None, d=None, i=None):
        nama = next((k.nama for k in s.tr if k.id == i), '') if i is not None else ''; s.events.append((t, jenis, c, dari, ke, d, nama)); fm = lambda p: ['', ''] if not p else [f'{p[0]:.2f}', f'{p[1]:.2f}']
        w_kej.writerow([f'{t:.1f}', jenis, c, *fm(dari), *fm(ke), '' if d is None else f'{d:.2f}', i if i is not None else '', nama]); f_kej.flush()
    def _lepas(s, k):
        if k.cls in SLOTS and k.slot is not None and SLOTS[k.cls][k.slot]['track'] is k: SLOTS[k.cls][k.slot]['track'] = None
    def _ambil_slot(s, k):
        sl_ = SLOTS[k.cls]; free = [i for i, q in enumerate(sl_) if q['track'] is None]
        if not free: return False
        i_ = min(free, key=lambda i: (math.hypot(k.x - sl_[i]['home']['x'], k.y - sl_[i]['home']['y']) if sl_[i]['home'] else 0.0)); sl_[i_]['track'] = k; k.slot = i_; k.nama = sl_[i_]['nama']; k.home = sl_[i_]['home']; return True
    def update(s, dets, t, luar=()):
        for d in luar:      # objek skenario terlihat di LUAR garis ruang uji (pusat > 0,10 m di luar): objek yang tadi di dalam langsung keluar dari peta dan grafik
            if s.baseline:
                if not any(q[0] == d['cls'] and math.hypot(q[1] - d['x'], q[2] - d['y']) < 0.5 for q in s.luar_base): s.luar_base.append((d['cls'], d['x'], d['y']))      # benda di luar sejak baseline (mis. meja kelas) diabaikan
                continue
            if any(q[0] == d['cls'] and math.hypot(q[1] - d['x'], q[2] - d['y']) < 0.5 for q in s.luar_base): continue
            cand = [k for k in s.tr if k.cls == d['cls'] and k.status in ('ada', 'bergerak') and math.hypot(k.x - d['x'], k.y - d['y']) <= 2.0]
            if cand:
                k = min(cand, key=lambda k: math.hypot(k.x - d['x'], k.y - d['y'])); k.status = 'hilang'; k.t_hilang = t; s._lepas(k)
                s.log(t, 'LEFT_ROOM', k.cls, dari=(k.x, k.y), ke=(d['x'], d['y']), i=k.id)
        pakai = set()
        for d in sorted(dets, key=lambda d: -d['conf']):
            best, bd = None, R_ASOC
            for k in s.tr:
                if k.cls != d['cls'] or id(k) in pakai or k.status == 'hilang': continue
                dd = math.hypot(k.x - d['x'], k.y - d['y'])
                if dd <= bd: best, bd = k, dd
            if best is None and d['cls'] not in SLOTS:      # hidupkan lagi objek yang baru hilang di dekatnya (hanya kelas tanpa slot)
                for k in s.tr:
                    if k.cls == d['cls'] and k.status == 'hilang' and id(k) not in pakai and t - k.t_hilang < 20 and math.hypot(k.x - d['x'], k.y - d['y']) <= R_REVIVE:
                        best = k; k.status = 'ada'; k.t_hilang = None; k.diam_sejak = None; s.hilang_p = [e for e in s.hilang_p if e[3] != k.id]
                        if not s.baseline: s.log(t, 'RETURNED', k.cls, ke=(d['x'], d['y']), i=k.id)
                        break
            if best is None:
                if any(k.cls == d['cls'] and k.status != 'hilang' and math.hypot(k.x - d['x'], k.y - d['y']) <= R_ASOC for k in s.tr): continue      # deteksi ganda
                k = Track(s.n, d['cls'], d, t); s.n += 1; s.tr.append(k); pakai.add(id(k)); continue
            k = best; pakai.add(id(k)); k.terbaru(d, t)
            if k.status == 'tentatif' and k.hits >= N_KONF:
                lama_ = [o for o in s.tr if o is not k and o.cls == k.cls and o.status in ('ada', 'bergerak') and t - o.last > 2.0 and math.hypot(o.x - k.x, o.y - k.y) <= 1.5]
                if k.cls in SLOTS:
                    if lama_ and not s.baseline:      # objek lama tak terlihat > 2 dtk, objek kelas sama muncul <= 1,5 m: itu perpindahan; slot (nomor) diwariskan
                        o = min(lama_, key=lambda o: math.hypot(o.x - k.x, o.y - k.y)); i_ = o.slot; s._lepas(o); SLOTS[k.cls][i_]['track'] = k; k.slot = i_; k.nama = SLOTS[k.cls][i_]['nama']; k.home = SLOTS[k.cls][i_]['home']
                        k.status = 'ada'; k.terapkan_home(); k.anchor = (k.x, k.y); s.log(t, 'MOVED', k.cls, dari=(o.x, o.y), ke=(k.x, k.y), d=math.hypot(o.x - k.x, o.y - k.y), i=k.id); k.pernah_pindah = True; s.tr.remove(o); continue
                    if not s._ambil_slot(k): s.tr.remove(k); continue      # melebihi jumlah skenario (mis. kursi kedua): diabaikan dan dicatat di log
                    k.status = 'ada'; k.terapkan_home(); k.anchor = (k.x, k.y)
                    if not s.baseline: s.log(t, 'APPEARED', k.cls, ke=(k.x, k.y), i=k.id); s.muncul_p.append((t, k.cls, (k.x, k.y), k.id)); s.pasang(t)
                    continue
                k.status = 'ada'; k.anchor = (k.x, k.y)
                if lama_ and not s.baseline:
                    o = min(lama_, key=lambda o: math.hypot(o.x - k.x, o.y - k.y)); s.log(t, 'MOVED', k.cls, dari=(o.x, o.y), ke=(k.x, k.y), d=math.hypot(o.x - k.x, o.y - k.y), i=k.id); k.pernah_pindah = True; s.tr.remove(o)
                elif not s.baseline: s.log(t, 'APPEARED', k.cls, ke=(k.x, k.y), i=k.id); s.muncul_p.append((t, k.cls, (k.x, k.y), k.id)); s.pasang(t)
        for i, k1 in enumerate(list(s.tr)):      # gabungkan pelacak kelas sama yang saling mendekat
            for k2 in list(s.tr)[i + 1:]:
                if k1 in s.tr and k2 in s.tr and k1.cls == k2.cls and k1.status != 'hilang' and k2.status != 'hilang' and math.hypot(k1.x - k2.x, k1.y - k2.y) < 0.20 and k1.slot is None and k2.slot is None:
                    s.tr.remove(k2 if k1.hits >= k2.hits else k1)
        for k in list(s.tr):
            lim = N_HILANG if k.cls in SLOTS else T_HILANG
            if k.status == 'tentatif' and t - k.last > 3.0: s.tr.remove(k); continue
            if k.status in ('ada', 'bergerak') and t - k.last > lim:
                k.status = 'hilang'; k.t_hilang = t
                if not s.baseline: s.log(t, 'DISAPPEARED', k.cls, dari=(k.x, k.y), i=k.id); s.hilang_p.append((t, k.cls, (k.x, k.y), k.id)); s.pasang(t)
                s._lepas(k)
            if k.status == 'hilang' and t - k.t_hilang > 20: s.tr.remove(k); continue
            if k.status in ('ada', 'bergerak') and t - k.last < 1.0:
                lama = [p for p in k.path if t - p[0] >= 1.0]; v = math.hypot(k.x - lama[-1][1], k.y - lama[-1][2]) / max(t - lama[-1][0], 1e-3) if lama else 0.0
                if v > 0.12: k.status = 'bergerak'; k.diam_sejak = None
                else:
                    if k.status == 'bergerak': k.status = 'ada'
                    if k.diam_sejak is None: k.diam_sejak = t
                    if k.anchor and t - k.diam_sejak >= T_DIAM:
                        dj = math.hypot(k.x - k.anchor[0], k.y - k.anchor[1])
                        if dj > GESER_MIN and not s.baseline: s.log(t, 'MOVED', k.cls, dari=k.anchor, ke=(k.x, k.y), d=dj, i=k.id); k.pernah_pindah = True
                        if dj > GESER_MIN or s.baseline: k.anchor = (k.x, k.y)
        s.hilang_p = [e for e in s.hilang_p if t - e[0] < T_PASANG]; s.muncul_p = [e for e in s.muncul_p if t - e[0] < T_PASANG]
    def pasang(s, t):      # hilang di A + muncul di B (kelas sama, <= 12 dtk, <= 1,5 m) -> MOVED
        for h in list(s.hilang_p):
            for m in list(s.muncul_p):
                if h[1] == m[1] and h[3] != m[3]:
                    d = math.hypot(h[2][0] - m[2][0], h[2][1] - m[2][1])
                    if GESER_MIN < d <= 1.5: s.log(t, 'MOVED', h[1], dari=h[2], ke=m[2], d=d, i=m[3]); s.hilang_p.remove(h); s.muncul_p.remove(m); return
    def aktif(s): return [k for k in s.tr if k.status in ('ada', 'bergerak') and k.conf >= SKOR_TAMPIL]      # semua kelas (untuk log)
    def slots_urut(s): return [(q['nama'], c, q['track']) for c in ESKEN for q in SLOTS[c]]
    def aktif_tampil(s): return [q['track'] for c in ESKEN for q in SLOTS[c] if q['track'] is not None and q['track'].status in ('ada', 'bergerak')]

# ------------------------------------------------------------------ deteksi per frame
def deteksi(bgr, xyz):
    """Orang (COCO) dan objek (25 kelas). Operasi hanya pada kotak pembatas tiap mask (cepat); mask dibinarkan di GPU sebelum dipindah ke CPU."""
    out_ = []; ov = bgr.copy(); orang = []; pm_all = np.zeros(bgr.shape[:2], bool); lab = []; clsmap = np.full(bgr.shape[:2], 255, np.uint8); luar = []
    def kotak(mk):
        x0, y0, w_, h_ = cv2.boundingRect(mk); return x0, y0, w_, h_, mk[y0:y0 + h_, x0:x0 + w_]
    def titik(sub, x0, y0, w_, h_):
        reg = xyz[y0:y0 + h_, x0:x0 + w_]; pts = reg[cv2.erode(sub, vp.KER).astype(bool)]; pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 20: pts = reg[sub.astype(bool)]; pts = pts[np.isfinite(pts).all(1)]
        return pts
    def warna(sb, x0, y0, w_, h_, col, al, idx=255):
        reg = ov[y0:y0 + h_, x0:x0 + w_]; reg[sb] = ((1 - al) * reg[sb] + al * np.array(col)).astype(np.uint8)
        cnts, _ = cv2.findContours(sb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cb = tuple(min(255, int(v * 1.25 + 40)) for v in col); cv2.drawContours(ov, cnts, -1, cb, 2, cv2.LINE_AA, offset=(x0, y0))
        r2 = clsmap[y0:y0 + h_, x0:x0 + w_]; r2[sb] = idx
    rp = pmodel.predict(bgr, conf=0.35, classes=[0], imgsz=640, retina_masks=True, device=0, verbose=False)[0]
    if rp.masks is not None:
        for mk, cf in zip((rp.masks.data > 0.5).to(torch.uint8).cpu().numpy(), rp.boxes.conf.cpu().numpy()):
            x0, y0, w_, h_, sub = kotak(mk)
            if w_ == 0: continue
            pts = titik(sub, x0, y0, w_, h_)
            if len(pts) < 30: continue
            G = pts @ R.T + T; sb = sub.astype(bool); (warna(sb, x0, y0, w_, h_, (0, 140, 255), 0.55, 254) if a.tampil_semua else None); pm_all[y0:y0 + h_, x0:x0 + w_] |= sb
            orang.append(dict(x=float(np.median(G[:, 0])), y=float(np.median(G[:, 1])), conf=float(cf))); (lab.append(('person', float(cf), x0, y0, (0, 140, 255), float(np.median(np.linalg.norm(pts, axis=1))))) if a.tampil_semua else None)
    r = model.predict(bgr, conf=a.conf, iou=vp.P1['iou'], imgsz=vp.P1['imgsz'], retina_masks=vp.P1['retina_masks'], max_det=vp.P1['max_det'], device=0, verbose=False)[0]
    if r.masks is not None:
        M = (r.masks.data > 0.5).to(torch.uint8).cpu().numpy(); CL = r.boxes.cls.cpu().numpy().astype(int); CF = r.boxes.conf.cpu().numpy()
        for mk, c, cf in zip(M, CL, CF):
            x0, y0, w_, h_, sub = kotak(mk)
            if w_ == 0: continue
            sb = sub.astype(bool)
            if pm_all[y0:y0 + h_, x0:x0 + w_][sb].mean() > 0.5: continue      # deteksi di badan orang bukan benda
            cn = names[c]; pts = titik(sub, x0, y0, w_, h_)
            if len(pts) < 8: continue
            G = pts @ R.T + T; cx, cy, cz = np.median(G, 0)
            if cn == 'chair' and float(np.percentile(G[:, 2], 5)) > 0.55: continue      # kursi harus menyentuh lantai; di atas meja = salah kelas (mis. laptop)
            col = WARNA.get(cn, (200, 200, 200))
            if cn in TAMPIL or a.tampil_semua: warna(sb, x0, y0, w_, h_, col, 0.45, int(c)); lab.append((cn, float(cf), x0, y0, (255, 255, 255), float(np.median(np.linalg.norm(pts, axis=1)))))
            if cn in ESKEN and (cx < -0.10 or cx > LX + 0.10 or cy < -0.10 or cy > LY + 0.10): luar.append(dict(cls=cn, x=float(cx), y=float(cy), conf=float(cf))); continue
            if not (0.0 <= cx <= LX and 0.0 <= cy <= LY): continue      # statis = lapisan peta dasar; di luar ruang uji diabaikan
            if cn not in FURNITUR:      # buang titik terseret kedalaman: jendela 0,5 m dari sisi terdekat kamera
                dxy = np.hypot(G[:, 0] - T[0], G[:, 1] - T[1]); G = G[dxy <= np.percentile(dxy, 3) + 0.5]
            if len(G) >= 10:
                rect, _ = va.jejak(G[:, :2]); (rx, ry), (rw, rh), ang = rect; w2, h2 = max(rw, rh), min(rw, rh); ang = ang if rw >= rh else ang + 90.0
            else: rx, ry, w2, h2, ang = cx, cy, 0.1, 0.1, 0.0
            if cn == 'chair': w2 = h2 = LW_KURSI
            elif cn not in FURNITUR and max(w2, h2) > 0.9: continue      # kotak terlalu besar untuk benda kecil = titik terseret
            zz0, zz1 = (float(v) for v in np.percentile(G[:, 2], [5, 95])) if len(G) else (float(cz), float(cz))
            if cn == 'chair': zz0, zz1 = 0.0, 0.85
            out_.append(dict(cls=cn, conf=float(cf), x=float(rx), y=float(ry), z=float(cz), w=float(w2), h=float(h2), ang=float(ang), z0=zz0, z1=zz1))
    return out_, ov, orang, lab, clsmap, luar

# ------------------------------------------------------------------ tampilan
ORANG_NOW = []; ORANG_TRAIL = []; CAM_LAB = []
CW, CH = 1366, 768; S = 90; XMIN, YMIN = -0.45, -0.12; MX0, MY0 = 492, 68
P = lambda x, y: (int(MX0 + (x - XMIN) * S), int(MY0 + (y - YMIN) * S))
CAM_X, CAM_Y, CAM_W, CAM_H = 8, 62, 470, 264
CH_X0, CH_X1 = 1040, 1358          # kolom grafik batang
def teks_cv(img, s, p, sc=0.55, col=(255, 255, 255), th=1):
    cv2.putText(img, s, p, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 2, cv2.LINE_AA); cv2.putText(img, s, p, cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)
TXT = []
def teks(txt, x, y, px=16, fill=(255, 255, 255), stroke=(0, 0, 0), sw=0): TXT.append((txt, int(x), int(y), px, fill, stroke, sw))      # x,y = kiri-atas; fill RGB
def render_teks(cvs):
    if not TXT: return cvs
    im = Image.fromarray(cv2.cvtColor(cvs, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im)
    for txt, x, y, px, fill, stroke, sw in TXT: dr.text((x, y), txt, font=_font(px), fill=fill, stroke_width=sw, stroke_fill=stroke)
    TXT.clear(); return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
def nm(c): return c.replace('_', ' ')
GEL = {'table': 'table', 'chair': 'chair', 'bed': 'bed', 'water_gallon': 'gallon'}
def gelap(c, f=0.5): return tuple(int(v * f) for v in c)
def gambar_peta(tr, t, fase, fps, ov, info):
    cvs = np.full((CH, CW, 3), 245, np.uint8); DK = (15, 15, 15); PUTIH = (255, 255, 255)
    # ================= TENGAH: peta atas
    mw, mh = int((LX + 0.45 + 0.15) * S), int(3.9 * S); cvs[MY0:MY0 + mh, MX0:MX0 + mw] = (252, 252, 252)
    for x in np.arange(0, 5.6, 0.5): cv2.line(cvs, P(x, YMIN), P(x, YMIN + 3.9), (218, 218, 218), 1)
    for y in np.arange(0, 3.8, 0.5): cv2.line(cvs, P(XMIN, y), P(XMIN + 6.0, y), (218, 218, 218), 1)
    for x in range(0, 6): teks(str(x), P(x, 0)[0] - 5, MY0 + mh + 2, 17, DK)
    for y in range(0, 4): teks(str(y), MX0 + 2, P(0, y)[1] - 9, 17, DK)
    teks('x (m)', P(2.5, 0)[0], MY0 + mh + 22, 16, DK); teks('y (m)', MX0 + 2, MY0 + mh - 24, 15, DK)
    cv2.rectangle(cvs, P(0, 0), P(LX, LY), (156, 78, 31), 3); terpakai = []
    for kn, (kx, ky) in {'K1': (0, 0), 'K2': (LX, 0), 'K3': (LX, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}.items():
        pk = P(kx, ky); cv2.drawMarker(cvs, pk, (0, 0, 0), cv2.MARKER_DIAMOND, 12, 2); teks(kn, pk[0] + 8, pk[1] + 2, 14, DK, PUTIH, 2); terpakai.append((pk[0] + 6, pk[1], pk[0] + 32, pk[1] + 20))
    cx_ = max(T[0], XMIN + 0.05); c0 = P(cx_, T[1]); d = ARAH[:2] / np.linalg.norm(ARAH[:2]); cv2.circle(cvs, c0, 8, (0, 0, 190), -1); cv2.arrowedLine(cvs, c0, P(cx_ + 0.45 * d[0], T[1] + 0.45 * d[1]), (0, 0, 190), 3, tipLength=0.3)
    teks(f'ZED 2 camera (x {T[0]:.1f}, y {T[1]:.1f})', MX0 + 6, c0[1] - 34, 14, (190, 0, 0), PUTIH, 3)
    for e in tr.events:      # panah perpindahan terakhir (15 dtk)
        if e[1] == 'MOVED' and e[3] and e[4] and t - e[0] < 15: cv2.arrowedLine(cvs, P(*e[3]), P(*e[4]), (0, 140, 255), 3, cv2.LINE_AA, tipLength=0.15); cv2.circle(cvs, P(*e[3]), 6, (0, 140, 255), 2)
    objs = sorted(tr.aktif_tampil(), key=lambda k: -(k.w * k.h)); LBL = []
    for k in objs:
        pl = np.array([P(*q) for q in k.poly()], np.int32); col = WARNA.get(k.cls, (200, 200, 200)); x0_, y0_ = max(int(pl[:, 0].min()) - 2, 0), max(int(pl[:, 1].min()) - 2, 0); x1_, y1_ = min(int(pl[:, 0].max()) + 3, CW), min(int(pl[:, 1].max()) + 3, CH)
        if x1_ > x0_ and y1_ > y0_: roi = cvs[y0_:y1_, x0_:x1_]; lay = roi.copy(); cv2.fillPoly(lay, [pl - np.array([x0_, y0_])], col); cv2.addWeighted(lay, 0.55, roi, 0.45, 0, roi)
        cv2.polylines(cvs, [pl], True, (0, 0, 255) if k.status == 'bergerak' else gelap(col, 0.5), 3 if k.status == 'bergerak' else 2, cv2.LINE_AA)
        LBL.append((k, P(k.x, k.y), pl))
    mapbox = (MX0, MY0, MX0 + mw, MY0 + mh); PXL = 15; kotak_obj = [(int(pl[:, 0].min()), int(pl[:, 1].min()), int(pl[:, 0].max()), int(pl[:, 1].max())) for _, _, pl in LBL]
    def ov_(a_, b_): return max(0, min(a_[2], b_[2]) - max(a_[0], b_[0])) * max(0, min(a_[3], b_[3]) - max(a_[1], b_[1]))
    for k, pc, pl in LBL:
        tx = k.nama + (' *' if k.status == 'bergerak' else ''); tw, _ = _tw(tx, PXL); tw += 12; th = PXL + 10
        bw_ = pl[:, 0].max() - pl[:, 0].min(); bh_ = pl[:, 1].max() - pl[:, 1].min(); besar = bw_ >= tw * 1.1 and bh_ >= th * 1.3
        cands = [(0, 0)] if besar else []
        cands += [(dx * (bw_ / 2 + tw / 2 + g), dy * (bh_ / 2 + th / 2 + g)) for g in (4, 22, 48, 80, 120) for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0), (1, -1), (-1, -1), (1, 1), (-1, 1))]
        best = None
        for dx, dy in cands:
            x_, y_ = pc[0] + dx, pc[1] + dy; bx_ = (x_ - tw / 2, y_ - th / 2, x_ + tw / 2, y_ + th / 2)
            if bx_[0] < mapbox[0] + 2 or bx_[2] > mapbox[2] - 2 or bx_[1] < mapbox[1] + 2 or bx_[3] > mapbox[3] - 2: continue
            own = (pl[:, 0].min(), pl[:, 1].min(), pl[:, 0].max(), pl[:, 1].max())
            cost = sum(ov_(bx_, q) for q in terpakai) * 4 + sum(ov_(bx_, q) for q in kotak_obj if q != tuple(int(v) for v in own)) * 2 + (abs(dx) + abs(dy)) * 0.2
            if best is None or cost < best[0]: best = (cost, x_, y_, bx_, (dx, dy) != (0, 0))
        if best is None: continue
        _, x_, y_, bx_, geser_ = best; terpakai.append(bx_)
        if geser_: cv2.line(cvs, (int(pc[0]), int(pc[1])), (int(x_), int(y_)), (60, 60, 60), 1, cv2.LINE_AA); cv2.circle(cvs, (int(pc[0]), int(pc[1])), 3, (60, 60, 60), -1)
        cv2.rectangle(cvs, (int(bx_[0]), int(bx_[1])), (int(bx_[2]), int(bx_[3])), (255, 255, 255), -1); cv2.rectangle(cvs, (int(bx_[0]), int(bx_[1])), (int(bx_[2]), int(bx_[3])), gelap(WARNA.get(k.cls, (150, 150, 150)), 0.6), 2)
        teks(tx, bx_[0] + 6, bx_[1] + 3, PXL, (10, 10, 10))
    ly = MY0 + mh + 46      # legenda warna kelas (4 kelas skenario)
    for i, c in enumerate(ESKEN):
        lx = MX0 + i * 134; cv2.rectangle(cvs, (lx, ly), (lx + 18, ly + 18), WARNA[c], -1); cv2.rectangle(cvs, (lx, ly), (lx + 18, ly + 18), gelap(WARNA[c], 0.5), 2); teks(NAMA[c], lx + 24, ly - 1, 16, DK)
    teks('TOP-VIEW MAP   room 5.4 x 3.6 m', MX0, 42, 16, DK, PUTIH, 1); teks('only objects whose center is inside the blue line', MX0 + 6, MY0 + mh + 70, 13, (80, 80, 80))
    # ================= KIRI: kamera + masking
    cvs[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = cv2.resize(ov, (CAM_W, CAM_H)); cv2.rectangle(cvs, (CAM_X, CAM_Y), (CAM_X + CAM_W, CAM_Y + CAM_H), (80, 80, 80), 1)
    teks('ZED 2 CAMERA   masks + class + score', CAM_X, 42, 16, DK, PUTIH, 1); placed = []; sx, sy = CAM_W / 1280, CAM_H / 720
    for tx, cf, x0, y0, colr, dm in sorted(CAM_LAB, key=lambda l: -l[1]):
        s_ = f'{tx} {cf:.2f}  {dm:.1f} m'; w_, h_ = _tw(s_, 13); px_ = min(CAM_X + int(x0 * sx), CAM_X + CAM_W - w_ - 6); py_ = CAM_Y + int(y0 * sy)
        for dy in (-18, -38, -58, 2, 22):
            yy = py_ + dy; bx = (px_, yy, px_ + w_ + 4, yy + h_ + 6)
            if bx[1] < CAM_Y + 1 or bx[3] > CAM_Y + CAM_H - 1: continue
            if any(not (bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1] or bx[1] > q[3]) for q in placed): continue
            placed.append(bx); teks(s_, px_, yy, 13, (255, 150, 0) if tx == 'person' else (255, 255, 255), (0, 0, 0), 3); break
    teks('Object movements', CAM_X, CAM_Y + CAM_H + 14, 19, DK, PUTIH, 1)
    mv = [e for e in tr.events if e[1] in ('MOVED', 'LEFT_ROOM', 'APPEARED') and e[2] in TAMPIL][-9:][::-1]
    for i, e in enumerate(mv):
        tt, j, c, dr, ke, dj, nmo = e; nmo = nmo or nm(c)
        if j == 'MOVED': txt_ = f'{tt:6.1f} s  {nmo}  moved {dj:.2f} m  ({dr[0]:.1f}; {dr[1]:.1f}) -> ({ke[0]:.1f}; {ke[1]:.1f})'; col_ = (150, 0, 0)
        elif j == 'LEFT_ROOM': txt_ = f'{tt:6.1f} s  {nmo}  LEFT the room'; col_ = (170, 90, 0)
        else: txt_ = f'{tt:6.1f} s  {nmo}  appeared  ({ke[0]:.1f}; {ke[1]:.1f})'; col_ = (0, 100, 0)
        teks(txt_, CAM_X, CAM_Y + CAM_H + 42 + i * 21, 14, col_, PUTIH, 1)
    if not mv: teks('(no movements yet)', CAM_X, CAM_Y + CAM_H + 42, 15, (90, 90, 90))
    # ================= KANAN: grafik batang (skor deteksi per objek)
    teks('DETECTION SCORE per object', CH_X0 + 4, 42, 17, DK, PUTIH, 1)
    py0, py1 = 96, 470; px0, px1 = CH_X0 + 36, CH_X1 - 4; cv2.rectangle(cvs, (px0 - 4, py0 - 10), (px1 + 2, py1 + 50), (252, 252, 252), -1)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        yy = int(py1 - v * (py1 - py0)); cv2.line(cvs, (px0, yy), (px1, yy), (205, 205, 205) if v else (90, 90, 90), 1); teks(f'{v:.2f}', CH_X0 - 2, yy - 8, 13, DK)
    sl = tr.slots_urut(); stp = (px1 - px0) / len(sl)
    for i, (nama, c, k) in enumerate(sl):
        xc = int(px0 + stp * (i + 0.5)); partsn = nama.rsplit(' ', 1); col = WARNA[c]
        teks(partsn[0].replace('Water gallon', 'Gallon'), xc - _tw(partsn[0].replace('Water gallon', 'Gallon'), 12)[0] // 2, py1 + 8, 12, DK if k is not None else (150, 150, 150)); teks(partsn[1], xc - _tw(partsn[1], 12)[0] // 2, py1 + 24, 13, DK if k is not None else (150, 150, 150))
        if k is None or k.status not in ('ada', 'bergerak'): continue
        sc = max(0.0, min(1.0, k.skor_now)); top = int(py1 - sc * (py1 - py0)); mud = (t - k.last) > 1.5      # pudar bila tidak terdeteksi pada frame saat ini
        colb = tuple(int(v * 0.45 + 255 * 0.55) for v in col) if mud else col; cv2.rectangle(cvs, (xc - 15, top), (xc + 15, py1), colb, -1); cv2.rectangle(cvs, (xc - 15, top), (xc + 15, py1), gelap(col, 0.5), 2)
        teks(f'{sc:.2f}', xc - 15, top - 18, 14, DK, PUTIH, 1)
    cnt = {c: sum(1 for q in SLOTS[c] if q['track'] is not None and q['track'].status in ('ada', 'bergerak')) for c in ESKEN}
    ctxt = ' / '.join(f'{GEL[c]}: {cnt[c]}' for c in ESKEN); pxs = 17
    while _tw(ctxt, pxs)[0] > CH_X1 - CH_X0 and pxs > 11: pxs -= 1
    teks('Objects in the room', CH_X0, 534, 17, DK, PUTIH, 1); teks(ctxt, CH_X0, 560, pxs, (0, 70, 140), PUTIH, 1)
    teks('Scenario: 3 table, 1 chair, 1 bed, 1 water gallon', CH_X0, 590, 13, (80, 80, 80))
    teks(f'A bar disappears when the object leaves the room', CH_X0, 616, 13, DK); teks(f'or is not seen for more than {N_HILANG:.0f} s.', CH_X0, 634, 13, DK)
    teks('Faded bar = not detected in the current frame.', CH_X0, 660, 13, (80, 80, 80))
    # ================= atas dan bawah
    cv2.rectangle(cvs, (0, 0), (CW, 34), (45, 45, 45), -1)
    teks(f'LIVE ZED 2 MAPPING   t = {t:5.1f} s     {fps:3.1f} FPS     {MS_LAST:3.0f} ms/frame (avg {MS_AVG:3.0f}, max {MS_MAX:3.0f})     objects in room: {len(objs)}', 10, 5, 19, (255, 255, 255))
    cv2.rectangle(cvs, (0, CH - 40), (CW, CH), (0, 120, 0) if fase.startswith('READY') else (0, 120, 215), -1); teks(fase, 10, CH - 33, 19, (255, 255, 255)); teks(info, 1210, CH - 31, 15, (255, 255, 255))
    return render_teks(cvs)

# ------------------------------------------------------------------ cek kamera tidak bergeser (ORB terhadap frame U2)
def cek_geser(bgr):
    """Geseran kamera terhadap rekaman U2: median geser pasangan titik INLIER (RANSAC homografi), piksel."""
    ref = cv2.imread(f'{TA}/gambar_peta_rapi/peta_3d/diagnosa_kursi/frame_U2_terang_f300.png')
    if ref is None: return None
    o = cv2.ORB_create(4000); g1, g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); k1, d1 = o.detectAndCompute(g1, None); k2, d2 = o.detectAndCompute(g2, None)
    if d1 is None or d2 is None: return None
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda x: x.distance)[:600]
    if len(m) < 30: return None
    pa = np.float32([k1[x.queryIdx].pt for x in m]); pb = np.float32([k2[x.trainIdx].pt for x in m]); H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    if H is None or inl is None or int(inl.sum()) < 20: return None
    ok = inl.ravel() > 0; return float(np.median(np.linalg.norm(pb[ok] - pa[ok], axis=1)))

# ------------------------------------------------------------------ point cloud, render 3D, ROS 2
STRIDE = 3
PALARR = np.zeros((256, 3), np.uint8)
for i_, n_ in names.items(): PALARR[i_] = WARNA.get(n_, (200, 200, 200))
PALARR[254] = (0, 140, 255)
def terang(c): return tuple(min(255, int(v * 1.2 + 40)) for v in c)
def bangun_awan(xyzc, clsmap):
    """Point cloud berwarna dalam bingkai ruangan, hanya di dalam ruang uji. Warna asli kamera; titik di dalam mask diberi warna kelas."""
    sub = xyzc[::STRIDE, ::STRIDE]; P_ = sub[:, :, :3].reshape(-1, 3); rgb = np.ascontiguousarray(sub[:, :, 3]).view(np.uint8).reshape(-1, 4)[:, :3]; cm = clsmap[::STRIDE, ::STRIDE].reshape(-1)
    ok = np.isfinite(P_).all(1); P_, rgb, cm = P_[ok], rgb[ok], cm[ok]; G = (P_ @ R.T + T).astype(np.float32)
    ok = (G[:, 0] >= -0.05) & (G[:, 0] <= LX + 0.05) & (G[:, 1] >= -0.05) & (G[:, 1] <= LY + 0.05) & (G[:, 2] >= -0.15) & (G[:, 2] <= 2.4)
    G, rgb, cm = G[ok], rgb[ok], cm[ok]; col = rgb[:, ::-1].copy(); has = cm != 255
    if has.any(): col[has] = PALARR[cm[has]]
    return G, col, cm
_VW = {}
def _fit(size, az, el):
    key = (size, az, el)
    if key not in _VW:
        a_, e_ = math.radians(az), math.radians(el); c = np.array([2.7, 1.8, 0.7]); cr = np.array([[x, y, z] for x in (0, LX) for y in (0, LY) for z in (0, 1.8)], float); d = cr - c
        f_ = d[:, 0] * math.cos(a_) + d[:, 1] * math.sin(a_); r_ = d[:, 0] * math.sin(a_) - d[:, 1] * math.cos(a_); up = d[:, 2] * math.cos(e_) + f_ * math.sin(e_)
        sc = min((size[0] - 10) / (r_.max() - r_.min()), (size[1] - 10) / (up.max() - up.min())); _VW[key] = (c, a_, e_, sc, size[0] / 2 - sc * (r_.max() + r_.min()) / 2, size[1] / 2 + sc * (up.max() + up.min()) / 2)
    return _VW[key]
def _proj(Pq, vw):
    c, a_, e_, sc, ox, oy = vw; d = np.asarray(Pq, float) - c; f_ = d[:, 0] * math.cos(a_) + d[:, 1] * math.sin(a_); r_ = d[:, 0] * math.sin(a_) - d[:, 1] * math.cos(a_)
    return r_ * sc + ox, oy - (d[:, 2] * math.cos(e_) + f_ * math.sin(e_)) * sc, -f_ * math.cos(e_) + d[:, 2] * math.sin(e_)
def render_awan(G, col, boxes, size, az=-35.0, el=36.0):
    W_, H_ = size; img = np.full((H_, W_, 3), 22, np.uint8); vw = _fit(size, az, el)
    u, v, dep = _proj(G, vw); o = np.argsort(dep); u = u[o].astype(np.int32); v = v[o].astype(np.int32); cc = col[o]
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        uu, vv = u + dx, v + dy; ok = (uu >= 0) & (uu < W_) & (vv >= 0) & (vv < H_); img[vv[ok], uu[ok]] = cc[ok]
    ru, rv, _ = _proj(np.array([[0, 0, 0], [LX, 0, 0], [LX, LY, 0], [0, LY, 0]]), vw); cv2.polylines(img, [np.stack([ru, rv], 1).astype(np.int32)], True, (220, 140, 60), 2, cv2.LINE_AA)
    labels = []
    for P2, z0, z1, colb, txt, th in boxes:
        n_ = len(P2); bu, bv, _ = _proj(np.c_[P2, np.full(n_, z0)], vw); tu, tv, _ = _proj(np.c_[P2, np.full(n_, z1)], vw)
        pb = np.stack([bu, bv], 1).astype(np.int32); pt = np.stack([tu, tv], 1).astype(np.int32); cv2.polylines(img, [pb], True, colb, th, cv2.LINE_AA); cv2.polylines(img, [pt], True, colb, th, cv2.LINE_AA)
        for i in range(n_): cv2.line(img, tuple(int(q) for q in pb[i]), tuple(int(q) for q in pt[i]), colb, 1, cv2.LINE_AA)
        labels.append((txt, int(pt[:, 0].mean()), int(pt[:, 1].min()), colb))
    cu, cv_, _ = _proj(np.array([list(T)]), vw); cc0 = (int(cu[0]), int(cv_[0])); cv2.circle(img, cc0, 6, (0, 0, 220), -1, cv2.LINE_AA); labels.append(('ZED 2 camera', cc0[0], cc0[1] - 4, (0, 0, 220)))
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im); placed = []
    for txt, x, y, colb in labels:
        w_, h_ = _tw(txt, 14)
        for dy in (0, -17, -34, 17):
            bx = (x - w_ // 2, y - h_ - 8 + dy, x + w_ // 2 + 4, y - 2 + dy)
            if bx[0] < 2 or bx[2] > W_ - 2 or bx[1] < 2 or bx[3] > H_ - 2: continue
            if any(not (bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1] or bx[1] > q[3]) for q in placed): continue
            placed.append(bx); dr.text((bx[0], bx[1]), txt, font=_font(14), fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0)); break
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
def label_penuh(ov, lab):
    """Label kelas + skor + jarak pada gambar kamera ukuran penuh (untuk video dan topik ROS)."""
    im = Image.fromarray(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im); placed = []
    for tx, cf, x0, y0, colr, dm in sorted(lab, key=lambda l: -l[1]):
        s_ = f'{tx} {cf:.2f}  {dm:.1f} m'; w_, h_ = _tw(s_, 24)
        for dy in (-36, -68, -100, 4, 36):
            yy = y0 + dy; bx = (x0, yy, x0 + w_ + 6, yy + h_ + 10)
            if yy < 0 or bx[3] > 719 or bx[2] > 1279: continue
            if any(not (bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1] or bx[1] > q[3]) for q in placed): continue
            placed.append(bx); dr.text((x0, yy), s_, font=_font(24), fill=(255, 150, 0) if tx == 'person' else (255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0)); break
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
def mat2quat(Rm):
    t_ = np.trace(Rm)
    if t_ > 0: s_ = math.sqrt(t_ + 1.0) * 2; return ((Rm[2, 1] - Rm[1, 2]) / s_, (Rm[0, 2] - Rm[2, 0]) / s_, (Rm[1, 0] - Rm[0, 1]) / s_, 0.25 * s_)
    if Rm[0, 0] > Rm[1, 1] and Rm[0, 0] > Rm[2, 2]: s_ = math.sqrt(1.0 + Rm[0, 0] - Rm[1, 1] - Rm[2, 2]) * 2; return (0.25 * s_, (Rm[0, 1] + Rm[1, 0]) / s_, (Rm[0, 2] + Rm[2, 0]) / s_, (Rm[2, 1] - Rm[1, 2]) / s_)
    if Rm[1, 1] > Rm[2, 2]: s_ = math.sqrt(1.0 + Rm[1, 1] - Rm[0, 0] - Rm[2, 2]) * 2; return ((Rm[0, 1] + Rm[1, 0]) / s_, 0.25 * s_, (Rm[1, 2] + Rm[2, 1]) / s_, (Rm[0, 2] - Rm[2, 0]) / s_)
    s_ = math.sqrt(1.0 + Rm[2, 2] - Rm[0, 0] - Rm[1, 1]) * 2; return ((Rm[0, 2] + Rm[2, 0]) / s_, (Rm[1, 2] + Rm[2, 1]) / s_, 0.25 * s_, (Rm[1, 0] - Rm[0, 1]) / s_)
KELAS25 = [model.names[i] for i in sorted(model.names)]
NAMA_ID = {c: i for i, c in enumerate(KELAS25)}
LOGODDS = np.zeros((108, 72), np.float32)
def update_hunian(G):
    """Hunian 5 cm (aturan peta: terisi 0,15 <= z <= 1,8 m, lantai z < 0,15 = kosong; log-odds +0,85 / -0,40, batas +-4). Kembalikan string 'data[iy*108+ix]': 0 belum diketahui, 1 kosong, 2 terisi."""
    ix = np.floor(G[:, 0] / 0.05).astype(int); iy = np.floor(G[:, 1] / 0.05).astype(int); ok = (ix >= 0) & (ix < 108) & (iy >= 0) & (iy < 72); ix, iy, z = ix[ok], iy[ok], G[ok, 2]
    occ = np.zeros((108, 72), bool); fr = np.zeros((108, 72), bool); b = (z >= 0.15) & (z <= 1.8); occ[ix[b], iy[b]] = True; fr[ix[z < 0.15], iy[z < 0.15]] = True; fr &= ~occ
    LOGODDS[occ] = np.minimum(LOGODDS[occ] + 0.85, 4.0); LOGODDS[fr] = np.maximum(LOGODDS[fr] - 0.40, -4.0)
    st = np.zeros((108, 72), np.uint8); st[LOGODDS >= 0.85] = 2; st[LOGODDS <= -0.85] = 1
    return ''.join(map(str, st.T.ravel().tolist()))
def bangun_um(tr, t, fr, n_pc, geser_px):
    objs = []; lain = [] if a.topik_skenario_saja else [k for k in tr.aktif() if k.cls not in SLOTS]
    for k in list(tr.aktif_tampil()) + lain:
        P2 = np.asarray(k.poly()); l_, w_ = (max(k.w, k.h), min(k.w, k.h)); sd = np.array([P2[(i + 1) % len(P2)] - P2[i] for i in range(len(P2))]); ep = max(sd, key=lambda v: float(np.hypot(*v)))
        objs.append({'id': int(k.id), 'name': (k.nama or f"{k.cls.replace('_', ' ').capitalize()} #{k.id}"), 'in_scenario': bool(k.cls in SLOTS), 'class': k.cls, 'class_id': int(NAMA_ID.get(k.cls, -1)), 'confidence': round(float(k.skor_now), 4), 'confidence_mean': round(float(k.conf), 4), 'status': ('moving' if k.status == 'bergerak' else 'present'), 'moved': bool(k.pernah_pindah),
                     'position': {'x': round(float(k.x), 4), 'y': round(float(k.y), 4), 'z': round(float((k.z0 + k.z1) / 2), 4)}, 'yaw': round(float(math.atan2(ep[1], ep[0])), 4), 'dimensions': {'l': round(float(l_), 4), 'w': round(float(w_), 4), 'h': round(float(k.z1 - k.z0), 4)},
                     'z_base': round(float(k.z0), 4), 'z_top': round(float(k.z1), 4), 'polygon': [[round(float(a_), 4), round(float(b_), 4)] for a_, b_ in P2]})
    cnt = {c: sum(1 for o in objs if o['class'] == c) for c in sorted({o['class'] for o in objs} | set(ESKEN))}
    return {'timestamp': round(time.time(), 3), 'frame_id': 'room', 'frame_index': int(fr), 't_s': round(float(t), 2), 'source': 'peta_skenario_live.py (ZED 2, model T1T2_seg25_B)', 'scenario': {c: ESKEN[c] for c in ESKEN}, 'count': cnt, 'n_objects': len(objs),
            'rule_lost_s': N_HILANG, 'rule_inside': 'object center inside 0<=x<=5.4, 0<=y<=3.6 m; removed when outside or not seen > rule_lost_s', 'camera': {'x': round(float(T[0]), 3), 'y': round(float(T[1]), 3), 'z_calib': round(float(T[2]), 3), 'z_lens_measured': 2.4}, 'camera_shift_px': (None if geser_px is None else round(float(geser_px), 1)),
            'objects': objs, 'classes': [{'id': i, 'name': c} for i, c in enumerate(KELAS25)], 'note': 'x right along 5.4 m wall, y along 3.6 m wall, z up; origin = K1; meters; yaw = long side of box (rad)'}
class RosPub:
    """Penerbit ROS 2 di PROSES TERPISAH (scripts/ros_pub_proc.py) lewat pipa: loop deteksi tidak tertahan. Frame dilewati bila penerbit masih sibuk."""
    def __init__(s):
        import subprocess, queue as _q, threading as _th, struct as _st
        s.st = _st; s.proc = subprocess.Popen([sys.executable, f'{TA}/scripts/ros_pub_proc.py'], stdin=subprocess.PIPE)
        s.proc.stdin.write((json.dumps(dict(T=[float(v) for v in T], R=R.tolist())) + '\n').encode()); s.proc.stdin.flush()
        s.q = _q.Queue(maxsize=1); s.Full = _q.Full; s.ms_last = 0.0; s.th = _th.Thread(target=s._loop, daemon=True); s.th.start()
    def publish(s, G, col, ovl, boxes, tr, orang, t, um=None, occ=None):      # tidak menunggu
        try: s.q.put_nowait((G, col, ovl, boxes, list(tr.events), list(orang), t, um, occ))
        except s.Full: pass
    def _loop(s):
        while True:
            item = s.q.get()
            if item is None: break
            t0_ = time.perf_counter(); G, col, ovl, boxes, events, orang, t, um, occ = item
            try:
                arr = np.empty(len(G), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<f4')]); arr['x'], arr['y'], arr['z'] = G[:, 0], G[:, 1], G[:, 2]
                arr['rgb'] = ((col[:, 2].astype(np.uint32) << 16) | (col[:, 1].astype(np.uint32) << 8) | col[:, 0].astype(np.uint32)).view('<f4'); pc = arr.tobytes(); im = ovl.tobytes()
                meta = dict(um=um, occ=occ, n_pc=len(pc), n_im=len(im), t=float(t), boxes=[dict(poly=np.asarray(P2).tolist(), z0=float(z0), z1=float(z1), col=[int(v) for v in colb], txt=txt, th=int(th)) for P2, z0, z1, colb, txt, th in boxes], events=[list(e) for e in events], orang=orang)
                mj = json.dumps(meta).encode(); s.proc.stdin.write(s.st.pack('<Q', len(mj)) + mj + pc + im); s.proc.stdin.flush()
            except Exception as e_: print('ROS pipe error:', repr(e_), flush=True)
            s.ms_last = (time.perf_counter() - t0_) * 1000
    def close(s):
        try: s.q.put_nowait(None)
        except Exception: pass
        try: s.proc.stdin.close(); s.proc.wait(timeout=5)
        except Exception: pass

def _parse_sim(txt):
    if not txt: return None
    v = [float(x) for x in txt.split(',')]; return dict(t0=v[0], x=v[1], y=v[2], t1=(v[3] if len(v) > 3 else 1e9))
SIM_LUAR = _parse_sim(a.sim_luar); SIM_SEMBUNYI = _parse_sim(a.sim_sembunyi)
def terapkan_sim(dets, luar, t):
    """HANYA untuk uji tanpa kamera: meja di dekat (x,y) KELUAR ruang (digeser +6 m) atau TIDAK TERLIHAT pada selang [t0, t1). Ditandai di bar bawah."""
    dets = list(dets); luar = list(luar)
    for sim, mode in ((SIM_LUAR, 'luar'), (SIM_SEMBUNYI, 'sembunyi')):
        if sim and sim['t0'] <= t < sim['t1']:
            for d in list(dets):
                if d['cls'] == 'table' and math.hypot(d['x'] - sim['x'], d['y'] - sim['y']) < 0.9:
                    dets.remove(d)
                    if mode == 'luar': luar.append(dict(d, x=(LX + 0.3 if d['x'] > LX / 2 else -0.3)))
    return dets, luar
RT_NODEPTH = sl.RuntimeParameters(); RT_NODEPTH.enable_depth = False
# ------------------------------------------------------------------ loop utama
TL_PREV = 0.0; tr = Pelacak(); t0 = time.time(); n = 0; fps = 0.0; tfps = time.time(); geser = None; vw = None; ms_pc = ms_ros = 0.0; npts = 0; rospub = None; WIN = 'Live semantic map - U2 (q = quit, s = save image)'; sn_t = -99; frame_idx = 0
if a.tampil:
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, CW, CH); cv2.moveWindow(WIN, 0, 0)
    try: cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception: pass

def mulai_rekam():
    if a.sumber == 'kamera' and a.rekam_svo:
        try: print('rekam SVO:', cam.enable_recording(sl.RecordingParameters(f'{out}/rekam.svo2', sl.SVO_COMPRESSION_MODE.H264)))
        except Exception as e: print('rekam SVO gagal:', e)

def preview():
    """Tampilan kamera langsung SEBELUM mulai. Tidak ada deteksi, pelacakan, atau perekaman. ENTER = mulai, q = batal."""
    cp = cam.get_camera_information().camera_configuration.calibration_parameters.left_cam; fx, fy, cx0, cy0 = cp.fx, cp.fy, cp.cx, cp.cy
    def proj(Pm): C = (np.asarray(Pm, float) - T) @ R; return np.stack([fx * C[:, 0] / C[:, 2] + cx0, fy * C[:, 1] / C[:, 2] + cy0], 1).astype(int)
    kk = {'K1': (0, 0, 0), 'K2': (5.4, 0, 0), 'K3': (5.4, 2.67, 0), 'K4': (2.4, 1.8, 0), 'K5': (2.4, 0, 0)}; room = [(0, 0, 0), (5.4, 0, 0), (5.4, 3.6, 0), (0, 3.6, 0)]
    kosong = Pelacak(); g = None; i = 0; print('PREVIEW tampil di monitor. Menunggu ENTER. Belum merekam.')
    while True:
        if cam.grab() != sl.ERROR_CODE.SUCCESS: time.sleep(0.05); continue
        cam.retrieve_image(img_m, sl.VIEW.LEFT); im = np.ascontiguousarray(img_m.get_data()[:, :, :3]).copy(); i += 1
        if i % 20 == 1: g = cek_geser(im)
        cv2.polylines(im, [proj(room)], True, (156, 78, 31), 3, cv2.LINE_AA)
        for nm, pt in kk.items():
            u, v = proj([pt])[0]; cv2.drawMarker(im, (int(u), int(v)), (0, 0, 255), cv2.MARKER_DIAMOND, 16, 2); teks_cv(im, nm, (int(u) + 10, int(v) - 8), 0.6, (255, 255, 255))
        ok = g is not None and g <= 12; txt = 'geser kamera terhadap rekaman U2: ' + ('?' if g is None else f'{g:.1f} px') + ('  (OK)' if ok else ('  (PERIKSA: kamera bergeser?)' if g is not None else ''))
        cvs = gambar_peta(kosong, 0.0, 'PREVIEW - BELUM MEREKAM, BELUM MEMETAKAN.   Tekan ENTER untuk MULAI (baseline 10 dtk, lalu pindahkan benda)', 0.0, im, txt)
        cv2.rectangle(cvs, (0, 0), (CW, 40), (60, 60, 60), -1); teks(cvs, 'PETA SEMANTIK LANGSUNG  U2  -  PREVIEW (peta mulai terisi setelah ENTER)', (10, 27), 0.65, (255, 255, 255))
        cv2.imshow(WIN, cvs); k = cv2.waitKey(1) & 0xFF
        if k in (13, 10): return True
        if k not in (255, 0): print(f'[preview] tombol diterima: kode {k}', flush=True)

if a.tampil and a.sumber == 'kamera' and not a.tanpa_preview and not a.tunggu_enter:
    if not preview():
        print('dibatalkan sebelum mulai'); f_kej.close(); f_jej.close(); cam.close(); cv2.destroyAllWindows(); sys.exit(0)
    mulai_rekam(); t0 = time.time(); tfps = time.time(); print('MULAI (ENTER ditekan)')
else: mulai_rekam(); t0 = time.time(); tfps = time.time()
bag_proc = None
if not a.tanpa_ros:
    try:
        rospub = RosPub(); print('ROS 2 aktif: /zed_live/points, /zed_live/mask_image, /zed_live/objects, TF room->zed2_left_camera', flush=True)
        if a.bag:
            import subprocess; bag_proc = subprocess.Popen(['ros2', 'bag', 'record', '-o', f'{out}/bag', '/zed_live/points', '/zed_live/mask_image', '/zed_live/objects', '/tf_static'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print('rosbag2 merekam ke', f'{out}/bag')
    except Exception as e_: print('ROS 2 tidak aktif:', repr(e_)); rospub = None
vw = cv2.VideoWriter(f'{out}/video_komposit.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 5, (CW, CH)); vk = cv2.VideoWriter(f'{out}/video_mask_kamera.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 5, (1280, 720)); vt = 0.0
import queue as _qv, threading as _thv
VQ = _qv.Queue(maxsize=6)
def _vloop():
    while True:
        it = VQ.get()
        if it is None: break
        vw.write(it[0]); vk.write(it[1])
th_v = _thv.Thread(target=_vloop, daemon=True); th_v.start()
try:
    while True:
        if a.sumber == 'svo' and a.salto > 1 and frame_idx > 0:
            for _ in range(a.salto - 1): cam.grab(RT_NODEPTH)
        tl0 = time.perf_counter()
        if cam.grab() != sl.ERROR_CODE.SUCCESS: print('tidak ada frame baru; berhenti', flush=True); break
        if a.sumber == 'topik' and frame_idx == 0: t0 = time.time()      # baseline dihitung dari frame pertama yang diterima
        if a.sumber in ('kamera', 'topik'): t = time.time() - t0
        else:
            tsn = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            if frame_idx == 0: TS0 = tsn
            t = (tsn - TS0) / 1e9 if tsn else frame_idx / 15.0
        frame_idx += 1
        if t > a.durasi: break
        cam.retrieve_image(img_m, sl.VIEW.LEFT); cam.retrieve_measure(xyz_m, sl.MEASURE.XYZRGBA)
        bgr = np.ascontiguousarray(img_m.get_data()[:, :, :3]); xyzc = xyz_m.get_data(); xyz = xyzc[:, :, :3]
        if geser is None: geser = cek_geser(bgr); print('geser kamera terhadap rekaman U2 (ORB, piksel, median):', geser)
        tg1 = time.perf_counter(); dets, ov, orang, CAM_LAB, clsmap, luar = deteksi(bgr, xyz); dets, luar = terapkan_sim(dets, luar, t); tg2 = time.perf_counter(); ORANG_NOW = orang
        for o_ in orang: ORANG_TRAIL.append((t, o_['x'], o_['y'])); w_ora.writerow([f'{t:.1f}', f"{o_['x']:.3f}", f"{o_['y']:.3f}", f"{o_['conf']:.2f}"])
        tr.baseline = t < a.baseline; tr.update(dets, t, luar); n += 1; tg3 = time.perf_counter()
        tp0 = time.perf_counter(); boxes = [(k.poly(), k.z0, k.z1, terang(WARNA.get(k.cls, (200, 200, 200))), k.nama, 2) for k in tr.aktif_tampil()]
        if rospub: G_, colp_, cm_ = bangun_awan(xyzc, clsmap); npts = len(G_)
        ms_pc = (time.perf_counter() - tp0) * 1000; ovl = label_penuh(ov, CAM_LAB)
        if rospub:
            hun = update_hunian(G_); rospub.publish(G_, colp_, ovl, boxes, tr, orang, t, bangun_um(tr, t, n, npts, geser), dict(resolution=0.05, origin=[0.0, 0.0], width=108, height=72, frame='room', data=hun, code='0=unknown,1=free,2=occupied', order='data[iy*width+ix]; ix along x, iy along y'))
        ms_ros = rospub.ms_last if rospub else 0.0
        if n % 5 == 0: fps = 5 / max(time.time() - tfps, 1e-3); tfps = time.time()
        for k in tr.aktif():
            if n % 3 == 0: w_jej.writerow([f'{t:.1f}', k.id, k.cls, k.status, f'{k.x:.3f}', f'{k.y:.3f}', f'{k.conf:.2f}', k.nama])
        fase = (f'BASELINE {max(a.baseline - t, 0):2.0f} s: do not move objects, do not touch the camera' if tr.baseline else 'READY: move one object, release 3 s  (q = quit)')
        if SIM_LUAR and SIM_LUAR['t0'] <= t < SIM_LUAR['t1']: fase += '   [SIM: table outside]'
        if SIM_SEMBUNYI and SIM_SEMBUNYI['t0'] <= t < SIM_SEMBUNYI['t1']: fase += '   [SIM: table hidden]'
        info = (f'camera shift {geser:.1f} px' + (' (!)' if geser > 12 else '')) if geser is not None else ''
        cvs = gambar_peta(tr, t, fase, fps, ov, info)
        while vt <= t: VQ.put((cvs, ovl)); vt += 0.2      # video berpatokan waktu nyata (5 gambar/dtk)
        if t - sn_t >= 10 or (tr.events and tr.events[-1][0] == t): cv2.imwrite(f'{out}/snap_{t:06.1f}s.png', cvs); sn_t = t
        tg4 = time.perf_counter(); tot = (tl0 - TL_PREV) * 1000 if TL_PREV else (tg4 - tl0) * 1000; TL_PREV = tl0
        if n > 1: MS_LIST.append(tot); MS_LAST = tot; MS_AVG = sum(MS_LIST) / len(MS_LIST); MS_MAX = max(MS_LIST)
        w_ms.writerow([n, f'{t:.2f}', f'{tot:.1f}', f'{(tg1 - tl0) * 1000:.1f}', f'{(tg2 - tg1) * 1000:.1f}', f'{(tg3 - tg2) * 1000:.1f}', f'{(tg4 - tg3) * 1000:.1f}', len(tr.aktif()), len(orang), f'{ms_pc:.1f}', f'{ms_ros:.1f}', npts]); f_ms.flush()
        if a.tampil:
            cv2.imshow(WIN, cvs); kk = cv2.waitKey(1) & 0xFF
            if kk == ord('q'): break
            if kk == ord('s'): cv2.imwrite(f'{out}/snap_manual_{t:06.1f}s.png', cvs)
finally:
    akhir = tr.aktif(); T_akhir = (time.time() - t0) if a.sumber in ('kamera', 'topik') else frame_idx / 15
    VQ.put(None); th_v.join(timeout=30)
    if vw: vw.release()
    try: vk.release()
    except Exception: pass
    cv2.imwrite(f'{out}/peta_akhir.png', gambar_peta(tr, T_akhir if a.sumber in ('kamera', 'topik') else t, 'AKHIR', fps, np.zeros((720, 1280, 3), np.uint8), '')) if 't' in dir() else None
    json.dump(dict(waktu_detik=round(T_akhir, 1), frame=n, objek=[dict(id=k.id, kelas=k.cls, status=k.status, x=round(k.x, 3), y=round(k.y, 3), panjang=round(max(k.w, k.h), 3), lebar=round(min(k.w, k.h), 3), skor=round(k.conf, 2), pernah_pindah=k.pernah_pindah) for k in akhir]), open(f'{out}/peta_terakhir.json', 'w'), indent=1)
    cnt = {}
    for k in akhir: cnt[k.cls] = cnt.get(k.cls, 0) + 1
    with open(f'{out}/ringkasan.md', 'w') as f:
        f.write(f'# Rekaman peta langsung U2\n\n- sumber: {a.sumber}; durasi {T_akhir:.1f} dtk; frame diproses {n}; FPS rata-rata {n / max(T_akhir, 1e-3):.2f}\n- geser kamera terhadap rekaman U2 (ORB, median, piksel): {geser}\n- bobot {a.bobot}; conf {a.conf}; kalibrasi {a.kal}\n- aturan pelacak: asosiasi <= {R_ASOC} m; ada setelah {N_KONF} deteksi; hilang setelah {T_HILANG} dtk (furnitur {T_HILANG_STAT} dtk); PINDAH bila bergeser > {GESER_MIN} m lalu diam {T_DIAM} dtk, atau hilang di A dan muncul di B dalam {T_PASANG} dtk\n- baseline (tanpa kejadian): {a.baseline} dtk pertama\n\n## Objek di akhir\n')
        for c, v in sorted(cnt.items()): f.write(f'- {c}: {v}\n')
        f.write('\n## Kejadian\n\n| t (dtk) | jenis | kelas | dari (x;y) | ke (x;y) | jarak (m) |\n|---|---|---|---|---|---|\n')
        for e in tr.events: f.write(f"| {e[0]:.1f} | {e[1]} | {e[2]} | {'' if not e[3] else '%.2f;%.2f' % e[3]} | {'' if not e[4] else '%.2f;%.2f' % e[4]} | {'' if e[5] is None else '%.2f' % e[5]} |\n")
        if not tr.events: f.write('| (tidak ada kejadian tercatat) | | | | | |\n')
    f_ms.close()
    try:
        if bag_proc: bag_proc.terminate()
        if rospub: rospub.close()
    except Exception: pass
    with open(f'{out}/ringkasan.md', 'a') as f:
        npin = sum(1 for e in tr.events if e[1] == 'MOVED'); f.write(f'\n## Ringkasan kinerja\n\n- durasi {T_akhir:.1f} dtk; kejadian PINDAH {npin} (MUNCUL/HILANG {len(tr.events) - npin})\n- ms per iterasi: rata-rata {MS_AVG:.0f}, maksimum {MS_MAX:.0f}; FPS rata-rata {n / max(T_akhir, 1e-3):.2f}\n- kursi di peta pada akhir: {sum(1 for k in akhir if k.cls == "chair")}\n- person tidak dimasukkan ke peta (hanya posisi di posisi_orang.csv); deteksi yang menimpa badan orang (>50%) dibuang\n\n## File\n\n')
        for fn in sorted(os.listdir(out)): f.write(f'- {out}/{fn}\n')
    f_kej.close(); f_jej.close(); f_ora.close()
    try: cam.disable_recording()
    except Exception: pass
    cam.close(); cv2.destroyAllWindows(); print('selesai ->', out)
