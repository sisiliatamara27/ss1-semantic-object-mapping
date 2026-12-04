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
ap.add_argument('--sumber', default='kamera', choices=['kamera', 'svo']); ap.add_argument('--svo', default='')
ap.add_argument('--durasi', type=float, default=150); ap.add_argument('--tampil', action='store_true'); ap.add_argument('--rekam-svo', action='store_true')
ap.add_argument('--kal', default=f'{TA}/ukur_20261130/sesi/U2_terang_kalibrasi.json'); ap.add_argument('--bobot', default=f'{TA}/runs/T1T2_seg25_B/weights/best.pt')
ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--baseline', type=float, default=8.0); ap.add_argument('--fps-kamera', type=int, default=15)
ap.add_argument('--orang-bobot', default=f'{TA}/yolov8n-seg.pt'); ap.add_argument('--tunggu-enter', action='store_true', help='kamera BARU dinyalakan setelah ENTER di jendela SIAP'); ap.add_argument('--orang-di-peta', action='store_true'); ap.add_argument('--tanpa-ros', action='store_true'); ap.add_argument('--bag', action='store_true', help='rekam topik ROS ke rosbag2'); ap.add_argument('--tanpa-preview', action='store_true'); ap.add_argument('--keluar', default=''); a = ap.parse_args()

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
f_kej = open(f'{out}/kejadian.csv', 'w', newline=''); w_kej = csv.writer(f_kej); w_kej.writerow(['t_s', 'event', 'class', 'from_x', 'from_y', 'to_x', 'to_y', 'distance_m', 'object_id'])
f_ora = open(f'{out}/posisi_orang.csv', 'w', newline=''); w_ora = csv.writer(f_ora); w_ora.writerow(['t_s', 'x', 'y', 'score'])
f_ms = open(f'{out}/ms_per_frame.csv', 'w', newline=''); w_ms = csv.writer(f_ms); w_ms.writerow(['frame', 't_s', 'ms_total_iteration', 'ms_grab_frame', 'ms_detection', 'ms_tracker', 'ms_draw_record_show', 'map_objects', 'persons_detected', 'ms_pointcloud_render', 'ms_ros_publish', 'cloud_points'])
MS_LAST = MS_AVG = MS_MAX = 0.0; MS_LIST = []
f_jej = open(f'{out}/jejak_objek.csv', 'w', newline=''); w_jej = csv.writer(f_jej); w_jej.writerow(['t_s', 'object_id', 'class', 'status', 'x', 'y', 'score'])

# ------------------------------------------------------------------ model + kamera (urutan seperti node: torch dulu, baru ZED)
torch.zeros(8, 8, device='cuda') @ torch.zeros(8, 8, device='cuda')
pmodel = YOLO(a.orang_bobot); pmodel.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, device=0, verbose=False)
model = YOLO(a.bobot); names = model.names; model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=vp.P1['imgsz'], device=0, verbose=False); torch.cuda.synchronize()
init = sl.InitParameters(); init.depth_mode = sl.DEPTH_MODE.NEURAL; init.coordinate_units = sl.UNIT.METER
if a.sumber == 'svo': init.set_from_svo_file(a.svo); init.svo_real_time_mode = False
else: init.camera_resolution = sl.RESOLUTION.HD720; init.camera_fps = a.fps_kamera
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
cam = sl.Camera(); st = cam.open(init)
if st != sl.ERROR_CODE.SUCCESS: sys.exit(f'GAGAL membuka {a.sumber}: {st} (kamera dipakai proses lain?)')
if False:      # perekaman SVO dimulai setelah ENTER (lihat mulai_rekam)
    try:
        r_ = cam.enable_recording(sl.RecordingParameters(f'{out}/rekam.svo2', sl.SVO_COMPRESSION_MODE.H264)); print('rekam SVO:', r_)
    except Exception as e: print('rekam SVO gagal:', e)
XMIN, YMIN = -0.95, -0.12
img_m, xyz_m = sl.Mat(), sl.Mat()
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

# ------------------------------------------------------------------ pelacak (stabil)
LAPIS_STATIS = f'{TA}/gambar_peta_rapi/peta_U2_ukuran_nyata/final_rapi/data/unified_map_rapi_U2_terang.json'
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

class Statis:      # lapisan statis = peta dasar U2 (furnitur tidak ikut bergerak)
    stat = True
    def __init__(s, o): s.cls = o['class']; s.id = -1; s.x, s.y = o['kotak_pusat']; s.w, s.h = o['dimensions']['l'], o['dimensions']['w']; s.status = 'ada'; s.conf = o['confidence']; s._p = np.array(o['kotak_sudut'], float); s.z0, s.z1 = max(o.get('dasar_p5', 0.0), 0.0), o.get('tinggi_p95', 0.8)
    def poly(s): return s._p
STATIS_OBJ = []
try:
    STATIS_OBJ = [Statis(o) for o in json.load(open(LAPIS_STATIS))['objects'] if o['class'] in STAT]
except Exception as e_: print('lapisan statis tidak terbaca:', e_)
print('lapisan statis (peta dasar U2):', [(o.cls) for o in STATIS_OBJ], flush=True)

class Track:
    stat = False
    def __init__(s, i, c, d, t):
        s.id, s.cls = i, c; s.obs = [(t, d['x'], d['y'], d['w'], d['h'], d['ang'])]; s.confs = [d['conf']]; s.conf = d['conf']; s.z = d['z']; s.z0, s.z1 = d['z0'], d['z1']
        s.x, s.y, s.w, s.h, s.ang = d['x'], d['y'], d['w'], d['h'], d['ang']; s.first = s.last = t; s.hits = 1; s.status = 'tentatif'
        s.path = [(t, s.x, s.y)]; s.anchor = None; s.diam_sejak = None; s.pernah_pindah = False; s.t_hilang = None
    def terbaru(s, d, t):
        s.obs = (s.obs + [(t, d['x'], d['y'], d['w'], d['h'], d['ang'])])[-9:]; s.confs = (s.confs + [d['conf']])[-10:]; s.conf = float(np.mean(s.confs)); s.z = d['z']; s.z0 = 0.7 * s.z0 + 0.3 * d['z0']; s.z1 = 0.7 * s.z1 + 0.3 * d['z1']; s.last = t; s.hits += 1
        mx = float(np.median([q[1] for q in s.obs])); my = float(np.median([q[2] for q in s.obs]))
        if math.hypot(mx - s.x, my - s.y) > DEADBAND: s.x, s.y = mx, my          # posisi tampilan hanya berubah bila geser nyata
        if s.hits <= 12 or s.status == 'bergerak':                                # ukuran dan sudut dikunci setelah terkonfirmasi
            s.w = float(np.median([q[3] for q in s.obs])); s.h = float(np.median([q[4] for q in s.obs])); a2 = np.radians(2 * np.array([q[5] for q in s.obs])); s.ang = math.degrees(math.atan2(np.sin(a2).mean(), np.cos(a2).mean()) / 2)
        s.path.append((t, s.x, s.y))
    def poly(s):
        P_ = cv2.boxPoints(((s.x, s.y), (max(s.w, 0.04), max(s.h, 0.04)), s.ang)); C_ = potong_ruang(P_); return C_ if len(C_) >= 3 else P_

class Pelacak:
    def __init__(s): s.tr = []; s.n = 0; s.events = []; s.hilang_p = []; s.muncul_p = []; s.baseline = True
    def log(s, t, jenis, c, dari=None, ke=None, d=None, i=None):
        s.events.append((t, jenis, c, dari, ke, d)); fm = lambda p: ['', ''] if not p else [f'{p[0]:.2f}', f'{p[1]:.2f}']
        w_kej.writerow([f'{t:.1f}', jenis, c, *fm(dari), *fm(ke), '' if d is None else f'{d:.2f}', i if i is not None else '']); f_kej.flush()
    def update(s, dets, t, orang=()):
        pakai = set()
        for d in sorted(dets, key=lambda d: -d['conf']):
            if d['cls'] in STAT: continue
            best, bd = None, R_ASOC
            for k in s.tr:
                if k.cls != d['cls'] or id(k) in pakai or k.status == 'hilang': continue
                dd = math.hypot(k.x - d['x'], k.y - d['y'])
                if dd <= bd: best, bd = k, dd
            if best is None:      # hidupkan lagi objek yang baru hilang di dekatnya (bukan objek baru)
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
                k.status = 'ada'; k.anchor = (k.x, k.y)
                lama_ = [o for o in s.tr if o is not k and o.cls == k.cls and o.status in ('ada', 'bergerak') and t - o.last > 2.0 and math.hypot(o.x - k.x, o.y - k.y) <= 1.5]
                if lama_ and not s.baseline:      # objek lama tidak terlihat >2 dtk, objek kelas sama muncul <= 1,5 m: itu perpindahan (bukan objek baru)
                    o = min(lama_, key=lambda o: math.hypot(o.x - k.x, o.y - k.y)); s.log(t, 'MOVED', k.cls, dari=(o.x, o.y), ke=(k.x, k.y), d=math.hypot(o.x - k.x, o.y - k.y), i=k.id); k.pernah_pindah = True; s.tr.remove(o)
                elif not s.baseline: s.log(t, 'APPEARED', k.cls, ke=(k.x, k.y), i=k.id); s.muncul_p.append((t, k.cls, (k.x, k.y), k.id)); s.pasang(t)
        for i, k1 in enumerate(list(s.tr)):      # gabungkan pelacak kelas sama yang saling mendekat
            for k2 in list(s.tr)[i + 1:]:
                if k1 in s.tr and k2 in s.tr and k1.cls == k2.cls and k1.status != 'hilang' and k2.status != 'hilang' and math.hypot(k1.x - k2.x, k1.y - k2.y) < 0.20: s.tr.remove(k2 if k1.hits >= k2.hits else k1)
        for k in list(s.tr):
            if k.status == 'tentatif' and t - k.last > 3.0: s.tr.remove(k); continue
            if k.status in ('ada', 'bergerak') and t - k.last > T_HILANG:
                if any(math.hypot(k.x - o_['x'], k.y - o_['y']) < 0.9 for o_ in orang): continue      # tertutup/dipegang orang: tahan, bukan hilang
                k.status = 'hilang'; k.t_hilang = t
                if not s.baseline: s.log(t, 'DISAPPEARED', k.cls, dari=(k.x, k.y), i=k.id); s.hilang_p.append((t, k.cls, (k.x, k.y), k.id)); s.pasang(t)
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
    def pasang(s, t):      # hilang di A + muncul di B (kelas sama, <= 12 dtk) -> PINDAH
        for h in list(s.hilang_p):
            for m in list(s.muncul_p):
                if h[1] == m[1] and h[3] != m[3]:
                    d = math.hypot(h[2][0] - m[2][0], h[2][1] - m[2][1])
                    if GESER_MIN < d <= 1.5: s.log(t, 'MOVED', h[1], dari=h[2], ke=m[2], d=d, i=m[3]); s.hilang_p.remove(h); s.muncul_p.remove(m); return      # pasangan hilang/muncul > 1,5 m dianggap objek berbeda
    def aktif(s): return [k for k in s.tr if k.status in ('ada', 'bergerak') and k.conf >= SKOR_TAMPIL]

# ------------------------------------------------------------------ deteksi per frame
def deteksi(bgr, xyz):
    """Orang (COCO) dan objek (25 kelas). Operasi hanya pada kotak pembatas tiap mask (cepat); mask dibinarkan di GPU sebelum dipindah ke CPU."""
    out_ = []; ov = bgr.copy(); orang = []; pm_all = np.zeros(bgr.shape[:2], bool); lab = []; clsmap = np.full(bgr.shape[:2], 255, np.uint8)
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
            G = pts @ R.T + T; sb = sub.astype(bool); warna(sb, x0, y0, w_, h_, (0, 140, 255), 0.55, 254); pm_all[y0:y0 + h_, x0:x0 + w_] |= sb
            orang.append(dict(x=float(np.median(G[:, 0])), y=float(np.median(G[:, 1])), conf=float(cf))); lab.append(('person', float(cf), x0, y0, (0, 140, 255), float(np.median(np.linalg.norm(pts, axis=1)))))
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
            col = WARNA.get(cn, (200, 200, 200)); warna(sb, x0, y0, w_, h_, col, 0.45, int(c)); lab.append((cn, float(cf), x0, y0, (255, 255, 255), float(np.median(np.linalg.norm(pts, axis=1)))))
            if cn in STAT or not (0.03 <= cx <= LX - 0.03 and 0.03 <= cy <= LY - 0.03): continue      # statis = lapisan peta dasar; di luar ruang uji diabaikan
            if cn not in STAT:      # buang titik terseret kedalaman: jendela 0,5 m dari sisi terdekat kamera
                dxy = np.hypot(G[:, 0] - T[0], G[:, 1] - T[1]); G = G[dxy <= np.percentile(dxy, 3) + 0.5]
            if len(G) >= 10:
                rect, _ = va.jejak(G[:, :2]); (rx, ry), (rw, rh), ang = rect; w2, h2 = max(rw, rh), min(rw, rh); ang = ang if rw >= rh else ang + 90.0
            else: rx, ry, w2, h2, ang = cx, cy, 0.1, 0.1, 0.0
            if cn == 'chair': w2 = h2 = LW_KURSI
            elif max(w2, h2) > 0.9: continue      # kotak terlalu besar untuk benda kecil = titik terseret
            zz0, zz1 = (float(v) for v in np.percentile(G[:, 2], [5, 95])) if len(G) else (float(cz), float(cz))
            if cn == 'chair': zz0, zz1 = 0.0, 0.85
            out_.append(dict(cls=cn, conf=float(cf), x=float(rx), y=float(ry), z=float(cz), w=float(w2), h=float(h2), ang=float(ang), z0=zz0, z1=zz1))
    return out_, ov, orang, lab, clsmap

# ------------------------------------------------------------------ tampilan
ORANG_NOW = []; ORANG_TRAIL = []; CAM_LAB = []
PC_IMG = None
CW, CH = 1366, 768; S = 104; XMIN, YMIN = -0.95, -0.12; MX0, MY0 = 650, 66
P = lambda x, y: (int(MX0 + (x - XMIN) * S), int(MY0 + (y - YMIN) * S))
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
def gambar_peta(tr, t, fase, fps, ov, info):
    cvs = np.full((CH, CW, 3), 245, np.uint8); cvs[MY0:MY0 + int(4.0 * S), MX0:MX0 + int(6.8 * S)] = (252, 252, 252)
    for x in np.arange(-0.5, 5.9, 0.5): cv2.line(cvs, P(x, -0.12), P(x, 3.88), (215, 215, 215), 1)
    for y in np.arange(0, 3.9, 0.5): cv2.line(cvs, P(-0.95, y), P(5.85, y), (215, 215, 215), 1)
    for x in range(0, 6): teks(str(x), P(x, 0)[0] - 5, P(0, 3.86)[1] + 3, 18, (15, 15, 15))
    for y in range(0, 4): teks(str(y), P(0, y)[0] - 22, P(0, y)[1] - 10, 18, (15, 15, 15))
    teks('x (m)', P(2.5, 0)[0], P(0, 3.86)[1] + 24, 17, (15, 15, 15)); teks('y (m)', MX0 + 2, P(0, 3.6)[1] + 6, 17, (15, 15, 15))
    cv2.rectangle(cvs, P(0, 0), P(LX, LY), (156, 78, 31), 3); terpakai = []
    for kn, (kx, ky) in {'K1': (0, 0), 'K2': (5.4, 0), 'K3': (5.4, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}.items():
        pk = P(kx, ky); cv2.drawMarker(cvs, pk, (0, 0, 0), cv2.MARKER_DIAMOND, 14, 2); teks(kn, pk[0] + 9, pk[1] + 3, 16, (0, 0, 0), (255, 255, 255), 2); terpakai.append((pk[0] + 7, pk[1] + 1, pk[0] + 40, pk[1] + 24))
    c0 = P(T[0], T[1]); d = ARAH[:2] / np.linalg.norm(ARAH[:2]); cv2.circle(cvs, c0, 9, (0, 0, 190), -1); cv2.arrowedLine(cvs, c0, P(T[0] + 0.6 * d[0], T[1] + 0.6 * d[1]), (0, 0, 190), 3, tipLength=0.3)
    teks(f'ZED 2 camera  (x {T[0]:.1f}, y {T[1]:.1f}, lens 2.4 m)', MX0 + 2, c0[1] - 38, 16, (190, 0, 0), (255, 255, 255), 3)
    for e in tr.events:      # panah perpindahan terakhir (15 dtk)
        if e[1] == 'MOVED' and e[3] and e[4] and t - e[0] < 15: cv2.arrowedLine(cvs, P(*e[3]), P(*e[4]), (0, 140, 255), 3, cv2.LINE_AA, tipLength=0.15); cv2.circle(cvs, P(*e[3]), 6, (0, 140, 255), 2)
    for e_ in (ORANG_NOW if a.orang_di_peta else []):
        if XMIN <= e_['x'] <= 5.85 and YMIN <= e_['y'] <= 3.88: pc_ = P(e_['x'], e_['y']); cv2.circle(cvs, pc_, int(0.25 * S), (0, 140, 255), -1, cv2.LINE_AA); cv2.circle(cvs, pc_, int(0.25 * S), (255, 255, 255), 2, cv2.LINE_AA)
    LBL = []
    for k in sorted(STATIS_OBJ + tr.aktif(), key=lambda k: -(k.w * k.h)):
        pl = np.array([P(*q) for q in k.poly()], np.int32); col = WARNA.get(k.cls, (200, 200, 200)); x0_, y0_ = max(int(pl[:, 0].min()) - 2, 0), max(int(pl[:, 1].min()) - 2, 0); x1_, y1_ = min(int(pl[:, 0].max()) + 3, CW), min(int(pl[:, 1].max()) + 3, CH)
        if x1_ > x0_ and y1_ > y0_: roi = cvs[y0_:y1_, x0_:x1_]; lay = roi.copy(); cv2.fillPoly(lay, [pl - np.array([x0_, y0_])], col); cv2.addWeighted(lay, 0.5, roi, 0.5, 0, roi)
        cv2.polylines(cvs, [pl], True, (0, 0, 255) if k.status == 'bergerak' else tuple(int(v * 0.5) for v in col), 3 if k.status == 'bergerak' else 2, cv2.LINE_AA)
        LBL.append((k, P(k.x, k.y), pl))
    mapbox = (MX0, MY0, MX0 + int(6.8 * S), MY0 + int(4.0 * S)); PXL = 16
    def ov_(a_, b_): return max(0, min(a_[2], b_[2]) - max(a_[0], b_[0])) * max(0, min(a_[3], b_[3]) - max(a_[1], b_[1]))
    for k, pc, pl in LBL:      # label peta: furnitur di tengah, benda kecil digeser + garis penunjuk, tidak saling menimpa
        tx = nm(k.cls) + (' *' if k.status == 'bergerak' else ''); tw, _ = _tw(tx, PXL); tw += 12; th = PXL + 10
        bw_ = pl[:, 0].max() - pl[:, 0].min(); bh_ = pl[:, 1].max() - pl[:, 1].min(); besar = bw_ >= tw * 1.1 and bh_ >= th * 1.3
        cands = [(0, 0)] if besar else []
        cands += [(dx * (bw_ / 2 + tw / 2 + g), dy * (bh_ / 2 + th / 2 + g)) for g in (4, 22, 48, 80) for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0), (1, -1), (-1, -1), (1, 1), (-1, 1))]
        best = None
        for dx, dy in cands:
            x_, y_ = pc[0] + dx, pc[1] + dy; bx_ = (x_ - tw / 2, y_ - th / 2, x_ + tw / 2, y_ + th / 2)
            if bx_[0] < mapbox[0] + 2 or bx_[2] > mapbox[2] - 2 or bx_[1] < mapbox[1] + 2 or bx_[3] > mapbox[3] - 2: continue
            cost = sum(ov_(bx_, q) for q in terpakai) * 4 + (abs(dx) + abs(dy)) * 0.2
            if best is None or cost < best[0]: best = (cost, x_, y_, bx_, (dx, dy) != (0, 0))
        if best is None: continue
        _, x_, y_, bx_, geser_ = best; terpakai.append(bx_)
        if geser_: cv2.line(cvs, (int(pc[0]), int(pc[1])), (int(x_), int(y_)), (60, 60, 60), 1, cv2.LINE_AA); cv2.circle(cvs, (int(pc[0]), int(pc[1])), 3, (60, 60, 60), -1)
        cv2.rectangle(cvs, (int(bx_[0]), int(bx_[1])), (int(bx_[2]), int(bx_[3])), (255, 255, 255), -1); cv2.rectangle(cvs, (int(bx_[0]), int(bx_[1])), (int(bx_[2]), int(bx_[3])), tuple(int(v * 0.6) for v in WARNA.get(k.cls, (150, 150, 150))), 2)
        teks(tx, bx_[0] + 6, bx_[1] + 3, PXL, (10, 10, 10))
    # panel kiri: kamera + label kelas/skor
    cvs[66:66 + 346, 12:12 + 615] = cv2.resize(ov, (615, 346)); cv2.rectangle(cvs, (12, 66), (627, 412), (80, 80, 80), 1)
    teks('3D POINT CLOUD   (points colored by class,  boxes = tracked objects)', 12, 416, 17, (15, 15, 15), (255, 255, 255), 1)
    if PC_IMG is not None: cvs[440:768, 12:627] = PC_IMG
    teks('ZED 2 CAMERA   masks + class + score + distance  (orange = person)', 12, 40 + 2, 17, (15, 15, 15), (255, 255, 255), 1); teks('SEMANTIC MAP  top view, room 5.4 x 3.6 m   (furniture = U2 base map)', MX0, 42, 17, (15, 15, 15), (255, 255, 255), 1)
    placed = []
    for tx, cf, x0, y0, colr, dm in sorted(CAM_LAB, key=lambda l: -l[1]):
        s_ = f'{tx} {cf:.2f}  {dm:.1f} m'; w_, h_ = _tw(s_, 15); px_ = min(12 + int(x0 * 615 / 1280), 626 - w_ - 6); py_ = 66 + int(y0 * 346 / 720)
        for dy in (-20, -42, -64, 2, 24):
            yy = py_ + dy; bx = (px_, yy, px_ + w_ + 4, yy + h_ + 6)
            if bx[1] < 67 or bx[3] > 411: continue
            if any(not (bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1] or bx[1] > q[3]) for q in placed): continue
            placed.append(bx); teks(s_, px_, yy, 15, (255, 150, 0) if tx == 'person' else (255, 255, 255), (0, 0, 0), 3); break
    teks('Object movements', 650, 540, 20, (15, 15, 15), (255, 255, 255), 1)
    mv = [e for e in tr.events if e[1] == 'MOVED'][-8:][::-1]
    for i, e in enumerate(mv):
        tt, j, c, dr, ke, dj = e; teks(f'{tt:6.1f} s   {nm(c)}   {dj:.2f} m    ({dr[0]:.1f}; {dr[1]:.1f}) -> ({ke[0]:.1f}; {ke[1]:.1f})', 650, 566 + i * 22, 17, (150, 0, 0), (255, 255, 255), 1)
    if not mv: teks('(no movements yet)', 650, 566, 17, (90, 90, 90))
    cv2.rectangle(cvs, (0, 0), (CW, 34), (45, 45, 45), -1)
    teks(f'LIVE ZED 2 MAPPING  U2    t = {t:5.1f} s    {fps:3.1f} FPS    {MS_LAST:3.0f} ms/frame (avg {MS_AVG:3.0f}, max {MS_MAX:3.0f})    map objects: {len(tr.aktif()) + len(STATIS_OBJ)}    persons: {len(ORANG_NOW)}', 10, 5, 19, (255, 255, 255))
    cv2.rectangle(cvs, (650, CH - 40), (CW, CH), (0, 120, 0) if fase.startswith('READY') else (0, 120, 215), -1); teks(fase, 658, CH - 33, 19, (255, 255, 255)); teks(info, 1210, CH - 31, 16, (255, 255, 255))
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
class RosPub:
    """Penerbit ROS 2 di PROSES TERPISAH (scripts/ros_pub_proc.py) lewat pipa: loop deteksi tidak tertahan. Frame dilewati bila penerbit masih sibuk."""
    def __init__(s):
        import subprocess, queue as _q, threading as _th, struct as _st
        s.st = _st; s.proc = subprocess.Popen([sys.executable, f'{TA}/scripts/ros_pub_proc.py'], stdin=subprocess.PIPE)
        s.proc.stdin.write((json.dumps(dict(T=[float(v) for v in T], R=R.tolist())) + '\n').encode()); s.proc.stdin.flush()
        s.q = _q.Queue(maxsize=1); s.Full = _q.Full; s.ms_last = 0.0; s.th = _th.Thread(target=s._loop, daemon=True); s.th.start()
    def publish(s, G, col, ovl, boxes, tr, orang, t):      # tidak menunggu
        try: s.q.put_nowait((G, col, ovl, boxes, list(tr.events), list(orang), t))
        except s.Full: pass
    def _loop(s):
        while True:
            item = s.q.get()
            if item is None: break
            t0_ = time.perf_counter(); G, col, ovl, boxes, events, orang, t = item
            try:
                arr = np.empty(len(G), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<f4')]); arr['x'], arr['y'], arr['z'] = G[:, 0], G[:, 1], G[:, 2]
                arr['rgb'] = ((col[:, 2].astype(np.uint32) << 16) | (col[:, 1].astype(np.uint32) << 8) | col[:, 0].astype(np.uint32)).view('<f4'); pc = arr.tobytes(); im = ovl.tobytes()
                meta = dict(n_pc=len(pc), n_im=len(im), t=float(t), boxes=[dict(poly=np.asarray(P2).tolist(), z0=float(z0), z1=float(z1), col=[int(v) for v in colb], txt=txt, th=int(th)) for P2, z0, z1, colb, txt, th in boxes], events=[list(e) for e in events], orang=orang)
                mj = json.dumps(meta).encode(); s.proc.stdin.write(s.st.pack('<Q', len(mj)) + mj + pc + im); s.proc.stdin.flush()
            except Exception as e_: print('ROS pipe error:', repr(e_), flush=True)
            s.ms_last = (time.perf_counter() - t0_) * 1000
    def close(s):
        try: s.q.put_nowait(None)
        except Exception: pass
        try: s.proc.stdin.close(); s.proc.wait(timeout=5)
        except Exception: pass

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
        tl0 = time.perf_counter()
        if cam.grab() != sl.ERROR_CODE.SUCCESS: break
        if a.sumber == 'kamera': t = time.time() - t0
        else:
            tsn = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            if frame_idx == 0: TS0 = tsn
            t = (tsn - TS0) / 1e9 if tsn else frame_idx / 15.0
        frame_idx += 1
        if t > a.durasi: break
        cam.retrieve_image(img_m, sl.VIEW.LEFT); cam.retrieve_measure(xyz_m, sl.MEASURE.XYZRGBA)
        bgr = np.ascontiguousarray(img_m.get_data()[:, :, :3]); xyzc = xyz_m.get_data(); xyz = xyzc[:, :, :3]
        if geser is None: geser = cek_geser(bgr); print('geser kamera terhadap rekaman U2 (ORB, piksel, median):', geser)
        tg1 = time.perf_counter(); dets, ov, orang, CAM_LAB, clsmap = deteksi(bgr, xyz); tg2 = time.perf_counter(); ORANG_NOW = orang
        for o_ in orang: ORANG_TRAIL.append((t, o_['x'], o_['y'])); w_ora.writerow([f'{t:.1f}', f"{o_['x']:.3f}", f"{o_['y']:.3f}", f"{o_['conf']:.2f}"])
        tr.baseline = t < a.baseline; tr.update(dets, t, orang); n += 1; tg3 = time.perf_counter()
        tp0 = time.perf_counter(); G_, colp_, cm_ = bangun_awan(xyzc, clsmap); npts = len(G_)
        boxes = [(k.poly(), k.z0, k.z1, terang(WARNA.get(k.cls, (200, 200, 200))), nm(k.cls), 1 if getattr(k, 'stat', False) else 2) for k in STATIS_OBJ + tr.aktif()]
        PC_IMG = render_awan(G_, colp_, boxes, (615, 328)); ms_pc = (time.perf_counter() - tp0) * 1000; ovl = label_penuh(ov, CAM_LAB)
        tp1 = time.perf_counter()
        if rospub: rospub.publish(G_, colp_, ovl, boxes, tr, orang, t)
        ms_ros = rospub.ms_last if rospub else 0.0
        if n % 5 == 0: fps = 5 / max(time.time() - tfps, 1e-3); tfps = time.time()
        for k in tr.aktif():
            if n % 3 == 0: w_jej.writerow([f'{t:.1f}', k.id, k.cls, k.status, f'{k.x:.3f}', f'{k.y:.3f}', f'{k.conf:.2f}'])
        fase = (f'BASELINE {max(a.baseline - t, 0):2.0f} s: do not move objects, do not touch the camera' if tr.baseline else 'READY: move one object, release 3 s  (q = quit)')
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
    akhir = tr.aktif(); T_akhir = (time.time() - t0) if a.sumber == 'kamera' else frame_idx / 15
    VQ.put(None); th_v.join(timeout=30)
    if vw: vw.release()
    try: vk.release()
    except Exception: pass
    cv2.imwrite(f'{out}/peta_akhir.png', gambar_peta(tr, T_akhir if a.sumber == 'kamera' else t, 'AKHIR', fps, np.zeros((720, 1280, 3), np.uint8), '')) if 't' in dir() else None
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
