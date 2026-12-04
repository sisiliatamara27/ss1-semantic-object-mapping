#!/usr/bin/env python3
"""Waktu proses per tahap. Dua sumber (ditulis jelas di keterangan):
 (1) LOG rekaman skenario (ms_per_frame.csv): ambil frame+kedalaman (grab), tracking, render/rekam/tampil, dan jumlah frame/durasi -> FPS.
 (2) PROFIL ulang dari rekaman SVO yang sama (tanpa kamera, mode daya 15 W, model dan parameter yang sama): inferensi (model person + model 25 kelas + mask ke CPU) dan proyeksi 3D (mask -> titik -> bingkai ruangan -> kotak) dipisah, karena log hanya mencatat gabungannya (ms_detection).
Venv: venv_gpu."""
import sys, csv, json, time, math
sys.path.insert(0, '/home/labros/ta/scripts')
import numpy as np, cv2, torch
import peta_v2_proses as vp, peta_v2_analisis as va
from ultralytics import YOLO
import pyzed.sl as sl
D = '/home/labros/ta/rekam_peta_live/skenario_20261202_001353'; OUT = '/home/labros/ta/gambar_peta_rapi/gambar_paper'; NF = 40; SALTO = 5
kal = json.load(open('/home/labros/ta/ukur_20261130/sesi/U2_terang_kalibrasi.json')); R = np.array(kal['R']); T = np.array(kal['t']); FURN = {'table', 'bed', 'water_gallon', 'dish_rack'}
torch.zeros(8, 8, device='cuda') @ torch.zeros(8, 8, device='cuda'); model = YOLO('/home/labros/ta/runs/T1T2_seg25_B/weights/best.pt'); pmodel = YOLO('/home/labros/ta/yolov8n-seg.pt'); P1 = vp.P1
for _ in range(2): model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, device=0, verbose=False); pmodel.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, device=0, verbose=False)
ip = sl.InitParameters(); ip.set_from_svo_file(f'{D}/rekam.svo2'); ip.svo_real_time_mode = False; ip.depth_mode = sl.DEPTH_MODE.NEURAL; ip.coordinate_units = sl.UNIT.METER; cam = sl.Camera(); assert cam.open(ip) == sl.ERROR_CODE.SUCCESS
im_m, xyz_m = sl.Mat(), sl.Mat(); rt = sl.RuntimeParameters(); rt0 = sl.RuntimeParameters(); rt0.enable_depth = False; rows = []
def sync(): torch.cuda.synchronize()
for k in range(NF + 3):
    for _ in range(SALTO - 1 if k else 5): cam.grab(rt0)
    t0 = time.perf_counter(); assert cam.grab(rt) == sl.ERROR_CODE.SUCCESS; cam.retrieve_image(im_m, sl.VIEW.LEFT); cam.retrieve_measure(xyz_m, sl.MEASURE.XYZRGBA); t1 = time.perf_counter()
    bgr = np.ascontiguousarray(im_m.get_data()[:, :, :3]); xyz = xyz_m.get_data()[:, :, :3]
    rp = pmodel.predict(bgr, conf=0.35, classes=[0], imgsz=640, retina_masks=True, device=0, verbose=False)[0]; r = model.predict(bgr, conf=0.25, iou=P1['iou'], imgsz=P1['imgsz'], retina_masks=True, max_det=P1['max_det'], device=0, verbose=False)[0]
    Mp = (rp.masks.data > 0.5).to(torch.uint8).cpu().numpy() if rp.masks is not None else []; M = (r.masks.data > 0.5).to(torch.uint8).cpu().numpy() if r.masks is not None else []; CL = r.boxes.cls.cpu().numpy().astype(int) if r.masks is not None else []; sync(); t2 = time.perf_counter()
    nm_ = 0
    for mk, c in list(zip(M, CL)) + [(m_, -1) for m_ in Mp]:
        x0, y0, w_, h_ = cv2.boundingRect(mk)
        if w_ == 0: continue
        sub = mk[y0:y0 + h_, x0:x0 + w_]; reg = xyz[y0:y0 + h_, x0:x0 + w_]; pts = reg[cv2.erode(sub, vp.KER).astype(bool)]; pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 20: pts = reg[sub.astype(bool)]; pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 8: continue
        G = pts @ R.T + T; np.median(G, 0); cn = model.names[c] if c >= 0 else 'person'; dm = np.median(np.linalg.norm(pts, axis=1))
        if cn not in FURN and cn != 'person': dxy = np.hypot(G[:, 0] - T[0], G[:, 1] - T[1]); G = G[dxy <= np.percentile(dxy, 3) + 0.5]
        if len(G) >= 10: va.jejak(G[:, :2]); np.percentile(G[:, 2], [5, 95])
        nm_ += 1
    t3 = time.perf_counter()
    if k >= 3: rows.append(((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, len(M), len(Mp)))
cam.close(); A = np.array(rows)
ms = list(csv.DictReader(open(f'{D}/ms_per_frame.csv')))[3:]; g = lambda k: np.array([float(x[k]) for x in ms]); T_END = float(ms[-1]['t_s']); NFR = len(ms) + 3
stages = [('Frame grab + depth (ZED, NEURAL)', g('ms_grab_frame'), 'log'), ('Inference (person + 25-class YOLOv8s-seg)', A[:, 1], f'profile ({NF} frames)'), ('3D projection (masks to room frame, boxes)', A[:, 2], f'profile ({NF} frames)'),
          ('Tracking and slot assignment', g('ms_tracker'), 'log'), ('Render, record and display', g('ms_draw_record_show'), 'log')]
with open(f'{OUT}/fig6_waktu_proses.csv', 'w', newline='') as o:
    w = csv.writer(o); w.writerow(['stage', 'source', 'n_frames', 'mean_ms', 'sd_ms', 'median_ms', 'max_ms'])
    for nm, v, src in stages: w.writerow([nm, src, len(v), f'{v.mean():.2f}', f'{v.std(ddof=1):.2f}', f'{np.median(v):.2f}', f'{v.max():.2f}'])
    tot = sum(v.mean() for _, v, _ in stages); w.writerow(['SUM of stage means', '', '', f'{tot:.2f}', '', '', '']); w.writerow(['Whole loop iteration (log ms_total_iteration)', 'log', len(ms), f'{g("ms_total_iteration").mean():.2f}', f'{g("ms_total_iteration").std(ddof=1):.2f}', f'{np.median(g("ms_total_iteration")):.2f}', f'{g("ms_total_iteration").max():.2f}'])
    w.writerow(['ms_detection in log (inference + projection + overlay)', 'log', len(ms), f'{g("ms_detection").mean():.2f}', f'{g("ms_detection").std(ddof=1):.2f}', f'{np.median(g("ms_detection")):.2f}', f'{g("ms_detection").max():.2f}'])
    w.writerow(['Average FPS (frames / duration)', 'log', NFR, f'{NFR / T_END:.4f}', '', '', '']); w.writerow(['Profile: masks per frame (25-class, person)', 'profile', NF, f'{A[:, 3].mean():.2f}', '', f'{A[:, 4].mean():.2f}', ''])
print(open(f'{OUT}/fig6_waktu_proses.csv').read())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'axes.linewidth': 0.5}); FS = 6.8; cols = ['#999999', '#0072B2', '#009E73', '#E69F00', '#CC79A7']
fig, ax = plt.subplots(figsize=(7.1, 2.7), dpi=300); y = np.arange(len(stages))[::-1]
for yy, (nm, v, src), c in zip(y, stages, cols): ax.barh(yy, v.mean(), xerr=v.std(ddof=1), color=c, ec='#333', lw=0.5, height=0.62, error_kw=dict(lw=0.7, capsize=2)); ax.text(v.mean() + v.std(ddof=1) + 8, yy, f'{v.mean():.0f} ms', va='center', fontsize=FS, fontweight='bold')
ax.set_yticks(y); ax.set_yticklabels([f'{nm}\n[{src}]' for nm, _, src in stages], fontsize=FS - 0.3); ax.set_xlabel('time per processed frame (ms); bars = mean, whiskers = standard deviation', fontsize=FS); ax.tick_params(labelsize=FS - 0.4, length=2, width=0.4); ax.set_xlim(0, max(v.mean() + v.std(ddof=1) for _, v, _ in stages) * 1.22)
ax.set_title(f'Processing time per stage, scenario recording ({NFR} frames, {T_END:.0f} s)\nAverage {NFR / T_END:.2f} FPS; whole loop {g("ms_total_iteration").mean():.0f} ms per frame; Jetson Orin Nano, 15 W', fontsize=FS, fontweight='bold', loc='left')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.subplots_adjust(left=0.33, right=0.985, top=0.84, bottom=0.17); fig.savefig(f'{OUT}/fig6_waktu_proses.png', dpi=300)
