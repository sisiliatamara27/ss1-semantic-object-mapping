# Posisi pusat tiap label tangan T2 (bersih) di bingkai ruangan + dalam/luar ruangan 5,4 x 3,6 m, + overlay.
# Pose kamera: <rekaman>_kalibrasi.json dari U2 (kamera sama dgn T2: ORB 0 px, IMU 0,14 deg). R,t hanya dipakai untuk pose, bukan untuk menilai model.
# titik_ruang = R @ titik_kamera + t ; titik_kamera = ((u-cx)z/fx, (v-cy)z/fy, z). Frame SVO = 15 + 15*k (sama dgn hitung_iou.py).
import sys, os, glob, csv, json
import numpy as np, cv2
import pyzed.sl as sl
SES = '/home/labros/ta/ukur_20261130/sesi'; LAB = '/home/labros/ta/iou_T2_bersih/labels'; IMG = '/home/labros/ta/iou_T2/images'
OUT = '/home/labros/ta/hasil_iou_A_dalam/gabungan'; os.makedirs(OUT, exist_ok=True)
KAL = {'T2_terang': 'U2_terang', 'T2_redup': 'U2_redup'}
XMAX, YMAX = 5.4, 3.6
KELAS = "table bed chair dish_rack water_gallon bowl plate doll tupperware pot book laptop bag slippers knife spoon fork rice_ladle comb hair_clip hanger stick bottle shirt cup".split()
ROOM = {'K1': (0, 0, 0), 'K5': (2.4, 0, 0), 'K4': (2.4, 1.8, 0.9)}
rows = []
for video, kal in KAL.items():
    j = json.load(open(f'{SES}/{kal}_kalibrasi.json')); R = np.array(j['R']); t = np.array(j['t'])
    z = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(f'{SES}/{video}.svo2'); ip.svo_real_time_mode = False
    ip.coordinate_units = sl.UNIT.METER; ip.depth_mode = sl.DEPTH_MODE.NEURAL
    if z.open(ip) != sl.ERROR_CODE.SUCCESS: sys.exit('gagal buka ' + video)
    cp = z.get_camera_information().camera_configuration.calibration_parameters.left_cam
    for jpg in sorted(glob.glob(f'{IMG}/{video}_*.jpg')):
        nm = os.path.basename(jpg)[:-4]; k = int(nm.rsplit('_', 1)[1]); z.set_svo_position(15 + 15 * k); z.grab(sl.RuntimeParameters())
        dm = sl.Mat(); z.retrieve_measure(dm, sl.MEASURE.DEPTH); Z = dm.get_data().copy(); Z[~np.isfinite(Z)] = np.nan
        H, W = Z.shape; uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        P = np.dstack([(uu - cp.cx) * Z / cp.fx, (vv - cp.cy) * Z / cp.fy, Z])
        if k == 0:  # periksa kalibrasi dengan titik K di frame ini
            for kn, (u, v) in zip(['K1', 'K5', 'K4'], [(1088, 638), (895, 304), (654, 304)]):
                w = P[v - 2:v + 3, u - 2:u + 3].reshape(-1, 3); w = w[np.isfinite(w).all(1)]
                g = R @ np.median(w, 0) + t; print(f'  cek {nm} {kn}: sistem ({g[0]:.2f};{g[1]:.2f};{g[2]:.2f}) acuan {ROOM[kn]} selisih {np.linalg.norm(g-np.array(ROOM[kn])):.3f} m')
        ov = cv2.imread(jpg); lay = ov.copy()
        for i, ln in enumerate([l for l in open(f'{LAB}/{nm}.txt').read().splitlines() if l.strip()]):
            p = ln.split(); cls = KELAS[int(p[0])]
            pts = (np.array(p[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
            m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [pts], 1)
            me = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool); Q = P[me]; Q = Q[np.isfinite(Q).all(1)]
            if len(Q) < 20: Q = P[m.astype(bool)]; Q = Q[np.isfinite(Q).all(1)]
            if len(Q) == 0: rows.append([nm, i, cls, '', '', '', 'tidak_ada_depth', 0]); continue
            g = R @ np.median(Q, 0) + t; dalam = 0 <= g[0] <= XMAX and 0 <= g[1] <= YMAX
            rows.append([nm, i, cls, round(g[0], 3), round(g[1], 3), round(g[2], 3), 'dalam' if dalam else 'luar', len(Q)])
            cv2.fillPoly(lay, [pts], (0, 200, 0) if dalam else (0, 0, 230))
            cv2.polylines(ov, [pts], True, (0, 120, 0) if dalam else (0, 0, 160), 1)
            cx, cy = pts.mean(0).astype(int); cv2.putText(lay, cls, (int(cx) - 20, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        if k == 0: cv2.imwrite(f'{OUT}/overlay_{nm}_hijau_dalam_merah_luar.jpg', cv2.addWeighted(lay, 0.55, ov, 0.45, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    z.close()
with open(f'{OUT}/objek_dalam_luar_T2.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['gambar', 'urutan_label', 'kelas', 'x', 'y', 'z', 'dalam_luar', 'titik_depth']); w.writerows(rows)
print(len(rows), 'objek')
