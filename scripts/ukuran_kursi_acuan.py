# Ukuran SATU kursi dari label tangan T1/T2: mask + depth ZED + arah vertikal dari IMU (tanpa kalibrasi ruangan, tanpa U1/U2).
# Panjang/lebar = minAreaRect titik kursi pada bidang mendatar (persentil 5-95), tinggi = p95 - p5 sepanjang arah atas.
# Frame SVO = 15 + 15*k (sama dengan hitung_iou.py). Keluaran: CSV per kursi.
import sys, os, glob, csv
import numpy as np, cv2
import pyzed.sl as sl

PAKET = '/home/labros/ta/ukur_20261130/sesi/paket_latih_25kelas'
SVO = '/home/labros/ta/ukur_20261130/sesi'
OUT = sys.argv[1]
KELAS = "table bed chair dish_rack water_gallon bowl plate doll tupperware pot book laptop bag slippers knife spoon fork rice_ladle comb hair_clip hanger stick bottle shirt cup".split()
CH = KELAS.index('chair')
os.makedirs(OUT, exist_ok=True)
rows = []
for video in ['T1_terang', 'T1_redup', 'T2_terang', 'T2_redup']:
    z = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(f'{SVO}/{video}.svo2'); ip.svo_real_time_mode = False
    ip.coordinate_units = sl.UNIT.METER; ip.depth_mode = sl.DEPTH_MODE.NEURAL
    if z.open(ip) != sl.ERROR_CODE.SUCCESS: sys.exit('gagal buka ' + video)
    cp = z.get_camera_information().camera_configuration.calibration_parameters.left_cam
    for jpg in sorted(glob.glob(f'{PAKET}/images/{video}_*.jpg')):
        nm = os.path.basename(jpg)[:-4]; k = int(nm.rsplit('_', 1)[1]); idx = 15 + 15 * k
        z.set_svo_position(idx); z.grab(sl.RuntimeParameters())
        dm = sl.Mat(); z.retrieve_measure(dm, sl.MEASURE.DEPTH); Z = dm.get_data().copy(); Z[~np.isfinite(Z)] = np.nan
        im = sl.Mat(); z.retrieve_image(im, sl.VIEW.LEFT); bgr = cv2.cvtColor(im.get_data(), cv2.COLOR_BGRA2BGR)
        ref = cv2.imread(jpg); H, W = ref.shape[:2]
        beda = float(np.mean(np.abs(cv2.resize(bgr, (W, H)).astype(float) - ref.astype(float))))
        s = sl.SensorsData(); z.get_sensors_data(s, sl.TIME_REFERENCE.IMAGE)
        up = np.array(s.get_imu_data().get_linear_acceleration(), float); up /= np.linalg.norm(up)
        e1 = np.cross(up, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
        uu, vv = np.meshgrid(np.arange(Z.shape[1]), np.arange(Z.shape[0]))
        X = (uu - cp.cx) * Z / cp.fx; Y = (vv - cp.cy) * Z / cp.fy; P = np.dstack([X, Y, Z])
        lab = open(f'{PAKET}/labels/{nm}.txt').read().splitlines(); seen = set(); j = 0
        for ln in lab:
            p = ln.split()
            if len(p) < 7 or int(p[0]) != CH or ln in seen: continue
            seen.add(ln); j += 1
            pts = (np.array(p[1:], float).reshape(-1, 2) * [Z.shape[1], Z.shape[0]]).astype(np.int32)
            m = np.zeros(Z.shape, np.uint8); cv2.fillPoly(m, [pts], 1)
            me = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
            Q = P[me]; Q = Q[np.isfinite(Q).all(1)]
            if len(Q) < 50: rows.append([nm, j, '', '', '', '', len(Q), round(beda, 2)]); continue
            a, b, h = Q @ e1, Q @ e2, Q @ up
            la, ha = np.percentile(a, [5, 95]); lb, hb = np.percentile(b, [5, 95]); lh, hh = np.percentile(h, [5, 95])
            keep = (a >= la) & (a <= ha) & (b >= lb) & (b <= hb)
            (_, _), (w1, w2), _ = cv2.minAreaRect(np.stack([a[keep], b[keep]], 1).astype(np.float32))
            L, Wd = max(w1, w2), min(w1, w2)
            jarak = float(np.median(np.linalg.norm(Q, axis=1)))
            rows.append([nm, j, round(L, 3), round(Wd, 3), round(float(hh - lh), 3), round(jarak, 2), len(Q), round(beda, 2)])
    z.close()
with open(f'{OUT}/ukuran_satu_kursi_label_T1T2.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['gambar', 'kursi_ke', 'panjang_m', 'lebar_m', 'tinggi_m', 'jarak_kamera_m', 'titik_depth', 'beda_gambar_svo_vs_jpg']); w.writerows(rows)
print(len(rows), 'kursi')
