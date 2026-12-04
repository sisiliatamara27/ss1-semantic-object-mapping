# Ukur otomatis dari rekaman ZED 2 (.svo2): klik K1..K5 saja, benda dideteksi model YOLO lalu diukur dari kedalaman.
# Pakai: python3 ukur_otomatis.py U1_terang.svo2 --bobot /alamat/best.pt
# Tombol: z = batal klik, n = lewati K2/K3 (kalau tertutup), q = selesai klik
import sys, csv, argparse, math, json, os, gc
import numpy as np, cv2

def kabsch(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Qc - R @ Pc

def kotak(xy):
    # kotak berputar terkecil dari titik lantai -> pusat, A, B (tengah ujung pendek), panjang, lebar, yaw
    lo, hi = np.percentile(xy, 2, axis=0), np.percentile(xy, 98, axis=0)
    xy = xy[(xy >= lo).all(1) & (xy <= hi).all(1)]
    rect = cv2.minAreaRect(xy.astype(np.float32)); bx = cv2.boxPoints(rect)
    e1, e2 = bx[1] - bx[0], bx[2] - bx[1]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    L, W = max(np.linalg.norm(e1), np.linalg.norm(e2)), min(np.linalg.norm(e1), np.linalg.norm(e2))
    u = e / np.linalg.norm(e); c = np.array(rect[0])
    A, B = c - u * L / 2, c + u * L / 2
    if (A[0], A[1]) > (B[0], B[1]): A, B = B, A
    yaw = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0]))
    return c, A, B, L, W, yaw

def main():
    import pyzed.sl as sl
    from ultralytics import YOLO
    ap = argparse.ArgumentParser(); ap.add_argument('svo'); ap.add_argument('--bobot', required=True)
    ap.add_argument('--frames', type=int, default=15); ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--imgsz', type=int, default=640); ap.add_argument('--mulai', type=float, default=10.0); ap.add_argument('--gpu', action='store_true'); ap.add_argument('--ulang', action='store_true')
    a = ap.parse_args()
    zed = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(a.svo); ip.svo_real_time_mode = False; ip.coordinate_units = sl.UNIT.METER
    for mode in (sl.DEPTH_MODE.NEURAL, sl.DEPTH_MODE.ULTRA):
        ip.depth_mode = mode
        if zed.open(ip) == sl.ERROR_CODE.SUCCESS: print('mode depth:', mode); break
    else: sys.exit('Gagal membuka SVO.')
    cp = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    fx, fy, cx, cy = cp.fx, cp.fy, cp.cx, cp.cy
    fps = getattr(zed.get_camera_information().camera_configuration, 'fps', 15) or 15
    nfr = zed.get_svo_number_of_frames(); mulai = min(int(a.mulai * fps), max(nfr - a.frames - 1, 0)); zed.set_svo_position(mulai)
    print(f'rekaman {nfr} frame; dipakai mulai frame {mulai} (detik ke-{mulai / fps:.0f})')
    rt = sl.RuntimeParameters(); dm = sl.Mat(); im = sl.Mat(); D = []; frame = None
    while len(D) < a.frames:
        if zed.grab(rt) != sl.ERROR_CODE.SUCCESS: break
        zed.retrieve_measure(dm, sl.MEASURE.DEPTH); d = dm.get_data().copy(); d[~np.isfinite(d)] = np.nan; D.append(d)
        if frame is None: zed.retrieve_image(im, sl.VIEW.LEFT); frame = cv2.cvtColor(im.get_data(), cv2.COLOR_BGRA2BGR)
    zed.close(); gc.collect(); Dm = np.nanmedian(np.stack(D), axis=0); H, Wd = Dm.shape; print('frame dipakai:', len(D))

    room = {'K1': (0, 0, 0), 'K2': (5.4, 0, 0), 'K3': (5.4, 2.67, 0), 'K4': (2.4, 1.8, 0), 'K5': (2.4, 0, 0)}
    order = ['K1', 'K5', 'K4', 'K2', 'K3']; clicks = []; st = {'i': 0}
    base = a.svo.replace('.svo2', ''); jfile = base + '_klik_K.json'
    pakai = os.path.exists(jfile) and not a.ulang
    pesan = {'K1': 'K1 (pink, lantai)', 'K5': 'K5 (pink, lantai)', 'K4': 'K4 (pink, lantai)', 'K2': 'K2 (kalau tertutup, tekan n)', 'K3': 'K3 (kalau tertutup, tekan n)'}
    def cb(ev, u, v, fl, pr):
        if ev == cv2.EVENT_LBUTTONDOWN and st['i'] < 5: clicks.append((order[st['i']], u, v)); st['i'] += 1
    if pakai:
        clicks = [tuple(c) for c in json.load(open(jfile))]; print('memakai klik K tersimpan:', jfile, '(tambah --ulang untuk klik lagi)')
    else:
        cv2.namedWindow('ukur'); cv2.setMouseCallback('ukur', cb)
        while True:
            im2 = frame.copy()
            for n, u, v in clicks: cv2.circle(im2, (u, v), 6, (0, 255, 255), -1); cv2.putText(im2, n, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            txt = 'klik ' + pesan[order[st['i']]] if st['i'] < 5 else 'selesai, tekan q'
            cv2.rectangle(im2, (0, 0), (1280, 34), (0, 0, 0), -1); cv2.putText(im2, f'[{st["i"]}/5] {txt}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow('ukur', im2); k = cv2.waitKey(30) & 0xFF
            if k == ord('q') and st['i'] >= 3: break
            if k == ord('z') and clicks: clicks.pop(); st['i'] -= 1
            if k == ord('n') and 3 <= st['i'] < 5: st['i'] += 1
        cv2.destroyAllWindows()
        json.dump(clicks, open(jfile, 'w'))
    def xyz(u, v):
        w = Dm[max(v-2, 0):v+3, max(u-2, 0):u+3]; w = w[np.isfinite(w) & (w > 0)]
        if w.size < 8: return None
        z = float(np.median(w)); return np.array([(u-cx)*z/fx, (v-cy)*z/fy, z])
    pts = [(n, xyz(u, v)) for n, u, v in clicks]; pts = [(n, p) for n, p in pts if p is not None]
    fit = [(n, p) for n, p in pts if n in ('K1', 'K5', 'K4')]; cek = [(n, p) for n, p in pts if n not in ('K1', 'K5', 'K4')]
    if len(fit) < 3: sys.exit('K1, K5, K4 harus diklik dan kedalamannya valid.')
    R, t = kabsch(np.array([p for n, p in fit]), np.array([room[n] for n, p in fit], float))
    dd = dict(fit)
    for p_, q_ in (('K1', 'K5'), ('K5', 'K4'), ('K1', 'K4')): print(f'jarak {p_}-{q_} dari depth {np.linalg.norm(dd[p_]-dd[q_]):.2f} m, seharusnya {np.linalg.norm(np.array(room[p_])-np.array(room[q_])):.2f} m')
    print('posisi kamera di ruangan (kira-kira -0,9; 1,8; 2,4):', t.round(2))
    if np.linalg.norm(t - np.array([-0.9, 1.8, 2.4])) > 0.5: print('PERINGATAN: posisi kamera menyimpang >0,5 m. Klik K1/K5/K4 mungkin salah titik, jalankan lagi dengan --ulang.')
    for n, p in cek: print(f'  cek {n} (tidak dipakai menghitung): salah {np.linalg.norm(R @ p + t - np.array(room[n])):.3f} m')
    cam = np.array([-0.9, 1.8])
    model = YOLO(a.bobot); res = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False, device=('cuda:0' if a.gpu else 'cpu'))[0]
    if res.masks is None: sys.exit('Tidak ada benda terdeteksi.')
    rows = []; vis = frame.copy()
    for i in range(len(res.boxes)):
        poly = res.masks.xy[i].astype(np.int32)
        if len(poly) < 3: continue
        mk = np.zeros((H, Wd), np.uint8); cv2.fillPoly(mk, [poly], 1); ys, xs = np.nonzero(mk)
        z = Dm[ys, xs]; ok = np.isfinite(z) & (z > 0); ys, xs, z = ys[ok], xs[ok], z[ok]
        if len(z) < 40: continue
        if len(z) > 20000: s = np.random.default_rng(0).choice(len(z), 20000, replace=False); ys, xs, z = ys[s], xs[s], z[s]
        P = (R @ np.stack([(xs-cx)*z/fx, (ys-cy)*z/fy, z])).T + t
        P = P[P[:, 2] > 0.02]
        if len(P) < 40: continue
        c, A, B, L, W, yaw = kotak(P[:, :2]); tinggi = float(np.percentile(P[:, 2], 98))
        j = math.hypot(c[0]-cam[0], c[1]-cam[1]); dalam = -0.2 <= c[0] <= 5.6 and -0.2 <= c[1] <= 3.8
        zona = 'kamar' if c[0] < 2.4 else ('dapur' if c[1] < 1.8 else 'ruang makan')
        rows.append([model.names[int(res.boxes.cls[i])], round(float(res.boxes.conf[i]), 2), round(A[0], 2), round(A[1], 2), round(B[0], 2), round(B[1], 2), round(W, 2), round(L, 2), round(yaw, 1), round(tinggi, 2), round(c[0], 2), round(c[1], 2), round(j, 2), 'dekat' if j < 2.0 else ('sedang' if j < 3.5 else 'jauh'), zona, 'ya' if dalam else 'TIDAK (buang)', len(P)])
        cv2.polylines(vis, [poly], True, (0, 255, 0) if dalam else (0, 0, 255), 2); cv2.putText(vis, str(len(rows)), tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(base + '_deteksi.png', vis)
    with open(base + '_ukuran_otomatis.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['no', 'kelas', 'skor', 'A_x', 'A_y', 'B_x', 'B_y', 'lebar', 'panjang', 'yaw_derajat', 'tinggi_z', 'pusat_x', 'pusat_y', 'jarak_kamera', 'kelas_jarak', 'zona', 'di_dalam_ruangan', 'jumlah_titik'])
        for n, r in enumerate(rows, 1): w.writerow([n] + r)
    print('terdeteksi:', len(rows), '| tersimpan:', base + '_ukuran_otomatis.csv dan', base + '_deteksi.png')
main()
