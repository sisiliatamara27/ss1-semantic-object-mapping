# Ukur posisi benda dari KEDALAMAN ZED 2 pada rekaman .svo2
# Pakai:  python3 ukur_dari_depth.py U1_terang.svo2            (Grup A)
#         python3 ukur_dari_depth.py U1_terang.svo2 --grupB    (tambah Grup B)
# Tombol: z = batal klik terakhir, n = lewati benda ini, q = selesai
import sys, csv, argparse, math
import numpy as np, cv2

def kabsch(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Qc - R @ Pc

def main():
    import pyzed.sl as sl
    ap = argparse.ArgumentParser(); ap.add_argument('svo'); ap.add_argument('--grupB', action='store_true'); ap.add_argument('--frames', type=int, default=15)
    a = ap.parse_args()
    zed = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(a.svo); ip.svo_real_time_mode = False
    ip.coordinate_units = sl.UNIT.METER
    for mode in (sl.DEPTH_MODE.NEURAL, sl.DEPTH_MODE.ULTRA):
        ip.depth_mode = mode
        if zed.open(ip) == sl.ERROR_CODE.SUCCESS: print('mode depth:', mode); break
    else: sys.exit('Gagal membuka SVO.')
    cp = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    fx, fy, cx, cy = cp.fx, cp.fy, cp.cx, cp.cy
    rt = sl.RuntimeParameters(); dm = sl.Mat(); im = sl.Mat(); D = []; frame = None
    while len(D) < a.frames:
        if zed.grab(rt) != sl.ERROR_CODE.SUCCESS: break
        zed.retrieve_measure(dm, sl.MEASURE.DEPTH); D.append(dm.get_data().copy())
        if frame is None: zed.retrieve_image(im, sl.VIEW.LEFT); frame = cv2.cvtColor(im.get_data(), cv2.COLOR_BGRA2BGR)
    zed.close(); D = np.stack(D); print('frame dipakai:', len(D))

    A = ['meja kamar','meja makan','meja dapur','bed','dish_rack','water_gallon','kursi makan 1','kursi makan 2','kursi kamar','bag 1','bag 2','doll 1','doll 2','bowl 1','bowl 2','plate 1','plate 2','book 1','book 2','slippers','tupperware','pot','laptop']
    B = ['knife','spoon','fork','comb','hair_clip','stick','hanger','shirt','rice_ladle','bottle 1','bottle 2','cup 1','cup 2']
    steps = [('KALIBRASI', 'K1', 'klik tanda K1 (pink, di LANTAI)'), ('KALIBRASI', 'K5', 'klik tanda K5 (pink, lantai)'), ('KALIBRASI', 'K4', 'klik tanda K4 (pink, lantai)')]
    for n in A: steps += [(n, 'A', f'{n}: klik tengah UJUNG PENDEK pertama (A)'), (n, 'B', f'{n}: klik tengah UJUNG PENDEK kedua (B)'), (n, 'S', f'{n}: klik tengah TEPI SAMPING (untuk lebar)')]
    if a.grupB:
        for n in B: steps.append((n, 'C', f'{n}: klik TITIK TENGAH benda'))
    clicks = []; state = {'i': 0}
    def tarik(u, v):
        w = D[:, max(v-2, 0):v+3, max(u-2, 0):u+3]; w = w[np.isfinite(w) & (w > 0)]
        if w.size < 10: return None
        z = float(np.median(w)); return np.array([(u-cx)*z/fx, (v-cy)*z/fy, z])
    def cb(ev, u, v, fl, pr):
        if ev == cv2.EVENT_LBUTTONDOWN and state['i'] < len(steps): clicks.append((steps[state['i']][0], steps[state['i']][1], u, v)); state['i'] += 1
    cv2.namedWindow('ukur'); cv2.setMouseCallback('ukur', cb)
    while True:
        im2 = frame.copy()
        for n, r, u, v in clicks: cv2.circle(im2, (u, v), 5, (0, 255, 255), -1)
        txt = steps[state['i']][2] if state['i'] < len(steps) else 'selesai: tekan q'
        cv2.rectangle(im2, (0, 0), (1280, 34), (0, 0, 0), -1); cv2.putText(im2, f'[{state["i"]}/{len(steps)}] {txt}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('ukur', im2); k = cv2.waitKey(30) & 0xFF
        if k == ord('q') or state['i'] >= len(steps) and k != 255: break
        if k == ord('z') and clicks and state['i'] > 0: clicks.pop(); state['i'] -= 1
        if k == ord('n') and state['i'] >= 3 and state['i'] < len(steps):
            nm = steps[state['i']][0]
            while state['i'] < len(steps) and steps[state['i']][0] == nm: state['i'] += 1
    cv2.imwrite(a.svo.replace('.svo2', '') + '_klik.png', im2); cv2.destroyAllWindows()
    ck = {r: tarik(u, v) for n, r, u, v in clicks if n == 'KALIBRASI'}
    if len(ck) < 3 or any(v is None for v in ck.values()): sys.exit('Tanda K1/K5/K4 belum lengkap atau kedalamannya tidak valid.')
    room = {'K1': (0, 0, 0), 'K5': (2.4, 0, 0), 'K4': (2.4, 1.8, 0)}
    ks = ['K1', 'K5', 'K4']; R, t = kabsch(np.array([ck[k] for k in ks]), np.array([room[k] for k in ks], float))
    print('posisi kamera di ruangan (harus kira-kira -0,9; 1,8; 2,4):', t.round(2))
    for p, q in (('K1', 'K5'), ('K5', 'K4'), ('K1', 'K4')): print(f'jarak {p}-{q} terukur depth {np.linalg.norm(ck[p]-ck[q]):.2f} m, seharusnya {np.linalg.norm(np.array(room[p])-np.array(room[q])):.2f} m')
    cam = np.array([-0.9, 1.8])
    P = {}
    for n, r, u, v in clicks:
        if n == 'KALIBRASI': continue
        x = tarik(u, v); P.setdefault(n, {})[r] = None if x is None else R @ x + t
    out = a.svo.replace('.svo2', '') + '_ukuran_depth.csv'
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['benda', 'A_x', 'A_y', 'B_x', 'B_y', 'lebar', 'tinggi_permukaan_z', 'pusat_x', 'pusat_y', 'jarak_kamera', 'kelas_jarak', 'catatan'])
        for n, d in P.items():
            if 'C' in d:
                c = d['C']
                if c is None: w.writerow([n] + [''] * 11); continue
                row = [n, '', '', '', '', '', round(c[2], 2), round(c[0], 2), round(c[1], 2)]
            else:
                if any(d.get(k) is None for k in 'ABS'): w.writerow([n, '', '', '', '', '', '', '', '', '', '', 'klik kurang / depth tidak valid']); continue
                a_, b_, s_ = d['A'], d['B'], d['S']; ab = b_[:2] - a_[:2]; L = np.linalg.norm(ab)
                lebar = 2 * abs(ab[0]*(s_[1]-a_[1]) - ab[1]*(s_[0]-a_[0])) / L if L > 0 else float('nan')
                cen = (a_[:2] + b_[:2]) / 2; row = [n, round(a_[0], 2), round(a_[1], 2), round(b_[0], 2), round(b_[1], 2), round(lebar, 2), round(float(np.mean([a_[2], b_[2], s_[2]])), 2), round(cen[0], 2), round(cen[1], 2)]
            j = math.hypot(row[7]-cam[0], row[8]-cam[1]); row += [round(j, 2), 'dekat' if j < 2.0 else ('sedang' if j < 3.5 else 'jauh'), 'PERKIRAAN dari depth ZED (bukan meteran)']
            w.writerow(row)
    print('tersimpan:', out)
main()
