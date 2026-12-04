# Buat file kalibrasi ruangan (R, t) untuk node ROS 2 dari klik K yang SUDAH tersimpan oleh ukur_otomatis.py.
# Pakai:  python3 buat_kalibrasi.py S1_tukar.svo2      -> menulis S1_tukar_kalibrasi.json
# Syarat: file S1_tukar_klik_K.json ada (dibuat saat ukur_otomatis.py dijalankan pada rekaman yang sama).
# Hitungannya SAMA dengan ukur_otomatis.py: median 15 frame dari detik ke-10, klik K1, K5, K4, Kabsch. Konvensi: titik_ruang = R @ titik_kamera + t
import sys, json, os, gc
import numpy as np

ROOM = {'K1': (0, 0, 0), 'K2': (5.4, 0, 0), 'K3': (5.4, 2.67, 0), 'K4': (2.4, 1.8, 0), 'K5': (2.4, 0, 0)}

def kabsch(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Qc - R @ Pc

def hitung(klik, Dm, fx, fy, cx, cy):
    def xyz(u, v):
        w = Dm[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]; w = w[np.isfinite(w) & (w > 0)]
        if w.size < 8: return None
        z = float(np.median(w)); return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
    pts = [(n, xyz(int(u), int(v))) for n, u, v in klik]
    fit = [(n, p) for n, p in pts if p is not None and n in ('K1', 'K5', 'K4')]
    if len(fit) < 3: raise SystemExit('K1, K5, K4 harus ada dan kedalamannya valid.')
    R, t = kabsch(np.array([p for n, p in fit]), np.array([ROOM[n] for n, p in fit], float))
    res = [float(np.linalg.norm(R @ p + t - np.array(ROOM[n]))) for n, p in fit]
    return R, t, res

if __name__ == '__main__':
    import pyzed.sl as sl
    svo = sys.argv[1]; base = svo.replace('.svo2', '').replace('.svo', ''); jf = base + '_klik_K.json'
    if not os.path.exists(jf): sys.exit(f'{jf} tidak ada. Jalankan dulu: python3 ukur_otomatis.py {svo} --bobot <bobot.pt> (untuk klik K).')
    klik = json.load(open(jf))
    zed = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(svo); ip.svo_real_time_mode = False; ip.coordinate_units = sl.UNIT.METER
    for mode in (sl.DEPTH_MODE.NEURAL, sl.DEPTH_MODE.ULTRA):
        ip.depth_mode = mode
        if zed.open(ip) == sl.ERROR_CODE.SUCCESS: print('mode depth:', mode); break
    else: sys.exit('Gagal membuka SVO.')
    cp = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    fps = getattr(zed.get_camera_information().camera_configuration, 'fps', 15) or 15
    nfr = zed.get_svo_number_of_frames(); mulai = min(int(10.0 * fps), max(nfr - 15 - 1, 0)); zed.set_svo_position(mulai)
    rt = sl.RuntimeParameters(); dm = sl.Mat(); D = []
    while len(D) < 15:
        if zed.grab(rt) != sl.ERROR_CODE.SUCCESS: break
        zed.retrieve_measure(dm, sl.MEASURE.DEPTH); d = dm.get_data().copy(); d[~np.isfinite(d)] = np.nan; D.append(d)
    zed.close(); gc.collect(); Dm = np.nanmedian(np.stack(D), axis=0)
    R, t, res = hitung(klik, Dm, cp.fx, cp.fy, cp.cx, cp.cy)
    print('posisi kamera di ruangan:', t.round(2), '| sisa Kabsch per titik K (m):', [round(r, 3) for r in res])
    if np.linalg.norm(t - np.array([-0.9, 1.8, 2.4])) > 0.5: print('PERINGATAN: posisi kamera menyimpang >0,5 m dari yang diukur; periksa klik K.')
    out = base + '_kalibrasi.json'
    json.dump({'R': R.tolist(), 't': t.tolist(), 'sumber': svo, 'klik': klik, 'catatan': 'R @ titik_kamera + t = titik_ruang; K1, K5, K4'}, open(out, 'w'), indent=1)
    print('tersimpan:', out)
