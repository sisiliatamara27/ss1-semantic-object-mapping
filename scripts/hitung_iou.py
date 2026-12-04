# Hitung IoU mask pada frame yang sudah dilabeli (YOLO-seg), per objek, per kelas, dan per jarak.
# Untuk model A (latih T1 saja) pada frame T2 (aman, T2 tidak dipakai melatih A):
#   mkdir -p iou_T2/images iou_T2/labels
#   cp paket_latih_25kelas/images/T2_* iou_T2/images/ ; cp paket_latih_25kelas/labels/T2_* iou_T2/labels/
#   python3 hitung_iou.py --bobot ~/ta/runs/T1T2_seg25_A/weights/best.pt \
#       --gambar iou_T2/images --label iou_T2/labels --svo <folder yang berisi T2_*.svo2> --out hasil_iou_A
# Berjalan di CPU secara bawaan (aman dari error CUBLAS di Jetson).
# --svo = folder yang berisi T2_terang.svo2 dst. (opsional; dipakai membagi dekat/sedang/jauh dari depth ZED).
import argparse, os, glob, csv, sys, collections, statistics as st
import numpy as np, cv2
KELAS25 = "table bed chair dish_rack water_gallon bowl plate doll tupperware pot book laptop bag slippers knife spoon fork rice_ladle comb hair_clip hanger stick bottle shirt cup".split()

def baca_label(path, w, h):
    """YOLO seg (id x1 y1 x2 y2 ...) -> daftar (nama_kelas, mask bool)"""
    out = []
    if not os.path.exists(path): return out
    for ln in open(path):
        p = ln.split()
        if len(p) < 7: continue
        pts = (np.array(p[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [pts], 1)
        out.append((KELAS25[int(p[0])], m.astype(bool)))
    return out

def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0

def pasangkan(gt_list, pred_list):
    """Tiap GT dipasangkan dgn prediksi KELAS SAMA yang IoU-nya tertinggi; 0 bila tidak ada.
    gt_list: [(nama, mask)], pred_list: [(nama, mask, skor)]. Return [(nama, iou, skor)]"""
    hasil = []
    for nama, g in gt_list:
        best, sk = 0.0, None
        for pn, pm, ps in pred_list:
            if pn != nama: continue
            v = iou(g, pm)
            if v > best: best, sk = v, ps
        hasil.append((nama, best, sk))
    return hasil

def kelas_jarak(d):
    return None if d is None else ('dekat' if d < 2.0 else 'sedang' if d < 3.5 else 'jauh')

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--bobot', required=True); ap.add_argument('--gambar', required=True); ap.add_argument('--label', required=True)
    ap.add_argument('--svo', default=None); ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--gpu', action='store_true'); ap.add_argument('--out', default='hasil_iou')
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.bobot); nama_model = set(model.names.values())
    print('kelas model:', len(nama_model))
    zed_ok = False
    if a.svo:
        try:
            import pyzed.sl as sl; zed_ok = True
        except Exception as e:
            print('pyzed tidak ada, jarak dilewati:', e)
    files = sorted(glob.glob(os.path.join(a.gambar, '*.jpg')))
    if not files: sys.exit('Tidak ada gambar di ' + a.gambar)
    zeds = {}
    def jarak_gt(nama_gambar, masks):
        """jarak Euclid kamera->objek (median titik 3D di dalam mask) dari depth SVO. Frame SVO = 15 + 15*k (k = nomor di nama file)."""
        video, k = nama_gambar.rsplit('_', 1); k = int(k); idx = 15 + 15 * k
        if video not in zeds:
            p = next((q for q in (os.path.join(a.svo, video + e) for e in ('.svo2', '.svo')) if os.path.exists(q)), os.path.join(a.svo, video + '.svo2'))
            if not os.path.exists(p): zeds[video] = None; print('SVO tidak ada:', p); return [None] * len(masks)
            zed = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(p); ip.svo_real_time_mode = False; ip.coordinate_units = sl.UNIT.METER
            for mode in (sl.DEPTH_MODE.NEURAL, sl.DEPTH_MODE.ULTRA):
                ip.depth_mode = mode
                if zed.open(ip) == sl.ERROR_CODE.SUCCESS: break
            else: zeds[video] = None; return [None] * len(masks)
            zeds[video] = zed
        zed = zeds[video]
        if zed is None: return [None] * len(masks)
        cp = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        zed.set_svo_position(idx); zed.grab(sl.RuntimeParameters()); dm = sl.Mat(); zed.retrieve_measure(dm, sl.MEASURE.DEPTH)
        Z = dm.get_data().copy(); Z[~np.isfinite(Z)] = np.nan; H, W = Z.shape
        uu, vv = np.meshgrid(np.arange(W), np.arange(H)); X = (uu - cp.cx) * Z / cp.fx; Y = (vv - cp.cy) * Z / cp.fy
        R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2); out = []
        for m in masks:
            v = R[m]; v = v[np.isfinite(v)]; out.append(float(np.median(v)) if v.size > 20 else None)
        return out
    baris = []; luar = collections.Counter()
    for f in files:
        nm = os.path.splitext(os.path.basename(f))[0]; img = cv2.imread(f); h, w = img.shape[:2]
        gt_all = baca_label(os.path.join(a.label, nm + '.txt'), w, h)
        gt = [(n, m) for n, m in gt_all if n in nama_model]
        for n, m in gt_all:
            if n not in nama_model: luar[n] += 1
        r = model.predict(img, imgsz=a.imgsz, conf=a.conf, device=(0 if a.gpu else 'cpu'), retina_masks=True, verbose=False)[0]
        pred = []
        if r.masks is not None:
            for i in range(len(r.boxes)):
                pred.append((model.names[int(r.boxes.cls[i])], r.masks.data[i].cpu().numpy() > 0.5, float(r.boxes.conf[i])))
        hs = pasangkan(gt, pred)
        jr = jarak_gt(nm, [m for _, m in gt]) if zed_ok else [None] * len(gt)
        for (n, v, s), (_, m), d in zip(hs, gt, jr):
            baris.append(dict(gambar=nm, kelas=n, iou=round(v, 4), skor=None if s is None else round(s, 3), jarak_m=None if d is None else round(d, 2), kelas_jarak=kelas_jarak(d), luas_px=int(m.sum())))
        print(nm, 'GT:', len(gt), 'prediksi:', len(pred), 'IoU rata2:', round(float(np.mean([v for _, v, _ in hs])), 3) if hs else None)
    for z in zeds.values():
        if z is not None: z.close()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'iou_per_objek.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(baris[0].keys())); wr.writeheader(); wr.writerows(baris)
    def ringkas(nama, kunci):
        g = collections.defaultdict(list)
        for b in baris: g[kunci(b)].append(b['iou'])
        with open(os.path.join(a.out, nama), 'w', newline='') as fh:
            wr = csv.writer(fh); wr.writerow(['kelompok', 'jumlah_objek', 'iou_rata2', 'iou_median', 'objek_tak_terdeteksi_(IoU=0)'])
            for k in sorted(g, key=str): wr.writerow([k, len(g[k]), round(st.mean(g[k]), 3), round(st.median(g[k]), 3), sum(1 for v in g[k] if v == 0)])
        print('\n==', nama); [print(k, len(g[k]), 'rata2', round(st.mean(g[k]), 3), 'tak terdeteksi', sum(1 for v in g[k] if v == 0)) for k in sorted(g, key=str)]
    ringkas('iou_per_kelas.csv', lambda b: b['kelas']); ringkas('iou_per_jarak.csv', lambda b: b['kelas_jarak'] or 'tanpa_jarak'); ringkas('iou_semua.csv', lambda b: 'semua')
    print('\nobjek berlabel di luar 19 kelas (dilewati):', dict(luar)); print('hasil di folder:', a.out)
