# IoU peta (occupancy grid 5 cm, bingkai ruangan) untuk 12 frame T2, objek DI DALAM ruangan 5,4 x 3,6 m. Peta SATU frame (tanpa akumulasi).
# Aturan hunian TIDAK ditulis ulang: vp.okupansi_frame (peta_v2_proses.py, dipakai peta_node.py) + konstanta vp.SEL/NX/NY/HMIN/HMAX/PX/KER/P1.
# Bedanya dengan node: node memanggil okupansi_frame untuk SELURUH gambar; di sini dipanggil per objek (titik mask tererosi KER, tiap PX piksel)
# supaya sel punya kelas. Pose kamera = <U2>_kalibrasi.json (kamera sama dengan T2). Frame SVO = 15 + 15*k; kedalaman XYZ NEURAL (seperti node).
import sys, os, glob, csv, json, collections as C
sys.path.insert(0, '/home/labros/ta/scripts')
import numpy as np, cv2
import peta_v2_proses as vp
import pyzed.sl as sl
from ultralytics import YOLO

SES = '/home/labros/ta/ukur_20261130/sesi'; LAB = '/home/labros/ta/iou_T2_bersih/labels'; IMG = '/home/labros/ta/iou_T2/images'
OUT = '/home/labros/ta/hasil_iou_peta'; os.makedirs(OUT, exist_ok=True)
BOBOT = '/home/labros/ta/runs/T1T2_seg25_A/weights/best.pt'
KAL = {'T2_terang': 'U2_terang', 'T2_redup': 'U2_redup'}
KELAS = "table bed chair dish_rack water_gallon bowl plate doll tupperware pot book laptop bag slippers knife spoon fork rice_ladle comb hair_clip hanger stick bottle shirt cup".split()
XMAX, YMAX = 5.4, 3.6
SEL, NX, NY, PX, KER = vp.SEL, vp.NX, vp.NY, vp.PX, vp.KER
P1 = vp.P1
model = YOLO(BOBOT)

def titik(m, xyz, R, t):
    """m bool (H,W). Pusat = median semua piksel tererosi (aturan node); titik hunian = tiap PX piksel. Kembalikan (pusat_xyz_ruang, G_hunian) atau None."""
    me = cv2.erode(m.astype(np.uint8), KER).astype(bool)
    pts = xyz[me]; pts = pts[np.isfinite(pts).all(1)]; mm = me
    if len(pts) < 20:
        pts = xyz[m]; pts = pts[np.isfinite(pts).all(1)]; mm = m
    if len(pts) == 0: return None
    pc = R @ np.median(pts, 0) + t
    sub = np.zeros_like(mm); sub[::PX, ::PX] = mm[::PX, ::PX]
    q = xyz[sub]; q = q[np.isfinite(q).all(1)]
    return pc, (q @ R.T + t), len(pts)

def sel_kelas(objs, cam):
    """objs: [(kelas, G)] -> {kelas: bool (NX,NY)} lewat vp.okupansi_frame (hanya lapisan 'terisi')."""
    d = {}
    for k, G in objs:
        if len(G) == 0: continue
        occ, _ = vp.okupansi_frame(G, cam)
        d[k] = d.get(k, np.zeros((NX, NY), bool)) | occ
    return d

def jarak_sel(Gs, cam):
    """jarak 3D kamera -> pusat sel (x,y di tengah sel, z = median z titik hunian di sel itu). Nan bila sel tanpa titik."""
    D = np.full((NX, NY), np.nan)
    if not Gs: return D
    G = np.concatenate(Gs); G = G[(G[:, 2] >= vp.HMIN) & (G[:, 2] <= vp.HMAX)]
    ix = np.floor(G[:, 0] / SEL).astype(int); iy = np.floor(G[:, 1] / SEL).astype(int); ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    G, ix, iy = G[ok], ix[ok], iy[ok]; key = ix * NY + iy; o = np.argsort(key); key, zz = key[o], G[o, 2]
    u, st = np.unique(key, return_index=True)
    for a, b, kk in zip(st, list(st[1:]) + [len(key)], u):
        x, y = (kk // NY + 0.5) * SEL, (kk % NY + 0.5) * SEL
        D[kk // NY, kk % NY] = np.linalg.norm(np.array([x, y, np.median(zz[a:b])]) - cam)
    return D

def iou(a, b):
    u = (a | b).sum(); return (a & b).sum() / u if u else np.nan

frames = []   # satu entri per (conf, gambar)
cek_objek = C.defaultdict(lambda: C.defaultdict(list))   # kelas -> info objek acuan dalam
n_acuan_dalam = 0; n_acuan_luar = 0; n_pusat_beda = 0
for video, kal in KAL.items():
    j = json.load(open(f'{SES}/{kal}_kalibrasi.json')); R = np.array(j['R']); t = np.array(j['t'])
    z = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(f'{SES}/{video}.svo2'); ip.svo_real_time_mode = False
    ip.coordinate_units = sl.UNIT.METER; ip.depth_mode = sl.DEPTH_MODE.NEURAL
    if z.open(ip) != sl.ERROR_CODE.SUCCESS: sys.exit('gagal buka ' + video)
    for jpg in sorted(glob.glob(f'{IMG}/{video}_*.jpg')):
        nm = os.path.basename(jpg)[:-4]; k = int(nm.rsplit('_', 1)[1]); z.set_svo_position(15 + 15 * k); z.grab(sl.RuntimeParameters())
        im, xm = sl.Mat(), sl.Mat(); z.retrieve_image(im, sl.VIEW.LEFT); z.retrieve_measure(xm, sl.MEASURE.XYZ)
        bgr = np.ascontiguousarray(im.get_data()[:, :, :3]); xyz = xm.get_data()[:, :, :3].copy(); H, W = xyz.shape[:2]
        # --- acuan
        gt = []
        for ln in [l for l in open(f'{LAB}/{nm}.txt').read().splitlines() if l.strip()]:
            p = ln.split(); c = KELAS[int(p[0])]
            pts = (np.array(p[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32); m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [pts], 1)
            r = titik(m.astype(bool), xyz, R, t)
            if r is None: continue
            pc, G, n = r
            if 0 <= pc[0] <= XMAX and 0 <= pc[1] <= YMAX:
                gt.append((c, G)); n_acuan_dalam += 1; cek_objek[c]['n'].append(1)
                Gb = G[(G[:, 2] >= vp.HMIN) & (G[:, 2] <= vp.HMAX)]
                cek_objek[c]['z95'].append(float(np.percentile(G[:, 2], 95)) if len(G) else np.nan); cek_objek[c]['nG'].append(len(G)); cek_objek[c]['nband'].append(len(Gb))
            else: n_acuan_luar += 1
        cg = sel_kelas(gt, t)
        for conf in (0.25, 0.10):
            r = model.predict(bgr, conf=conf, iou=P1['iou'], imgsz=P1['imgsz'], retina_masks=P1['retina_masks'], max_det=P1['max_det'], device='cpu', verbose=False)[0]
            pr = []
            if r.masks is not None:
                for mk, c in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy().astype(int)):
                    rr = titik(mk, xyz, R, t)
                    if rr is None: continue
                    pc, G, n = rr
                    if 0 <= pc[0] <= XMAX and 0 <= pc[1] <= YMAX: pr.append((model.names[int(c)], G))
            cp = sel_kelas(pr, t)
            D = jarak_sel([G for _, G in gt] + [G for _, G in pr], t)
            frames.append(dict(conf=conf, gambar=nm, gt=cg, pr=cp, D=D, n_gt=len(gt), n_pr=len(pr)))
    z.close()
print('objek acuan dalam', n_acuan_dalam, 'luar', n_acuan_luar, '(12 frame x 2 rekaman: harus 372 dan 36)')
import pickle; pickle.dump(dict(frames=frames, cek={k: dict(v) for k, v in cek_objek.items()}, dalam=n_acuan_dalam, luar=n_acuan_luar), open(f'{OUT}/_hasil_mentah.pkl', 'wb'))
