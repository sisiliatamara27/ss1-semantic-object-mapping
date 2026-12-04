# Gambar point cloud 3D (tampak miring, depan, samping, atas) untuk 4 rekaman. Keluaran: ~/ta/gambar_peta_rapi/peta_3d/pointcloud/pc_<rekaman>_<tampak>.png (300 dpi).
# Titik objek: titik_deteksi.npz (deteksi yang cocok dengan objek yang digambar, aturan 0,30 m seperti peta_3d_rapi.py), warna = kelas.
# Titik lantai/latar (abu-abu): satu frame SVO (frame 300) -> bingkai ruangan via R,t kalibrasi (Kabsch), file bg_<rek>.npy dari pc_latar_svo.py; titik latar di dalam kotak objek dibuang.
# Semua titik dibatasi 0<=x<=5,4 dan 0<=y<=3,6. Venv: venv_gpu.
import sys, os, json, csv, math
sys.path.insert(0, '/home/labros/ta/scripts')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.patches import Polygon, Rectangle, Patch
from matplotlib.path import Path as MPath
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import peta_3d_rapi as P3

TMP = '/tmp/claude-1000/-home-labros-ta/37a72eae-dd80-403d-859e-95fab550c0d8/scratchpad/pc'
OUT = os.environ.get('P3D_PC_OUT', '/home/labros/ta/gambar_peta_rapi/peta_3d/pointcloud')
CAMZ = float(os.environ['P3D_CAMZ']) if os.environ.get('P3D_CAMZ') else None
N_OBJ_TARGET, N_BG = 100000, 150000
GRAY = '#A9A9A9'; PAL = P3.PAL; nama = P3.nama; REK = P3.REK
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'svg.fonttype': 'path'})
SK = float(os.environ.get('P3D_SKALA', '1')); FS = 10 * SK ** 0.85

def titik_objek(d):
    import csv as _c
    pd = f'{P3.HASIL}/peta_k25_{d["rek"]}'; z = np.load(f'{pd}/titik_deteksi.npz'); T = z['titik']; off = z['offset']
    det = list(_c.DictReader(open(f'{pd}/deteksi.csv'))); objs = [(o['id'], o['class'], o['position']['x'], o['position']['y']) for o in d['objs']]
    per = {o['id']: [] for o in d['objs']}
    for r in det:
        x, y = float(r['x']), float(r['y'])
        if not (0 <= x <= 5.4 and 0 <= y <= 3.6): continue
        best = None
        for i, c, ox, oy in objs:
            if c != r['kelas']: continue
            dd = math.hypot(x - ox, y - oy)
            if dd <= 0.30 and (best is None or dd < best[0]): best = (dd, i)
        if best is None: continue
        di = int(r['det_id']); per[best[1]].append(T[off[di]:off[di + 1]].astype(np.float32))
    out = {}
    for i, l in per.items():
        if not l: continue
        p = np.concatenate(l); ok = (p[:, 0] >= 0) & (p[:, 0] <= 5.4) & (p[:, 1] >= 0) & (p[:, 1] <= 3.6); out[i] = p[ok]
    return out

def sampel(per, target, rng):
    """cap per objek (bisection) agar total ~ target; objek kecil tetap utuh."""
    n = np.array([len(p) for p in per.values()]); lo, hi = 1, int(n.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(n, mid).sum() <= target: lo = mid
        else: hi = mid - 1
    cap = lo; P, I = [], []
    for i, p in per.items():
        q = p if len(p) <= cap else p[np.sort(rng.choice(len(p), cap, replace=False))]
        P.append(q); I.append(np.full(len(q), i, np.int32))
    return np.concatenate(P), np.concatenate(I), cap

def render(d, rec_pts):
    rek = d['rek']; XYZ, COL, boxes = rec_pts['xyz'], rec_pts['col'], d['objs']; cam = rec_pts['cam']; cls = [c for c in P3.KELAS if any(o['class'] == c for o in boxes)]
    leg = [Patch(fc=GRAY, ec='none', label='Floor / background (one SVO frame)')] + [Patch(fc=PAL[c], ec='black', lw=0.4, label=nama(c)) for c in cls] + [plt.Line2D([], [], marker='s', color='black', ls='', ms=6, label='Camera (arrow: view direction)' + (f', height {CAMZ:.1f} m (manual)' if CAMZ else '')), Patch(fc='none', ec='black', lw=0.8, label='Object box (transparent)')]
    judul = f'Point cloud, {REK[rek]}'; cam = cam.copy()
    if CAMZ: cam[2] = CAMZ
    cx, cy, cz = cam[:3]; ax_, ay_, az_ = cam[3:]
    def rect(W, Hh, ncol, left=0.08, top=0.55):
        rows = math.ceil(len(leg) / ncol); lh = rows * 0.25 + 0.75; return [left, lh / Hh, 1 - left - 0.03, (Hh - lh - top) / Hh]
    def legenda(fig, ncol=5): fig.legend(handles=leg, loc='lower center', ncol=ncol, fontsize=FS - 1, frameon=False, handlelength=1.2, columnspacing=1.2)
    def kotak2d(ax, tampak):
        for o in boxes:
            c = PAL[o['class']]; P = o['_P']
            if tampak == 'atas': ax.add_patch(Polygon(P, closed=True, fc=mc.to_rgba(c, 0.18), ec=(0, 0, 0, 0.85), lw=0.8, zorder=1e6))
            else:
                a, b = (P[:, 0].min(), P[:, 0].max()) if tampak == 'depan' else (P[:, 1].min(), P[:, 1].max())
                ax.add_patch(Rectangle((a, o['_z0']), b - a, o['_z1'] - o['_z0'], fc=mc.to_rgba(c, 0.18), ec=(0, 0, 0, 0.85), lw=0.8, zorder=1e6))
    def pasang(fig, ax, X, Y, depth_key, xl, yl, xlabel, ylabel, sub, camxy, camdir, inv=False, W=10, Hh=6):
        o = np.argsort(depth_key, kind='stable'); ax.scatter(X[o], Y[o], c=COL[o], s=0.7 * SK, linewidths=0, rasterized=True, zorder=2)
        ax.set_xlim(*xl); ax.set_ylim(*(yl[::-1] if inv else yl)); ax.set_aspect('equal'); ax.set_xlabel(xlabel, fontsize=FS); ax.set_ylabel(ylabel, fontsize=FS); ax.tick_params(labelsize=FS - 1)
        ax.plot(*camxy, 's', color='black', ms=7 * SK, zorder=1e7); ax.annotate('', xy=(camxy[0] + 0.6 * camdir[0], camxy[1] + 0.6 * camdir[1]), xytext=camxy, arrowprops=dict(arrowstyle='-|>', color='black', lw=1.4 * SK), zorder=1e7)
        ax.grid(color='#DDDDDD', lw=0.4); ax.set_title(f'{judul}, {sub}', fontsize=FS + 2, fontweight='bold')
    X, Y, Z = XYZ[:, 0], XYZ[:, 1], XYZ[:, 2]; res = {}
    # atas
    fig = plt.figure(figsize=(10 * SK, 7.4 * SK), dpi=300); ax = fig.add_axes(rect(10, 7.4, 5)); pasang(fig, ax, X, Y, Z, (-1.1, 5.6), (-0.15, 3.75), 'x (m)', 'y (m)', 'top view', (cx, cy), (ax_, ay_), inv=True)
    ax.add_patch(Rectangle((0, 0), 5.4, 3.6, fill=False, ec='black', lw=1.2, zorder=1e5)); kotak2d(ax, 'atas'); legenda(fig); fig.savefig(f'{OUT}/pc_{rek}_atas.png', dpi=300); plt.close(fig)
    # depan (melihat ke +y; dekat = y kecil -> gambar y besar dulu)
    fig = plt.figure(figsize=(10 * SK, 6.2 * SK), dpi=300); ax = fig.add_axes(rect(10, 6.2, 5)); pasang(fig, ax, X, Z, -Y, (-1.1, 5.6), (-0.25, 2.5), 'x (m)', 'z (m)', 'front view (looking toward +y)', (cx, cz), (ax_, az_))
    kotak2d(ax, 'depan'); ax.axhline(0, color='black', lw=0.6, zorder=1e5); legenda(fig); fig.savefig(f'{OUT}/pc_{rek}_depan.png', dpi=300); plt.close(fig)
    # samping (melihat ke -x dari +x; dekat = x besar -> gambar x kecil dulu)
    fig = plt.figure(figsize=(8 * SK, 7.0 * SK), dpi=300); ax = fig.add_axes(rect(8, 7.0, 3, left=0.1)); pasang(fig, ax, Y, Z, X, (-0.2, 3.8), (-0.25, 2.5), 'y (m)', 'z (m)', 'side view (looking toward −x)', (cy, cz), (ay_, az_))
    kotak2d(ax, 'samping'); ax.axhline(0, color='black', lw=0.6, zorder=1e5); legenda(fig, 3); fig.savefig(f'{OUT}/pc_{rek}_samping.png', dpi=300); plt.close(fig)
    # miring
    fig = plt.figure(figsize=(10 * SK, 7.4 * SK), dpi=300); ax = fig.add_axes([0.0, 0.1, 1.0, 0.86], projection='3d')
    ax.scatter(X, Y, Z, c=COL, s=0.6 * SK, linewidths=0, depthshade=False, rasterized=True)
    for o in boxes:
        P = o['_P']; z0, z1 = o['_z0'], o['_z1']; c = mc.to_rgba(PAL[o['class']], 0.18); top = [[x, y, z1] for x, y in P]; bot = [[x, y, z0] for x, y in P]
        f = [bot, top] + [[bot[i], bot[(i + 1) % 4], top[(i + 1) % 4], top[i]] for i in range(4)]
        ax.add_collection3d(Poly3DCollection(f, facecolors=c, edgecolors=(0, 0, 0, 0.8), linewidths=0.6))
    ax.plot([0, 5.4, 5.4, 0, 0], [0, 0, 3.6, 3.6, 0], [0] * 5, color='black', lw=1.2)
    ax.scatter([cx], [cy], [cz], marker='s', c='black', s=40, depthshade=False); ax.quiver(cx, cy, cz, ax_, ay_, az_, length=0.7, color='black', arrow_length_ratio=0.25, linewidths=1.4)
    ax.set_xlim(-1.1, 5.5); ax.set_ylim(0, 3.6); ax.set_zlim(-0.25, 2.5); ax.set_box_aspect((6.6, 3.6, 3.3)); ax.view_init(elev=26, azim=-62)
    ax.set_xlabel('x (m)', fontsize=FS); ax.set_ylabel('y (m)', fontsize=FS); ax.set_zlabel('z (m)', fontsize=FS); ax.tick_params(labelsize=FS - 1)
    fig.suptitle(f'{judul}, oblique view', fontsize=FS + 2, fontweight='bold', y=0.97); legenda(fig); fig.savefig(f'{OUT}/pc_{rek}_miring.png', dpi=300); plt.close(fig)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0); rows = []
    for rek in [r for r in ['U1_terang', 'U2_terang', 'U1_redup', 'U2_redup'] if r in P3.REK]:
        d = P3.muat(rek); per = titik_objek(d); pts_o, ids, cap = sampel(per, N_OBJ_TARGET, rng)
        cmap = {o['id']: mc.to_rgb(PAL[o['class']]) for o in d['objs']}; col_o = np.array([cmap[i] for i in ids])
        bg = np.load(f'{TMP}/bg_{rek}.npy'); n_bg0 = len(bg); cam = np.load(f'{TMP}/cam_{rek}.npy')
        keep = np.ones(len(bg), bool)
        for o in d['objs']:   # buang latar yang jatuh di dalam kotak objek
            m = MPath(o['_P']).contains_points(bg[:, :2]) & (bg[:, 2] >= o['_z0']) & (bg[:, 2] <= o['_z1']); keep &= ~m
        bg = bg[keep]; n_bg1 = len(bg); bg = bg[np.sort(rng.choice(len(bg), min(N_BG, len(bg)), replace=False))]
        XYZ = np.concatenate([bg, pts_o]); COL = np.concatenate([np.tile(mc.to_rgb(GRAY), (len(bg), 1)), col_o])
        assert (XYZ[:, 0] >= 0).all() and (XYZ[:, 0] <= 5.4).all() and (XYZ[:, 1] >= 0).all() and (XYZ[:, 1] <= 3.6).all()
        n_obj_all = sum(len(p) for p in per.values())
        rows.append([rek, len(d['objs']), n_obj_all, len(pts_o), cap, n_bg0, n_bg1, len(bg), len(XYZ)]); print(rows[-1])
        render(d, dict(xyz=XYZ, col=COL, cam=cam))
    with open(f'{OUT}/pc_jumlah_titik.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['rekaman', 'objek_digambar', 'titik_objek_tersedia_dalam_ruangan', 'titik_objek_dipakai', 'batas_titik_per_objek', 'titik_latar_frame300_dalam_ruangan', 'titik_latar_setelah_buang_kotak_objek', 'titik_latar_dipakai', 'titik_total_dipakai']); w.writerows(rows)
    print('selesai')
