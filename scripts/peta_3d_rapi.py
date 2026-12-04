# Peta 3D (tampak atas, depan, samping, miring) + point cloud (PLY, HTML) dari keluaran peta U1/U2. Hanya objek di DALAM ruangan 5,4 x 3,6 m.
# Data dibaca dari ~/ta/hasil/peta_k25_*/ (unified_map_akhir.json, titik_deteksi.npz, deteksi.csv) dan pose kamera dari <rek>_kalibrasi.json. Data TIDAK diubah.
# Balok objek = poligon kotak_sudut (alas) dari dasar_p5 sampai tinggi_p95 (apa adanya dari JSON). Jalankan dengan venv_gpu (matplotlib + plotly).
import os, sys, json, csv, math, collections as C
import numpy as np
import matplotlib, matplotlib.patheffects; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.patches import Polygon, Rectangle, Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import plotly.graph_objects as go

CAMLBL = os.environ.get('P3D_CAMLBL', 'Camera')
BASE = '/home/labros/ta/gambar_peta_rapi'; OUT = f'{BASE}/peta_3d'; GAM = os.environ.get('P3D_GAM_RAPI', f'{OUT}/gambar'); PC = f'{OUT}/pointcloud'; DAT = f'{OUT}/data'
for d in (GAM, PC, DAT): os.makedirs(d, exist_ok=True)
HASIL = os.environ.get('P3D_HASIL', '/home/labros/ta/hasil'); SES = '/home/labros/ta/ukur_20261130/sesi'
REK = {'U1_terang': 'U1, bright light', 'U1_redup': 'U1, dim light', 'U2_terang': 'U2, bright light', 'U2_redup': 'U2, dim light'}
if os.environ.get('P3D_REK'): REK = {k: v for k, v in REK.items() if k in os.environ['P3D_REK'].split(',')}
PAL = json.load(open(f'{BASE}/palet_kelas25.json'))
KELAS = list(PAL)
BESAR = ['table', 'bed', 'chair', 'dish_rack', 'water_gallon']
XMAX, YMAX = 5.4, 3.6; XLIM, YLIM, ZLIM = (-1.3, 6.2), (-0.25, 3.85), (-0.1, 1.6)
KPT = {'K1': (0, 0), 'K2': (5.4, 0), 'K3': (5.4, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}
FS = 6.0
plt.rcParams.update({'font.family': ['Liberation Sans', 'Arial', 'DejaVu Sans'], 'svg.fonttype': 'path', 'axes.linewidth': 0.5})
nama = lambda c: c.replace('_', ' ')

def muat(rek):
    m = json.load(open(f'{HASIL}/peta_k25_{rek}/unified_map_akhir.json'))
    k = json.load(open(f'{SES}/{rek}_kalibrasi.json')); R = np.array(k['R']); t = np.array(k['t']); a = (R @ np.array([0, 0, 1.0]))[:2]; a /= np.linalg.norm(a)
    objs = [o for o in m['objects'] if 0 <= o['kotak_pusat'][0] <= XMAX and 0 <= o['kotak_pusat'][1] <= YMAX]
    for o in objs: o['_P'] = np.array(o['kotak_sudut']); o['_z0'] = o['dasar_p5']; o['_z1'] = o['tinggi_p95']
    return dict(rek=rek, objs=objs, n_total=len(m['objects']), cam=t, arah=a)

def urut_besar(objs):
    return sorted(objs, key=lambda o: (o['class'] not in BESAR, -(o['dimensions']['l'] * o['dimensions']['w'])))

def gaya_sumbu(ax, xl, yl, xt, yt):
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks(xt); ax.set_yticks(yt); ax.tick_params(labelsize=FS, length=2, width=0.4, pad=1.5)
    for s in ax.spines.values(): s.set_linewidth(0.5)

def v_atas(ax, d):
    ax.set_ylim(YLIM[1], YLIM[0]); ax.set_xlim(*XLIM); ax.set_aspect('equal', adjustable='box', anchor='NW')
    for x in np.arange(-1.0, 6.01, 0.5): ax.plot([x, x], YLIM, color='#CCCCCC', lw=0.25, zorder=1)
    for y in np.arange(0, 3.81, 0.5): ax.plot(XLIM, [y, y], color='#CCCCCC', lw=0.25, zorder=1)
    ax.add_patch(Rectangle((0, 0), XMAX, YMAX, fill=False, ec='black', lw=0.8, zorder=2))
    for i, o in enumerate(urut_besar(d['objs'])): ax.add_patch(Polygon(o['_P'], closed=True, fc=PAL[o['class']], ec='black', lw=0.4, alpha=0.9, zorder=3 + i * 0.01 + (3 if o['class'] not in BESAR else 0)))
    halo = [matplotlib.patheffects.withStroke(linewidth=1.4, foreground='white')]
    for kn, (kx, ky) in KPT.items():
        ax.plot(kx, ky, 'D', ms=2.6, mfc='white', mec='black', mew=0.5, zorder=9); ax.text(kx + (-0.1 if kx > 5 else 0.1), ky + 0.12, kn, fontsize=FS, ha='right' if kx > 5 else 'left', va='center', zorder=10, path_effects=halo)
    cx, cy = d['cam'][:2]; ax.plot(cx, cy, 's', ms=3, mfc='black', mec='black', zorder=9)
    ax.annotate('', xy=(cx + 0.55 * d['arah'][0], cy + 0.55 * d['arah'][1]), xytext=(cx, cy), arrowprops=dict(arrowstyle='-|>', color='black', lw=0.7, mutation_scale=5))
    ax.text(cx, cy + 0.2, CAMLBL, fontsize=FS, ha='center', va='top', path_effects=halo)
    ax.set_xticks(np.arange(-1, 7, 1)); ax.set_yticks(np.arange(0, 4, 1)); ax.tick_params(labelsize=FS, length=2, width=0.4, pad=1.5)
    ax.set_xlabel('x (m)', fontsize=FS, labelpad=1); ax.set_ylabel('y (m)', fontsize=FS, labelpad=1); ax.set_title('Top view', fontsize=FS + 1, fontweight='bold', pad=2)

def v_depan(ax, d, sisi):
    """front: lihat searah +y (x ke kanan); side: lihat searah -x (y ke kanan)."""
    ax.set_xlim(*(XLIM if sisi == 'front' else YLIM)); ax.set_ylim(*ZLIM); ax.set_aspect('equal', adjustable='box', anchor='NW')
    ax.axhline(0, color='#555555', lw=0.5, zorder=1)
    lim = (0, XMAX) if sisi == 'front' else (0, YMAX)
    for v in lim: ax.axvline(v, color='#999999', lw=0.4, ls='--', zorder=1)
    for z in np.arange(0, 1.51, 0.5): ax.plot(ax.get_xlim(), [z, z], color='#DDDDDD', lw=0.25, zorder=0)
    if sisi == 'front': key = lambda o: -o['position']['y']; ext = lambda o: (o['_P'][:, 0].min(), o['_P'][:, 0].max())
    else: key = lambda o: o['position']['x']; ext = lambda o: (o['_P'][:, 1].min(), o['_P'][:, 1].max())
    for i, o in enumerate(sorted(d['objs'], key=key)):
        a, b = ext(o); ax.add_patch(Rectangle((a, o['_z0']), b - a, o['_z1'] - o['_z0'], fc=PAL[o['class']], ec='black', lw=0.4, alpha=0.92, zorder=3 + i * 0.01))
    ax.set_xticks(np.arange(-1, 7, 1) if sisi == 'front' else np.arange(0, 4, 1)); ax.set_yticks([0, 0.5, 1.0, 1.5]); ax.tick_params(labelsize=FS, length=2, width=0.4, pad=1.5)
    ax.set_xlabel('x (m)' if sisi == 'front' else 'y (m)', fontsize=FS, labelpad=1); ax.set_ylabel('z (m)', fontsize=FS, labelpad=1)
    ax.set_title('Front view (looking toward +y)' if sisi == 'front' else 'Side view (looking toward −x)', fontsize=FS + 1, fontweight='bold', pad=2)

def v_miring(ax, d, elev=28, azim=-62):
    ax.set_xlim(0, XMAX); ax.set_ylim(0, YMAX); ax.set_zlim(0, 1.6); ax.set_box_aspect((XMAX, YMAX, 1.4)); ax.view_init(elev=elev, azim=azim)
    fl = np.array([[0, 0, 0], [XMAX, 0, 0], [XMAX, YMAX, 0], [0, YMAX, 0], [0, 0, 0]])
    ax.plot(fl[:, 0], fl[:, 1], fl[:, 2], color='black', lw=0.8)
    for x in range(1, 5): ax.plot([x, x], [0, YMAX], [0, 0], color='#BBBBBB', lw=0.3)
    for y in range(1, 4): ax.plot([0, XMAX], [y, y], [0, 0], color='#BBBBBB', lw=0.3)
    faces, cols = [], []
    for o in urut_besar(d['objs']):
        P = o['_P']; z0, z1 = o['_z0'], o['_z1']; c = np.array(mc.to_rgb(PAL[o['class']]))
        top = [[x, y, z1] for x, y in P]; bot = [[x, y, z0] for x, y in P]
        for i in range(4): faces.append([bot[i], bot[(i + 1) % 4], top[(i + 1) % 4], top[i]]); cols.append(tuple(c * 0.78))
        faces.append(bot); cols.append(tuple(c * 0.6)); faces.append(top); cols.append(tuple(np.minimum(c * 1.08, 1)))
    ax.add_collection3d(Poly3DCollection(faces, facecolors=cols, edgecolors='black', linewidths=0.3))
    ax.set_xlabel('x (m)', fontsize=FS, labelpad=-6); ax.set_ylabel('y (m)', fontsize=FS, labelpad=-6); ax.set_zlabel('z (m)', fontsize=FS, labelpad=-6)
    ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_yticks([0, 1, 2, 3]); ax.set_zticks([0, 0.5, 1.0, 1.5]); ax.tick_params(labelsize=FS, pad=-3)
    ax.set_title('Oblique view', fontsize=FS + 1, fontweight='bold', pad=-4)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis): pane.pane.set_alpha(0.0); pane._axinfo['grid']['linewidth'] = 0.25

def legenda(fig, classes, y_in, x0_in=0.1, w_in=None, ncol=6):
    W, H = fig.get_size_inches(); w_in = w_in or W - 0.2
    h = [Patch(fc=PAL[c], ec='black', lw=0.4, label=nama(c)) for c in classes]
    fig.legend(handles=h, loc='upper left', bbox_to_anchor=(x0_in / W, 1 - y_in / H), ncol=ncol, fontsize=FS, frameon=False, handlelength=1.0, handleheight=0.8, columnspacing=1.0, labelspacing=0.3, handletextpad=0.4, borderaxespad=0)
    return math.ceil(len(h) / ncol) * FS * 1.6 / 72

def figur_tampak(d, versi):
    rek = d['rek']; classes = [c for c in KELAS if any(o['class'] == c for o in d['objs'])]; judul = f'Unified Map (3D), {REK[rek]}'
    if versi == '2kolom':
        W = 7.1; l = 0.4; cw_ = 3.15; gx = 0.3; mwid = cw_ - 0.35
        h_top = mwid * 4.1 / 7.5; h_fr = mwid * 1.7 / 7.5; h_row1 = 2.35; tp = 0.3
        nlegrows = math.ceil(len(classes) / 7); h_leg = nlegrows * FS * 1.6 / 72
        y2 = tp + h_row1 + 0.2; hfr = mwid * (ZLIM[1] - ZLIM[0]) / 7.5; wsd = mwid * 4.1 / 7.5; hsd = wsd * (ZLIM[1] - ZLIM[0]) / 4.1
        H = y2 + max(hfr, hsd) + 0.4 + h_leg + 0.1 + 0.25
        fig = plt.figure(figsize=(W, H), dpi=300)
        a1 = fig.add_axes([l / W, 1 - (tp + h_top) / H, mwid / W, h_top / H]); v_atas(a1, d)
        a2 = fig.add_axes([(l + cw_ + gx - 0.3) / W, 1 - (tp + h_row1 - 0.05) / H, (cw_ + 0.3) / W, (h_row1 - 0.1) / H], projection='3d'); v_miring(a2, d)
        a3 = fig.add_axes([l / W, 1 - (y2 + hfr) / H, mwid / W, hfr / H]); v_depan(a3, d, 'front')
        a4 = fig.add_axes([(l + cw_ + gx) / W, 1 - (y2 + hsd) / H, wsd / W, hsd / H]); v_depan(a4, d, 'side')
        fig.text(0.5, 1 - 0.1 / H, judul, fontsize=FS + 2, fontweight='bold', ha='center', va='center')
        legenda(fig, classes, y2 + max(hfr, hsd) + 0.4, 0.4, W - 0.8, 7)
    else:
        W = 3.4; l = 0.38; mwid = W - l - 0.08; tp = 0.28
        h_top = mwid * 4.1 / 7.5; hfr = mwid * (ZLIM[1] - ZLIM[0]) / 7.5; hsd = mwid * (ZLIM[1] - ZLIM[0]) / 4.1; h_ob = 2.2; nlegrows = math.ceil(len(classes) / 3)
        H = tp + (h_top + 0.45) + (hfr + 0.45) + (hsd + 0.45) + h_ob + 0.1 + nlegrows * FS * 1.6 / 72 + 0.12
        fig = plt.figure(figsize=(W, H), dpi=300); y = tp + 0.12
        a1 = fig.add_axes([l / W, 1 - (y + h_top) / H, mwid / W, h_top / H]); v_atas(a1, d); y += h_top + 0.45
        a3 = fig.add_axes([l / W, 1 - (y + hfr) / H, mwid / W, hfr / H]); v_depan(a3, d, 'front'); y += hfr + 0.45
        a4 = fig.add_axes([l / W, 1 - (y + hsd) / H, mwid / W, hsd / H]); v_depan(a4, d, 'side'); y += hsd + 0.35
        a2 = fig.add_axes([0.0, 1 - (y + h_ob) / H, 1.0, h_ob / H], projection='3d'); v_miring(a2, d); y += h_ob + 0.05
        fig.text(0.5, 1 - 0.1 / H, judul, fontsize=FS + 1, fontweight='bold', ha='center', va='center')
        legenda(fig, classes, y, 0.1, W - 0.2, 3)
    for ext in ('png', 'svg'): fig.savefig(f'{GAM}/peta3d_{rek}_tampak_{versi}.{ext}', dpi=300)
    plt.close(fig)

def figur_gabungan(D):
    W = 7.1; allc = [c for c in KELAS if any(o['class'] == c for d in D for o in d['objs'])]; ph = 2.15; H = 0.28 + 2 * ph + 0.1 + math.ceil(len(allc) / 7) * FS * 1.6 / 72 + 0.15
    fig = plt.figure(figsize=(W, H), dpi=300)
    for i, d in enumerate(D):
        r, c = divmod(i, 2); ax = fig.add_axes([c * 0.5, 1 - (0.28 + r * ph + ph) / H, 0.5, ph / H], projection='3d'); v_miring(ax, d)
        ax.set_title(f'({"abcd"[i]}) Oblique view, {REK[d["rek"]]}', fontsize=FS + 1, fontweight='bold', pad=-4)
    fig.text(0.5, 1 - 0.1 / H, 'Unified Map (3D), four recordings (same scale and colors)', fontsize=FS + 2, fontweight='bold', ha='center', va='center')
    legenda(fig, allc, 0.28 + 2 * ph + 0.05, 0.4, W - 0.8, 7)
    for ext in ('png', 'svg'): fig.savefig(f'{GAM}/peta3d_4_rekaman_miring_2kolom.{ext}', dpi=300)
    plt.close(fig)

def pointcloud(d, rng):
    rek = d['rek']; pd = f'{HASIL}/peta_k25_{rek}'; z = np.load(f'{pd}/titik_deteksi.npz'); T = z['titik']; off = z['offset']
    det = list(csv.DictReader(open(f'{pd}/deteksi.csv'))); nm_obj = [(o['id'], o['class'], o['position']['x'], o['position']['y']) for o in d['objs']]
    pts = []; oid = []; cls = []; n_cocok = 0
    for r in det:
        x, y = float(r['x']), float(r['y'])
        if not (0 <= x <= XMAX and 0 <= y <= YMAX): continue
        best = None
        for i, c, ox, oy in nm_obj:
            if c != r['kelas']: continue
            dd = math.hypot(x - ox, y - oy)
            if dd <= 0.30 and (best is None or dd < best[0]): best = (dd, i, c)
        if best is None: continue
        di = int(r['det_id']); p = T[off[di]:off[di + 1]].astype(np.float32)
        pts.append(p); oid.append(np.full(len(p), best[1], np.int32)); cls.append(np.full(len(p), KELAS.index(best[2]), np.uint8)); n_cocok += 1
    P = np.concatenate(pts); O = np.concatenate(oid); K = np.concatenate(cls); n_all = len(P)
    ok = (P[:, 0] >= 0) & (P[:, 0] <= XMAX) & (P[:, 1] >= 0) & (P[:, 1] <= YMAX); n_dlm = int(ok.sum()); P, O, K = P[ok], O[ok], K[ok]
    cap = 300000
    if len(P) > cap: s = np.sort(rng.choice(len(P), cap, replace=False)); P, O, K = P[s], O[s], K[s]
    rgb = np.array([[int(PAL[KELAS[k]][i:i + 2], 16) for i in (1, 3, 5)] for k in K], np.uint8)
    v = np.zeros(len(P), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'), ('class_id', 'u1'), ('object_id', '<i4')])
    v['x'], v['y'], v['z'] = P[:, 0], P[:, 1], P[:, 2]; v['red'], v['green'], v['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]; v['class_id'] = K; v['object_id'] = O
    hdr = ('ply\nformat binary_little_endian 1.0\ncomment Unified Map point cloud %s (room frame, m); class_id = index in KELAS25; object_id = id in unified_map_akhir.json\n' % rek
           + f'element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar class_id\nproperty int object_id\nend_header\n')
    with open(f'{PC}/pointcloud_{rek}.ply', 'wb') as f: f.write(hdr.encode()); f.write(v.tobytes())
    # HTML (plotly), <= 40k titik
    h = np.sort(rng.choice(len(P), min(40000, len(P)), replace=False)); fig = go.Figure()
    for k in sorted(set(K[h].tolist())):
        m = h[K[h] == k]; fig.add_trace(go.Scatter3d(x=P[m, 0], y=P[m, 1], z=P[m, 2], mode='markers', name=nama(KELAS[k]), legendgroup=KELAS[k], marker=dict(size=1.6, color=PAL[KELAS[k]], opacity=0.85)))
    for o in d['objs']:
        Pp = o['_P']; z0, z1 = o['_z0'], o['_z1']; xs, ys, zs = [], [], []
        for zz in (z0, z1):
            for q in list(Pp) + [Pp[0]]: xs.append(q[0]); ys.append(q[1]); zs.append(zz)
            xs.append(None); ys.append(None); zs.append(None)
        for q in Pp: xs += [q[0], q[0], None]; ys += [q[1], q[1], None]; zs += [z0, z1, None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(color='black', width=1.5), legendgroup=o['class'], showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter3d(x=[0, XMAX, XMAX, 0, 0], y=[0, 0, YMAX, YMAX, 0], z=[0] * 5, mode='lines', line=dict(color='#444444', width=3), name='Room 5.4 x 3.6 m', hoverinfo='skip'))
    fig.update_layout(title=f'Unified Map point cloud, {REK[rek]}', scene=dict(xaxis_title='x (m)', yaxis_title='y (m)', zaxis_title='z (m)', aspectmode='data', xaxis=dict(range=[0, XMAX]), yaxis=dict(range=[0, YMAX])),
                      legend=dict(itemsizing='constant', font=dict(size=11)), margin=dict(l=0, r=0, t=40, b=0), template='plotly_white')
    fig.write_html(f'{PC}/pointcloud_{rek}.html', include_plotlyjs=True, full_html=True)
    return dict(rekaman=rek, deteksi_cocok=n_cocok, deteksi_total=len(det), titik_cocok=n_all, titik_dalam_ruangan=n_dlm, titik_ply=len(v), titik_html=len(h))

if __name__ == '__main__':
    D = [muat(r) for r in REK]; rows = []
    for d in D:
        print(d['rek'], 'total di JSON', d['n_total'], 'dalam ruangan', len(d['objs']))
        for o in d['objs']:
            rows.append([d['rek'], o['id'], o['class'], round(o['position']['x'], 3), round(o['position']['y'], 3), round(o['position']['z'], 3), o['dimensions']['l'], o['dimensions']['w'], o['dimensions']['h'], o['dasar_p5'], o['tinggi_p95'], o['confidence']])
    with open(f'{DAT}/objek_digambar_3d.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['rekaman', 'id', 'kelas', 'x', 'y', 'z_pusat', 'panjang', 'lebar', 'tinggi', 'dasar_p5', 'tinggi_p95', 'skor']); w.writerows(rows)
    cnt = C.Counter((r[0], r[2]) for r in rows)
    with open(f'{DAT}/jumlah_per_kelas_3d.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['kelas'] + list(REK) + ['total'])
        for c in KELAS: w.writerow([c] + [cnt[(r, c)] for r in REK] + [sum(cnt[(r, c)] for r in REK)])
        w.writerow(['SEMUA'] + [sum(cnt[(r, c)] for c in KELAS) for r in REK] + [len(rows)])
    for d in D:
        for v in ('1kolom', '2kolom'): figur_tampak(d, v)
    figur_gabungan(D)
    rng = np.random.default_rng(0); st = [pointcloud(d, rng) for d in D]
    with open(f'{DAT}/ringkasan_pointcloud.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(st[0])); w.writeheader(); w.writerows(st)
    print(*st, sep='\n'); print('selesai')
