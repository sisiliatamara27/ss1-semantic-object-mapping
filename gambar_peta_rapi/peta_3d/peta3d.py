#!/usr/bin/env python3
"""Peta 3D gaya contoh dosen (lantai hunian + kotak transparan + label bergaris penunjuk + legenda kanan), data dari ~/ta/hasil/peta_k25_<rekaman>/.
Struktur mengikuti ~/ta/scripts/peta_v2_3d_rapi.py (zip contoh tidak memuat peta3d.py); ditulis ulang untuk format unified_map_akhir.json.
Hanya objek dengan pusat kotak di DALAM ruangan 5,4 x 3,6 m. Teks gambar berbahasa Inggris. Data hanya dibaca.
  source ~/ta/venv_gpu/bin/activate && python ~/ta/gambar_peta_rapi/peta_3d/peta3d.py [tanpa_titik|dengan_titik|semua]
Keluaran (nama baru, tidak menimpa):  gambar/peta3d_<rek>_<tampak>_tanpa_titik.png   pointcloud/peta3d_<rek>_<tampak>_dengan_titik.png
"""
import sys, os, json, csv, math
sys.path.insert(0, '/home/labros/ta/scripts')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox
from matplotlib.path import Path as MPath
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from mpl_toolkits.mplot3d import proj3d

BASE = '/home/labros/ta/gambar_peta_rapi'; OUT = f'{BASE}/peta_3d'; OUTROOT = os.environ.get('P3D_OUTROOT', OUT); GAM = f'{OUTROOT}/gambar'; PC = f'{OUTROOT}/pointcloud'; DAT = f'{OUT}/data'
CAMZ = float(os.environ['P3D_CAMZ']) if os.environ.get('P3D_CAMZ') else None      # tinggi kamera manual (m) hanya untuk marker; geometri peta tidak berubah
CAMLBL = f'camera (height {CAMZ:.1f} m, manual)' if CAMZ else 'camera'
HASIL = os.environ.get('P3D_HASIL', '/home/labros/ta/hasil'); SES = '/home/labros/ta/ukur_20261130/sesi'
TMP = '/tmp/claude-1000/-home-labros-ta/37a72eae-dd80-403d-859e-95fab550c0d8/scratchpad/pc'     # bg_<rek>.npy dari scripts/pc_latar_svo.py
REK = {'U1_terang': 'U1, bright light', 'U2_terang': 'U2, bright light', 'U1_redup': 'U1, dim light', 'U2_redup': 'U2, dim light'}
if os.environ.get('P3D_REK'): REK = {k: v for k, v in REK.items() if k in os.environ['P3D_REK'].split(',')}
PAL = json.load(open(f'{BASE}/palet_kelas25.json')); KELAS = list(PAL)
LX, LY, SEL = 5.4, 3.6, 0.05
OKU = {1: '#f2f2f2', 2: '#111111', 0: '#6e6e6e'}                 # kosong, terisi, belum diketahui (warna peta v2)
XL, YL, ZL = (-1.1, 6.2), (3.9, -0.3), (0, 2.5)
SUDUT = {'miring': (28, -125, 'persp'), 'depan': (0, 180, 'ortho'), 'samping': (0, -90, 'ortho'), 'atas': (90, -90, 'ortho')}
SK = float(os.environ.get('P3D_SKALA', '1')); FS = 10 * SK ** 0.85; VOX_B, VOX_A, MAKS_B = 0.05, 0.15, 150000
GESER = [(0, 14), (0, 32), (40, 20), (-40, 20), (56, 0), (-56, 0), (0, -22), (0, 52), (70, 38), (-70, 38), (84, 0), (-84, 0), (0, 74), (0, -44), (96, 56), (-96, 56), (0, 96), (110, 20), (-110, 20), (0, -70)]
GESER = [(a * SK, b * SK) for a, b in GESER]
nama = lambda c: c.replace('_', ' ')
dark = lambda c, f=0.6: tuple(np.array(mc.to_rgb(c)) * f)

def muat(rek):
    m = json.load(open(f'{HASIL}/peta_k25_{rek}/unified_map_akhir.json')); o = json.load(open(f'{HASIL}/peta_k25_{rek}/occupancy_map_akhir.json'))
    k = json.load(open(f'{SES}/{rek}_kalibrasi.json')); R = np.array(k['R']); t = np.array(k['t']); a = R @ np.array([0, 0, 1.0])
    objs = [x for x in m['objects'] if 0 <= x['kotak_pusat'][0] <= LX and 0 <= x['kotak_pusat'][1] <= LY]
    return dict(rek=rek, objs=objs, n_total=len(m['objects']), grid=np.array(list(o['data']), int).reshape(o['height'], o['width']), cam=t, arah=a / np.linalg.norm(a))

def voxel(xyz, rgb, v):
    if not len(xyz): return xyz, rgb
    key = np.concatenate([np.floor(xyz / v).astype(np.int64), rgb], 1); u, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); cnt = np.bincount(inv)
    return np.stack([np.bincount(inv, xyz[:, k]) / cnt for k in range(3)], 1), u[:, 3:6]

def siapkan_titik(d, rng):
    import pc_gambar_4tampak as PCG          # titik_objek(): titik_deteksi.npz -> per objek (aturan 0,30 m)
    per = PCG.titik_objek(d); P = []; C = []
    for o in d['objs']:
        p = per.get(o['id'])
        if p is None or not len(p): continue
        P.append(p); C.append(np.tile(np.array(mc.to_rgb(PAL[o['class']])) * 255, (len(p), 1)).astype(np.int64))
    P = np.concatenate(P); C = np.concatenate(C); n_raw = len(P)
    mb, cb = voxel(P, C, VOX_B); n_vox = len(mb)
    if len(mb) > MAKS_B: s = np.sort(rng.choice(len(mb), MAKS_B, replace=False)); mb, cb = mb[s], cb[s]
    bg = np.load(f'{TMP}/bg_{d["rek"]}.npy'); n_bg0 = len(bg); keep = np.ones(len(bg), bool)
    for o in d['objs']:
        keep &= ~(MPath(np.array(o['kotak_sudut'])).contains_points(bg[:, :2]) & (bg[:, 2] >= o['dasar_p5']) & (bg[:, 2] <= o['tinggi_p95']))
    bg = bg[keep]; n_bg1 = len(bg); bg = bg[bg[:, 2] <= ZL[1]]
    mg, _ = voxel(bg, np.zeros((len(bg), 3), np.int64), VOX_A)
    ok = lambda m: (m[:, 0] >= 0) & (m[:, 0] <= LX) & (m[:, 1] >= 0) & (m[:, 1] <= LY); mb_ok = ok(mb); mg_ok = ok(mg)
    assert mb_ok.all() and mg_ok.all()
    return dict(obj=(mb, cb), bg=mg, stat=dict(objek_titik_asli=n_raw, objek_voxel_5cm=n_vox, objek_digambar=len(mb), latar_frame300=n_bg0, latar_setelah_kotak_dibuang=n_bg1, latar_voxel_15cm_digambar=len(mg)))

def gambar(fig, ax, d, sudut, judul, titik=None):
    ax.computed_zorder = False
    for s_, col in ((1, OKU[1]), (2, OKU[2]), (0, OKU[0])):         # lantai (zorder terendah)
        iy, ix = np.nonzero(d['grid'] == s_)
        polys = [[(a * SEL, b * SEL, 0), ((a + 1) * SEL, b * SEL, 0), ((a + 1) * SEL, (b + 1) * SEL, 0), (a * SEL, (b + 1) * SEL, 0)] for a, b in zip(ix, iy)]
        if polys: ax.add_collection3d(Poly3DCollection(polys, facecolor=col, edgecolor='#d8d8d8' if s_ == 1 else 'none', linewidth=0.1, zorder=1))
    ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], [0] * 5, color='#1f4e9c', lw=1.6 * SK, zorder=2)
    if titik is not None:
        g = titik['bg']; ax.scatter(g[:, 0], g[:, 1], g[:, 2], s=2.2 * SK ** 2, c='#9a9a9a', depthshade=False, alpha=0.45, linewidths=0, zorder=3)
    faces, fcol = [], []; segs_s, segs_d = [], []
    for o in sorted(d['objs'], key=lambda o: -(o['dimensions']['l'] * o['dimensions']['w'])):
        z0, z1 = o['dasar_p5'], o['tinggi_p95']; s = np.array(o['kotak_sudut']); n = len(s); bot = [(p[0], p[1], z0) for p in s]; top = [(p[0], p[1], z1) for p in s]
        f = [bot, top] + [[bot[a], bot[(a + 1) % n], top[(a + 1) % n], top[a]] for a in range(n)]; al = 0.45 if o['layer'] == 'statis' else 0.28
        faces += f; fcol += [mc.to_rgba(PAL[o['class']], al)] * len(f)
        sg = [[bot[a], bot[(a + 1) % n]] for a in range(n)] + [[top[a], top[(a + 1) % n]] for a in range(n)] + [[bot[a], top[a]] for a in range(n)]
        (segs_s if o['layer'] == 'statis' else segs_d).append((sg, dark(PAL[o['class']], 0.55)))
    ax.add_collection3d(Poly3DCollection(faces, facecolors=fcol, edgecolor='none', zorder=4))
    for lst, ls_ in ((segs_s, 'solid'), (segs_d, 'dashed')):
        for sg, col in lst: ax.add_collection3d(Line3DCollection(sg, colors=[col], linewidths=1.8 * SK, linestyles=ls_, zorder=6))
    if titik is not None:
        m, c = titik['obj']; ax.scatter(m[:, 0], m[:, 1], m[:, 2], s=1.6 * SK ** 2, c=c / 255, depthshade=False, alpha=0.8, linewidths=0, zorder=5)
    t, a = d['cam'].copy(), d['arah']
    if CAMZ: t[2] = CAMZ
    e = t + 0.8 * a
    ax.scatter([t[0]], [t[1]], [t[2]], color='#c00000', s=60 * SK ** 2, depthshade=False, zorder=7); ax.plot([t[0], e[0]], [t[1], e[1]], [t[2], e[2]], color='#c00000', lw=3 * SK, zorder=7)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_zlim(*ZL)
    el, az, pr = SUDUT[sudut]; ax.view_init(elev=el, azim=az); ax.set_proj_type(pr)
    zoom = {'miring': 1.0, 'depan': 2.0, 'samping': 1.25, 'atas': 1.25}[sudut]; ax.set_box_aspect((XL[1] - XL[0], YL[0] - YL[1], 2.5 * (1.0 if sudut == 'miring' else 1.5)), zoom=zoom)
    ax.tick_params(labelsize=FS - 1); ax.set_xlabel('x (m)', fontsize=FS + 1); ax.set_ylabel('y (m)', fontsize=FS + 1); ax.set_zlabel('z (m)', fontsize=FS + 1)
    if sudut == 'depan': ax.set_xticks([]); ax.set_xlabel('')
    if sudut == 'samping': ax.set_yticks([]); ax.set_ylabel('')
    if sudut == 'atas': ax.set_zticks([]); ax.set_zlabel('')
    ax.set_title(judul, fontsize=FS + 4, pad=4)
    # ---- label: layar, tanpa tumpang tindih, garis penunjuk bila digeser ----
    fig.canvas.draw(); M = ax.get_proj(); scale = fig.dpi / 72.0
    sud = np.array([ax.transData.transform(proj3d.proj_transform(x, y, z, M)[:2]) for x in XL for y in (YL[1], YL[0]) for z in ZL])
    ab = Bbox([[sud[:, 0].min(), sud[:, 1].min()], [sud[:, 0].max(), sud[:, 1].max()]])
    def layar(x, y, z): x2, y2, _ = proj3d.proj_transform(x, y, z, M); return (x2, y2), ax.transData.transform((x2, y2))
    item = []
    for o in d['objs']:
        p2, pd = layar(o['kotak_pusat'][0], o['kotak_pusat'][1], o['tinggi_p95'])
        item.append(dict(teks=nama(o['class']), p2=p2, pd=pd, col=PAL[o['class']], urut=(0 if o['layer'] == 'statis' else 1, -o['dimensions']['l'] * o['dimensions']['w'])))
    item.append(dict(teks=CAMLBL, p2=layar(*t)[0], pd=layar(*t)[1], col='#c00000', urut=(-1, 0)))
    titik_lain = [it['pd'] for it in item]; terpakai = []
    for it in sorted(item, key=lambda it: it['urut']):
        w = (len(it['teks']) * FS * 0.6 + 8) * scale; h = (FS * 1.5 + 5) * scale; pilih = None
        for tahap in (1, 2):
            for dx, dy in GESER:
                cx, cy = it['pd'][0] + dx * scale, it['pd'][1] + dy * scale; bx = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if bx[0] < ab.x0 or bx[2] > ab.x1 or bx[1] < ab.y0 or bx[3] > ab.y1: continue
                if any(not (bx[2] < k[0] or bx[0] > k[2] or bx[3] < k[1] or bx[1] > k[3]) for k in terpakai): continue
                if tahap == 1 and any(bx[0] <= p[0] <= bx[2] and bx[1] <= p[1] <= bx[3] for p in titik_lain if p is not it['pd']): continue
                pilih = (dx, dy, bx); break
            if pilih: break
        if pilih is None: dx, dy = GESER[0]; cx, cy = it['pd'][0], it['pd'][1] + dy * scale; pilih = (dx, dy, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        dx, dy, bx = pilih; terpakai.append(bx); jauh = (dx, dy) != GESER[0]
        fig.add_artist(Annotation(it['teks'], xy=tuple(it['p2']), xycoords=ax.transData, xytext=(dx, dy), textcoords='offset points', ha='center', va='center', fontsize=FS,
                                  color='#c00000' if it['col'] == '#c00000' else '#111', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=it['col'], lw=1.0 * SK, alpha=0.88),
                                  arrowprops=dict(arrowstyle='-', color=it['col'], lw=1.0 * SK) if jauh else None, annotation_clip=False))
    return len(terpakai)

def legenda(fig, d, titik):
    cls = [c for c in KELAS if any(o['class'] == c for o in d['objs'])]
    h = [Patch(fc=OKU[1], ec='#999', label='floor: free'), Patch(fc=OKU[2], label='floor: occupied'), Patch(fc=OKU[0], label='floor: unknown')]
    h += [Patch(fc=PAL[c], ec=dark(PAL[c], 0.55), alpha=0.7, label=nama(c)) for c in cls]
    h += [Line2D([], [], color='k', lw=2, label='static (solid line)'), Line2D([], [], color='k', lw=2, ls='--', label='dynamic (dashed line)'), Line2D([], [], marker='o', color='#c00000', lw=2, label=('camera + view direction' + (f' (marker at z = {CAMZ:.1f} m)' if CAMZ else '')))]
    if titik: h += [Line2D([], [], marker='.', color='#9a9a9a', ls='', ms=9, label=f'floor/background points, voxel {int(VOX_A * 100)} cm'), Line2D([], [], marker='.', color='#555', ls='', ms=9, label=f'object points (class color), voxel {int(VOX_B * 100)} cm')]
    fig.legend(handles=h, loc='center right', fontsize=FS, frameon=False, bbox_to_anchor=(0.995, 0.5))

def pangkas(fn, pad=int(70 * SK)):
    from PIL import Image, ImageChops
    im = Image.open(fn).convert('RGB'); bg = Image.new('RGB', im.size, (255, 255, 255)); bb = ImageChops.difference(im, bg).getbbox()
    if bb: im.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.size[0]), min(bb[3] + pad, im.size[1]))).save(fn, dpi=(300, 300))

def hasil(d, tampak, titik, outdir, suffix):
    fig = plt.figure(figsize=(14 * SK, {'miring': 9.6, 'depan': 7.2, 'samping': 6.8, 'atas': 7.6}[tampak] * SK), dpi=300); ax = fig.add_axes([0.2, 0.02, 0.57, 0.92], projection='3d')
    ket = 'with points' if titik is not None else 'no points'
    n = gambar(fig, ax, d, tampak, f'Unified Map 3D, {REK[d["rek"]]}, {dict(miring="oblique", depan="front", samping="side", atas="top")[tampak]} view ({ket})', titik)
    legenda(fig, d, titik is not None); fn = f'{outdir}/peta3d_{d["rek"]}_{tampak}_{suffix}.png'; fig.canvas.draw(); rd = fig.canvas.get_renderer(); ex = [fig.bbox] + [l.get_window_extent(rd) for l in (ax.xaxis.label, ax.yaxis.label, ax.zaxis.label) if l.get_text()] + [a.get_window_extent(rd) for a in fig.artists] + [t.get_window_extent(rd) for t in fig.texts]
    u = Bbox.union(ex); bi = Bbox([[u.x0 / fig.dpi - 0.3, u.y0 / fig.dpi - 0.3], [u.x1 / fig.dpi + 0.3, u.y1 / fig.dpi + 0.3]])
    fig.savefig(fn, dpi=300, bbox_inches=bi); plt.close(fig); pangkas(fn); return fn, n

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'semua'; os.makedirs(GAM, exist_ok=True); os.makedirs(PC, exist_ok=True)
    D = [muat(r) for r in REK]; rng = np.random.default_rng(0); rows = []; exp = {'U1_terang': 14, 'U1_redup': 13, 'U2_terang': 25, 'U2_redup': 24}
    for d in D: print(d['rek'], 'total JSON', d['n_total'], 'dalam ruangan', len(d['objs']), 'harapan', exp[d['rek']], 'COCOK' if len(d['objs']) == exp[d['rek']] else 'TIDAK')
    for d in D:
        if mode in ('tanpa_titik', 'semua'):
            for t in SUDUT: fn, n = hasil(d, t, None, GAM, 'tanpa_titik'); print(os.path.basename(fn), 'label', n)
        if mode in ('dengan_titik', 'semua'):
            tp = siapkan_titik(d, rng); rows.append(dict(rekaman=d['rek'], **tp['stat']))
            for t in SUDUT: fn, n = hasil(d, t, tp, PC, 'dengan_titik'); print(os.path.basename(fn), 'label', n)
    if rows:
        with open(f'{PC}/peta3d_jumlah_titik.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(*rows, sep='\n')
