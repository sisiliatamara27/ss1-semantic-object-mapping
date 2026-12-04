# Gambar peta semantik (Unified Map) rapi untuk paper: 4 rekaman U1/U2, hanya objek di DALAM ruangan 5,4 x 3,6 m.
# Data dibaca dari ~/ta/hasil/peta_k25_*/ (unified_map_akhir.json, occupancy_map_akhir.json) + pose kamera dari <rekaman>_kalibrasi.json. Data TIDAK diubah.
import sys, os, json, csv, math, collections as C
sys.path.insert(0, '/home/labros/ta/scripts')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path as MPath
import matplotlib.patheffects as pe
from paleta_kelas25 import KELAS, BESAR, bangun

OUT = os.environ.get('P3D_OUT2D', '/home/labros/ta/gambar_peta_rapi'); os.makedirs(OUT, exist_ok=True)
HASIL = os.environ.get('P3D_HASIL', '/home/labros/ta/hasil'); SES = '/home/labros/ta/ukur_20261130/sesi'
REK = {'U1_terang': 'U1, bright light', 'U1_redup': 'U1, dim light', 'U2_terang': 'U2, bright light', 'U2_redup': 'U2, dim light'}
if os.environ.get('P3D_REK'): REK = {k: v for k, v in REK.items() if k in os.environ['P3D_REK'].split(',')}
LWS = 1.0      # pengali tebal garis/penanda (versi besar > 1)
PAL = bangun()
XMAX, YMAX = 5.4, 3.6
XLIM, YLIM = (-1.3, 6.2), (-0.25, 3.85)
KPT = {'K1': (0, 0), 'K2': (5.4, 0), 'K3': (5.4, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}   # sama dengan buat_kalibrasi.py
OCC_C = {0: '#E3E3E3', 1: '#FFFFFF', 2: '#9A9A9A'}      # unknown, free, occupied
plt.rcParams.update({'font.family': ['Liberation Sans', 'Arial', 'DejaVu Sans'], 'svg.fonttype': 'path', 'axes.linewidth': 0.5})

def nama(c): return c.replace('_', ' ')
def lum(h): r, g, b = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]; return 0.2126 * r + 0.7152 * g + 0.0722 * b
def ov(a, b):   # rect=(cx,cy,w,h) -> luas irisan
    dx = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2); dy = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    return max(dx, 0) * max(dy, 0)

def muat(rek):
    m = json.load(open(f'{HASIL}/peta_k25_{rek}/unified_map_akhir.json')); o = json.load(open(f'{HASIL}/peta_k25_{rek}/occupancy_map_akhir.json'))
    k = json.load(open(f'{SES}/{rek}_kalibrasi.json')); R = np.array(k['R']); t = np.array(k['t']); ax_ = (R @ np.array([0, 0, 1.0]))[:2]; ax_ /= np.linalg.norm(ax_)
    objs = [x for x in m['objects'] if 0 <= x['kotak_pusat'][0] <= XMAX and 0 <= x['kotak_pusat'][1] <= YMAX]
    grid = np.array(list(o['data']), int).reshape(o['height'], o['width'])
    return dict(rek=rek, objs=objs, n_total=len(m['objects']), grid=grid, cam=t[:2], arah=ax_)

def gambar_peta(ax, d, fs):
    """Gambar satu peta pada ax (sudah berukuran final). Kembalikan daftar bernomor [(no, kelas, skor, warna)]."""
    fig = ax.figure
    ax.set_xlim(*XLIM); ax.set_ylim(YLIM[1], YLIM[0]); ax.set_aspect('equal', adjustable='box')
    img = np.array([[matplotlib.colors.to_rgb(OCC_C[v]) for v in r] for r in d['grid']])
    ax.imshow(img, extent=[0, XMAX, YMAX, 0], origin='upper', zorder=0, interpolation='nearest')
    for x in np.arange(-1.0, 6.01, 0.5): ax.plot([x, x], YLIM, color='#B8B8B8', lw=0.25 * LWS, zorder=1)
    for y in np.arange(0, 3.81, 0.5): ax.plot(XLIM, [y, y], color='#B8B8B8', lw=0.25 * LWS, zorder=1)
    ax.add_patch(Rectangle((0, 0), XMAX, YMAX, fill=False, ec='black', lw=0.8 * LWS, zorder=2))
    ax.set_xticks(np.arange(-1, 7, 1)); ax.set_yticks(np.arange(0, 4, 1)); ax.tick_params(labelsize=fs, length=2 * LWS, width=0.4 * LWS, pad=1.5 * LWS)
    ax.set_xlabel('x (m)', fontsize=fs, labelpad=1); ax.set_ylabel('y (m)', fontsize=fs, labelpad=1)
    fig.canvas.draw()
    p0 = ax.transData.transform((0, 0)); p1 = ax.transData.transform((1, 0)); ptm = abs(p1[0] - p0[0]) * 72 / fig.dpi   # pt per meter
    cw = lambda s: 0.58 * fs * len(s) / ptm         # lebar teks (m), perkiraan
    chh = 1.15 * fs / ptm
    halo = [pe.withStroke(linewidth=1.6 * LWS, foreground='white')]
    fixed = []
    # titik K + kamera
    for kn, (kx, ky) in KPT.items():
        ax.plot(kx, ky, marker='D', ms=3.0 * LWS, mfc='white', mec='black', mew=0.6 * LWS, zorder=9, ls='')
        dx = -0.10 if kx > 5 else 0.10; ha = 'right' if kx > 5 else 'left'
        ax.text(kx + dx, ky + 0.10, kn, fontsize=fs, ha=ha, va='center', zorder=10, path_effects=halo)
        fixed.append((kx + dx + (-cw(kn) / 2 if kx > 5 else cw(kn) / 2), ky + 0.10, cw(kn), chh))
    cx, cy = d['cam']; ex, ey = cx + 0.55 * d['arah'][0], cy + 0.55 * d['arah'][1]
    ax.plot(cx, cy, marker='s', ms=3.5 * LWS, mfc='black', mec='black', zorder=9)
    ax.annotate('', xy=(ex, ey), xytext=(cx, cy), arrowprops=dict(arrowstyle='-|>', color='black', lw=0.8 * LWS, mutation_scale=5 * LWS), zorder=9)
    ax.text(cx, cy + 0.2, 'Camera', fontsize=fs, ha='center', va='top', zorder=10, path_effects=halo); fixed.append((cx, cy + 0.2 + chh / 2, cw('Camera'), chh))
    # objek
    objs = d['objs']; poly = {}
    for o in objs:
        P = np.array(o['kotak_sudut']); poly[o['id']] = P
    besar = sorted([o for o in objs if o['class'] in BESAR], key=lambda o: -(o['dimensions']['l'] * o['dimensions']['w']))
    kecil = [o for o in objs if o['class'] not in BESAR]
    for i, o in enumerate(besar):
        ax.add_patch(Polygon(poly[o['id']], closed=True, fc=PAL[o['class']], ec='black', lw=0.5 * LWS, alpha=0.88, zorder=3 + i * 0.01))
    for o in kecil:
        ax.add_patch(Polygon(poly[o['id']], closed=True, fc=PAL[o['class']], ec='black', lw=0.45 * LWS, zorder=6))
    def muat_di(px, py, w_, h_, P, pad=0.02):
        c = np.array([[px - w_ / 2 - pad, py - h_ / 2 - pad], [px + w_ / 2 + pad, py - h_ / 2 - pad], [px + w_ / 2 + pad, py + h_ / 2 + pad], [px - w_ / 2 - pad, py + h_ / 2 + pad]])
        return bool(MPath(P).contains_points(c).all())
    def bb(o): P = poly[o['id']]; return ((P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2, np.ptp(P[:, 0]), np.ptp(P[:, 1]))
    entries = []; placed = []; nama_in = []
    kboxes = {o['id']: bb(o) for o in kecil}
    # nama di dalam kotak untuk furnitur besar bila muat
    nolabel = []
    for o in besar:
        b = bb(o); s = nama(o['class'])
        if True:
            c = PAL[o['class']]; bestn = None
            for fx_, fy_ in [(0, 0), (-0.3, 0), (0.3, 0), (-0.45, 0), (0.45, 0), (0, -0.3), (0, 0.3), (-0.3, -0.3), (0.3, 0.3), (-0.3, 0.3), (0.3, -0.3)]:
                px, py = b[0] + fx_ * b[2], b[1] + fy_ * b[3]; rect = (px, py, cw(s), chh)
                if not muat_di(px, py, cw(s), chh, poly[o['id']]): continue
                cst = sum(ov((q[0], q[1], q[2] * 1.5, q[3] * 1.3), rect) for q in fixed) / (cw(s) * chh) + 2 * sum(ov(rect, kb) for kb in kboxes.values()) / (cw(s) * chh) + 0.01 * (abs(fx_) + abs(fy_))
                if bestn is None or cst < bestn[0]: bestn = (cst, px, py)
            if bestn is None: nolabel.append(o); continue
            _, px, py = bestn; ax.text(px, py, s, fontsize=fs, ha='center', va='center', color='black' if lum(c) > 0.5 else 'white', zorder=8); fixed.append((px, py, cw(s), chh))
    # sisanya bernomor: urut kelas lalu x
    num = sorted(nolabel + kecil, key=lambda o: (KELAS.index(o['class']), o['kotak_pusat'][0]))
    for n, o in enumerate(num, 1):
        b = bb(o); s = str(n); lw_, lh_ = cw(s) + 1.0 / ptm, chh * 1.3
        c = PAL[o['class']]; entries.append((n, o['class'], o['confidence'], c))
        # nomor di dalam kotak bila muat
        if muat_di(poly[o['id']].mean(0)[0], poly[o['id']].mean(0)[1], lw_ * 1.2, lh_ * 1.1, poly[o['id']], pad=0.0):
            ax.text(poly[o['id']].mean(0)[0], poly[o['id']].mean(0)[1], s, fontsize=fs, ha='center', va='center', color='black' if lum(c) > 0.5 else 'white', zorder=8)
            placed.append((poly[o['id']].mean(0)[0], poly[o['id']].mean(0)[1], lw_, lh_)); continue
        best = None
        for r in (0.14, 0.2, 0.28, 0.38, 0.5, 0.65, 0.85):
            for th in range(0, 360, 30):
                px, py = b[0] + r * math.cos(math.radians(th)), b[1] + r * math.sin(math.radians(th)); rect = (px, py, lw_, lh_)
                cost = r * 8
                if px - lw_ / 2 < XLIM[0] + 0.02 or px + lw_ / 2 > XLIM[1] - 0.02 or py - lh_ / 2 < YLIM[0] + 0.02 or py + lh_ / 2 > YLIM[1] - 0.02: cost += 1e4
                a = lw_ * lh_
                cost += 1000 * sum(ov(rect, q) for q in placed) / a + 600 * sum(ov(rect, q) for q in fixed) / a
                cost += 150 * sum(ov(rect, kb) for i, kb in kboxes.items() if i != o['id']) / a + 60 * ov(rect, b) / a
                if best is None or cost < best[0]: best = (cost, px, py)
        _, px, py = best; placed.append((px, py, lw_, lh_))
        ax.plot([b[0], px], [b[1], py], color='#444444', lw=0.35 * LWS, zorder=7)
        ax.text(px, py, s, fontsize=fs, ha='center', va='center', zorder=10, path_effects=halo)
    return entries

def legenda_simbol(fig, x, y, w, classes, fs, ncol, judul=True):
    """Legenda kelas (swatch) + simbol peta pada kotak (x,y,w) dalam inci dari kiri-atas. Kembalikan tinggi (inci)."""
    W, H = fig.get_size_inches(); rowh = fs * 1.35 / 72
    items = [('sw', PAL[c], nama(c)) for c in classes] + [('occ', OCC_C[2], 'Occupied cell'), ('occ', OCC_C[1], 'Free cell'), ('occ', OCC_C[0], 'Unknown cell'), ('K', None, 'K1-K5 reference points'), ('cam', None, 'Camera (arrow: view)')]
    nrow = math.ceil(len(items) / ncol); colw = w / ncol
    for i, (typ, col, lab) in enumerate(items):
        r, c = i % nrow, i // nrow
        px, py = x + c * colw, y + r * rowh   # kiri-atas baris (inci)
        fx, fy = px / W, 1 - (py + rowh / 2) / H; sz = fs * 0.6 / 72
        if typ in ('sw', 'occ'): fig.patches.append(Rectangle((px / W, 1 - (py + rowh / 2 + sz / 2) / H), sz / W, sz / H, transform=fig.transFigure, fc=col, ec='black', lw=0.4))
        elif typ == 'K': fig.lines.append(plt.Line2D([px / W + sz / 2 / W], [fy], marker='D', ms=3, mfc='white', mec='black', mew=0.6, ls='', transform=fig.transFigure))
        else: fig.lines.append(plt.Line2D([px / W + sz / 2 / W], [fy], marker='s', ms=3.5 * LWS, mfc='black', mec='black', ls='', transform=fig.transFigure))
        fig.text((px + sz + 2 / 72) / W, fy, lab, fontsize=fs, ha='left', va='center')
    return nrow * rowh

def daftar_nomor(fig, x, y, w, entries, fs, ncol):
    W, H = fig.get_size_inches(); rowh = fs * 1.35 / 72; nrow = math.ceil(len(entries) / ncol) if entries else 0; colw = w / ncol
    for i, (n, c, sk, col) in enumerate(entries):
        r, k = i % nrow, i // nrow; px, py = x + k * colw, y + r * rowh; fy = 1 - (py + rowh / 2) / H; sz = fs * 0.6 / 72
        fig.patches.append(Rectangle((px / W, 1 - (py + rowh / 2 + sz / 2) / H), sz / W, sz / H, transform=fig.transFigure, fc=col, ec='black', lw=0.4))
        fig.text((px + sz + 2 / 72) / W, fy, f'{n}', fontsize=fs, ha='left', va='center', fontweight='bold')
        fig.text((px + sz + 2 / 72 + 0.13 * fs / 7.2 * (1.2 if n >= 10 else 0.8)) / W, fy, f'{nama(c)}  {sk:.2f}', fontsize=fs, ha='left', va='center')
    return nrow * rowh

def satu(d, versi, fs=6.0):
    rek = d['rek']; judul = f'Unified Map, {REK[rek]}'; classes = [c for c in KELAS if any(o['class'] == c for o in d['objs'])]
    if versi == '1kolom':
        W = 3.4; l, r, tp = 0.36, 0.06, 0.22; mw = W - l - r; mh = mw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
        nol = len([o for o in d['objs'] if o['class'] not in BESAR]) + 4   # perkiraan jumlah entri bernomor (dihitung ulang setelah gambar)
        # gambar sementara untuk tahu entri
        fig = plt.figure(figsize=(W, 6), dpi=300); ax = fig.add_axes([l / W, 1 - (tp + mh) / 6, mw / W, mh / 6]); ent = gambar_peta(ax, d, fs); plt.close(fig)
        h_leg = math.ceil((len(classes) + 5) / 2) * fs * 1.35 / 72; h_num = math.ceil(len(ent) / 3) * fs * 1.35 / 72
        H = tp + mh + 0.32 + h_leg + 0.28 + h_num + 0.08
        fig = plt.figure(figsize=(W, H), dpi=300); ax = fig.add_axes([l / W, 1 - (tp + mh) / H, mw / W, mh / H]); ent = gambar_peta(ax, d, fs)
        fig.text(0.5, 1 - 0.07 / H, judul, fontsize=fs + 1, fontweight='bold', ha='center', va='center')
        y0 = tp + mh + 0.32; fig.text(0.04, 1 - (y0 - 0.06) / H, 'Class colors and map symbols', fontsize=fs, fontweight='bold', va='center'); y0 += 0.04
        legenda_simbol(fig, 0.05, y0, W - 0.1, classes, fs, 2); y1 = y0 + h_leg + 0.12
        fig.text(0.04 * 1, 1 - (y1 - 0.0) / H, 'Numbered objects (No., class, score)', fontsize=fs, fontweight='bold', va='center'); daftar_nomor(fig, 0.05, y1 + 0.1, W - 0.1, ent, fs, 3)
    else:
        W = 7.1; l, tp = 0.38, 0.24; pw = 2.45; mw = W - l - pw - 0.25; mh = mw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
        fig0 = plt.figure(figsize=(W, 6), dpi=300); ax0 = fig0.add_axes([l / W, 1 - (tp + mh) / 6, mw / W, mh / 6]); ent = gambar_peta(ax0, d, fs); plt.close(fig0)
        h_leg = math.ceil((len(classes) + 5) / 2) * fs * 1.35 / 72; h_num = math.ceil(len(ent) / 2) * fs * 1.35 / 72
        H = max(tp + mh + 0.45, tp + 0.2 + h_leg + 0.3 + h_num + 0.1)
        fig = plt.figure(figsize=(W, H), dpi=300); ax = fig.add_axes([l / W, 1 - (tp + mh) / H, mw / W, mh / H]); ent = gambar_peta(ax, d, fs)
        fig.text((l + mw / 2) / W, 1 - 0.09 / H, judul, fontsize=fs + 1.5, fontweight='bold', ha='center', va='center')
        px = l + mw + 0.25; y0 = tp + 0.05; fig.text(px / W, 1 - y0 / H, 'Class colors and map symbols', fontsize=fs, fontweight='bold', va='center')
        legenda_simbol(fig, px, y0 + 0.1, pw, classes, fs, 2); y1 = y0 + 0.1 + h_leg + 0.18
        fig.text(px / W, 1 - y1 / H, 'Numbered objects (No., class, score)', fontsize=fs, fontweight='bold', va='center'); daftar_nomor(fig, px, y1 + 0.1, pw, ent, fs, 2)
    for ext in ('png', 'svg'): fig.savefig(f'{OUT}/peta_{rek}_{versi}.{ext}', dpi=300)
    plt.close(fig); return ent

def satu_besar(d, fs=11.0, sc=2.0):
    """Versi BESAR (permintaan dosen): lebar 14,2 inci, huruf 11 pt, garis/penanda lebih tebal. Isi sama dengan versi 2 kolom."""
    global LWS
    LWS = 1.8; rek = d['rek']; judul = f'Unified Map, {REK[rek]}'; classes = [c for c in KELAS if any(o['class'] == c for o in d['objs'])]
    W = 7.1 * sc; l, tp = 0.38 * sc, 0.24 * sc; pw = 2.6 * sc; mw = W - l - pw - 0.25 * sc; mh = mw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    fig0 = plt.figure(figsize=(W, 12), dpi=300); ax0 = fig0.add_axes([l / W, 1 - (tp + mh) / 12, mw / W, mh / 12]); ent = gambar_peta(ax0, d, fs); plt.close(fig0)
    rowh = fs * 1.4 / 72; h_leg = math.ceil((len(classes) + 5) / 2) * rowh; h_num = math.ceil(len(ent) / 2) * rowh
    H = max(tp + mh + 0.45 * sc, tp + 0.2 * sc + h_leg + 0.3 * sc + h_num + 0.1 * sc)
    fig = plt.figure(figsize=(W, H), dpi=300); ax = fig.add_axes([l / W, 1 - (tp + mh) / H, mw / W, mh / H]); ent = gambar_peta(ax, d, fs)
    fig.text((l + mw / 2) / W, 1 - 0.1 * sc / H, judul, fontsize=fs + 3, fontweight='bold', ha='center', va='center')
    px = l + mw + 0.25 * sc; y0 = tp + 0.05 * sc; fig.text(px / W, 1 - y0 / H, 'Class colors and map symbols', fontsize=fs, fontweight='bold', va='center')
    legenda_simbol(fig, px, y0 + 0.1 * sc, pw, classes, fs, 2); y1 = y0 + 0.1 * sc + h_leg + 0.18 * sc
    fig.text(px / W, 1 - y1 / H, 'Numbered objects (No., class, score)', fontsize=fs, fontweight='bold', va='center'); daftar_nomor(fig, px, y1 + 0.1 * sc, pw, ent, fs, 2)
    for ext in ('png', 'svg'): fig.savefig(f'{OUT}/peta_{rek}_besar.{ext}', dpi=300)
    plt.close(fig); LWS = 1.0; return ent

def gabungan(D, fs=6.0):
    W = 7.1; l, r, gap = 0.36, 0.08, 0.2; mw = (W - l - r - gap - 0.0) / 2 - 0.0; mw = (W - l * 2 - gap) / 2 + 0.0
    mw = (W - 2 * l - 0.1) / 2; mh = mw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0]); tp = 0.24; rowh = fs * 1.35 / 72
    ents = {}
    for d in D:
        f0 = plt.figure(figsize=(W, 6), dpi=300); a0 = f0.add_axes([l / W, 0.5, mw / W, mh / 6]); ents[d['rek']] = gambar_peta(a0, d, fs); plt.close(f0)
    keys = list(ents); nmaxr = [max(math.ceil(len(ents[k]) / 3) for k in keys[i:i + 2]) for i in (0, 2)]; cells = [tp + mh + 0.3 + (n * rowh + 0.2) + 0.1 for n in nmaxr]
    allc = [c for c in KELAS if any(o['class'] == c for d in D for o in d['objs'])]; h_leg = math.ceil((len(allc) + 5) / 5) * rowh
    H = sum(cells) + 0.22 + h_leg + 0.12
    fig = plt.figure(figsize=(W, H), dpi=300); tags = 'abcd'
    for i, d in enumerate(D):
        r_, c_ = i // 2, i % 2; x0 = l + c_ * (mw + l + 0.1 - 0.0) ; y0 = sum(cells[:r_])
        ax = fig.add_axes([x0 / W, 1 - (y0 + tp + mh) / H, mw / W, mh / H]); ent = gambar_peta(ax, d, fs)
        fig.text((x0 + mw / 2) / W, 1 - (y0 + 0.1) / H, f'({tags[i]}) Unified Map, {REK[d["rek"]]}', fontsize=fs + 1, fontweight='bold', ha='center', va='center')
        daftar_nomor(fig, x0 + 0.02, y0 + tp + mh + 0.36, mw, ent, fs, 3)
        fig.text((x0) / W, 1 - (y0 + tp + mh + 0.30) / H, 'Numbered objects (No., class, score)', fontsize=fs, fontweight='bold', va='center')
    yb = sum(cells) + 0.05; fig.text(0.02, 1 - yb / H, 'Class colors and map symbols', fontsize=fs, fontweight='bold', va='center')
    legenda_simbol(fig, 0.05, yb + 0.1, W - 0.1, allc, fs, 5)
    for ext in ('png', 'svg'): fig.savefig(f'{OUT}/peta_4_rekaman_2kolom.{ext}', dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    D = [muat(r) for r in REK]
    ok = True; rows = []
    for d in D:
        print(d['rek'], 'total di JSON', d['n_total'], 'dalam ruangan', len(d['objs']))
        for o in d['objs']:
            rows.append([d['rek'], o['id'], o['class'], round(o['kotak_pusat'][0], 3), round(o['kotak_pusat'][1], 3), o['dimensions']['l'], o['dimensions']['w'], o['confidence']])
    with open(f'{OUT}/objek_digambar.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['rekaman', 'id', 'kelas', 'x', 'y', 'panjang', 'lebar', 'skor']); w.writerows(rows)
    cnt = C.Counter((r[0], r[2]) for r in rows)
    with open(f'{OUT}/jumlah_per_kelas.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['kelas'] + list(REK) + ['total']);
        for c in KELAS: w.writerow([c] + [cnt[(r, c)] for r in REK] + [sum(cnt[(r, c)] for r in REK)])
        w.writerow(['SEMUA'] + [sum(cnt[(r, c)] for c in KELAS) for r in REK] + [len(rows)])
    json.dump(PAL, open(f'{OUT}/palet_kelas25.json', 'w'), indent=1)
    if os.environ.get('P3D_MODE') == 'besar':
        for d in D: satu_besar(d)
    else:
        for d in D:
            for v in ('1kolom', '2kolom'): satu(d, v)
        gabungan(D)
    print('selesai')
