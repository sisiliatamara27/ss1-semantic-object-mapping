#!/usr/bin/env python3
"""Bahan paper: (2) gambar proses satu frame U2 (a-e) dan (3) gambar ruang uji. Tanpa kamera: frame 300 dari U2_terang.svo2 (disimpan sebelumnya) + peta U2 rapi.
Keluaran: ~/ta/gambar_peta_rapi/gambar_paper/ (PNG, 300 dpi, lebar 7,1 inci dua kolom). Venv: venv_gpu."""
import sys, os, json, math
sys.path.insert(0, '/home/labros/ta/scripts')
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Patch
from matplotlib.lines import Line2D
import matplotlib.colors as mc
from PIL import Image, ImageDraw, ImageFont
import torch
import peta_v2_proses as vp
from ultralytics import YOLO

OUT = '/home/labros/ta/gambar_peta_rapi/gambar_paper'; os.makedirs(OUT, exist_ok=True)
S = '/tmp/claude-1000/-home-labros-ta/37a72eae-dd80-403d-859e-95fab550c0d8/scratchpad/kursi'
FD = '/home/labros/ta/gambar_peta_rapi/peta_U2_ukuran_nyata/final_rapi/data'
SES = '/home/labros/ta/ukur_20261130/sesi'
PAL = json.load(open('/home/labros/ta/gambar_peta_rapi/palet_kelas25.json')); LX, LY = 5.4, 3.6
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'axes.linewidth': 0.5})
FP = '/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf'; _F = {}
def font(px): _F.setdefault(px, ImageFont.truetype(FP, px)); return _F[px]
nm = lambda c: c.replace('_', ' ')
rgb = lambda c: tuple(int(PAL[c][i:i + 2], 16) for i in (1, 3, 5))

# ---------------- data
img = cv2.imread(f'{S}/U2_terang_f300.png'); XYZ = np.load(f'{S}/U2_terang_f300_xyz.npy'); K = json.load(open(f'{S}/U2_terang_intr.json'))
kal = json.load(open(f'{SES}/U2_terang_kalibrasi.json')); R = np.array(kal['R']); T = np.array(kal['t'])
M = json.load(open(f'{FD}/unified_map_rapi_U2_terang.json')); OCC = json.load(open(f'{FD}/occupancy_map_rapi_U2_terang.json'))
grid = np.array(list(OCC['data']), int).reshape(OCC['height'], OCC['width']); objs = M['objects']
rgbimg = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); H, W = img.shape[:2]

# ---------------- deteksi satu frame (model B, parameter yang sama dengan peta)
model = YOLO('/home/labros/ta/runs/T1T2_seg25_B/weights/best.pt'); P1 = vp.P1
r = model.predict(img, conf=0.25, iou=P1['iou'], imgsz=P1['imgsz'], retina_masks=True, max_det=P1['max_det'], device=0, verbose=False)[0]
dets = []; clsmap = np.full((H, W), 255, np.uint8)
for mk, c, cf in zip((r.masks.data > 0.5).cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
    pts = XYZ[mk]; pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 8: continue
    G = pts @ R.T + T; cn = model.names[c]; inroom = bool(0 <= np.median(G[:, 0]) <= LX and 0 <= np.median(G[:, 1]) <= LY)
    dets.append(dict(cls=cn, conf=float(cf), dist=float(np.median(np.linalg.norm(pts, axis=1))), mask=mk, inroom=inroom)); clsmap[mk] = c
print('deteksi pada frame:', len(dets), '| di dalam ruang uji:', sum(d['inroom'] for d in dets))
names = model.names; ID = {v: k for k, v in names.items()}

# ---------------- (b) mask + kelas + skor + jarak
def panel_b():
    ov = rgbimg.copy()
    for d in dets:
        col = np.array(rgb(d['cls'])); ov[d['mask']] = (0.5 * ov[d['mask']] + 0.5 * col).astype(np.uint8)
        cn, _ = cv2.findContours(d['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(ov, cn, -1, tuple(int(v) for v in np.clip(col * 1.15 + 30, 0, 255)), 3, cv2.LINE_AA)
    im = Image.fromarray(ov); dr = ImageDraw.Draw(im); placed = []; nl = 0; skip = []
    for d in sorted(dets, key=lambda d: -d['conf']):
        ys, xs = np.nonzero(d['mask']); x0, y0 = int(xs.min()), int(ys.min()); s_ = f"{nm(d['cls'])} {d['conf']:.2f} | {d['dist']:.1f} m"; b = font(34).getbbox(s_); w_, h_ = b[2] - b[0], b[3] - b[1]; ok = False
        for dx_, dy in [(0, -44), (0, -86), (0, 8), (0, 50), (0, -128), (-140, -44), (140, -44), (-140, 8), (140, 8), (0, 92), (-260, -44), (260, -44), (-260, 50), (260, 50), (-380, 8), (380, 8), (-380, 50), (380, 50), (-260, 92), (260, 92), (0, 134), (-140, 134), (140, 134), (-380, 92), (380, 92), (0, 176)]:
            xx = min(max(x0 + dx_, 2), W - w_ - 8); yy = y0 + dy
            if yy < 2 or yy + h_ + 12 > H - 2: continue
            bx = (xx, yy, xx + w_ + 6, yy + h_ + 10)
            if any(not (bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1] or bx[1] > q[3]) for q in placed): continue
            placed.append(bx); dr.text((xx, yy), s_, font=font(34), fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0)); ok = True; nl += 1; break
        if not ok: skip.append(f"{d['cls']} {d['conf']:.2f}")
    print('(b) label tampil:', nl, 'dari', len(dets), '| tanpa label (tidak ada ruang):', skip)
    return np.array(im), sorted({d['cls'] for d in dets})

# ---------------- (c)/(d) point cloud
def awan():
    sub = XYZ[::2, ::2]; Pp = sub.reshape(-1, 3); cm = clsmap[::2, ::2].reshape(-1); col0 = rgbimg[::2, ::2].reshape(-1, 3)
    ok = np.isfinite(Pp).all(1); Pp, cm, col0 = Pp[ok], cm[ok], col0[ok]; G = (Pp @ R.T + T).astype(np.float32)
    ok = (G[:, 0] >= -0.05) & (G[:, 0] <= LX + 0.05) & (G[:, 1] >= -0.05) & (G[:, 1] <= LY + 0.05) & (G[:, 2] >= -0.12) & (G[:, 2] <= 1.8); G, cm, col0 = G[ok], cm[ok], col0[ok]
    colc = np.tile(np.array([185, 185, 185], np.uint8), (len(G), 1)); has = cm != 255
    for i in np.unique(cm[has]): colc[cm == i] = rgb(names[int(i)])
    return G, colc, col0
AZ, EL = -40.0, 27.0
def vw(size):
    a_, e_ = math.radians(AZ), math.radians(EL); c = np.array([2.7, 1.8, 0.7]); cr = np.array([[x, y, z] for x in (0, LX) for y in (0, LY) for z in (0, 1.6)], float); d = cr - c
    f_ = d[:, 0] * math.cos(a_) + d[:, 1] * math.sin(a_); r_ = d[:, 0] * math.sin(a_) - d[:, 1] * math.cos(a_); up = d[:, 2] * math.cos(e_) + f_ * math.sin(e_)
    sc = min((size[0] - 12) / (r_.max() - r_.min()), (size[1] - 12) / (up.max() - up.min())); return c, a_, e_, sc, size[0] / 2 - sc * (r_.max() + r_.min()) / 2, size[1] / 2 + sc * (up.max() + up.min()) / 2
def proj(Pq, v):
    c, a_, e_, sc, ox, oy = v; d = np.asarray(Pq, float) - c; f_ = d[:, 0] * math.cos(a_) + d[:, 1] * math.sin(a_); r_ = d[:, 0] * math.sin(a_) - d[:, 1] * math.cos(a_)
    return r_ * sc + ox, oy - (d[:, 2] * math.cos(e_) + f_ * math.sin(e_)) * sc, -f_ * math.cos(e_) + d[:, 2] * math.sin(e_)
def render_pc(G, col, boxes=False, size=(1280, 720)):
    w_, h_ = size; im = np.full((h_, w_, 3), 255, np.uint8); v = vw(size); u, vv, dep = proj(G, v); o = np.argsort(dep); u = u[o].astype(np.int32); vv = vv[o].astype(np.int32); cc = col[o]
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        uu, v2 = u + dx, vv + dy; ok = (uu >= 0) & (uu < w_) & (v2 >= 0) & (v2 < h_); im[v2[ok], uu[ok]] = cc[ok]
    ru, rv, _ = proj(np.array([[0, 0, 0], [LX, 0, 0], [LX, LY, 0], [0, LY, 0]]), v); cv2.polylines(im, [np.stack([ru, rv], 1).astype(np.int32)], True, (31, 78, 156), 3, cv2.LINE_AA)
    pil = None
    if boxes:
        for o_ in objs:
            P2 = np.array(o_['kotak_sudut']); z0, z1 = max(o_['dasar_p5'], 0.0), o_['tinggi_p95']; cl = tuple(int(x * 0.55) for x in rgb(o_['class'])); n_ = len(P2)
            bu, bv, _ = proj(np.c_[P2, np.full(n_, z0)], v); tu, tv, _ = proj(np.c_[P2, np.full(n_, z1)], v); pb = np.stack([bu, bv], 1).astype(np.int32); pt = np.stack([tu, tv], 1).astype(np.int32)
            cv2.polylines(im, [pb], True, cl, 3, cv2.LINE_AA); cv2.polylines(im, [pt], True, cl, 3, cv2.LINE_AA)
            for i in range(n_): cv2.line(im, tuple(int(q) for q in pb[i]), tuple(int(q) for q in pt[i]), cl, 2, cv2.LINE_AA)
        pil = Image.fromarray(im); dr = ImageDraw.Draw(pil); placed = []
        for o_ in sorted([q for q in objs if q['class'] in ('table', 'bed', 'chair', 'dish_rack', 'water_gallon')], key=lambda q: -q['dimensions']['l'] * q['dimensions']['w']):
            P2 = np.array(o_['kotak_sudut']); tu, tv, _ = proj(np.c_[P2, np.full(len(P2), o_['tinggi_p95'])], v); s_ = nm(o_['class']); b = font(34).getbbox(s_); w2, h2 = b[2] - b[0], b[3] - b[1]; cx_, cy_ = int(tu.mean()), int(tv.min())
            for dy in (-6, -48, -90, 30):
                bx = (cx_ - w2 // 2, cy_ - h2 - 12 + dy, cx_ + w2 // 2 + 6, cy_ - 2 + dy)
                if bx[0] < 2 or bx[2] > w_ - 2 or bx[1] < 2 or bx[3] > h_ - 2 or any(not (bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1] or bx[1] > q[3]) for q in placed): continue
                placed.append(bx); dr.text((bx[0], bx[1]), s_, font=font(34), fill=(0, 0, 0), stroke_width=4, stroke_fill=(255, 255, 255)); break
        im = np.array(pil)
    return im

# ---------------- (e) peta atas (matplotlib, huruf 6,5-7 pt pada lebar 7,1 inci)
OKU = {1: '#F4F4F4', 2: '#8C8C8C', 0: '#CFCFCF'}; BESAR = ['table', 'bed', 'chair', 'dish_rack', 'water_gallon']
dark = lambda c, f=0.55: tuple(np.array(mc.to_rgb(c)) * f)
def peta_atas(figw=7.1, figh=4.0, fs=6.6, kamera=True, judul=None):
    fig = plt.figure(figsize=(figw, figh), dpi=300); ax = fig.add_axes([0.05, 0.19, 0.93, 0.79]); XL, YL = (-1.05, 5.75), (3.78, -0.2); ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect('equal', adjustable='box')
    ax.imshow(np.array([[mc.to_rgb(OKU[v]) for v in rw] for rw in grid]), extent=[0, LX, LY, 0], origin='upper', zorder=0, interpolation='nearest')
    for x in np.arange(-1, 5.76, 0.5): ax.plot([x, x], YL, color='#C9C9C9', lw=0.3, zorder=1)
    for y in np.arange(0, 3.78, 0.5): ax.plot(XL, [y, y], color='#C9C9C9', lw=0.3, zorder=1)
    ax.add_patch(Rectangle((0, 0), LX, LY, fill=False, ec='#1f4e9c', lw=1.3, zorder=2)); ax.set_xticks(range(-1, 6)); ax.set_yticks(range(0, 4)); ax.tick_params(labelsize=fs, length=2, width=0.4, pad=1.5)
    ax.set_xlabel('x (m)', fontsize=fs, labelpad=1); ax.set_ylabel('y (m)', fontsize=fs, labelpad=1)
    for i, o in enumerate(sorted(objs, key=lambda o: (o['class'] not in BESAR, -o['dimensions']['l'] * o['dimensions']['w']))):
        c = '#' + ''.join('%02x' % v for v in rgb(o['class'])); ax.add_patch(Polygon(np.array(o['kotak_sudut']), closed=True, fc=mc.to_rgba(c, 0.62), ec=dark(c), lw=0.9, zorder=3 + i * 0.01 + (2 if o['class'] not in BESAR else 0)))
    for kn, (kx, ky) in {'K1': (0, 0), 'K2': (LX, 0), 'K3': (LX, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}.items(): ax.plot(kx, ky, 'D', ms=3.6, mfc='white', mec='black', mew=0.7, zorder=9)
    if kamera:
        d_ = (R @ np.array([0, 0, 1.0]))[:2]; d_ /= np.linalg.norm(d_); ax.plot(T[0], T[1], 'o', ms=5, color='#c00000', zorder=9); ax.annotate('', xy=(T[0] + 0.5 * d_[0], T[1] + 0.5 * d_[1]), xytext=(T[0], T[1]), arrowprops=dict(arrowstyle='-|>', color='#c00000', lw=1.2, mutation_scale=8), zorder=9)
    fig.canvas.draw(); rd = fig.canvas.get_renderer(); Tr = ax.transData; axb = ax.get_window_extent(rd); pad = 0.25 * fs * 300 / 72 + 2
    def tsz(s_): t = ax.text(0, 0, s_, fontsize=fs); b = t.get_window_extent(rd); t.remove(); return b.width + 2 * pad, b.height + 2 * pad
    pb = {o['id']: (lambda P_: (P_[:, 0].min(), P_[:, 1].min(), P_[:, 0].max(), P_[:, 1].max()))(Tr.transform(np.array(o['kotak_sudut']))) for o in objs}; fixed = []
    for kn, (kx, ky) in {'K1': (0, 0), 'K2': (LX, 0), 'K3': (LX, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}.items():
        p = Tr.transform((kx, ky)); w_, h_ = tsz(kn); right = kx > 5; x_ = p[0] - 16 - w_ / 2 if right else p[0] + 16 + w_ / 2; fixed.append((x_ - w_ / 2, p[1] - h_ / 2, x_ + w_ / 2, p[1] + h_ / 2))
        ax.text(*Tr.inverted().transform((x_, p[1])), kn, fontsize=fs, ha='center', va='center', zorder=10, fontweight='bold')
    if kamera:
        p = Tr.transform((T[0], T[1])); w_, h_ = tsz('ZED 2 camera'); fixed.append((p[0] - 5, p[1] + 40, p[0] - 5 + w_, p[1] + 40 + h_))
        ax.text(*Tr.inverted().transform((p[0] - 5 + w_ / 2, p[1] + 40 + h_ / 2)), 'ZED 2 camera', fontsize=fs, ha='center', va='center', color='#c00000', zorder=10, fontweight='bold')
    placed = []; ov_ = lambda a_, b_: max(0, min(a_[2], b_[2]) - max(a_[0], b_[0])) * max(0, min(a_[3], b_[3]) - max(a_[1], b_[1]))
    for o in sorted(objs, key=lambda o: -o['dimensions']['l'] * o['dimensions']['w']):
        s_ = nm(o['class']); w_, h_ = tsz(s_); b = pb[o['id']]; cx_, cy_ = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; bw, bh = b[2] - b[0], b[3] - b[1]; kecil = o['class'] not in BESAR; cands = []
        if not kecil:
            for fx in np.linspace(0.2, 0.8, 7):
                for fy in np.linspace(0.2, 0.8, 7):
                    x_, y_ = b[0] + fx * bw, b[1] + fy * bh; cr = np.array([[x_ - w_ / 2, y_ - h_ / 2], [x_ + w_ / 2, y_ - h_ / 2], [x_ + w_ / 2, y_ + h_ / 2], [x_ - w_ / 2, y_ + h_ / 2]])
                    from matplotlib.path import Path as MP
                    if MP(Tr.transform(np.array(o['kotak_sudut']))).contains_points(cr).all(): cands.append((x_, y_, 0))
        cands += [(cx_ + dx * (bw / 2 + w_ / 2 + g), cy_ + dy * (bh / 2 + h_ / 2 + g), g) for g in (6, 24, 50, 80, 120) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
        best = None
        for x_, y_, g in cands:
            rc = (x_ - w_ / 2, y_ - h_ / 2, x_ + w_ / 2, y_ + h_ / 2)
            if rc[0] < axb.x0 + 3 or rc[2] > axb.x1 - 3 or rc[1] < axb.y0 + 3 or rc[3] > axb.y1 - 3: continue
            a_ = w_ * h_; cost = g * 0.5 + 3000 * sum(ov_(rc, q) for q in placed + fixed) / a_ + 600 * sum(ov_(rc, pb[k]) for k in pb if k != o['id'] and next(q['class'] for q in objs if q['id'] == k) not in BESAR) / a_
            if g == 0: cost -= 25
            elif kecil: cost += 3000 * ov_(rc, b) / a_
            if best is None or cost < best[0]: best = (cost, x_, y_, rc, g)
        if best is None: continue
        _, x_, y_, rc, g = best; placed.append(rc); c = '#' + ''.join('%02x' % v for v in rgb(o['class']))
        if not MP_contains(Tr, o, x_, y_): ox, oy = Tr.inverted().transform((cx_, cy_)); lx, ly = Tr.inverted().transform((x_, y_)); ax.plot([ox, lx], [oy, ly], color=dark(c, 0.7), lw=0.5, zorder=8); ax.plot([ox], [oy], 'o', ms=1.6, color=dark(c, 0.7), zorder=8)
        ax.text(*Tr.inverted().transform((x_, y_)), s_, fontsize=fs, ha='center', va='center', zorder=10, color='#111', bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=dark(c, 0.8), lw=0.7, alpha=0.93))
    cls = [c for c in PAL if any(o['class'] == c for o in objs)]
    hd = [Patch(fc=OKU[1], ec='#999', lw=0.4, label='free'), Patch(fc=OKU[2], ec='#555', lw=0.4, label='occupied'), Patch(fc=OKU[0], ec='#999', lw=0.4, label='unknown')] + [Patch(fc=mc.to_rgba(PAL[c], 0.7), ec=dark(PAL[c]), lw=0.5, label=nm(c)) for c in cls] + [Patch(fc='#b9b9b9', ec='#555', lw=0.4, label='background points (c, d)')]
    fig.legend(handles=hd, loc='lower center', ncol=9, fontsize=fs - 0.4, frameon=False, handlelength=1.2, columnspacing=0.9, handletextpad=0.4, bbox_to_anchor=(0.5, -0.005))
    if judul: fig.text(0.5, 0.995, judul, fontsize=fs + 1.5, fontweight='bold', ha='center', va='top')
    fig.canvas.draw(); arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); return fig, arr
def MP_contains(Tr, o, x_, y_):
    from matplotlib.path import Path as MP; return MP(Tr.transform(np.array(o['kotak_sudut']))).contains_point((x_, y_))

def simpan_panel(arr, judul, fn, w_in=7.1):
    h_in = w_in * arr.shape[0] / arr.shape[1]; fig = plt.figure(figsize=(w_in, h_in + 0.28), dpi=300); ax = fig.add_axes([0, 0, 1, h_in / (h_in + 0.28)]); ax.imshow(arr); ax.axis('off'); fig.text(0.01, 0.985, judul, fontsize=8, fontweight='bold', va='top'); fig.savefig(f'{OUT}/{fn}', dpi=300); plt.close(fig)

def proj_img(P):
    C = (np.asarray(P, float) - T) @ R; return np.stack([K['fx'] * C[:, 0] / C[:, 2] + K['cx'], K['fy'] * C[:, 1] / C[:, 2] + K['cy']], 1)
def fig_ruang():
    fs = 6.8; FW, FH = 7.1, 6.3; fig = plt.figure(figsize=(FW, FH), dpi=300); KP = {'K1': (0, 0, 0), 'K2': (LX, 0, 0), 'K3': (LX, 2.67, 0), 'K4': (2.4, 1.8, 0), 'K5': (2.4, 0, 0)}
    ain = lambda l, b, w, h: fig.add_axes([l / FW, b / FH, w / FW, h / FH]); PE = __import__('matplotlib.patheffects', fromlist=['x'])
    a1 = ain(0.03, FH - 0.32 - 1.88, 3.34, 1.88); a1.imshow(rgbimg); a1.axis('off'); room = proj_img([(0, 0, 0), (LX, 0, 0), (LX, LY, 0), (0, LY, 0), (0, 0, 0)]); a1.plot(room[:, 0], room[:, 1], color='#1f4e9c', lw=1.4)
    kp = proj_img(list(KP.values()))
    for (kn, _), q in zip(KP.items(), kp): a1.plot(q[0], q[1], 'D', ms=4, mfc='white', mec='black', mew=0.8); a1.text(q[0] + 14, q[1] - 12, kn, fontsize=fs, fontweight='bold', color='white', path_effects=[PE.withStroke(linewidth=1.6, foreground='black')])
    a1.set_xlim(0, W); a1.set_ylim(H, 0); fig.text(0.01, 0.992, '(a) Test room (ZED 2 left image); blue line = 5.4 x 3.6 m test zone', fontsize=fs + 0.2, fontweight='bold', va='top')
    a2 = ain(3.95, FH - 0.32 - 2.02, 3.1, 2.02); XL, YL = (-1.15, 6.2), (4.45, -0.4); a2.set_xlim(*XL); a2.set_ylim(*YL); a2.set_aspect('equal', adjustable='box')
    a2.imshow(np.array([[mc.to_rgb(OKU[v]) for v in rw] for rw in grid]), extent=[0, LX, LY, 0], origin='upper', zorder=0, interpolation='nearest')
    for x in np.arange(-1, 6.1, 0.5): a2.plot([x, x], YL, color='#CCCCCC', lw=0.3, zorder=1)
    for y in np.arange(0, 4.2, 0.5): a2.plot(XL, [y, y], color='#CCCCCC', lw=0.3, zorder=1)
    a2.add_patch(Rectangle((0, 0), LX, LY, fill=False, ec='#1f4e9c', lw=1.4, zorder=2)); a2.set_xticks(range(-1, 7)); a2.set_yticks(range(0, 5)); a2.tick_params(labelsize=fs - 0.4, length=2, width=0.4, pad=1.5); a2.set_xlabel('x (m)', fontsize=fs, labelpad=1); a2.set_ylabel('y (m)', fontsize=fs, labelpad=1)
    for kn, (kx, ky, _) in KP.items(): a2.plot(kx, ky, 'D', ms=4, mfc='white', mec='black', mew=0.8, zorder=9); a2.text(kx + (-0.12 if kx > 5 else 0.12), ky + 0.25, kn, fontsize=fs, fontweight='bold', ha='right' if kx > 5 else 'left', zorder=10)
    d_ = (R @ np.array([0, 0, 1.0]))[:2]; d_ /= np.linalg.norm(d_); a2.plot(T[0], T[1], 's', ms=5, color='#c00000', zorder=9); a2.annotate('', xy=(T[0] + 0.55 * d_[0], T[1] + 0.55 * d_[1]), xytext=(T[0], T[1]), arrowprops=dict(arrowstyle='-|>', color='#c00000', lw=1.3, mutation_scale=9), zorder=9)
    a2.text(-0.98, T[1] - 0.3, 'Camera', fontsize=fs - 0.4, color='#c00000', fontweight='bold', va='bottom', ha='left', zorder=10); a2.text(-0.98, T[1] + 0.3, 'h = 2.4 m', fontsize=fs - 0.4, color='#c00000', fontweight='bold', va='top', ha='left', zorder=10)
    a2.annotate('', xy=(0, 3.85), xytext=(LX, 3.85), arrowprops=dict(arrowstyle='<->', color='black', lw=0.9)); a2.text(LX / 2, 4.02, '5.4 m', fontsize=fs + 0.4, fontweight='bold', ha='center', va='bottom')
    a2.annotate('', xy=(5.65, 0), xytext=(5.65, LY), arrowprops=dict(arrowstyle='<->', color='black', lw=0.9)); a2.text(5.78, LY / 2, '3.6 m', fontsize=fs + 0.4, fontweight='bold', rotation=90, ha='left', va='center')
    fig.text(3.95 / FW, 0.992, '(b) Occupancy map, top view', fontsize=fs + 0.2, fontweight='bold', va='top')
    fig.legend(handles=[Patch(fc=OKU[1], ec='#999', lw=0.4, label='free'), Patch(fc=OKU[2], ec='#555', lw=0.4, label='occupied'), Patch(fc=OKU[0], ec='#999', lw=0.4, label='unknown')], loc='center', bbox_to_anchor=((3.95 + 1.55) / FW, (FH - 0.32 - 2.02 - 0.42) / FH), ncol=3, fontsize=fs - 0.4, frameon=False, handlelength=1.1)
    a3 = ain(0.62, 0.55, 6.3, 2.6); a3.set_xlim(-1.3, 6.2); a3.set_ylim(-0.25, 2.85); a3.set_aspect('equal', adjustable='box'); a3.axhline(0, color='black', lw=1.0); a3.fill_between([-1.3, 6.2], -0.25, 0, color='#E6E6E6')
    a3.add_patch(Rectangle((0, 0), LX, 0.05, fc='#1f4e9c', ec='none')); a3.plot([T[0]], [2.4], 's', ms=5.5, color='#c00000', zorder=5)
    ax_, az_ = (R @ np.array([0, 0, 1.0]))[0], (R @ np.array([0, 0, 1.0]))[2]; nrm = math.hypot(ax_, az_); a3.annotate('', xy=(T[0] + 1.3 * ax_ / nrm, 2.4 + 1.3 * az_ / nrm), xytext=(T[0], 2.4), arrowprops=dict(arrowstyle='-|>', color='#c00000', lw=1.2, mutation_scale=9))
    a3.plot([T[0], T[0]], [0, 2.4], color='black', lw=0.6, ls=':'); a3.annotate('', xy=(T[0] - 0.2, 0), xytext=(T[0] - 0.2, 2.4), arrowprops=dict(arrowstyle='<->', color='black', lw=0.9)); a3.text(T[0] + 0.1, 0.9, '2.4 m', fontsize=fs + 0.4, fontweight='bold', ha='left', va='center')
    a3.text(T[0] + 0.15, 2.5, 'ZED 2 (lens)', fontsize=fs, color='#c00000', fontweight='bold', ha='left', va='bottom')
    a3.annotate('', xy=(0, 0.5), xytext=(LX, 0.5), arrowprops=dict(arrowstyle='<->', color='black', lw=0.9)); a3.text(LX / 2, 0.58, 'test zone 5.4 m (x axis)', fontsize=fs, fontweight='bold', ha='center', va='bottom')
    for kn in ('K1', 'K5', 'K2'): a3.plot(KP[kn][0], 0.0, 'D', ms=3.6, mfc='white', mec='black', mew=0.7, zorder=6); a3.text(KP[kn][0], 0.1, kn, fontsize=fs, fontweight='bold', ha='center', va='bottom')
    a3.set_xticks(range(-1, 7)); a3.set_yticks([0, 1, 2]); a3.tick_params(labelsize=fs - 0.4, length=2, width=0.4, pad=1.5); a3.set_xlabel('x (m)', fontsize=fs, labelpad=1); a3.set_ylabel('z (m)', fontsize=fs, labelpad=1)
    fig.text(0.01, (0.55 + 2.6 + 0.32) / FH, '(c) Side view (x-z plane), floor = 0 m', fontsize=fs + 0.2, fontweight='bold', va='top'); fig.savefig(f'{OUT}/fig3_ruang_uji.png', dpi=300); plt.close(fig)

if __name__ == '__main__':
    pa = rgbimg; pb_, clsb = panel_b(); G, colc, col0 = awan(); pc_ = render_pc(G, colc); pd_ = render_pc(G, colc, boxes=True); fig_e, pe_ = peta_atas(judul=None)
    T_ = {'a': '(a) Left image, ZED 2 (frame 300, U2 bright light)', 'b': '(b) Instance masks, class, score and distance', 'c': '(c) Point cloud colored by class (gray = background)', 'd': '(d) Point cloud and 3D object boxes', 'e': '(e) Top-view unified map (U2 bright light)'}
    for k, a_ in zip('abcd', (pa, pb_, pc_, pd_)): simpan_panel(a_, T_[k], f'fig2_proses_panel_{k}.png')
    fig_e.text(0.01, 0.998, T_['e'], fontsize=8, fontweight='bold', va='top'); fig_e.savefig(f'{OUT}/fig2_proses_panel_e.png', dpi=300)
    # gabungan 7,1 inci: baris 1 (a)(b), baris 2 (c)(d), baris 3 (e)
    pw = 7.1 / 2 - 0.02; ph = pw * 720 / 1280; th = 0.2; eh = 7.1 * pe_.shape[0] / pe_.shape[1]; Ht = 2 * (ph + th) + eh + th + 0.25
    fig = plt.figure(figsize=(7.1, Ht), dpi=300); y = Ht
    for r_, (k1, k2, a1, a2) in enumerate((('a', 'b', pa, pb_), ('c', 'd', pc_, pd_))):
        for c_, (k, a_) in enumerate(((k1, a1), (k2, a2))):
            ax = fig.add_axes([c_ * (7.1 / 2) / 7.1 + 0.005, (y - th - ph) / Ht, pw / 7.1, ph / Ht]); ax.imshow(a_); ax.axis('off'); fig.text((c_ * 3.55 + 0.03) / 7.1, (y - 0.02) / Ht, T_[k], fontsize=6.6, fontweight='bold', va='top')
        y -= ph + th
    ax = fig.add_axes([0, (y - th - eh) / Ht, 1, eh / Ht]); ax.imshow(pe_); ax.axis('off'); fig.text(0.004, (y - 0.02) / Ht, T_['e'], fontsize=6.6, fontweight='bold', va='top')
    fig.savefig(f'{OUT}/fig2_proses_gabungan.png', dpi=300); plt.close(fig)
    fig_ruang(); print('fig2 dan fig3 selesai')
