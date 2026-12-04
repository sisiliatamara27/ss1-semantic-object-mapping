#!/usr/bin/env python3
"""Peta semantik RAPI U2 (tampak atas): nama kelas langsung di peta (tanpa daftar nomor), label tidak bertumpuk, lantai hunian, kotak transparan.
Aturan tampilan (semua dicatat di data/unified_map_rapi_U2_<rek>.json -> rapi_catatan):
  R1  objek yang terbukti salah klasifikasi di gambar kamera dikeluarkan dari tampilan rapi (lihat SALAH).
  R2  kursi: ukuran meteran 0,42 x 0,42 x 0,85 m (dari data_koreksi).
  R3  objek bukan furnitur dengan panjang > 0,8 m (terseret kedalaman): jejak dihitung ulang dari titik terdekat kamera (jendela 0,5 m dari sisi dekat;
      cara yang sama dengan uji kursi, hasilnya cocok dengan meteran 0,42 m).
  R4  objek lain: kotak dari kedalaman ZED apa adanya.
  R5  kotak yang melewati batas ruang uji 5,4 x 3,6 m DIPOTONG tepat di batas (hanya tampilan; kotak asli disimpan di kotak_sudut_asli).
  R6  sel hunian 'terisi' atau 'belum diketahui' yang berada > 3 cm di luar semua kotak objek dianggap noise (dinding/bayangan/bintik) dan ditampilkan sebagai kosong.
Data asli tidak diubah.
"""
import sys, os, json, math
sys.path.insert(0, '/home/labros/ta/scripts')
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.patches import Polygon, Rectangle, Patch
from matplotlib.path import Path as MPath
from matplotlib.lines import Line2D
import peta_v2_analisis as va

BASE = Path('/home/labros/ta/gambar_peta_rapi/peta_U2_ukuran_nyata'); ROOT = BASE / 'data_koreksi'; OUT = BASE / 'final_rapi'; (OUT / 'data').mkdir(parents=True, exist_ok=True)
SES = '/home/labros/ta/ukur_20261130/sesi'; PAL = json.load(open('/home/labros/ta/gambar_peta_rapi/palet_kelas25.json')); KELAS = list(PAL)
REK = {'U2_terang': 'U2, bright light', 'U2_redup': 'U2, dim light'}
SALAH = {('U2_terang', 29): 'mainan merah di meja ruang makan terbaca "bag" (skor 0,27); bukan tas'}
BESAR = ['table', 'bed', 'chair', 'dish_rack', 'water_gallon']
LX, LY, SEL = 5.4, 3.6, 0.05; XL, YL = (-1.1, 5.75), (3.78, -0.2); MARGIN = 0.03
OKU = {1: '#F4F4F4', 2: '#8C8C8C', 0: '#CFCFCF'}
KPT = {'K1': (0, 0), 'K2': (5.4, 0), 'K3': (5.4, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}
FS = 14.5
plt.rcParams.update({'font.family': ['Liberation Sans', 'Arial', 'DejaVu Sans'], 'svg.fonttype': 'path'})
nama = lambda c: c.replace('_', ' ')
dark = lambda c, f=0.55: tuple(np.array(mc.to_rgb(c)) * f)

def potong(P, x0=0.0, x1=LX, y0=0.0, y1=LY):
    """Sutherland-Hodgman: potong poligon di persegi ruang."""
    out = [tuple(p) for p in P]
    for ins, itr in [(lambda p: p[0] >= x0, lambda a, b: (x0, a[1] + (b[1] - a[1]) * (x0 - a[0]) / (b[0] - a[0]))), (lambda p: p[0] <= x1, lambda a, b: (x1, a[1] + (b[1] - a[1]) * (x1 - a[0]) / (b[0] - a[0]))),
                     (lambda p: p[1] >= y0, lambda a, b: (a[0] + (b[0] - a[0]) * (y0 - a[1]) / (b[1] - a[1]), y0)), (lambda p: p[1] <= y1, lambda a, b: (a[0] + (b[0] - a[0]) * (y1 - a[1]) / (b[1] - a[1]), y1))]:
        inp, out = out, []
        for i in range(len(inp)):
            a, b = inp[i - 1], inp[i]
            if ins(b):
                if not ins(a): out.append(itr(a, b))
                out.append(b)
            elif ins(a): out.append(itr(a, b))
    return np.array(out)

def luas(P): return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1)))

def bersihkan_hunian(grid, objs):
    """Sel terisi di luar semua kotak objek (+ MARGIN) -> kosong. Kembalikan grid baru dan jumlah sel dibuang."""
    import cv2
    r = np.zeros((int(LY * 100), int(LX * 100)), np.uint8)
    for o in objs: cv2.fillPoly(r, [np.round(np.array(o['kotak_sudut']) * 100).astype(np.int32)], 1)
    k = int(round(MARGIN * 100)); r = cv2.dilate(r, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    g = grid.copy(); iy, ix = np.nonzero(grid != 1); dalam = r[np.minimum(iy * 5 + 2, r.shape[0] - 1), np.minimum(ix * 5 + 2, r.shape[1] - 1)] > 0
    g[iy[~dalam], ix[~dalam]] = 1
    return g, int((~dalam).sum()), int(len(iy))

def siapkan(rek):
    """Objek tampilan rapi (R1-R4) + catatan perubahan."""
    m = json.load(open(ROOT / f'peta_k25_{rek}' / 'unified_map_akhir.json')); cat = []
    sd = Path(f'/home/labros/ta/hasil/peta_k25_{rek}'); det, titik, off, info = va.baca(sd); cl = va.klaster(det)
    kal = json.load(open(f'{SES}/{rek}_kalibrasi.json')); cam = np.array(kal['t']); R = np.array(kal['R']); arah = R @ np.array([0, 0, 1.0])
    objs = []
    for o in m['objects']:
        if not (0 <= o['kotak_pusat'][0] <= LX and 0 <= o['kotak_pusat'][1] <= LY): continue
        if (rek, o['id']) in SALAH: cat.append(dict(id=o['id'], kelas=o['class'], aturan='R1 dikeluarkan', alasan=SALAH[(rek, o['id'])])); continue
        if o['class'] not in BESAR and o['dimensions']['l'] > 0.8:
            G = np.concatenate([titik[off[i]:off[i + 1]] for i in [r['det_id'] for r in cl[o['id']]['obs']]]).astype(np.float64)
            dxy = np.hypot(G[:, 0] - cam[0], G[:, 1] - cam[1]); d0 = np.percentile(dxy, 3); core = G[(dxy <= d0 + 0.5) & (G[:, 2] >= -0.05) & (G[:, 2] <= 0.95)]
            rect, box = va.jejak(core[:, :2]); (cx, cy), (w, h), ang = rect
            cat.append(dict(id=o['id'], kelas=o['class'], aturan='R3 jejak dari titik terdekat kamera', lama=[o['dimensions']['l'], o['dimensions']['w']], baru=[round(max(w, h), 3), round(min(w, h), 3)]))
            o['dimensions'] = dict(l=round(max(w, h), 4), w=round(min(w, h), 4), h=o['dimensions']['h']); o['kotak_pusat'] = [round(cx, 4), round(cy, 4)]; o['kotak_sudut'] = box.astype(float).round(4).tolist()
        if o.get('ukuran_dikoreksi_meteran'): cat.append(dict(id=o['id'], kelas='chair', aturan='R2 ukuran meteran 0,42 x 0,42 x 0,85 m'))
        objs.append(o)
    for o in objs:
        P = np.array(o['kotak_sudut']); ex = max(-P[:, 0].min(), P[:, 0].max() - LX, -P[:, 1].min(), P[:, 1].max() - LY, 0)
        if ex > 0.005:
            C = potong(P); o['kotak_sudut_asli'] = o['kotak_sudut']; o['kotak_sudut'] = C.round(4).tolist()
            cat.append(dict(id=o['id'], kelas=o['class'], aturan='R5 dipotong di batas ruang', keluar_maks_cm=round(ex * 100, 1), bagian_luar_persen=round(100 * (1 - luas(C) / luas(P)), 1)))
    m['objects'] = objs; m['rapi_catatan'] = cat
    json.dump(m, open(OUT / 'data' / f'unified_map_rapi_{rek}.json', 'w'), indent=1)
    occ = json.load(open(sd / 'occupancy_map_akhir.json')); grid0 = np.array(list(occ['data']), int).reshape(occ['height'], occ['width'])
    grid, n_buang, n_isi = bersihkan_hunian(grid0, objs); cat.append(dict(aturan='R6 noise hunian', sel_terisi_atau_unknown_semula=n_isi, sel_dibuang=n_buang, persen=round(100 * n_buang / max(n_isi, 1), 1)))
    occ2 = dict(occ); occ2['data'] = ''.join(map(str, grid.ravel().tolist())); occ2['catatan_rapi'] = 'sel terisi/unknown di luar kotak objek (+3 cm) ditampilkan kosong (R6)'
    json.dump(occ2, open(OUT / 'data' / f'occupancy_map_rapi_{rek}.json', 'w'))
    m['rapi_catatan'] = cat; json.dump(m, open(OUT / 'data' / f'unified_map_rapi_{rek}.json', 'w'), indent=1)
    return objs, grid, cam, arah, cat

def gambar(rek, objs, grid, cam, arah):
    W = 19.0; l_m, r_m, tp, leg_h = 1.15, 0.3, 0.85, 1.75; mw = W - l_m - r_m; mh = mw * (YL[0] - YL[1]) / (XL[1] - XL[0]); bt = 0.85 + leg_h; H = tp + mh + bt
    fig = plt.figure(figsize=(W, H), dpi=300); ax = fig.add_axes([l_m / W, bt / H, mw / W, mh / H]); ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect('equal', adjustable='box')
    ax.imshow(np.array([[mc.to_rgb(OKU[v]) for v in r] for r in grid]), extent=[0, LX, LY, 0], origin='upper', zorder=0, interpolation='nearest')
    for x in np.arange(-1.0, 5.96, 0.5): ax.plot([x, x], YL, color='#BDBDBD', lw=0.5, zorder=1)
    for y in np.arange(0, 3.81, 0.5): ax.plot(XL, [y, y], color='#BDBDBD', lw=0.5, zorder=1)
    ax.add_patch(Rectangle((0, 0), LX, LY, fill=False, ec='#1f4e9c', lw=3.2, zorder=2))
    ax.set_xticks(range(-1, 6)); ax.set_yticks(range(0, 4)); ax.tick_params(labelsize=FS, length=4, width=0.8); ax.set_xlabel('x (m)', fontsize=FS + 1); ax.set_ylabel('y (m)', fontsize=FS + 1)
    for s in ax.spines.values(): s.set_linewidth(0.8)
    order = sorted(objs, key=lambda o: (o['class'] not in BESAR, -(o['dimensions']['l'] * o['dimensions']['w'])))
    for i, o in enumerate(order):
        c = PAL[o['class']]; st = o['layer'] == 'statis'
        ax.add_patch(Polygon(np.array(o['kotak_sudut']), closed=True, fc=mc.to_rgba(c, 0.62 if st else 0.5), ec=dark(c), lw=2.8, ls='-' if st else (0, (5, 2.5)), zorder=3 + i * 0.01 + (2 if o['class'] not in BESAR else 0)))
    # K + kamera
    for kn, (kx, ky) in KPT.items(): ax.plot(kx, ky, 'D', ms=9, mfc='white', mec='black', mew=1.6, zorder=9)
    ax.plot(cam[0], cam[1], 'o', ms=13, color='#c00000', zorder=9); d = arah[:2] / np.linalg.norm(arah[:2]); ax.annotate('', xy=(cam[0] + 0.6 * d[0], cam[1] + 0.6 * d[1]), xytext=(cam[0], cam[1]), arrowprops=dict(arrowstyle='-|>', color='#c00000', lw=3.0, mutation_scale=22), zorder=9)
    fig.canvas.draw(); rd = fig.canvas.get_renderer(); T = ax.transData; axb = ax.get_window_extent(rd)
    def px(p): return T.transform(p)
    def tsize(s):
        t = ax.text(0, 0, s, fontsize=FS); bb = t.get_window_extent(rd); t.remove(); pad = 0.25 * FS * fig.dpi / 72 + 2; return bb.width + 2 * pad, bb.height + 2 * pad
    # kotak layar objek + K + kamera (area terlarang untuk label)
    pb = {o['id']: (lambda P: (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()))(px(np.array(o['kotak_sudut']))) for o in objs}
    pp = {o['id']: px(np.array(o['kotak_sudut'])) for o in objs}
    fixed = []
    for kn, (kx, ky) in KPT.items():
        p = px((kx, ky)); w, h = tsize(kn); off = 14
        # label K di sisi dalam ruangan agar tidak keluar sumbu
        fixed.append((p[0] + off - 2, p[1] - h / 2 - 2, p[0] + off + w + 2, p[1] + h / 2 + 2) if kx < 5 else (p[0] - off - w - 2, p[1] - h / 2 - 2, p[0] - off + 2, p[1] + h / 2 + 2))
        t = ax.text(*T.inverted().transform((p[0] + off, p[1])) if kx < 5 else T.inverted().transform((p[0] - off, p[1])), kn, fontsize=FS - 1, ha='left' if kx < 5 else 'right', va='center', zorder=10, bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))
    pc = px(cam[:2]); w, h = tsize('camera'); cl = (pc[0] - w / 2, pc[1] - 28 - h, pc[0] + w / 2, pc[1] - 28)
    ax.text(*T.inverted().transform((pc[0], pc[1] - 28 - h / 2)), 'camera', fontsize=FS, color='#c00000', ha='center', va='center', zorder=10, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#c00000', lw=1.4)); fixed.append(cl)
    placed = []
    def inter(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    cands_r = (0, 22, 48, 80, 120, 170, 230)
    for o in sorted(objs, key=lambda o: -(o['dimensions']['l'] * o['dimensions']['w'])):
        s = nama(o['class']); w, h = tsize(s); b = pb[o['id']]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; best = None; own = o['id']
        poly = np.array(o['kotak_sudut']);
        bw, bh = b[2] - b[0], b[3] - b[1]; kecil = o['class'] not in BESAR
        inside = []
        if not kecil:
            for fx_ in np.linspace(0.15, 0.85, 8):
                for fy_ in np.linspace(0.15, 0.85, 8):
                    x_, y_ = b[0] + fx_ * bw, b[1] + fy_ * bh
                    cr = np.array([[x_ - w / 2, y_ - h / 2], [x_ + w / 2, y_ - h / 2], [x_ + w / 2, y_ + h / 2], [x_ - w / 2, y_ + h / 2]])
                    if MPath(pp[o['id']]).contains_points(cr).all(): inside.append((x_, y_, 0))
        cands = inside + [(cx + dx * (bw / 2 + w / 2 + g), cy + dy * (bh / 2 + h / 2 + g), g) for g in (8, 30, 70, 120, 180, 250) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
        for x, y, r in cands:
            rc = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            if rc[0] < axb.x0 + 4 or rc[2] > axb.x1 - 4 or rc[1] < axb.y0 + 4 or rc[3] > axb.y1 - 4: continue
            a = w * h; cost = r * 0.5
            cost += 3000 * sum(inter(rc, q) for q in placed) / a + 3000 * sum(inter(rc, q) for q in fixed) / a
            cost += 600 * sum(inter(rc, pb[k]) for k in pb if k != own and objs_by_id[k]['class'] not in BESAR) / a
            cost += 30 * sum(inter(rc, pb[k]) for k in pb if k != own and objs_by_id[k]['class'] in BESAR) / a
            if r == 0:      # di dalam objek hanya bila muat
                if kecil: continue
                cost -= 25 + 0.002 * ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            else: cost += (3000 if kecil else 30) * inter(rc, b) / a        # benda kecil: label tidak boleh menutupi bendanya
            if best is None or cost < best[0]: best = (cost, x, y, rc, r)
        if best is None: best = (0, cx, cy - 30, (cx - w / 2, cy - 30 - h / 2, cx + w / 2, cy - 30 + h / 2), 1)
        _, x, y, rc, r = best; placed.append(rc); c = PAL[o['class']]
        if not MPath(pp[o['id']]).contains_point((x, y)):   # garis penunjuk bila label di luar kotak objek
            ox, oy = T.inverted().transform((cx, cy)); lx, ly = T.inverted().transform((x, y)); ax.plot([ox, lx], [oy, ly], color=dark(c, 0.7), lw=1.3, zorder=8)
            ax.plot([ox], [oy], 'o', ms=4, color=dark(c, 0.7), zorder=8)
        ax.text(*T.inverted().transform((x, y)), s, fontsize=FS, ha='center', va='center', zorder=10, color='#111', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=dark(c, 0.8), lw=1.6, alpha=0.93))
    # legenda kanan
    cls = [c for c in KELAS if any(o['class'] == c for o in objs)]
    hd = [Patch(fc=OKU[1], ec='#999', label='floor: free'), Patch(fc=OKU[2], ec='#555', label='floor: occupied'), Patch(fc=OKU[0], ec='#999', label='floor: unknown')]
    hd += [Patch(fc=mc.to_rgba(PAL[c], 0.7), ec=dark(PAL[c]), lw=1.6, label=nama(c)) for c in cls]
    hd += [Line2D([], [], color='k', lw=2.2, label='static (solid edge)'), Line2D([], [], color='k', lw=2.2, ls=(0, (5, 2.5)), label='dynamic (dashed edge)'), Line2D([], [], marker='o', color='#c00000', lw=2.4, label='camera + view direction'), Line2D([], [], marker='D', color='k', mfc='white', ls='', ms=8, label='K1-K5 reference points'), Patch(fc='none', ec='#1f4e9c', lw=2.4, label='room 5.4 x 3.6 m')]
    fig.legend(handles=hd, loc='lower center', bbox_to_anchor=(0.5, 0.012), ncol=8, fontsize=FS - 1.5, frameon=False, handlelength=1.8, columnspacing=1.6, labelspacing=0.7)
    fig.text((l_m + mw / 2) / W, 1 - 0.4 / H, f'Semantic Map (Unified Map), {REK[rek]}, room 5.4 x 3.6 m', fontsize=FS + 5, fontweight='bold', ha='center', va='center')
    for ext in ('png', 'svg'): fig.savefig(OUT / f'peta_semantik_rapi_{rek}.{ext}', dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    for rek in REK:
        objs, grid, cam, arah, cat = siapkan(rek); objs_by_id = {o['id']: o for o in objs}
        print(rek, 'objek tampil', len(objs), '| catatan:', [(c.get('id'), c.get('kelas'), c['aturan'], c.get('keluar_maks_cm'), c.get('sel_dibuang')) for c in cat if not c['aturan'].startswith('R2')])
        gambar(rek, objs, grid, cam, arah)
