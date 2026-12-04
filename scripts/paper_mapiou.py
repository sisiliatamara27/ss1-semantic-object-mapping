#!/usr/bin/env python3
"""Peta vs acuan (Map IoU, sel 5 cm): TP / FP / FN untuk satu frame T2 (T2_terang_000, conf 0,25), tiga kelompok jarak kamera-ke-sel (near <2,0; middle 2,0-3,5; far >=3,5 m).
Sumber: hasil_iou_peta/_hasil_mentah.pkl (sel acuan = label tangan + kedalaman ZED, sel prediksi = model A; hanya objek di dalam ruangan; aturan hunian peta 0,15-1,8 m; satu frame, belum diakumulasi).
TP = acuan & prediksi; FP = prediksi saja; FN = acuan saja; Map IoU = TP / (TP + FP + FN) pada sel di kelompok jarak itu (sel semua kelas digabung). Tanpa pembulatan pada hitungan."""
import pickle, csv, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
FR = sys.argv[1] if len(sys.argv) > 1 else 'T2_terang_000'; CONF = 0.25; OUT = '/home/labros/ta/gambar_peta_rapi/gambar_paper'; LX, LY = 5.4, 3.6; FS = 6.8
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'axes.linewidth': 0.5})
d = pickle.load(open('/home/labros/ta/hasil_iou_peta/_hasil_mentah.pkl', 'rb')); f = [x for x in d['frames'] if x['conf'] == CONF and x['gambar'] == FR][0]; D = f['D']
g = np.zeros(D.shape, bool); p = np.zeros(D.shape, bool)
for v in f['gt'].values(): g |= v
for v in f['pr'].values(): p |= v
BANDS = [('near (< 2.0 m)', 0, 2.0), ('middle (2.0 - 3.5 m)', 2.0, 3.5), ('far (>= 3.5 m)', 3.5, 99)]; COL = {'TP': (0, 158, 115), 'FP': (213, 94, 0), 'FN': (0, 114, 178)}
KP = {'K1': (0, 0), 'K2': (LX, 0), 'K3': (LX, 2.67), 'K4': (2.4, 1.8), 'K5': (2.4, 0)}; rows = []
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.55), dpi=300)
for ax, (nm, lo, hi) in zip(axs, BANDS):
    M = (D >= lo) & (D < hi) & ~np.isnan(D); tp = g & p & M; fp = p & ~g & M; fn = g & ~p & M; iou = tp.sum() / (tp.sum() + fp.sum() + fn.sum()); rows.append([FR, CONF, nm, int(tp.sum()), int(fp.sum()), int(fn.sum()), f'{iou:.6f}'])
    img = np.full((D.shape[1], D.shape[0], 3), 247, np.uint8); ctx = (g | p) & ~M; img[ctx.T] = (222, 222, 222)
    for k, m in (('FN', fn), ('FP', fp), ('TP', tp)): img[m.T] = COL[k]
    ax.imshow(img, extent=[0, LX, LY, 0], origin='upper', interpolation='nearest'); ax.add_patch(Rectangle((0, 0), LX, LY, fill=False, ec='#1f4e9c', lw=1.0))
    for kn, (kx, ky) in KP.items(): ax.plot(kx, ky, 'D', ms=2.8, mfc='white', mec='black', mew=0.5); ax.text(kx + (-0.1 if kx > 5 else 0.1), ky + 0.2, kn, fontsize=FS - 1.2, fontweight='bold', ha='right' if kx > 5 else 'left')
    ax.set_xlim(-0.1, LX + 0.1); ax.set_ylim(LY + 0.1, -0.1); ax.set_aspect('equal'); ax.set_xticks(range(0, 6)); ax.set_yticks(range(0, 4)); ax.tick_params(labelsize=FS - 0.6, length=2, width=0.4, pad=1.2); ax.set_xlabel('x (m)', fontsize=FS, labelpad=1)
    if ax is axs[0]: ax.set_ylabel('y (m)', fontsize=FS, labelpad=1)
    ax.set_title(f'{nm}\nIoU = {iou:.3f}   TP {tp.sum()}, FP {fp.sum()}, FN {fn.sum()}', fontsize=FS, fontweight='bold', pad=3)
fig.legend(handles=[Patch(fc=np.array(COL['TP']) / 255, label='TP (reference and map)'), Patch(fc=np.array(COL['FP']) / 255, label='FP (map only)'), Patch(fc=np.array(COL['FN']) / 255, label='FN (reference only)'), Patch(fc=(222 / 255,) * 3, label='cells of other distance groups')], loc='lower center', ncol=4, fontsize=FS - 0.4, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.1, columnspacing=1.2)
fig.text(0.5, 0.075, f'Single frame {FR} (bright light), model A, conf 0.25. Cells are 5 cm; distance = camera-to-cell center; all classes merged; only objects inside the room.', fontsize=FS - 1.1, ha='center', color='#333')
fig.subplots_adjust(left=0.05, right=0.995, top=0.80, bottom=0.25, wspace=0.12); fig.savefig(f'{OUT}/fig5_map_iou_TP_FP_FN.png', dpi=300)
with open(f'{OUT}/fig5_map_iou_TP_FP_FN.csv', 'w', newline='') as o: w = csv.writer(o); w.writerow(['frame', 'conf', 'distance_group', 'TP_cells', 'FP_cells', 'FN_cells', 'map_IoU']); w.writerows(rows)
for r in rows: print(r)
