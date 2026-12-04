#!/usr/bin/env python3
"""Grafik waktu skenario perpindahan objek dari log rekaman skenario terakhir (tanpa kamera).
Sumber: jejak_objek.csv (skor dan posisi per objek; baris hanya ada saat objek berstatus 'ada/bergerak' = batang tampil) dan kejadian.csv.
Aturan hilang (SAMA dengan grafik batang live): objek hilang dari peta/grafik bila (i) pusatnya terlihat > 0,10 m di luar garis ruang uji 5,4 x 3,6 m (LEFT_ROOM), atau (ii) tidak terdeteksi > 5 dtk (DISAPPEARED). Muncul lagi bila terdeteksi di dalam ruang (APPEARED) atau digeser (MOVED).
Skor yang digambar = skor rata-rata berjalan (<= 10 deteksi terakhir) yang tercatat di log; batang live menampilkan skor frame saat ini."""
import csv, collections as C, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D = sys.argv[1] if len(sys.argv) > 1 else '/home/labros/ta/rekam_peta_live/skenario_20261202_001353'; OUT = '/home/labros/ta/gambar_peta_rapi/gambar_paper/fig4_waktu_skenario.png'
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'axes.linewidth': 0.5}); FS = 6.8
PAL = __import__('json').load(open('/home/labros/ta/gambar_peta_rapi/palet_kelas25.json')); NAMES = ['Table 1', 'Table 2', 'Table 3', 'Chair 1', 'Bed 1', 'Water gallon 1']; CL = {'Table': 'table', 'Chair': 'chair', 'Bed': 'bed', 'Water': 'water_gallon'}
jej = [r for r in csv.DictReader(open(f'{D}/jejak_objek.csv')) if r['name']]; ev = [e for e in csv.DictReader(open(f'{D}/kejadian.csv')) if e['name']]
ms = list(csv.DictReader(open(f'{D}/ms_per_frame.csv'))); TEND = float(ms[-1]['t_s']); BASE = 8.0
fig, axs = plt.subplots(len(NAMES), 1, figsize=(7.1, 5.6), sharex=True, dpi=300); stat = []
for ax, nm in zip(axs, NAMES):
    col = PAL[CL[nm.split()[0]]]; rows = sorted([(float(r['t_s']), float(r['score'])) for r in jej if r['name'] == nm]); E = sorted([(float(e['t_s']), e['event']) for e in ev if e['name'] == nm])
    absen = [(t, e) for t, e in E if e in ('LEFT_ROOM', 'DISAPPEARED')]; back = [t for t, e in E if e in ('APPEARED', 'MOVED')]
    # selang tidak ada: dari tiap kejadian hilang sampai baris/kejadian muncul berikutnya
    seg = []; ti = [r[0] for r in rows]
    for t0, e in absen:
        nxt = [r for r in ti if r > t0 + 1e-6]; t1 = min(nxt) if nxt else TEND; seg.append((t0, t1, e))
    for t0, t1, e in seg: ax.axvspan(t0, t1, color='#D9D9D9' if e == 'DISAPPEARED' else '#F2C9C9', lw=0, zorder=0)
    # garis tanpa menyambung melewati selang tidak ada
    cur_t, cur_s = [], []
    def flush():
        global cur_t, cur_s
        if cur_t: ax.plot(cur_t, cur_s, color=col, lw=1.3, zorder=3)
        cur_t, cur_s = [], []
    for t, sc in rows:
        if cur_t and (any(a[0] > cur_t[-1] and a[0] < t for a in seg) or t - cur_t[-1] > 8.0): flush()
        cur_t.append(t); cur_s.append(sc)
    flush()
    for t, e in E:
        if t < BASE: continue
        if e == 'MOVED': ax.axvline(t, color='#E07000', lw=0.7, ls=':', zorder=2); ax.plot([t], [1.07], marker='v', ms=3.6, color='#E07000', clip_on=False, zorder=5)
        elif e == 'LEFT_ROOM': ax.plot([t], [0.04], marker='x', ms=3.8, mew=1.1, color='#C00000', zorder=5)
        elif e == 'DISAPPEARED': ax.plot([t], [0.04], marker='x', ms=3.8, mew=1.1, color='black', zorder=5)
        elif e == 'APPEARED': ax.plot([t], [0.04], marker='o', ms=3.0, color='#2E8B2E', zorder=5)
    ax.set_ylim(0, 1.05); ax.set_xlim(0, TEND); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=FS - 0.5, length=2, width=0.4, pad=1.2); ax.set_ylabel(nm, fontsize=FS, rotation=0, ha='right', va='center', labelpad=4, fontweight='bold')
    ax.axvspan(0, BASE, color='#EEF3FA', lw=0, zorder=0); [s.set_linewidth(0.4) for s in ax.spines.values()]
    stat.append((nm, sum(t1 - t0 for t0, t1, e in seg), sum(1 for t, e in E if e == 'MOVED' and t >= BASE), sum(1 for t, e in E if e == 'LEFT_ROOM' and t >= BASE), sum(1 for t, e in E if e == 'DISAPPEARED' and t >= BASE)))
axs[-1].set_xlabel('time (s)', fontsize=FS, labelpad=1); fig.text(0.008, 0.5, 'detection score (running mean, 0-1)', rotation=90, fontsize=FS, va='center')
fig.legend(handles=[Line2D([], [], color='#444', lw=1.3, label='score while the object is on the map'), Line2D([], [], color='#E07000', marker='v', ms=3.6, ls=':', lw=0.7, label='moved (event log)'), Line2D([], [], color='#C00000', marker='x', ls='', ms=4, mew=1.1, label='left the test zone (bar removed)'),
                    Line2D([], [], color='black', marker='x', ls='', ms=4, mew=1.1, label='not detected > 5 s (bar removed)'), Line2D([], [], color='#2E8B2E', marker='o', ls='', ms=3.2, label='appeared (bar returns)')], loc='upper center', ncol=3, fontsize=FS - 0.5, frameon=False, bbox_to_anchor=(0.54, 0.995), columnspacing=1.0, handlelength=1.6)
fig.text(0.5, 0.012, 'Removal rule (same as the live bar chart): an object is removed from the map and the chart when its center is more than 0.10 m outside the 5.4 x 3.6 m test zone,\nor when it is not detected for more than N = 5 s; it returns when it is detected again inside the zone. Blue area = 8 s baseline (events not logged).', fontsize=FS - 1.0, ha='center', va='bottom', color='#333')
fig.subplots_adjust(left=0.155, right=0.985, top=0.915, bottom=0.115, hspace=0.18); fig.savefig(OUT, dpi=300)
with open(OUT.replace('.png', '_ringkasan.csv'), 'w', newline='') as f: w = csv.writer(f); w.writerow(['object', 'seconds_absent_from_chart', 'n_MOVED', 'n_LEFT_ROOM', 'n_DISAPPEARED']); [w.writerow([a, f'{b:.1f}', c, d, e]) for a, b, c, d, e in stat]
for r in stat: print(r)
print('durasi', TEND)
