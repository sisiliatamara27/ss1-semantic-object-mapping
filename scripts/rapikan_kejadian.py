#!/usr/bin/env python3
"""Daftar kejadian RAPI dari kejadian.csv mentah (data mentah tidak diubah). Aturan (dicatat di keluaran):
 R1 DISAPPEARED lalu RETURNED kelas sama dalam 15 dtk dan posisi < 0,20 m  -> berkedip, kedua baris dibuang.
 R2 APPEARED lalu DISAPPEARED kelas sama dalam 10 dtk dan posisi < 0,30 m  -> berkedip, kedua baris dibuang.
 R3 MOVED dengan jarak > 1,5 m -> ditandai 'unverified' (disimpan, tidak dihapus): kemungkinan dua objek berbeda yang dipasangkan.
Pemakaian: python rapikan_kejadian.py <folder_skenario>"""
import sys, csv, math, json, collections as C
d = sys.argv[1]; ev = list(csv.DictReader(open(f'{d}/kejadian.csv'))); ms = list(csv.DictReader(open(f'{d}/ms_per_frame.csv')))
f = lambda e, k: float(e[k]) if e[k] != '' else None
def jarak(a, b, ka, kb):
    try: return math.hypot(f(a, ka + '_x') - f(b, kb + '_x'), f(a, ka + '_y') - f(b, kb + '_y'))
    except TypeError: return 99
buang = set()
for i, e in enumerate(ev):
    if e['event'] == 'DISAPPEARED':
        for j in range(i + 1, len(ev)):
            r = ev[j]
            if j in buang or r['class'] != e['class'] or f(r, 't_s') - f(e, 't_s') > 15: continue
            if r['event'] == 'RETURNED' and jarak(e, r, 'from', 'to') < 0.20: buang |= {i, j}; break
    if e['event'] == 'APPEARED':
        for j in range(i + 1, len(ev)):
            r = ev[j]
            if j in buang or r['class'] != e['class'] or f(r, 't_s') - f(e, 't_s') > 10: continue
            if r['event'] == 'DISAPPEARED' and jarak(e, r, 'to', 'from') < 0.30: buang |= {i, j}; break
bersih = [dict(e, flag=('unverified (>1.5 m)' if e['event'] == 'MOVED' and f(e, 'distance_m') > 1.5 else '')) for i, e in enumerate(ev) if i not in buang]
with open(f'{d}/kejadian_rapi.csv', 'w', newline='') as o:
    w = csv.DictWriter(o, fieldnames=list(ev[0].keys()) + ['flag']); w.writeheader(); w.writerows(bersih)
v = [float(x['ms_total_iteration']) for x in ms[1:]]; T = float(ms[-1]['t_s'])
mentah = C.Counter(e['event'] for e in ev); rapi = C.Counter(e['event'] for e in bersih); pindah = [e for e in bersih if e['event'] == 'MOVED']
with open(f'{d}/ringkasan_rapi.md', 'w') as o:
    o.write(f'# Ringkasan skenario (rapi)\n\n- folder: {d}\n- durasi {T:.1f} dtk; frame {len(ms)}; FPS rata-rata {len(ms) / T:.2f}\n- ms per iterasi: rata-rata {sum(v) / len(v):.0f}, maksimum {max(v):.0f}\n')
    o.write(f'- kejadian mentah: {dict(mentah)}\n- kejadian rapi : {dict(rapi)} (dibuang {len(buang)} baris berkedip: aturan R1 dan R2)\n- perpindahan: {len(pindah)}; ditandai unverified (>1,5 m): {sum(1 for e in pindah if e["flag"])}\n\n## Perpindahan\n\n| t (dtk) | kelas | dari (x;y) | ke (x;y) | jarak (m) | catatan |\n|---|---|---|---|---|---|\n')
    for e in pindah: o.write(f"| {e['t_s']} | {e['class']} | {e['from_x']};{e['from_y']} | {e['to_x']};{e['to_y']} | {e['distance_m']} | {e['flag']} |\n")
print('mentah', dict(mentah), '| rapi', dict(rapi), '| dibuang', len(buang), '| unverified', sum(1 for e in pindah if e['flag']))
