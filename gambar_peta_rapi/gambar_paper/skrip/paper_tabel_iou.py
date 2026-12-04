#!/usr/bin/env python3
"""Tabel IoU per ambang (T2, model A, hanya objek DI DALAM ruangan = 372, label ganda dibuang).
Sumber (hanya dibaca): hasil_iou_A_bersih[_conf010]/iou_per_objek.csv (408 baris: label bersih) + hasil_iou_A_dalam/gabungan/objek_dalam_luar_T2.csv (dalam/luar).
IoU per objek = IoU tertinggi antara mask label dan prediksi KELAS SAMA (0 bila tidak ada). Tidak ada pembulatan pada hitungan; persen ditulis dengan 4 desimal penuh.
Catatan: iou_per_objek.csv menyimpan IoU dengan 4 desimal (hitung_iou.py: round(v,4)); IoU < 0,00005 akan tertulis 0."""
import csv, collections as C
O = '/home/labros/ta/hasil_iou_A_dalam/gabungan/objek_dalam_luar_T2.csv'; OUT = '/home/labros/ta/gambar_peta_rapi/gambar_paper/tabel1_iou_per_ambang.csv'
pos = list(csv.DictReader(open(O))); P = C.defaultdict(list)
for x in pos: P[x['gambar']].append(x)
GRP = [('near (<2.0 m)', 'dekat'), ('middle (2.0-3.5 m)', 'sedang'), ('far (>=3.5 m)', 'jauh'), ('all distances', None)]; TH = [0.0, 0.25, 0.5]; rows = []
for conf, folder in (('0.25', 'hasil_iou_A_bersih'), ('0.10', 'hasil_iou_A_bersih_conf010')):
    allr = list(csv.DictReader(open(f'/home/labros/ta/{folder}/iou_per_objek.csv'))); idx = C.Counter(); dalam = []
    for r in allr:
        p = P[r['gambar']][idx[r['gambar']]]; idx[r['gambar']] += 1; assert p['kelas'] == r['kelas']
        if p['dalam_luar'] == 'dalam': dalam.append(r)
    assert len(dalam) == 372, len(dalam)
    for nama, key in GRP:
        sub = [r for r in dalam if key is None or r['kelas_jarak'] == key]; n = len(sub); v = [float(r['iou']) for r in sub]; row = [conf, nama, n]
        for th in TH: k = sum(1 for x in v if x > th); row += [k, f'{100 * k / n:.4f}']
        rows.append(row)
with open(OUT, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['conf', 'distance', 'n_objects', 'n_IoU>0', 'pct_IoU>0', 'n_IoU>0.25', 'pct_IoU>0.25', 'n_IoU>0.5', 'pct_IoU>0.5']); w.writerows(rows)
print(open(OUT).read())
