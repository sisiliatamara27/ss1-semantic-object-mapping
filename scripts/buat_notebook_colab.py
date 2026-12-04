#!/usr/bin/env python3
"""Tulis notebook Colab latih_L01-L13_colab.ipynb (aturan training Tamara 20 Nov, lihat CLAUDE.md)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "latih_L01-L13_colab.ipynb"

sel = []
def md(s): sel.append({"cell_type": "markdown", "metadata": {}, "source": s})
def py(s): sel.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# Latih YOLOv8s-seg L01-L13 (19 kelas, hanya L-seri)

Jalankan sel **berurutan**, Runtime -> Change runtime type -> **T4 GPU**.
Sebelumnya unggah `yolo_seg_L01-L13_20261120.zip` ke Google Drive folder `MyDrive/ta_L/`.
Pengaturan sesuai keputusan Tamara 20 Nov 2026. Jangan mengubah nilai di sel 3 tanpa mencatatnya.""")

py("""# Sel 1: GPU dan pustaka (versi dikunci sama dengan Jetson)
!nvidia-smi
!pip install -q ultralytics==8.4.110
import ultralytics, torch, sys, platform
print('ultralytics', ultralytics.__version__, '| torch', torch.__version__, '| CUDA', torch.version.cuda,
      '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'TIDAK ADA', '| Python', sys.version.split()[0])
assert ultralytics.__version__ == '8.4.110', 'versi ultralytics bukan 8.4.110: BERHENTI dan laporkan ke Claude'
assert torch.cuda.is_available(), 'GPU tidak aktif: ganti runtime ke T4'""")

py("""# Sel 2: Drive dan dataset
from google.colab import drive
drive.mount('/content/drive')
import os, zipfile
ZIP = '/content/drive/MyDrive/ta_L/yolo_seg_L01-L13_20261120.zip'
NAMA_DATA = 'yolo_seg_L01-L13_20261120'
assert os.path.exists(ZIP), f'tidak ada {ZIP}'
zipfile.ZipFile(ZIP).extractall('/content')
DATA = f'/content/{NAMA_DATA}/data.yaml'
DATA_REDUP = f'/content/{NAMA_DATA}/data_uji_redup.yaml'
for s in ['train', 'val', 'test_terang', 'test_redup']:
    print(s, len(os.listdir(f'/content/{NAMA_DATA}/images/{s}')), 'gambar')
print(open(DATA).read())""")

py("""# Sel 3: pengaturan (EKSPLISIT, tanpa 'auto')
from ultralytics.cfg import get_cfg
MODEL_AWAL = 'yolov8s-seg.pt'          # pralatih COCO
ARGS = dict(
    epochs=100, patience=100,          # tanpa early stop, harus selesai 100 epoch
    imgsz=640, batch=8,                # bila memori habis: ganti batch=4 lalu CATAT
    optimizer='AdamW', lr0=0.001, lrf=0.01, weight_decay=0.0005, warmup_epochs=3,
    seed=0, deterministic=True,
    # augmentasi: bawaan Ultralytics (nilainya tercatat di args.yaml)
)
bawaan = vars(get_cfg())
tidak_ada = [k for k in ARGS if k not in bawaan]
assert not tidak_ada, f'argumen tidak dikenal versi ini: {tidak_ada} -> BERHENTI, laporkan ke Claude/Tamara'
for k, v in ARGS.items():
    print(f'{k:15s} = {v!r:10}  (bawaan {bawaan[k]!r})')
from datetime import datetime
TGL = datetime.now().strftime('%Y%m%d')
PROJECT = '/content/drive/MyDrive/ta_runs'
NAME = f'L01-L13_seg_{TGL}'
RUN = f'{PROJECT}/{NAME}'
assert not os.path.exists(RUN), f'{RUN} sudah ada; jangan ditimpa (ganti NAME)'
print('hasil ke', RUN)""")

py("""# Sel 4: LATIH (sekitar [isi] menit di T4)
import time, json
from ultralytics import YOLO
model = YOLO(MODEL_AWAL)
t0 = time.time()
model.train(data=DATA, project=PROJECT, name=NAME, exist_ok=False, plots=True, **ARGS)
durasi = time.time() - t0
json.dump({'durasi_latih_detik': durasi, 'mulai': datetime.fromtimestamp(t0).isoformat(), 'model_awal': MODEL_AWAL,
           'args_diminta': ARGS}, open(f'{RUN}/waktu_latih.json', 'w'), indent=1)
print(f'selesai {durasi/60:.1f} menit')""")

py("""# Sel 5: cek 100 epoch dan epoch best.pt (dari file nyata)
import pandas as pd, torch
df = pd.read_csv(f'{RUN}/results.csv'); df.columns = [c.strip() for c in df.columns]
print('jumlah epoch di results.csv:', len(df))
assert len(df) == 100, 'tidak 100 epoch: laporkan'
# best.pt yang sudah di-strip menyimpan epoch = -1, jadi epoch best dihitung dari results.csv dengan rumus
# ultralytics 8.4.110: fitness segmentasi = mAP50-95(B) + mAP50-95(M); diganti hanya bila LEBIH BESAR -> epoch pertama dari nilai maks
fit = df['metrics/mAP50-95(B)'] + df['metrics/mAP50-95(M)']
i_best = int(fit.idxmax())
ep_best = int(df.loc[i_best, 'epoch'])
kol = [c for c in df.columns if c.startswith('metrics/')]
info = {'epoch_best_pt': ep_best, 'fitness_best': float(fit[i_best]), 'metrik_epoch_best': df.loc[i_best, kol].to_dict(),
        'epoch_terakhir': int(df.iloc[-1]['epoch']), 'metrik_epoch_100': df.iloc[-1][kol].to_dict(),
        'cara': 'argmax pertama (mAP50-95(B)+mAP50-95(M)) di results.csv'}
json.dump(info, open(f'{RUN}/epoch_best.json', 'w'), indent=1)
print(json.dumps(info, indent=1))""")

py("""# Sel 6: uji TERANG dan REDUP terpisah dengan best.pt
import numpy as np
best = YOLO(f'{RUN}/weights/best.pt')
names = best.names
ringkas = {}
for nama_uji, yml in [('uji_terang', DATA), ('uji_redup', DATA_REDUP)]:
    r = best.val(data=yml, split='test', imgsz=640, batch=8, project=RUN, name=nama_uji, exist_ok=False, plots=True)
    ringkas[nama_uji] = {'total': {k: float(v) for k, v in r.results_dict.items()}, 'speed_ms_per_gambar_T4': r.speed}
    rows = []
    for jenis, m in [('kotak', r.box), ('mask', r.seg)]:
        for j, c in enumerate(m.ap_class_index):
            rows.append({'jenis': jenis, 'id': int(c), 'kelas': names[int(c)], 'presisi': float(m.p[j]),
                         'recall': float(m.r[j]), 'mAP50': float(m.ap50[j]), 'mAP50-95': float(m.ap[j])})
    pd.DataFrame(rows).to_csv(f'{RUN}/{nama_uji}/per_kelas.csv', index=False)
    print(nama_uji, json.dumps(ringkas[nama_uji], indent=1))
json.dump(ringkas, open(f'{RUN}/hasil_uji.json', 'w'), indent=1)""")

py("""# Sel 7: catat lingkungan, jumlah parameter, kecepatan T4
import shutil, glob
lay, par, grad, flops = best.info()
env = {'ultralytics': ultralytics.__version__, 'torch': torch.__version__, 'cuda': torch.version.cuda,
       'gpu': torch.cuda.get_device_name(0), 'python': sys.version.split()[0], 'platform': platform.platform(),
       'arsitektur': 'YOLOv8s-seg', 'jumlah_kelas': len(names), 'lapisan': lay, 'parameter': par, 'GFLOPs': flops}
# kecepatan murni T4: 50 kali prediksi satu gambar uji (pemanasan 10)
img = sorted(glob.glob(f'/content/{NAMA_DATA}/images/test_terang/*.png'))[0]
for _ in range(10): best.predict(img, imgsz=640, verbose=False)
t = []
for _ in range(50):
    t0 = time.time(); best.predict(img, imgsz=640, verbose=False); t.append(time.time() - t0)
env['T4_ms_per_gambar_predict_median'] = 1000 * float(np.median(t)); env['T4_FPS'] = 1 / float(np.median(t))
json.dump(env, open(f'{RUN}/lingkungan.json', 'w'), indent=1)
for f in ['data.yaml', 'data_uji_redup.yaml', 'rekap.csv', 'rekap.md']:
    shutil.copy2(f'/content/{NAMA_DATA}/{f}', RUN)
print(json.dumps(env, indent=1))""")

py("""# Sel 8: zip folder hasil untuk dibawa ke Jetson
shutil.make_archive(RUN, 'zip', PROJECT, NAME)
print('unduh:', RUN + '.zip')
!ls -la {RUN} {RUN}/weights""")

nb = {"cells": sel, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("tulis", OUT)
