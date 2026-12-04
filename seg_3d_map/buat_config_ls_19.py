#!/usr/bin/env python3
"""buat_config_ls_19.py -- konfigurasi Label Studio (PolygonLabels) dari kelas_19.py -> label_config_19.xml.
Sama dengan buat_config_ls.py (20 kelas lama, tidak diubah), hanya sumber kelasnya kelas_19."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_19 as K
from buat_config_ls import warna

L = ['<View>', '  <Filter name="cari_kelas" toName="label" hotkey="shift+f" minlength="1" placeholder="ketik nama kelas..."/>',
     '  <Image name="image" value="$image" zoom="true"/>',
     '  <PolygonLabels name="label" toName="image" strokeWidth="2" pointSize="small" opacity="0.4">']
L += [f'    <Label value="{n}" background="{warna(i, len(K.NAMES))}"/>' for i, n in enumerate(K.NAMES)]
L += ['  </PolygonLabels>', '</View>']
open("label_config_19.xml", "w", encoding="utf-8").write("\n".join(L) + "\n")
print(f"label_config_19.xml dibuat ({len(K.NAMES)} kelas, urutan = ID).")
