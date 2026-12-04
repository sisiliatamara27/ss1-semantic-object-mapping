#!/usr/bin/env python3
"""
buat_config_ls.py -- Buat konfigurasi Label Studio (PolygonLabels) berisi 20 kelas dengan URUTAN = ID kelas.
  python buat_config_ls.py            -> label_config.xml
Tempel isinya di Label Studio: Project -> Settings -> Labeling Interface -> Code.
Tag Image bernama "image", tag PolygonLabels bernama "label" (sesuai bawaan prelabel.py).
"""
import colorsys, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K


def warna(i, n):
    r, g, b = colorsys.hsv_to_rgb((i * 0.618033988) % 1.0, 0.65, 0.95)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def buat_xml():
    L = ['<View>', '  <Filter name="cari_kelas" toName="label" hotkey="shift+f" minlength="1" placeholder="ketik nama kelas..."/>',
         '  <Image name="image" value="$image" zoom="true"/>',
         '  <PolygonLabels name="label" toName="image" strokeWidth="2" pointSize="small" opacity="0.4">']
    for i, n in enumerate(K.NAMES):
        L.append(f'    <Label value="{n}" background="{warna(i, len(K.NAMES))}"/>')
    L += ['  </PolygonLabels>', '</View>']
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    open("label_config.xml", "w", encoding="utf-8").write(buat_xml())
    print("label_config.xml dibuat (20 kelas, urutan = ID).")
