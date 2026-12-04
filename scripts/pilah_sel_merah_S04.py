#!/usr/bin/env python3
"""Pilah sel merah S04 (sel terisi di luar semua kotak benda; 3d/rapi/sel_terisi_luar_kotak.csv) ke 4 kategori SALING LEPAS,
diperiksa berurutan (a) -> (b) -> (c) -> (d):
 (a) tepi ruang : jarak pusat sel ke dinding/batas ruang terdekat <= 0,10 m
 (b) tepi kotak besar : bukan (a), jarak pusat sel ke kotak bed/table terdekat (poligon kotak_sudut) <= 0,10 m
 (c) terpencil : bukan (a)/(b), tidak ada sel terisi lain (merah atau abu) di 8 sel tetangga
 (d) lainnya
Pola (jendela pusat sel, ditetapkan dari gambar sebelum menghitung):
 lengkung  : x 1,25-1,55 ; y 2,30-3,60
 mendatar  : x 2,30-3,20 ; y 1,70-1,85
Tinggi titik 3D: voxel 5 cm dari okupansi_hitung.npz (vox_kunci = floor(XYZ/0,05), hanya titik pita 0,15-1,8 m, vox_jumlah = jumlah
frame okupansi [dari 61] voxel berisi titik). Tinggi = pusat voxel (iz + 0,5) x 0,05, resolusi 5 cm; titik mentah tidak disimpan pipeline.
Kolom "n" pada statistik = jumlah voxel (tinggi_voxel_m) atau jumlah sel (statistik per sel).
Hanya angka, tanpa menyimpulkan penyebab.

  source ~/ta/venv_gpu/bin/activate && python scripts/pilah_sel_merah_S04.py
Keluaran: hasil/peta_v2_tambahan_20261122/sel_merah/
"""
import csv, json
from pathlib import Path
import numpy as np

TA = Path(__file__).resolve().parent.parent
V2 = TA / "hasil/peta_semantik_v2_20261120"
OUT = TA / "hasil/peta_v2_tambahan_20261122/sel_merah"; OUT.mkdir(parents=True, exist_ok=True)
SEL, LX, LY, BATAS = 0.05, 5.4, 3.6, 0.10
POLA = {"lengkung x 1,25-1,55": ((1.25, 1.55), (2.30, 3.60)), "mendatar y 1,70-1,85": ((2.30, 3.20), (1.70, 1.85))}
GARIS = ((1.72, 2.43), (1.72, 3.33))

rows = [r for r in csv.DictReader(open(V2 / "3d/rapi/sel_terisi_luar_kotak.csv")) if r["sesi"] == "S04"]
st = np.load(V2 / "S04/okupansi_keadaan.npy")          # (108, 72), 2 = terisi
bj = json.load(open(V2 / "S04/benda_v2.json"))
besar = [np.array(o["kotak_sudut"]) for o in bj["benda"] if o["kelas"] in ("bed", "table")]
zo = np.load(V2 / "S04/okupansi_hitung.npz")
vk, vj = zo["vox_kunci"], zo["vox_jumlah"]


def jarak_poligon(p, poly):
    x, y = p
    inside = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    if inside:
        return 0.0
    d = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        v = b - a; t = np.clip(np.dot(np.array(p) - a, v) / np.dot(v, v), 0, 1)
        d.append(np.hypot(*(np.array(p) - (a + t * v))))
    return float(min(d))


def jarak_garis(x, y):
    (ax, ay), (bx, by) = GARIS
    t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
    return float(np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)))


out = []
for r in rows:
    ix, iy = int(r["ix"]), int(r["iy"]); x, y = float(r["x_pusat"]), float(r["y_pusat"])
    d_din = min(x, y, LX - x, LY - y)
    d_bsr = min(jarak_poligon((x, y), p) for p in besar)
    tet = sum(st[ix + dx, iy + dy] == 2 for dx in (-1, 0, 1) for dy in (-1, 0, 1)
              if (dx or dy) and 0 <= ix + dx < st.shape[0] and 0 <= iy + dy < st.shape[1])
    kat = "a" if d_din <= BATAS else "b" if d_bsr <= BATAS else "c" if tet == 0 else "d"
    pola = next((nm for nm, ((x0, x1), (y0, y1)) in POLA.items() if x0 <= x <= x1 and y0 <= y <= y1), "")
    out.append(dict(ix=ix, iy=iy, x_pusat=x, y_pusat=y, jarak_dinding_m=round(d_din, 3), jarak_kotak_bed_table_m=round(d_bsr, 3),
                    tetangga_terisi=int(tet), kategori=kat, pola=pola, jarak_garis_zona_m=round(jarak_garis(x, y), 3)))
n = len(out)
NAMA = {"a": "(a) <= 10 cm dari dinding/tepi ruang", "b": "(b) <= 10 cm dari tepi kotak bed/table", "c": "(c) terpencil", "d": "(d) lainnya"}
kategori = [dict(kategori=NAMA[k], jumlah=sum(o["kategori"] == k for o in out),
                 persen=round(100 * sum(o["kategori"] == k for o in out) / n, 1)) for k in "abcd"]


def statz(v, w=None):
    v = np.array(v, float)
    if not len(v):
        return dict(n=0)
    d = dict(n=len(v), min=round(float(v.min()), 3), median=round(float(np.median(v)), 3), maks=round(float(v.max()), 3))
    if w is not None:
        o = np.argsort(v); cw = np.cumsum(np.array(w)[o]); d["median_bobot_frame"] = round(float(v[o][np.searchsorted(cw, cw[-1] / 2)]), 3)
    return d


pola = []
for nm, ((x0, x1), (y0, y1)) in POLA.items():
    sel = [o for o in out if o["pola"] == nm]
    kunci = {(o["ix"], o["iy"]) for o in sel}
    m = np.array([(a, b) in kunci for a, b in vk[:, :2]], bool)
    z = (vk[m, 2] + 0.5) * SEL
    tinggi_sel = [float(((vk[(vk[:, 0] == o["ix"]) & (vk[:, 1] == o["iy"]), 2] + 0.5) * SEL).max()) for o in sel]
    pola.append(dict(pola=nm, jendela_x=[x0, x1], jendela_y=[y0, y1], sel_merah=len(sel),
                     per_kategori={k: sum(o["kategori"] == k for o in sel) for k in "abcd"},
                     tinggi_voxel_m=statz(z, vj[m]), tinggi_voxel_tertinggi_per_sel_m=statz(tinggi_sel),
                     x_min=min(o["x_pusat"] for o in sel) if sel else None, x_maks=max(o["x_pusat"] for o in sel) if sel else None,
                     y_min=min(o["y_pusat"] for o in sel) if sel else None, y_maks=max(o["y_pusat"] for o in sel) if sel else None,
                     jarak_ke_garis_zona_m=statz([o["jarak_garis_zona_m"] for o in sel])))
ring = dict(n_sel_merah=n, kategori=kategori, pola=pola,
            definisi=dict(a="min(x, y, 5,4-x, 3,6-y) <= 0,10 m", b="jarak ke poligon kotak bed/table (termasuk kotak table di luar ruang) <= 0,10 m",
                          c="0 sel terisi di 8 tetangga", d="sisanya", urutan="a, b, c, d (saling lepas)", jarak="dari pusat sel 5 cm"),
            catatan_tinggi="pusat voxel 5 cm; hanya titik pita 0,15-1,8 m yang disimpan pipeline (titik lantai < 0,15 m tidak ada di npz)")
json.dump(ring, open(OUT / "pilah_sel_merah_S04.json", "w"), indent=1)
with open(OUT / "sel_merah_S04_kategori.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
with open(OUT / "pilah_sel_merah_S04_ringkasan.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=["kategori", "jumlah", "persen"]); w.writeheader(); w.writerows(kategori)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
img = np.ones((72, 108, 3)); img[(st == 2).T] = (0.75, 0.75, 0.75)
col = {"a": (0.2, 0.45, 0.9), "b": (0.95, 0.6, 0.1), "c": (0.55, 0.1, 0.75), "d": (0.85, 0.05, 0.05)}
for o in out:
    img[o["iy"], o["ix"]] = col[o["kategori"]]
fig, ax = plt.subplots(figsize=(10, 6.8), dpi=170)
ax.imshow(img, extent=[0, LX, LY, 0], interpolation="nearest")
for o in bj["benda"]:
    s = np.array(o["kotak_sudut"] + [o["kotak_sudut"][0]]); ax.plot(s[:, 0], s[:, 1], color="k", lw=0.8, ls="-" if o["statis"] else "--")
for p in pola:
    (x0, x1), (y0, y1) = p["jendela_x"], p["jendela_y"]
    ax.add_patch(plt.Rectangle((x0 - .025, y0 - .025), x1 - x0 + .05, y1 - y0 + .05, fill=False, ec="#00a000", lw=1.3, ls=":"))
    ax.text(x0, y0 - 0.05, f"{p['pola']}: {p['sel_merah']} sel".replace(".", ","), color="#007000", fontsize=7.5)
ax.plot([GARIS[0][0], GARIS[1][0]], [GARIS[0][1], GARIS[1][1]], color="k", lw=2.4, ls=(0, (6, 3)))
ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], color="#1f4e9c", lw=1)
ax.legend(handles=[Patch(fc=(0.75,) * 3, label="terisi di dalam kotak")] +
          [Patch(fc=col[k["kategori"][1]], label=f"{k['kategori']}: {k['jumlah']} ({k['persen']}%)".replace(".", ",")) for k in kategori] +
          [Line2D([], [], color="k", lw=2.4, ls=(0, (6, 3)), label="batas zona (manual, diukur)"),
           Line2D([], [], color="#00a000", lw=1.3, ls=":", label="jendela pola")],
          loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
ax.set_xlim(-0.05, LX + 0.05); ax.set_ylim(LY + 0.05, -0.05); ax.set_aspect("equal")
ax.set_xlabel("x (m) dari O = K1"); ax.set_ylabel("y (m)")
ax.set_title(f"S04: {n} sel merah (terisi di luar semua kotak benda), 4 kategori saling lepas", fontsize=10)
fig.savefig(OUT / "pilah_sel_merah_S04.png", bbox_inches="tight")
print(json.dumps(ring, indent=1))
