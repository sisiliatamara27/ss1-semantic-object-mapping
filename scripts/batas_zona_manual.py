#!/usr/bin/env python3
"""Lapisan manual "batas zona (manual)": garis solatip hitam di lantai, diukur Sisilia (22 Nov 2026).
Ujung A (1,72; 2,43), ujung B (1,72; 3,33) (dikonfirmasi Tamara 22 Nov; panjang 0,90 m, x tetap).

Garis HANYA digambar. Garis tidak masuk okupansi: skrip ini hanya membaca okupansi_keadaan.npy, benda_v2.json,
dan sel_terisi_luar_kotak.csv yang sudah ada, tanpa menulis ulang file itu.
Sel merah = sel terisi di luar kotak benda (definisi peta_v2_3d_rapi.py, CSV 3d/rapi/sel_terisi_luar_kotak.csv).
"Dekat garis" = jarak pusat sel (sel 5 cm) ke ruas garis <= 0,10 m.
Pembanding: kepadatan sel merah di pita 10 cm vs kepadatan sel merah di seluruh ruangan (108 x 72 sel).

  source ~/ta/venv_gpu/bin/activate && python scripts/batas_zona_manual.py
Keluaran: hasil/peta_semantik_v2_20261120/3d/rapi/batas_zona/
"""
import csv, json
from pathlib import Path
import numpy as np

TA = Path(__file__).resolve().parent.parent
V2 = TA / "hasil/peta_semantik_v2_20261120"
R = V2 / "3d/rapi"; OUT = R / "batas_zona"; OUT.mkdir(exist_ok=True)
SEL, NX, NY, LX, LY, JARAK = 0.05, 108, 72, 5.4, 3.6, 0.10
A = (1.72, 2.43)
VERSI = {"B_y3,33": (1.72, 3.33)}
SESI = ["S04", "L11_terang", "L11_redup", "L12_terang", "L12_redup"]


def jarak_ruas(px, py, a, b):
    ax, ay = a; bx, by = b
    vx, vy = bx - ax, by - ay
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0, 1)
    return np.hypot(px - (ax + t * vx), py - (ay + t * vy))


gx, gy = np.meshgrid((np.arange(NX) + 0.5) * SEL, (np.arange(NY) + 0.5) * SEL)  # (72,108)
pita = {v: jarak_ruas(gx, gy, A, b) <= JARAK + 1e-9 for v, b in VERSI.items()}
merah_all = [r for r in csv.DictReader(open(R / "sel_terisi_luar_kotak.csv"))]

hasil, rinci = [], []
for s in SESI:
    rows = [r for r in merah_all if r["sesi"] == s]
    st = np.load(V2 / s / "okupansi_keadaan.npy")  # (108,72), 2 = terisi
    n_ter = int((st == 2).sum())
    for v, b in VERSI.items():
        dekat = [r for r in rows if jarak_ruas(float(r["x_pusat"]), float(r["y_pusat"]), A, b) <= JARAK + 1e-9]
        n_pita = int(pita[v].sum())
        terisi_pita = int(((st == 2).T & pita[v]).sum())
        kat = {k: sum(r["kategori"] == k for r in dekat) for k in sorted({r["kategori"] for r in rows})}
        hasil.append(dict(sesi=s, versi=v, sel_merah_total=len(rows), sel_merah_dekat_garis=len(dekat),
                          persen_dari_merah=round(100 * len(dekat) / max(1, len(rows)), 1),
                          sel_di_pita=n_pita, sel_terisi_di_pita=terisi_pita,
                          kepadatan_merah_pita=round(len(dekat) / n_pita, 3),
                          kepadatan_merah_ruangan=round(len(rows) / (NX * NY), 3),
                          rasio_kepadatan=round((len(dekat) / n_pita) / max(1e-9, len(rows) / (NX * NY)), 2),
                          **{"dekat_" + k.split(" (")[0].replace(" ", "_"): n for k, n in kat.items()}))
        for r in dekat:
            rinci.append(dict(sesi=s, versi=v, ix=r["ix"], iy=r["iy"], x_pusat=r["x_pusat"], y_pusat=r["y_pusat"],
                              jarak_ke_garis_m=round(float(jarak_ruas(float(r["x_pusat"]), float(r["y_pusat"]), A, b)), 3),
                              kategori=r["kategori"]))

for nm, rows in (("sel_merah_dekat_garis_ringkasan.csv", hasil), ("sel_merah_dekat_garis.csv", rinci)):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / nm, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys, restval=0); w.writeheader(); w.writerows(rows)
json.dump(dict(ujung_A=A, ujung_B=VERSI, jarak_m=JARAK, sel_m=SEL, sumber="ukur manual Sisilia 22 Nov 2026",
               catatan="garis tidak masuk hitungan sel terisi; ujung B dikonfirmasi Tamara 22 Nov"),
          open(OUT / "parameter_batas_zona.json", "w"), indent=1)

# gambar: sel merah per sesi + garis manual
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys_path = __import__("sys").path; sys_path.insert(0, str(TA / "scripts"))
import peta_v2_3d as G  # noqa: E402
for s in SESI:
    st = np.load(V2 / s / "okupansi_keadaan.npy"); bj = json.load(open(V2 / s / "benda_v2.json"))
    img = np.ones((NY, NX, 3)); img[(st == 2).T] = (0.55, 0.55, 0.55)
    for r in merah_all:
        if r["sesi"] == s:
            img[int(r["iy"]), int(r["ix"])] = (0.85, 0.05, 0.05)
    fig, ax = plt.subplots(figsize=(9.5, 6.4), dpi=170)
    ax.imshow(img, extent=[0, LX, LY, 0], interpolation="nearest")
    for o in bj["benda"]:
        q = np.array(o["kotak_sudut"] + [o["kotak_sudut"][0]])
        ax.plot(q[:, 0], q[:, 1], color=G.WARNA.get(o["kelas"], "#000"), lw=1.0, ls="-" if o["statis"] else "--")
    ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], color="#1f4e9c", lw=1)
    b1 = VERSI["B_y3,33"]
    ax.plot([A[0], b1[0]], [A[1], b1[1]], color="#111", lw=2.4, ls=(0, (5, 3)))
    ax.text(A[0] + 0.06, (A[1] + b1[1]) / 2, "batas zona (manual, diukur)", fontsize=8, rotation=90, va="center",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    h = [x for x in hasil if x["sesi"] == s]
    ax.set_title(f"{s}: sel merah {h[0]['sel_merah_total']}; dalam 10 cm dari garis: "
                 f"{h[0]['sel_merah_dekat_garis']}", fontsize=9)
    ax.legend(handles=[Patch(fc=(0.55,) * 3, label="terisi di dalam kotak"), Patch(fc=(0.85, 0.05, 0.05), label="terisi di luar kotak (merah)"),
                       Line2D([], [], color="#111", lw=2.4, ls=(0, (5, 3)), label="batas zona (manual, diukur)")],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_xlim(-0.1, LX + 0.1); ax.set_ylim(LY + 0.1, -0.1); ax.set_aspect("equal")
    ax.set_xlabel("x (m) dari O = K1"); ax.set_ylabel("y (m)")
    fig.savefig(OUT / f"sel_merah_batas_zona_{s}.png", bbox_inches="tight"); plt.close(fig)

for x in hasil:
    print(x)
