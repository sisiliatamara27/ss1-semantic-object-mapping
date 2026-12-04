#!/usr/bin/env python3
"""Uraian 495 sel terisi di luar kotak S04 (dari 3d/rapi/sel_terisi_luar_kotak.csv) ke 3 kategori saling lepas:
(a) jarak ke jejak benda terdekat <= 0,15 m; (b) bukan (a) dan y pusat < 0,10 m; (c) sisanya.
(c) dipecah komponen terhubung 8-tetangga; jendela pola: garis y 1,70-1,85 dan garis x 1,25-1,55 (dari permintaan Tamara).
Hanya data, tanpa menebak benda. Keluaran: 3d/rapi/uraian_S04/.
"""
import csv, json
from pathlib import Path
import numpy as np, cv2
TA = Path(__file__).resolve().parent.parent
R = TA / "hasil/peta_semantik_v2_20261120/3d/rapi"; O = R / "uraian_S04"
rows = [r for r in csv.DictReader(open(R / "sel_terisi_luar_kotak.csv")) if r["sesi"] == "S04"]
for r in rows:
    r["x"], r["y"], r["d"] = float(r["x_pusat"]), float(r["y_pusat"]), float(r["jarak_ke_kotak_m"])
    r["kat"] = "a" if r["d"] <= 0.15 else ("b" if r["y"] < 0.10 else "c")
n = len(rows)
ring = {k: sum(r["kat"] == k for r in rows) for k in "abc"}
# komponen (c)
g = np.zeros((72, 108), np.uint8)
for r in rows:
    if r["kat"] == "c":
        g[int(r["iy"]), int(r["ix"])] = 1
nl, lab = cv2.connectedComponents(g, connectivity=8)
komp = []
for k in range(1, nl):
    iy, ix = np.nonzero(lab == k)
    x, y = (ix + 0.5) * 0.05, (iy + 0.5) * 0.05
    komp.append(dict(id=k, sel=len(ix), x_min=round(x.min() - .025, 3), x_maks=round(x.max() + .025, 3), y_min=round(y.min() - .025, 3),
                     y_maks=round(y.max() + .025, 3), x_rata=round(x.mean(), 3), y_rata=round(y.mean(), 3),
                     jenis="terisolasi (1-2 sel)" if len(ix) <= 2 else "kelompok/garis (>= 3 sel)"))
def jendela(nm, xr, yr):
    ks = [c for c in komp if c["sel"] >= 3 and c["x_maks"] >= xr[0] and c["x_min"] <= xr[1] and c["y_maks"] >= yr[0] and c["y_min"] <= yr[1]]
    sel = [r for r in rows if r["kat"] == "c" and any(lab[int(r["iy"]), int(r["ix"])] == c["id"] for c in ks)]
    return dict(pola=nm, jendela_x=xr, jendela_y=yr, komponen=[c["id"] for c in ks], sel=len(sel),
                x_min=min(c["x_min"] for c in ks) if ks else None, x_maks=max(c["x_maks"] for c in ks) if ks else None,
                y_min=min(c["y_min"] for c in ks) if ks else None, y_maks=max(c["y_maks"] for c in ks) if ks else None,
                daftar_sel=[(r["x"], r["y"]) for r in sorted(sel, key=lambda r: (r["y"], r["x"]))])
pola = [jendela("garis horizontal y ~1,75-1,8", (0.0, 5.4), (1.70, 1.85)), jendela("garis lengkung x ~1,3-1,5", (1.25, 1.55), (0.0, 3.6))]
iso = sum(c["sel"] for c in komp if c["sel"] <= 2); grp = sum(c["sel"] for c in komp if c["sel"] >= 3)
out = dict(n=n, kategori={"a_bingkai_<=0,15m": ring["a"], "b_tepi_belakang_y<0,10": ring["b"], "c_sisanya": ring["c"]},
           persen={k: round(100 * v / n, 1) for k, v in ring.items()}, c_terisolasi_sel=iso, c_kelompok_sel=grp,
           c_jumlah_komponen=len(komp), pola=pola)
json.dump(out, open(O / "uraian.json", "w"), indent=1)
with open(O / "sel_kategori.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["ix", "iy", "x_pusat", "y_pusat", "jarak_ke_kotak_m", "kategori", "komponen_c"])
    for r in rows:
        w.writerow([r["ix"], r["iy"], r["x"], r["y"], r["d"], r["kat"], int(lab[int(r["iy"]), int(r["ix"])]) if r["kat"] == "c" else ""])
with open(O / "komponen_c.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(komp[0].keys())); w.writeheader(); w.writerows(komp)
# gambar
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
st = np.load(TA / "hasil/peta_semantik_v2_20261120/S04/okupansi_keadaan.npy")
bj = json.load(open(TA / "hasil/peta_semantik_v2_20261120/S04/benda_v2.json"))
img = np.ones((72, 108, 3)); img[(st == 2).T] = (0.75, 0.75, 0.75)
col = {"a": (0.95, 0.6, 0.1), "b": (0.2, 0.45, 0.9), "c": (0.85, 0.05, 0.05)}
for r in rows:
    img[int(r["iy"]), int(r["ix"])] = col[r["kat"]]
fig, ax = plt.subplots(figsize=(10, 6.8), dpi=170)
ax.imshow(img, extent=[0, 5.4, 3.6, 0], interpolation="nearest")
for o in bj["benda"]:
    s = np.array(o["kotak_sudut"] + [o["kotak_sudut"][0]]); ax.plot(s[:, 0], s[:, 1], color="k", lw=0.8, ls="-" if o["statis"] else "--")
for p in pola:
    if p["x_min"] is not None:
        ax.add_patch(plt.Rectangle((p["x_min"], p["y_min"]), p["x_maks"] - p["x_min"], p["y_maks"] - p["y_min"], fill=False, ec="#7a00a0", lw=1.5))
        ax.text(p["x_min"], p["y_min"] - 0.04, p["pola"], color="#7a00a0", fontsize=8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc=(0.75,)*3, label="terisi di bawah kotak"), Patch(fc=col["a"], label=f"(a) bingkai <= 0,15 m: {ring['a']}"),
                   Patch(fc=col["b"], label=f"(b) tepi belakang y < 0,10: {ring['b']}"), Patch(fc=col["c"], label=f"(c) sisanya: {ring['c']}")],
          loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
ax.set_xlim(-0.05, 5.45); ax.set_ylim(3.65, -0.05); ax.set_aspect("equal"); ax.set_xlabel("x (m) dari O = K1"); ax.set_ylabel("y (m)")
ax.set_title(f"S04: {n} sel terisi di luar kotak benda, 3 kategori saling lepas", fontsize=10)
fig.savefig(O / "uraian_sel_S04.png", bbox_inches="tight")
print(json.dumps({k: v for k, v in out.items() if k != "pola"}, indent=1))
for p in pola: print({k: v for k, v in p.items() if k != "daftar_sel"})
