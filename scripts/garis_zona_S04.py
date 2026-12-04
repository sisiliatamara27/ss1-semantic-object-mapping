#!/usr/bin/env python3
"""Tambahkan garis "batas zona (manual, diukur)" ke semua gambar peta v2 S04 + kedua peta HTML. File lama TIDAK ditimpa:
semua keluaran ditulis ke hasil/peta_v2_tambahan_20261122/garis_zona/.

Garis: solatip hitam di lantai, A (1,72; 2,43) - B (1,72; 3,33), z = 0 (dikonfirmasi Tamara 22 Nov 2026).
Garis HANYA digambar: okupansi_keadaan.npy, benda_v2.json, dan hitungan sel terisi tidak diubah (dibaca saja).
Gambar dibuat ulang dengan fungsi gambar yang sama (peta_v2_3d_rapi, peta_v2_3d, peta_v2_analisis) dari data yang sama,
lalu garis ditambahkan sebelum disimpan. HTML 2D: salinan file lama + garis disisipkan. HTML 3D: dibuat ulang + satu jejak garis.

  source ~/ta/venv_gpu/bin/activate && python scripts/garis_zona_S04.py
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure as MF
import matplotlib.axes as MA
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import peta_v2_3d as G            # noqa: E402
import peta_v2_3d_rapi as RP      # noqa: E402
import peta_v2_analisis as AN     # noqa: E402
import peta_analisis as v1        # noqa: E402

TA = Path(__file__).resolve().parent.parent
V2 = TA / "hasil/peta_semantik_v2_20261120"
OUT = TA / "hasil/peta_v2_tambahan_20261122/garis_zona"
A, B, Z = (1.72, 2.43), (1.72, 3.33), 0.005
LABEL = "batas zona (manual, diukur)"
GAYA = dict(color="#000000", lw=2.6, ls=(0, (6, 3)), path_effects=[pe.Stroke(linewidth=4.6, foreground="white"), pe.Normal()])
SESI = "S04"
for d in ("rapi", "3d", "2d", "html"):
    (OUT / d).mkdir(parents=True, exist_ok=True)


def handle():
    return Line2D([], [], **GAYA, label=LABEL)


# legenda: setiap legenda yang dibuat fungsi gambar lama mendapat satu entri tambahan
_fl, _al = MF.Figure.legend, MA.Axes.legend
MF.Figure.legend = lambda self, *a, **k: _fl(self, *a, **dict(k, handles=list(k.get("handles", [])) + [handle()]))
MA.Axes.legend = lambda self, *a, **k: _al(self, *a, **dict(k, handles=list(k.get("handles", [])) + [handle()]))
# simpan: gambar garis di setiap sumbu peta sebelum disimpan
_sv = MF.Figure.savefig


def savefig(self, *a, **k):
    from mpl_toolkits.mplot3d import proj3d
    self.canvas.draw()
    for ax in self.axes:
        if ax.name == "3d":
            M = ax.get_proj()
            p = [proj3d.proj_transform(x, y, Z, M)[:2] for x, y in (A, B)]
            self.add_artist(Line2D([p[0][0], p[1][0]], [p[0][1], p[1][1]], transform=ax.transData, zorder=50, **GAYA))
        else:
            ax.plot([A[0], B[0]], [A[1], B[1]], zorder=50, **GAYA)
    return _sv(self, *a, **k)


MF.Figure.savefig = savefig
sd = V2 / SESI
bj = json.load(open(sd / "benda_v2.json")); st = np.load(sd / "okupansi_keadaan.npy"); info = json.load(open(sd / "info.json"))
n_terisi_sebelum = int((st == 2).sum())
ac = v1.acuan(SESI)[0]
dibuat = []

# 1) gambar rapi: atas/depan/miring x dengan/tanpa titik (sama dengan peta_v2_3d_rapi.main untuk S04)
aw = RP.siapkan_awan(sd)
kelas = sorted({o["kelas"] for o in bj["benda"]})
for titik in (True, False):
    versi = "dengan_titik" if titik else "tanpa_titik"
    for nm, sdut in RP.SUDUT.items():
        fig = plt.figure(figsize=(10, 6.6), dpi=220)
        ax = fig.add_axes([0.0, 0.0, 0.8, 0.95], projection="3d")
        a_ = ac if nm == "atas" else None
        RP.gambar_ax(ax, fig, bj, st, info, aw, sdut, f"Peta v2 3D - {SESI} ({G.SESI[SESI]}) - tampak {nm} + batas zona", titik, a_)
        RP.legenda(fig, kelas, titik, a_)
        p = OUT / "rapi" / f"peta3d_{SESI}_{nm}_{versi}_garis_zona.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig); dibuat.append(p)

# 2) gambar 3D versi pertama (peta_v2_3d.png_sesi) + HTML 3D plotly
xyz, rgb = G.baca_ply(sd / "awan_titik_v2.ply")
awan = G.kurangi(xyz, rgb)
G.OUT = OUT / "3d"; (G.OUT / SESI).mkdir(exist_ok=True)
for p in G.png_sesi(SESI, bj, st, info, awan):
    q = p.with_name(p.stem + "_garis_zona.png"); p.rename(q); dibuat.append(q)
import plotly.graph_objects as go
_gf = go.Figure


def fig_garis(tr, *a, **k):
    if isinstance(tr, list):
        tr.append(go.Scatter3d(x=[A[0], B[0]], y=[A[1], B[1]], z=[Z, Z], mode="lines", line=dict(color="#000", width=7, dash="dash"),
                               name=LABEL, hovertext=f"{LABEL}<br>A (1,72; 2,43) - B (1,72; 3,33), panjang 0,90 m<br>hanya gambar, tidak dihitung sebagai sel terisi",
                               hoverinfo="text"))
    return _gf(tr, *a, **k)


go.Figure = fig_garis
p = G.html_sesi(SESI, bj, st, info, awan)
go.Figure = _gf
q = OUT / "html" / f"peta3d_{SESI}_garis_zona.html"; p.rename(q); dibuat.append(q)

# 3) gambar 2D (peta_v2_analisis.gambar_png): atas dan tinjauan (+ acuan)
cocok = {o["status"][len("cocok acuan "):]: o for o in bj["benda"] if o.get("status", "").startswith("cocok acuan ")}
for nm, kw in (("peta_v2_atas", {}), ("peta_v2_tinjauan", dict(ac=ac, cocok=cocok))):
    p = OUT / "2d" / f"{nm}_{SESI}_garis_zona.png"
    AN.gambar_png(SESI, st, bj["benda"], info, p, **kw); dibuat.append(p)
p = OUT / "2d" / f"sel_terisi_luar_kotak_{SESI}_garis_zona.png"   # gambar sel merah (sama dengan peta_v2_3d_rapi.main)
rows, n_ter, n_luar, luar = RP.sel_luar_kotak(SESI, bj, st)
fig, ax = plt.subplots(figsize=(9, 6.4), dpi=160)
img = np.ones((st.shape[1], st.shape[0], 3)); img[(st == 2).T] = (0.55, 0.55, 0.55); img[luar] = (0.85, 0.05, 0.05)
ax.imshow(img, extent=[0, G.LX, G.LY, 0], interpolation="nearest")
for o in bj["benda"]:
    s = np.array(o["kotak_sudut"] + [o["kotak_sudut"][0]])
    ax.plot(s[:, 0], s[:, 1], color=G.WARNA.get(o["kelas"], "#000"), lw=1.2, ls="-" if o["statis"] else "--")
ax.plot([0, G.LX, G.LX, 0, 0], [0, 0, G.LY, G.LY, 0], color="#1f4e9c", lw=1)
ax.set_xlim(-0.1, G.LX + 0.1); ax.set_ylim(G.LY + 0.1, -0.1); ax.set_aspect("equal")
ax.set_xlabel("x (m) dari O = K1"); ax.set_ylabel("y (m)")
ax.set_title(f"{SESI}: sel terisi di luar kotak benda (merah) = {n_luar} dari {n_ter} ({100 * n_luar / max(1, n_ter):.1f}%)".replace(".", ","), fontsize=9)
ax.legend(handles=[], loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
fig.savefig(p, bbox_inches="tight"); plt.close(fig); dibuat.append(p)

# 4) HTML 2D: salinan file lama + garis SVG + entri legenda (disisipkan sebelum blok zoom)
src = (sd / f"peta_v2_{SESI}.html").read_text()
kunci = "// zoom / geser"
assert src.count(kunci) == 1
sisip = (f"el('line',{{x1:{A[0]*100:.0f},y1:{A[1]*100:.0f},x2:{B[0]*100:.0f},y2:{B[1]*100:.0f},stroke:'#fff','stroke-width':6,'vector-effect':'non-scaling-stroke'}},g);\n"
         f"el('line',{{x1:{A[0]*100:.0f},y1:{A[1]*100:.0f},x2:{B[0]*100:.0f},y2:{B[1]*100:.0f},stroke:'#000','stroke-width':3,'stroke-dasharray':'9 5','vector-effect':'non-scaling-stroke'}},g)"
         f".appendChild(document.createElementNS(NS,'title')).textContent='{LABEL}: A (1,72; 2,43) - B (1,72; 3,33)';\n"
         f"add('<div class=\"lg\"><span class=\"ln d\" style=\"border-top:3px dashed #000\"></span>{LABEL}</div>');\n")
q = OUT / "html" / f"peta_v2_{SESI}_garis_zona.html"
q.write_text(src.replace(kunci, sisip + kunci)); dibuat.append(q)

assert int((np.load(sd / "okupansi_keadaan.npy") == 2).sum()) == n_terisi_sebelum
json.dump(dict(garis=dict(A=A, B=B, z=Z, panjang_m=round(float(np.hypot(B[0] - A[0], B[1] - A[1])), 3), label=LABEL,
                          sumber="ukur manual Sisilia, arah B dikonfirmasi 22 Nov 2026"),
               sel_terisi_S04=n_terisi_sebelum, sel_terisi_S04_setelah=int((st == 2).sum()),
               catatan="garis hanya digambar; tidak masuk okupansi maupun hitungan sel terisi",
               file=[str(p.relative_to(TA)) for p in dibuat]), open(OUT / "daftar_file.json", "w"), indent=1)
for p in dibuat:
    print(p.relative_to(TA))
