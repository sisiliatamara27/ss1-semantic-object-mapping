#!/usr/bin/env python3
"""Tampilan 3D peta v2: HTML plotly mandiri (offline) per sesi, PNG 3 sudut per sesi, PNG gabungan terang vs redup,
pemeriksaan tinggi. Hanya membaca keluaran v2; menulis ke hasil/peta_semantik_v2_20261120/3d/.

Parameter: hasil/peta_semantik_v2_20261120/3d/parameter_3d.json (dikunci sebelum dibuat).

  source ~/ta/venv_gpu/bin/activate && python scripts/peta_v2_3d.py
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peta_analisis as v1  # noqa: E402  (acuan(), WARNA, hex_rgb)

TA = Path(__file__).resolve().parent.parent
V2 = TA / "hasil" / "peta_semantik_v2_20261120"
OUT = V2 / "3d"
P = json.load(open(OUT / "parameter_3d.json"))
P2 = json.load(open(V2 / "parameter_v2.json"))
WARNA_OKU = P2["A_okupansi"]["warna"]
SEL = P2["A_okupansi"]["sel_m"]
LX, LY = 5.4, 3.6
SESI = v1.SESI
WARNA = v1.WARNA
LANTAI_KELAS = {"table", "bed"}
VOX = P["awan_titik"]["voxel_m"]; MAKS = P["awan_titik"]["maks_titik"]
TEBAL_MIN = 0.02
TAMPIL = (-1.0, 5.7, -0.3, 3.9, 2.5)   # x0, x1, y0, y1, z1 untuk PNG
ABU = (150, 150, 150)


def baca_ply(p):
    with open(p) as fo:
        n = 0
        while True:
            ln = fo.readline()
            if ln.startswith("element vertex"):
                n = int(ln.split()[-1])
            if ln.strip() == "end_header":
                break
        a = np.loadtxt(fo, max_rows=n)
    return a[:, :3], a[:, 3:6].astype(int)


def kurangi(xyz, rgb):
    """Satu titik per (voxel, warna) = rata-rata; lalu batasi MAKS (langkah tetap)."""
    key = np.concatenate([np.floor(xyz / VOX).astype(np.int64), rgb], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv)
    m = np.stack([np.bincount(inv, xyz[:, k]) / cnt for k in range(3)], 1)
    c = u[:, 3:6]
    n_vox = len(m)
    if len(m) > MAKS:
        idx = np.linspace(0, len(m) - 1, MAKS).astype(int)
        m, c = m[idx], c[idx]
    return m, c, n_vox


def batas_z(o):
    atas = o["tinggi_p95"]
    bawah = 0.0 if o["kelas"] in LANTAI_KELAS else max(0.0, o["dasar_p5"])
    tipis = atas - bawah < TEBAL_MIN
    if tipis:
        atas = bawah + TEBAL_MIN
    return bawah, atas, tipis


def kotak_mesh(sudut, z0, z1):
    s = np.array(sudut)
    x = np.r_[s[:, 0], s[:, 0]]; y = np.r_[s[:, 1], s[:, 1]]; z = np.r_[[z0] * 4, [z1] * 4]
    f = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
    for a in range(4):
        b = (a + 1) % 4
        f += [(a, b, b + 4), (a, b + 4, a + 4)]
    i, j, k = zip(*f)
    return x, y, z, i, j, k


def tepi(sudut, z0, z1):
    s = np.array(sudut)
    X, Y, Z = [], [], []
    for z in (z0, z1):
        for a in range(5):
            X.append(s[a % 4, 0]); Y.append(s[a % 4, 1]); Z.append(z)
        X.append(None); Y.append(None); Z.append(None)
    for a in range(4):
        X += [s[a, 0], s[a, 0], None]; Y += [s[a, 1], s[a, 1], None]; Z += [z0, z1, None]
    return X, Y, Z


def info_hover(o, z0, z1, tipis):
    f = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")
    return (f"<b>{o['kelas']}</b> ({'statis' if o['statis'] else 'dinamis'})<br>pusat x; y; z = {f(o['x'])}; {f(o['y'])}; {f(o['z'])} m"
            f"<br>jejak {f(o['kotak_panjang'])} x {f(o['kotak_lebar'])} m<br>tinggi p95 = {f(o['tinggi_p95'])} m, dasar p5 = {f(o['dasar_p5'])} m"
            f"<br>kotak digambar z {f(z0)} - {f(z1)} m{' (setebal minimum)' if tipis else ''}"
            f"<br>confidence rata-rata {f(o['conf_rata'], 3)}<br>pengamatan {o['jumlah_pengamatan']} frame<br>{o.get('status', '')}")


def html_sesi(sesi, bj, st, info, awan):
    import plotly.graph_objects as go
    tr = []
    # lantai: satu persegi per sel
    lut = {0: WARNA_OKU["belum_diketahui"], 1: WARNA_OKU["kosong"], 2: WARNA_OKU["terisi"]}
    nama = {0: "belum diketahui", 1: "kosong", 2: "terisi"}
    for s in (1, 2, 0):
        ix, iy = np.nonzero(st == s)
        if not len(ix):
            continue
        x0, y0 = ix * SEL, iy * SEL
        X = np.stack([x0, x0 + SEL, x0 + SEL, x0], 1).ravel(); Y = np.stack([y0, y0, y0 + SEL, y0 + SEL], 1).ravel()
        b = np.arange(len(ix)) * 4
        I = np.r_[b, b]; J = np.r_[b + 1, b + 2]; K = np.r_[b + 2, b + 3]
        tr.append(go.Mesh3d(x=X, y=Y, z=np.zeros_like(X), i=I, j=J, k=K, color=lut[s], opacity=1, flatshading=True,
                            name=f"lantai: {nama[s]}", showlegend=True, hoverinfo="name", legendgroup="lantai",
                            lighting=dict(ambient=1, diffuse=0, specular=0)))
    # kotak benda
    for o in bj["benda"]:
        z0, z1, tipis = batas_z(o)
        col = WARNA.get(o["kelas"], "#000000")
        x, y, z, i, j, k = kotak_mesh(o["kotak_sudut"], z0, z1)
        h = info_hover(o, z0, z1, tipis)
        g = f"kotak {o['kelas']}"
        tr.append(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color=col, opacity=0.45 if o["statis"] else 0.18, flatshading=True,
                            name=g, legendgroup=g, showlegend=False, hovertext=h, hoverinfo="text"))
        X, Y, Z = tepi(o["kotak_sudut"], z0, z1)
        tr.append(go.Scatter3d(x=X, y=Y, z=Z, mode="lines", line=dict(color=col, width=4, dash="solid" if o["statis"] else "dash"),
                               name=g, legendgroup=g, showlegend=False, hoverinfo="skip"))
        tr.append(go.Scatter3d(x=[o["kotak_pusat"][0]], y=[o["kotak_pusat"][1]], z=[z1 + 0.06], mode="text", text=[o["kelas"]],
                               textfont=dict(size=11, color="#111"), name=g, legendgroup=g, showlegend=False, hovertext=h, hoverinfo="text"))
    for k in sorted({o["kelas"] for o in bj["benda"]}):
        st_ = k in v1.STATIS
        tr.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", marker=dict(size=8, color=WARNA.get(k, "#000"), symbol="square"),
                               name=f"kotak {k} ({'statis' if st_ else 'dinamis'})", legendgroup=f"kotak {k}", showlegend=True))
    # awan titik
    m, c, _ = awan
    idx_awan = []
    for col in sorted({tuple(x) for x in c}):
        sel = (c == np.array(col)).all(1)
        kel = [k for k, v in WARNA.items() if v1.hex_rgb(v) == col]
        nm = "awan: terisi (bukan benda)" if col == ABU else f"awan: {kel[0] if kel else col}"
        idx_awan.append(len(tr))
        tr.append(go.Scatter3d(x=m[sel, 0], y=m[sel, 1], z=m[sel, 2], mode="markers", marker=dict(size=1.6, color=f"rgb{col}", opacity=0.8),
                               name=nm, legendgroup="awan", hoverinfo="skip", visible=True))
    # batas ruang + sekat + sumbu
    tr.append(go.Scatter3d(x=[0, LX, LX, 0, 0], y=[0, 0, LY, LY, 0], z=[0] * 5, mode="lines", line=dict(color="#1f4e9c", width=5),
                           name="batas ruang 5,4 x 3,6 m", hoverinfo="skip"))
    tr.append(go.Scatter3d(x=[2.4, 2.4, None, 2.4, LX], y=[0, LY, None, 1.8, 1.8], z=[0.001] * 5, mode="lines",
                           line=dict(color="#1f4e9c", width=2, dash="dot"), name="garis sekat (solatip)", hoverinfo="skip"))
    tr.append(go.Scatter3d(x=[0, 0.5, None, 0, 0, None, 0, 0], y=[0, 0, None, 0, 0.5, None, 0, 0], z=[0, 0, None, 0, 0, None, 0, 0.5],
                           mode="lines+text", text=["O = K1", "x", None, "", "y", None, "", "z"], line=dict(color="#000", width=6),
                           name="sumbu dari O = K1", hoverinfo="skip"))
    t, d = np.array(info["kamera_t"]), np.array(info["kamera_arah"])
    tr.append(go.Scatter3d(x=[t[0]], y=[t[1]], z=[t[2]], mode="markers+text", text=["kamera ZED 2"], marker=dict(size=7, color="#c00000"),
                           name="kamera ZED 2", legendgroup="kamera",
                           hovertext=f"kamera ZED 2<br>x; y; z = {t[0]:.2f}; {t[1]:.2f}; {t[2]:.2f} m".replace(".", ","), hoverinfo="text"))
    e = t + 0.8 * d
    tr.append(go.Scatter3d(x=[t[0], e[0]], y=[t[1], e[1]], z=[t[2], e[2]], mode="lines", line=dict(color="#c00000", width=6),
                           name="arah pandang", legendgroup="kamera", showlegend=False, hoverinfo="skip"))
    tr.append(go.Cone(x=[e[0]], y=[e[1]], z=[e[2]], u=[d[0]], v=[d[1]], w=[d[2]], sizemode="absolute", sizeref=0.25, anchor="tail",
                      colorscale=[[0, "#c00000"], [1, "#c00000"]], showscale=False, name="arah pandang", legendgroup="kamera", hoverinfo="skip"))
    fig = go.Figure(tr)
    n = len(tr)
    vis_on = [True] * n
    vis_off = [i not in idx_awan for i in range(n)]
    fig.update_layout(
        title=dict(text=f"Peta semantik v2 3D - {sesi} ({SESI[sesi]}) - model best.pt L01-L13, hasil belum final", x=0.01),
        scene=dict(xaxis=dict(title="x (m)", range=[-1.0, 5.7]), yaxis=dict(title="y (m)", range=[3.9, -0.3]),
                   zaxis=dict(title="z (m)", range=[0, 2.5]), aspectmode="data",
                   camera=dict(eye=dict(x=-1.2, y=-1.4, z=1.0))),
        legend=dict(itemsizing="constant", font=dict(size=11)), margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="#fafafa",
        updatemenus=[dict(type="buttons", direction="right", x=0.01, y=0.02, xanchor="left", yanchor="bottom",
                          buttons=[dict(label="Awan titik: nyala", method="restyle", args=[{"visible": vis_on}]),
                                   dict(label="Awan titik: mati", method="restyle", args=[{"visible": vis_off}])])],
        annotations=[dict(text="Putar: seret kiri | geser: seret kanan | zoom: roda | arahkan kursor ke kotak untuk rincian | klik legenda untuk menyalakan/mematikan",
                          x=0.01, y=0.11, xref="paper", yref="paper", showarrow=False, xanchor="left", font=dict(size=11, color="#555"))])
    p = OUT / sesi / f"peta3d_{sesi}.html"
    fig.write_html(p, include_plotlyjs=True, full_html=True, config=dict(displaylogo=False))
    return p


def gambar_ax(ax, bj, st, info, awan, sudut, judul):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    # lantai: gabung sel per keadaan dengan imshow-like polys (kasar: satu poligon per sel)
    for s, col in ((1, WARNA_OKU["kosong"]), (2, WARNA_OKU["terisi"]), (0, WARNA_OKU["belum_diketahui"])):
        ix, iy = np.nonzero(st == s)
        polys = [[(a * SEL, b * SEL, 0), ((a + 1) * SEL, b * SEL, 0), ((a + 1) * SEL, (b + 1) * SEL, 0), (a * SEL, (b + 1) * SEL, 0)]
                 for a, b in zip(ix, iy)]
        if polys:
            ax.add_collection3d(Poly3DCollection(polys, facecolor=col, edgecolor="none", alpha=1.0, zorder=0))
    m, c, _ = awan
    dalam = (m[:, 0] >= TAMPIL[0]) & (m[:, 0] <= TAMPIL[1]) & (m[:, 1] >= TAMPIL[2]) & (m[:, 1] <= TAMPIL[3]) & (m[:, 2] <= TAMPIL[4])
    m, c = m[dalam], c[dalam]
    k = np.linspace(0, len(m) - 1, min(len(m), 12000)).astype(int)
    ax.scatter(m[k, 0], m[k, 1], m[k, 2], s=0.4, c=c[k] / 255, depthshade=False, alpha=0.6)
    for o in bj["benda"]:
        s = np.array(o["kotak_sudut"])
        if not (TAMPIL[0] <= o["x"] <= TAMPIL[1] and TAMPIL[2] <= o["y"] <= TAMPIL[3]):
            continue                                   # PNG saja: matplotlib 3.5 tidak memotong; benda ini tetap ada di HTML
        z0, z1, _ = batas_z(o)
        bot = [(p[0], p[1], z0) for p in s]; top = [(p[0], p[1], z1) for p in s]
        faces = [bot, top] + [[bot[a], bot[(a + 1) % 4], top[(a + 1) % 4], top[a]] for a in range(4)]
        col = WARNA.get(o["kelas"], "#000")
        ax.add_collection3d(Poly3DCollection(faces, facecolor=col, alpha=0.45 if o["statis"] else 0.18, edgecolor="none"))
        segs = [[bot[a], bot[(a + 1) % 4]] for a in range(4)] + [[top[a], top[(a + 1) % 4]] for a in range(4)] + [[bot[a], top[a]] for a in range(4)]
        ax.add_collection3d(Line3DCollection(segs, colors=col, linewidths=1.3, linestyles="solid" if o["statis"] else "dashed"))
        ax.text(o["kotak_pusat"][0], o["kotak_pusat"][1], z1 + 0.06, o["kelas"], fontsize=6, ha="center", zorder=10)
    ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], [0] * 5, color="#1f4e9c", lw=1.2)
    t, d = np.array(info["kamera_t"]), np.array(info["kamera_arah"])
    ax.scatter([t[0]], [t[1]], [t[2]], color="#c00000", s=30)
    e = t + 0.8 * d
    ax.plot([t[0], e[0]], [t[1], e[1]], [t[2], e[2]], color="#c00000", lw=2)
    ax.text(t[0], t[1], t[2] + 0.12, "kamera", color="#c00000", fontsize=6)
    ax.set_xlim(-1.0, 5.7); ax.set_ylim(3.9, -0.3); ax.set_zlim(0, 2.5)
    try:
        ax.set_box_aspect((6.7, 4.2, 2.5))
    except Exception:
        pass
    ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("y (m)", fontsize=7); ax.set_zlabel("z (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    el, az, proj = sudut
    ax.view_init(elev=el, azim=az)
    ax.set_proj_type(proj)
    ax.set_title(judul, fontsize=9)


SUDUT = {"miring": (28, -125, "persp"), "depan": (0, 180, "ortho"), "atas": (90, -90, "ortho")}


def legenda(fig, kelas):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc=WARNA_OKU["kosong"], ec="#999", label="lantai: kosong"), Patch(fc=WARNA_OKU["terisi"], label="lantai: terisi"),
         Patch(fc=WARNA_OKU["belum_diketahui"], label="lantai: belum diketahui")]
    h += [Patch(fc=WARNA.get(k, "#000"), alpha=0.6, label=k) for k in kelas]
    h += [Line2D([], [], color="k", label="statis (garis penuh)"), Line2D([], [], color="k", ls="--", label="dinamis (putus-putus)"),
          Line2D([], [], marker="o", color="#c00000", label="kamera + arah pandang"),
          Line2D([], [], marker=".", color="#969696", ls="", label="awan titik terisi (bukan benda)")]
    fig.legend(handles=h, loc="center right", fontsize=7, frameon=False)


def png_sesi(sesi, bj, st, info, awan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    for nm, sd in SUDUT.items():
        fig = plt.figure(figsize=(9, 6.2), dpi=P["png"]["dpi"])
        ax = fig.add_axes([0.0, 0.0, 0.8, 0.95], projection="3d")
        gambar_ax(ax, bj, st, info, awan, sd, f"Peta v2 3D - {sesi} ({SESI[sesi]}) - tampak {nm}")
        legenda(fig, sorted({o["kelas"] for o in bj["benda"]}))
        p = OUT / sesi / f"peta3d_{sesi}_{nm}.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig); out.append(p)
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data, ring, cek = {}, [], []
    ac_rows = {r["sesi"] + "|" + r["benda"]: r for r in json.load(open(V2 / "ringkasan_v2.json"))["per_acuan"]}
    for sesi in SESI:
        sd = V2 / sesi
        (OUT / sesi).mkdir(parents=True, exist_ok=True)
        bj = json.load(open(sd / "benda_v2.json"))
        st = np.load(sd / "okupansi_keadaan.npy")
        info = json.load(open(sd / "info.json"))
        xyz, rgb = baca_ply(sd / "awan_titik_v2.ply")
        m, c, n_vox = kurangi(xyz, rgb)
        awan = (m, c, n_vox)
        data[sesi] = (bj, st, info, awan)
        ph = html_sesi(sesi, bj, st, info, awan)
        png_sesi(sesi, bj, st, info, awan)
        ring.append(dict(sesi=sesi, titik_ply_sebelum=len(xyz), titik_benda_sebelum=int((rgb != np.array(ABU)).any(1).sum()),
                         titik_setelah_voxel=n_vox, titik_di_html=len(m), voxel_m=VOX, maks=MAKS,
                         ukuran_html_mb=round(ph.stat().st_size / 1e6, 2)))
        # pemeriksaan tinggi
        ac, _ = v1.acuan(sesi)
        alas = {a["nama"]: a["z"] for a in ac}
        cocok = {o.get("status", "")[len("cocok acuan "):]: o for o in bj["benda"] if o.get("status", "").startswith("cocok acuan ")}
        for o in bj["benda"]:
            z0, z1, tipis = batas_z(o)
            nama = next((n for n, oo in cocok.items() if oo is o), "")
            catatan = []
            if not o["statis"] and o["tinggi_p95"] - o["dasar_p5"] > 0.50:
                catatan.append("TIDAK WAJAR: rentang z > 0,50 m (titik latar ikut?)")
            if o["tinggi_p95"] < 0.02 or o["dasar_p5"] < -0.03:
                catatan.append("TIDAK WAJAR: titik setinggi/di bawah lantai (titik lantai atau bias kalibrasi?)")
            sel_alas = None
            if nama:
                sel_alas = o["dasar_p5"] - alas[nama]
                if abs(sel_alas) > 0.10:
                    catatan.append("dasar tidak cocok tinggi alas (> 0,10 m)")
            if tipis:
                catatan.append("kotak digambar setebal minimum 0,02 m")
            cek.append(dict(sesi=sesi, kelas=o["kelas"], jenis="statis" if o["statis"] else "dinamis", acuan=nama or "-",
                            x=round(o["x"], 3), y=round(o["y"], 3), dasar_p5=round(o["dasar_p5"], 3), tinggi_p95=round(o["tinggi_p95"], 3),
                            rentang_z=round(o["tinggi_p95"] - o["dasar_p5"], 3), kotak_z0=round(z0, 3), kotak_z1=round(z1, 3),
                            tinggi_alas_acuan=alas.get(nama, "") if nama else "", selisih_dasar_alas=round(sel_alas, 3) if sel_alas is not None else "",
                            tinggi_asli_benda="[isi]", catatan="; ".join(catatan)))
        print(sesi, ring[-1])
    # gabungan terang vs redup
    fig = plt.figure(figsize=(14, 10), dpi=P["png"]["dpi"])
    for r, s in enumerate(["L11", "L12"]):
        for cI, cah in enumerate(["terang", "redup"]):
            ses = f"{s}_{cah}"
            ax = fig.add_subplot(2, 2, 2 * r + cI + 1, projection="3d")
            gambar_ax(ax, *data[ses], SUDUT["miring"], f"{ses}")
    legenda(fig, sorted({o["kelas"] for s in data for o in data[s][0]["benda"]}))
    fig.suptitle("Peta v2 3D - terang (kiri) vs redup (kanan), tampak miring - hasil belum final", fontsize=11)
    fig.subplots_adjust(left=0.0, right=0.84, wspace=0.02, hspace=0.05)
    fig.savefig(OUT / "peta3d_gabungan_terang_redup.png", bbox_inches="tight"); plt.close(fig)
    for nm, rows in (("awan_titik_ringkasan.csv", ring), ("pemeriksaan_tinggi.csv", cek)):
        with open(OUT / nm, "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(dict(awan=ring, pemeriksaan_tinggi=cek), open(OUT / "ringkasan_3d.json", "w"), indent=1)


if __name__ == "__main__":
    main()
