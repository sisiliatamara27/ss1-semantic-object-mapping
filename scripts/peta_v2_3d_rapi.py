#!/usr/bin/env python3
"""Gambar 3D v2 versi rapi (label tidak bertumpuk, sumbu bersih, dengan/tanpa awan titik) + pemeriksaan isi 2a-2c.
Hanya membaca keluaran v2/3d; menulis ke hasil/peta_semantik_v2_20261120/3d/rapi/. File lama tidak diubah.

  source ~/ta/venv_gpu/bin/activate && python scripts/peta_v2_3d_rapi.py
"""
import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peta_v2_3d as G  # noqa: E402  (baca_ply, batas_z, WARNA, WARNA_OKU, SEL, LX, LY, SESI, TAMPIL, legenda)
import peta_v2_analisis as AN  # noqa: E402  (baca, klaster)
import peta_analisis as v1  # noqa: E402

TA = Path(__file__).resolve().parent.parent
V2 = TA / "hasil" / "peta_semantik_v2_20261120"
OUT = V2 / "3d" / "rapi"
VOX_B, VOX_A, MAKS_B = 0.05, 0.15, 12000
ABU = (150, 150, 150)
SUDUT = {"miring": (28, -125, "persp"), "depan": (0, 180, "ortho"), "atas": (90, -90, "ortho")}
FS = 9
GESER = [(0, 12), (0, 28), (34, 18), (-34, 18), (48, 0), (-48, 0), (0, -20), (0, 46), (60, 34), (-60, 34), (70, 0), (-70, 0),
         (0, 64), (0, -40), (80, 50), (-80, 50), (0, 82)]


def voxel(xyz, rgb, v):
    if not len(xyz):
        return xyz, rgb
    key = np.concatenate([np.floor(xyz / v).astype(np.int64), rgb], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel(); cnt = np.bincount(inv)
    m = np.stack([np.bincount(inv, xyz[:, k]) / cnt for k in range(3)], 1)
    return m, u[:, 3:6]


def siapkan_awan(sd):
    xyz, rgb = G.baca_ply(sd / "awan_titik_v2.ply")
    abu = (rgb == np.array(ABU)).all(1)
    mb, cb = voxel(xyz[~abu], rgb[~abu], VOX_B)
    ma, ca = voxel(xyz[abu], rgb[abu], VOX_A)
    return dict(benda=(mb, cb), abu=(ma, ca), n_abu_ply=int(abu.sum()), n_benda_ply=int((~abu).sum()))


def dalam_tampil(m):
    T = G.TAMPIL
    return (m[:, 0] >= T[0]) & (m[:, 0] <= T[1]) & (m[:, 1] >= T[2]) & (m[:, 1] <= T[3]) & (m[:, 2] <= T[4])


def gambar_ax(ax, fig, bj, st, info, awan, sudut, judul, titik, acuan=None, tegas=False):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    from mpl_toolkits.mplot3d import proj3d
    SEL = G.SEL
    for s, col in ((1, G.WARNA_OKU["kosong"]), (2, G.WARNA_OKU["terisi"]), (0, G.WARNA_OKU["belum_diketahui"])):
        ix, iy = np.nonzero(st == s)
        polys = [[(a * SEL, b * SEL, 0), ((a + 1) * SEL, b * SEL, 0), ((a + 1) * SEL, (b + 1) * SEL, 0), (a * SEL, (b + 1) * SEL, 0)]
                 for a, b in zip(ix, iy)]
        if polys:
            ax.add_collection3d(Poly3DCollection(polys, facecolor=col, edgecolor="none", alpha=1.0))
    if titik:
        ma, ca = awan["abu"]; k = dalam_tampil(ma)
        ax.scatter(ma[k, 0], ma[k, 1], ma[k, 2], s=1.2, c="#9a9a9a", depthshade=False, alpha=0.35)
        mb, cb = awan["benda"]; k = np.nonzero(dalam_tampil(mb))[0]
        k = k[np.linspace(0, len(k) - 1, min(len(k), MAKS_B)).astype(int)] if len(k) else k
        ax.scatter(mb[k, 0], mb[k, 1], mb[k, 2], s=0.6, c=cb[k] / 255, depthshade=False, alpha=0.7)
    benda = [o for o in bj["benda"] if G.TAMPIL[0] <= o["x"] <= G.TAMPIL[1] and G.TAMPIL[2] <= o["y"] <= G.TAMPIL[3]]
    lw_din = 3.0 if tegas else 1.4
    for o in benda:
        z0, z1, _ = G.batas_z(o)
        s = np.array(o["kotak_sudut"])
        bot = [(p[0], p[1], z0) for p in s]; top = [(p[0], p[1], z1) for p in s]
        faces = [bot, top] + [[bot[a], bot[(a + 1) % 4], top[(a + 1) % 4], top[a]] for a in range(4)]
        col = G.WARNA.get(o["kelas"], "#000")
        a_din, lw_din = (0.6, 3.0) if tegas else (0.2, 1.4)      # tegas: hanya benda dinamis, warna kelas sama
        ax.add_collection3d(Poly3DCollection(faces, facecolor=col, alpha=0.45 if o["statis"] else a_din, edgecolor="none"))
        segs = [[bot[a], bot[(a + 1) % 4]] for a in range(4)] + [[top[a], top[(a + 1) % 4]] for a in range(4)] + [[bot[a], top[a]] for a in range(4)]
        ax.add_collection3d(Line3DCollection(segs, colors=col, linewidths=1.4 if o["statis"] else lw_din,
                                             linestyles="solid" if o["statis"] else "dashed"))
    ax.plot([0, G.LX, G.LX, 0, 0], [0, 0, G.LY, G.LY, 0], [0] * 5, color="#1f4e9c", lw=1.2)
    t, d = np.array(info["kamera_t"]), np.array(info["kamera_arah"])
    ax.scatter([t[0]], [t[1]], [t[2]], color="#c00000", s=30)
    e = t + 0.8 * d
    ax.plot([t[0], e[0]], [t[1], e[1]], [t[2], e[2]], color="#c00000", lw=2)
    if acuan:
        for a in acuan:
            ax.scatter([a["x"]], [a["y"]], [0.01], marker="x", color="#d000d0", s=70, linewidths=2.2, depthshade=False)
    ax.set_xlim(-1.0, 5.7); ax.set_ylim(3.9, -0.3); ax.set_zlim(0, 2.5)
    ax.set_box_aspect((6.7, 4.2, 2.5))
    el, az, proj = sudut
    ax.view_init(elev=el, azim=az); ax.set_proj_type(proj)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8); ax.set_zlabel("z (m)", fontsize=8)
    if sudut == SUDUT["depan"]:
        ax.set_xticks([]); ax.set_xlabel("")
        ax.set_ylabel("y (m)", fontsize=8, labelpad=8)
    if sudut == SUDUT["atas"]:
        ax.set_zticks([]); ax.set_zlabel("")
    ax.set_title(judul, fontsize=10)
    # ---- label: tempatkan di layar tanpa saling menimpa ----
    fig.canvas.draw()
    M = ax.get_proj()
    if tegas:   # kotak dinamis digambar ulang di atas lantai (lapisan figure, koordinat proyeksi yang sama); warna kelas sama
        from matplotlib.lines import Line2D
        from matplotlib.patches import Polygon as P2
        for o in benda:
            if o["statis"]:
                continue
            z0, z1, _ = G.batas_z(o)
            col = G.WARNA.get(o["kelas"], "#000")
            sq = np.array(o["kotak_sudut"])
            pb = [proj3d.proj_transform(p[0], p[1], z0, M)[:2] for p in sq]
            pt = [proj3d.proj_transform(p[0], p[1], z1, M)[:2] for p in sq]
            fig.add_artist(P2(pt, closed=True, fc=col, alpha=0.6, ec="none", transform=ax.transData))
            for a in range(4):
                b = (a + 1) % 4
                for q0, q1 in ((pb[a], pb[b]), (pt[a], pt[b]), (pb[a], pt[a])):
                    fig.add_artist(Line2D([q0[0], q1[0]], [q0[1], q1[1]], color=col, lw=lw_din, ls="--", transform=ax.transData))
    scale = fig.dpi / 72.0
    # batas label = kotak layar dari 8 sudut kubus data (bukan seluruh area sumbu, supaya tidak menimpa tulisan sumbu)
    sud = np.array([ax.transData.transform(proj3d.proj_transform(x, y, z, M)[:2])
                    for x in (-1.0, 5.7) for y in (-0.3, 3.9) for z in (0, 2.5)])
    from matplotlib.transforms import Bbox
    ab = Bbox([[sud[:, 0].min(), sud[:, 1].min()], [sud[:, 0].max(), sud[:, 1].max()]])

    def layar(x, y, z):
        x2, y2, _ = proj3d.proj_transform(x, y, z, M)
        return (x2, y2), ax.transData.transform((x2, y2))

    item = []
    for o in benda:
        z0, z1, _ = G.batas_z(o)
        p2, pd = layar(o["kotak_pusat"][0], o["kotak_pusat"][1], z1)
        item.append(dict(teks=o["kelas"], p2=p2, pd=pd, col=G.WARNA.get(o["kelas"], "#000"),
                         urut=(0 if o["statis"] else 1, -o["kotak_panjang"] * o["kotak_lebar"])))
    item.append(dict(teks="kamera", p2=layar(*t)[0], pd=layar(*t)[1], col="#c00000", urut=(-1, 0)))
    if acuan:
        for a in acuan:
            p2, pd = layar(a["x"], a["y"], 0.01)
            item.append(dict(teks=f"acuan {a['nama']}", p2=p2, pd=pd, col="#a000a0", urut=(2, 0)))
    titik_lain = [it["pd"] for it in item]
    kotak_terpakai = []
    for it in sorted(item, key=lambda it: it["urut"]):
        w = (len(it["teks"]) * FS * 0.6 + 6) * scale; h = (FS * 1.45 + 4) * scale
        pilih = None
        for dx, dy in GESER:
            cx, cy = it["pd"][0] + dx * scale, it["pd"][1] + dy * scale
            bx = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            if bx[0] < ab.x0 or bx[2] > ab.x1 or bx[1] < ab.y0 or bx[3] > ab.y1:
                continue
            if any(not (bx[2] < k[0] or bx[0] > k[2] or bx[3] < k[1] or bx[1] > k[3]) for k in kotak_terpakai):
                continue
            if any(bx[0] <= p[0] <= bx[2] and bx[1] <= p[1] <= bx[3] for p in titik_lain if p is not it["pd"]):
                continue
            pilih = (dx, dy, bx); break
        if pilih is None:      # tahap 2: abaikan aturan titik benda lain, tetap tanpa menimpa label lain
            for dx, dy in GESER:
                cx, cy = it["pd"][0] + dx * scale, it["pd"][1] + dy * scale
                bx = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if bx[0] < ab.x0 or bx[2] > ab.x1 or bx[1] < ab.y0 or bx[3] > ab.y1:
                    continue
                if any(not (bx[2] < k[0] or bx[0] > k[2] or bx[3] < k[1] or bx[1] > k[3]) for k in kotak_terpakai):
                    continue
                pilih = (dx, dy, bx); break
        if pilih is None:
            dx, dy = GESER[0]; cx, cy = it["pd"][0], it["pd"][1] + dy * scale
            pilih = (dx, dy, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        dx, dy, bx = pilih
        kotak_terpakai.append(bx)
        jauh = (dx, dy) != GESER[0]
        from matplotlib.text import Annotation
        # digambar di tingkat FIGURE (selalu di atas permukaan 3D); koordinat piksel figure dari proyeksi di atas
        fig.add_artist(Annotation(it["teks"], xy=tuple(it["p2"]), xycoords=ax.transData, xytext=(dx, dy), textcoords="offset points",
                                  ha="center", va="center", fontsize=FS,
                                  color="#111" if it["col"] not in ("#c00000", "#a000a0") else it["col"],
                                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=it["col"], lw=0.8, alpha=0.8),
                                  arrowprops=dict(arrowstyle="-", color=it["col"], lw=0.8) if jauh else None, annotation_clip=False))


def legenda(fig, kelas, titik, acuan):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc=G.WARNA_OKU["kosong"], ec="#999", label="lantai: kosong"), Patch(fc=G.WARNA_OKU["terisi"], label="lantai: terisi"),
         Patch(fc=G.WARNA_OKU["belum_diketahui"], label="lantai: belum diketahui")]
    h += [Patch(fc=G.WARNA.get(k, "#000"), alpha=0.6, label=k) for k in kelas]
    h += [Line2D([], [], color="k", label="statis (garis penuh)"), Line2D([], [], color="k", ls="--", label="dinamis (putus-putus)"),
          Line2D([], [], marker="o", color="#c00000", label="kamera + arah pandang")]
    if titik:
        h += [Line2D([], [], marker=".", color="#9a9a9a", ls="", label=f"titik terisi, voxel {int(VOX_A * 100)} cm"),
              Line2D([], [], marker=".", color="#555", ls="", label=f"titik benda (warna kelas), voxel {int(VOX_B * 100)} cm")]
    if acuan:
        h.append(Line2D([], [], marker="x", color="#d000d0", ls="", ms=8, mew=2, label="ukuran manual (acuan)"))
    fig.legend(handles=h, loc="center right", fontsize=8, frameon=False)


def sel_luar_kotak(sesi, bj, st):
    mask = np.zeros((int(round(G.LY / G.SEL)), int(round(G.LX / G.SEL))), np.uint8)  # (72, 108), baris = y
    for o in bj["benda"]:
        s = np.array(o["kotak_sudut"]) / G.SEL - 0.5          # koordinat pusat sel
        cv2.fillPoly(mask, [np.round(s).astype(np.int32)], 1)
    ter = (st == 2).T
    luar = ter & (mask == 0)
    # rincian deskriptif (ditambahkan setelah melihat gambar; tidak mengubah hitungan): jarak ke kotak terdekat dan tepi ruang
    dist = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 3) * G.SEL
    iy, ix = np.nonzero(luar)
    rows = []
    for a, b in zip(ix, iy):
        x, y = (a + 0.5) * G.SEL, (b + 0.5) * G.SEL
        d = float(dist[b, a])
        kat = ("menempel kotak (<= 0,15 m)" if d <= 0.15 else
               "tepi ruang (<= 0,15 m dari batas)" if min(x, y, G.LX - x, G.LY - y) <= 0.15 else "terpisah")
        rows.append(dict(sesi=sesi, ix=int(a), iy=int(b), x_pusat=round(x, 3), y_pusat=round(y, 3), jarak_ke_kotak_m=round(d, 3), kategori=kat))
    return rows, int(ter.sum()), int(luar.sum()), luar


def gabungan_tegas():
    """Gabungan terang vs redup tanpa titik, kotak dinamis lebih tegas (isi alfa 0,6, garis 3,0). File baru, yang lama tidak ditimpa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {}
    for s in ("L11_terang", "L11_redup", "L12_terang", "L12_redup"):
        sd = V2 / s
        data[s] = (json.load(open(sd / "benda_v2.json")), np.load(sd / "okupansi_keadaan.npy"), json.load(open(sd / "info.json")), None)
    fig = plt.figure(figsize=(16, 11), dpi=220)
    for r, s in enumerate(["L11", "L12"]):
        for c, cah in enumerate(["terang", "redup"]):
            ses = f"{s}_{cah}"
            ax = fig.add_axes([0.0 + 0.41 * c, 0.5 - 0.47 * r, 0.42, 0.45], projection="3d")
            gambar_ax(ax, fig, *data[ses], SUDUT["miring"], ses, False, tegas=True)
    legenda(fig, sorted({o["kelas"] for s in data for o in data[s][0]["benda"]}), False, None)
    fig.suptitle("Peta v2 3D - terang (kiri) vs redup (kanan), tampak miring, benda dinamis ditegaskan - hasil belum final", fontsize=12, y=1.03)
    fig.savefig(OUT / "peta3d_gabungan_terang_redup_tanpa_titik_tegas.png", bbox_inches="tight"); plt.close(fig)


def main():
    if "--hanya-tegas" in sys.argv:
        return gabungan_tegas()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {}
    ring_awan, sel_rows, sel_ring = [], [], []
    for sesi in G.SESI:
        sd = V2 / sesi
        (OUT / sesi).mkdir(parents=True, exist_ok=True)
        bj = json.load(open(sd / "benda_v2.json")); st = np.load(sd / "okupansi_keadaan.npy"); info = json.load(open(sd / "info.json"))
        aw = siapkan_awan(sd)
        acuan = v1.acuan(sesi)[0] if sesi == "S04" else None
        data[sesi] = (bj, st, info, aw)
        ring_awan.append(dict(sesi=sesi, titik_terisi_ply=aw["n_abu_ply"], titik_terisi_voxel_15cm=len(aw["abu"][0]),
                              titik_benda_ply=aw["n_benda_ply"], titik_benda_voxel_5cm=len(aw["benda"][0]), maks_titik_benda_png=MAKS_B))
        kelas = sorted({o["kelas"] for o in bj["benda"]})
        for titik in (True, False):
            versi = "dengan_titik" if titik else "tanpa_titik"
            for nm, sdut in SUDUT.items():
                fig = plt.figure(figsize=(10, 6.6), dpi=220)
                ax = fig.add_axes([0.0, 0.0, 0.8, 0.95], projection="3d")
                ac = acuan if (nm == "atas" and acuan) else None
                gambar_ax(ax, fig, bj, st, info, aw, sdut, f"Peta v2 3D - {sesi} ({G.SESI[sesi]}) - tampak {nm}", titik, ac)
                legenda(fig, kelas, titik, ac)
                fig.savefig(OUT / sesi / f"peta3d_{sesi}_{nm}_{versi}.png", bbox_inches="tight"); plt.close(fig)
        rows, n_ter, n_luar, luar = sel_luar_kotak(sesi, bj, st)
        sel_rows += rows
        kk = lambda k: sum(r["kategori"] == k for r in rows)
        sel_ring.append(dict(sesi=sesi, sel_terisi=n_ter, sel_terisi_luar_kotak=n_luar, persen=round(100 * n_luar / max(1, n_ter), 1),
                             menempel_kotak=kk("menempel kotak (<= 0,15 m)"), tepi_ruang=kk("tepi ruang (<= 0,15 m dari batas)"),
                             terpisah=kk("terpisah"), persen_terpisah_dari_terisi=round(100 * kk("terpisah") / max(1, n_ter), 1)))
        # gambar sel luar kotak (2D)
        fig, ax = plt.subplots(figsize=(9, 6.4), dpi=160)
        img = np.ones((st.shape[1], st.shape[0], 3))
        img[(st == 2).T] = (0.55, 0.55, 0.55); img[luar] = (0.85, 0.05, 0.05)
        ax.imshow(img, extent=[0, G.LX, G.LY, 0], interpolation="nearest")
        for o in bj["benda"]:
            s = np.array(o["kotak_sudut"] + [o["kotak_sudut"][0]])
            ax.plot(s[:, 0], s[:, 1], color=G.WARNA.get(o["kelas"], "#000"), lw=1.2, ls="-" if o["statis"] else "--")
        ax.plot([0, G.LX, G.LX, 0, 0], [0, 0, G.LY, G.LY, 0], color="#1f4e9c", lw=1)
        ax.set_xlim(-0.1, G.LX + 0.1); ax.set_ylim(G.LY + 0.1, -0.1); ax.set_aspect("equal")
        ax.set_xlabel("x (m) dari O = K1"); ax.set_ylabel("y (m)")
        ax.set_title(f"{sesi}: sel terisi di luar kotak benda (merah) = {n_luar} dari {n_ter} ({100 * n_luar / max(1, n_ter):.1f}%)".replace(".", ","),
                     fontsize=9)
        fig.savefig(OUT / sesi / f"sel_terisi_luar_kotak_{sesi}.png", bbox_inches="tight"); plt.close(fig)
        print(sesi, sel_ring[-1])
    # gabungan
    for titik in (True, False):
        versi = "dengan_titik" if titik else "tanpa_titik"
        fig = plt.figure(figsize=(16, 11), dpi=220)
        for r, s in enumerate(["L11", "L12"]):
            for c, cah in enumerate(["terang", "redup"]):
                ses = f"{s}_{cah}"
                ax = fig.add_axes([0.0 + 0.41 * c, 0.5 - 0.47 * r, 0.42, 0.45], projection="3d")
                gambar_ax(ax, fig, *data[ses], SUDUT["miring"], ses, titik)
        legenda(fig, sorted({o["kelas"] for s in data for o in data[s][0]["benda"]}), titik, None)
        fig.suptitle("Peta v2 3D - terang (kiri) vs redup (kanan), tampak miring - hasil belum final", fontsize=12, y=1.03)
        fig.savefig(OUT / f"peta3d_gabungan_terang_redup_{versi}.png", bbox_inches="tight"); plt.close(fig)
    # ---- pemeriksaan 2a, 2b ----
    sd = V2 / "S04"
    bj = json.load(open(sd / "benda_v2.json"))
    det, _, _, _ = AN.baca(sd)
    T = [o for o in bj["benda"] if o["kelas"] == "table"]
    pas = [dict(a=i, b=j, jarak_xy=math.hypot(T[i]["x"] - T[j]["x"], T[i]["y"] - T[j]["y"])) for i, j in itertools.combinations(range(len(T)), 2)]
    dobel = []
    for c in AN.klaster(det):
        if c["kelas"] != "table":
            continue
        byf = defaultdict(list)
        for r in c["obs"]:
            byf[r["frame"]].append(r)
        multi = [v for v in byf.values() if len(v) > 1]
        if multi:
            ds = [math.hypot(v[0]["x"] - v[1]["x"], v[0]["y"] - v[1]["y"]) for v in multi]
            dobel.append(dict(x=c["sx"] / c["n"], y=c["sy"] / c["n"], deteksi=c["n"], frame_berbeda=len(byf), frame_dua_deteksi=len(multi),
                              jarak_se_frame_median=float(np.median(ds)), jarak_se_frame_min=float(min(ds)), jarak_se_frame_maks=float(max(ds)),
                              conf_median_deteksi_1=float(np.median([max(v, key=lambda r: r["confidence"])["confidence"] for v in multi])),
                              conf_median_deteksi_2=float(np.median([min(v, key=lambda r: r["confidence"])["confidence"] for v in multi]))))
    ac = {a["nama"]: a for a in v1.acuan("S04")[0]}
    bw = [o for o in bj["benda"] if o["kelas"] == "bowl"]
    bwd = [r for r in det if r["kelas"] == "bowl"]
    pl = [r for r in det if r["kelas"] == "plate"]
    cek = dict(
        a_table=[dict(x=o["x"], y=o["y"], z=o["z"], pengamatan=o["jumlah_pengamatan"], deteksi=o["jumlah_deteksi"],
                      panjang=o["kotak_panjang"], lebar=o["kotak_lebar"], di_dalam_ruang=0 <= o["x"] <= 5.4 and 0 <= o["y"] <= 3.6) for o in T],
        a_jarak_antar_table=pas, a_jarak_min=min(p["jarak_xy"] for p in pas), a_ambang_gabung=0.30, a_satu_instance_dua_deteksi=dobel,
        b_bowl=[dict(x=o["x"], y=o["y"], pengamatan=o["jumlah_pengamatan"], conf_rata=o["conf_rata"],
                     jarak_ke_acuan_piring=math.hypot(o["x"] - ac["piring"]["x"], o["y"] - ac["piring"]["y"])) for o in bw],
        b_acuan_piring=[ac["piring"]["x"], ac["piring"]["y"]],
        b_conf_bowl_deteksi=dict(n=len(bwd), rata=float(np.mean([r["confidence"] for r in bwd])), median=float(np.median([r["confidence"] for r in bwd])),
                                 min=float(min(r["confidence"] for r in bwd)), maks=float(max(r["confidence"] for r in bwd))),
        b_deteksi_plate_S04=len(pl),
        b_conf_plate_pada_kotak_bowl="[isi] - deteksi.csv hanya menyimpan kelas teratas per kotak; skor kelas plate untuk kotak yang sama tidak disimpan",
        c_sel=sel_ring, awan=ring_awan)
    json.dump(cek, open(OUT / "pemeriksaan_isi.json", "w"), indent=1, default=float)
    for nm, rows in (("sel_terisi_luar_kotak.csv", sel_rows), ("sel_terisi_luar_kotak_ringkasan.csv", sel_ring), ("awan_titik_rapi.csv", ring_awan)):
        with open(OUT / nm, "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: v for k, v in cek.items() if k.startswith(("a_jarak_min", "a_satu", "b_"))}, indent=1, default=float))


if __name__ == "__main__":
    main()
