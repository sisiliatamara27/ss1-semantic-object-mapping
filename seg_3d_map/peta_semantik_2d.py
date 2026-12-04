#!/usr/bin/env python3
"""Peta semantik 2D (objek = persegi panjang berwarna di atas peta hunian bersih). MODEL BANTU, PENDAHULUAN.

  python peta_semantik_2d.py --dir ~/ta/hasil/peta_3d_20261118

Masukan (tidak diubah): statis/peta_statis.ply, statis/hunian_statis.npy, gabungan/peta_gabungan_<sesi>.ply
(titik dinamis = baris setelah titik statis), deteksi_ringkas.csv. Tidak membaca SVO.
Keluaran: <dir>/semantik/ (hunian_bersih.npy/.png, objek_semantik.csv, semantic_2d_<sesi>.png, semantic_2d.html).
Hanya titik HASIL DETEKSI (label kelas / latar-meja) yang digambar; posisi ukur manual tidak dipakai.
"""
import argparse, csv, json, os, warnings
import numpy as np, cv2

warnings.filterwarnings("ignore")
KET = "model bantu, pendahuluan"
VOX = 0.02; SEL = 0.05; GX, GY = 108, 72
BX, BY = 5.4, 3.6
MARGIN = 0.4                       # tepi luar ruangan yang digambar (abu tua, tidak ada data: peta 3D dipotong ke ruangan)
LABEL = ["latar", "latar-meja", "kasur", "rak_piring", "galon", "boneka", "taperwer", "piring", "orang", "berubah"]
# --- parameter ---
TETANGGA_MIN = 4                   # sel terisi dihapus bila tetangga terisi (8-tetangga) < 4
KERNEL_TUTUP = 3                   # closing kernel 3 x 3 sel = 15 x 15 cm
DB_EPS = 0.05                      # DBSCAN 3D pada pusat voxel 2 cm: eps 5 cm
DB_MIN = 4                         # DBSCAN min_samples
MIN_VOXEL_OBJEK = 50               # klaster < 50 voxel dibuang (dicatat)
MIN_TAMPIL = 0.20                  # ukuran tampilan minimum 20 cm
ZLANTAI_MAKS = 0.06                # titik latar z < 6 cm dipakai untuk menaksir z lantai

# kelas aktif (urutan kelas_aktif.py) + kelas ke-21 "table" (cadangan) -> 21 warna tetap
KELAS21 = ["bed", "bolster", "book", "bowl", "comb", "cup", "dish_rack", "doll", "fork", "frying_pan", "hair_clip",
           "hanger", "knife", "pillow", "plate", "pot", "rice_ladle", "spoon", "tupperware", "water_gallon", "table"]
WARNA21 = ["#2a78d6", "#8c564b", "#17becf", "#bcbd22", "#9edae5", "#ff7f0e", "#eb6834", "#eda100", "#c5b0d5",
           "#7f3c8d", "#f7b6d2", "#11a579", "#3969ac", "#80ba5a", "#008300", "#e73f74", "#a5aa99", "#f2b701",
           "#e87ba4", "#1baf7a", "#6b4c2a"]
WARNA_KELAS = dict(zip(KELAS21, WARNA21))
WARNA_KELAS["person (COCO)"] = "#6250d6"
WARNA_KELAS["meja (belum berkelas)"] = "#7f95ad"          # abu-biru, garis putus-putus
KE_KELAS = {"kasur": "bed", "rak_piring": "dish_rack", "galon": "water_gallon", "boneka": "doll",
            "taperwer": "tupperware", "piring": "plate", "orang": "person (COCO)", "latar-meja": "meja (belum berkelas)"}
DINAMIS = {"boneka", "taperwer", "piring", "orang"}
SESI = ["S02b", "S03b", "S04"]
# catatan dari laporan.md (pemeriksaan visual 18 Nov) - dipasang bila median deteksi <= 0,3 m dari tepi kotak klaster
CATATAN = {("S02b", "kasur"): "salah deteksi: mask 'bed' menutupi meja kayu dan lantai; kasur hitam asli tidak terdeteksi",
           ("S03b", "taperwer"): "salah deteksi: meja putih tengah (ruang makan B)",
           ("S04", "taperwer"): "salah deteksi: meja putih tengah (ruang makan B)",
           ("S03b", "orang"): "orang asli (COCO)",
           ("S04", "orang"): "ini boneka (salah kelas COCO 'person')"}


def baca_ply(p):
    with open(p, "rb") as f:
        n = 0
        while True:
            l = f.readline().decode().strip()
            if l.startswith("element vertex"): n = int(l.split()[-1])
            if l == "end_header": break
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("l", "u1")])
        return np.frombuffer(f.read(), dt, count=n)


def bersihkan(h):
    h = h.astype(np.uint8)
    k = np.ones((3, 3), np.float32); k[1, 1] = 0
    tet = cv2.filter2D(h, -1, k, borderType=cv2.BORDER_CONSTANT)
    hapus = (h == 1) & (tet < TETANGGA_MIN)
    h1 = h.copy(); h1[hapus] = 0
    h2 = cv2.morphologyEx(h1, cv2.MORPH_CLOSE, np.ones((KERNEL_TUTUP, KERNEL_TUTUP), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return h2.astype(bool), int(hapus.sum()), int((h2.astype(bool) & ~h1.astype(bool)).sum())


def ringkas_det(path):
    D = {}
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in f if not r.startswith("#")]
    for r in csv.DictReader(rows):
        D[(r["sesi"], r["kelas"])] = r
    return D


def objek_dari_titik(P, label, sesi_det, lapisan, z_lantai, det, sesi_tampil):
    from sklearn.cluster import DBSCAN
    out, buang = [], []
    if len(P) == 0: return out, buang
    cl = DBSCAN(eps=DB_EPS, min_samples=DB_MIN).fit_predict(np.c_[P["x"], P["y"], P["z"]])
    for c in sorted(set(cl.tolist())):
        m = cl == c; n = int(m.sum())
        if c < 0 or n < MIN_VOXEL_OBJEK:
            buang.append(n); continue
        xy = np.c_[P["x"][m], P["y"][m]].astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
        w, h = w + VOX, h + VOX                     # pusat voxel -> tepi voxel
        sudut = cv2.boxPoints(((cx, cy), (w, h), ang)).tolist()
        wt, ht = max(w, MIN_TAMPIL), max(h, MIN_TAMPIL)
        sudut_t = cv2.boxPoints(((cx, cy), (wt, ht), ang)).tolist()
        zmax = float(P["z"][m].max()) + VOX / 2
        kelas = KE_KELAS[label]
        o = dict(sesi=sesi_tampil, lapisan=lapisan, label=label, kelas=kelas, warna=WARNA_KELAS[kelas],
                 dinamis=label in DINAMIS, x=round(float(cx), 3), y=round(float(cy), 3),
                 panjang=round(float(max(w, h)), 3), lebar=round(float(min(w, h)), 3),
                 tinggi=round(zmax - z_lantai, 3), z_maks=round(zmax, 3), n_voxel=n,
                 kecil=bool(w < MIN_TAMPIL or h < MIN_TAMPIL),
                 sudut=[[round(a, 4), round(b, 4)] for a, b in sudut],
                 sudut_tampil=[[round(a, 4), round(b, 4)] for a, b in sudut_t])
        # confidence & frame dari deteksi_ringkas (sesi sumber deteksi)
        if label == "latar-meja":
            bag = []
            for s in SESI:
                r = det.get((s, "meja (COCO)"))
                bag.append(f"{s} {r['frame_terdeteksi']}/{r['dari_frame']} (conf {r['conf_rata']})" if r else f"{s} 0/30")
            o["confidence"] = "-"; o["frame"] = "area meja = gabungan deteksi COCO: " + "; ".join(bag)
            o["catatan"] = "meja tidak termasuk kelas terlatih; ditandai dari COCO 'dining table'"
        else:
            r = det.get((sesi_det, label))
            o["confidence"] = r["conf_rata"] if r and r["conf_rata"] else "-"
            o["frame"] = f"{r['frame_terdeteksi']}/{r['dari_frame']} ({sesi_det})" if r else "-"
            cat = CATATAN.get((sesi_det, label), "")
            if cat and r and r["median_x_m"]:
                dd = -cv2.pointPolygonTest(np.array(sudut, np.float32), (float(r["median_x_m"]), float(r["median_y_m"])), True)
                cat = cat if dd <= 0.3 else f"klaster lain ({dd:.2f} m dari median deteksi), belum diperiksa"
            o["catatan"] = cat
        o["sesi_deteksi"] = sesi_det
        out.append(o)
    return out, buang


def gambar_png(path, hb, objek, sesi, judul_ext):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Patch, Rectangle
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(13, 11.5), dpi=150, facecolor="white")
    ax = fig.add_axes([0.06, 0.03, 0.56, 0.83])
    ax.set_facecolor("#5f5f5f")                                    # luar ruangan: abu tua
    rgb = np.empty((GX, GY, 3)); rgb[:] = (0.86, 0.86, 0.86); rgb[hb] = (0.17, 0.17, 0.17)
    ax.imshow(rgb, extent=[0, BY, BX, 0], interpolation="nearest", zorder=1)
    ax.add_patch(Rectangle((0, 0), BY, BX, fill=False, ec="black", lw=2, zorder=2))
    ax.plot([0, BY], [2.4, 2.4], color="#1f4e9a", lw=2, ls="--", zorder=3)
    ax.plot([1.8, 1.8], [2.4, BX], color="#1f4e9a", lw=2, ls="--", zorder=3)
    for tx, ty, s in [(0.6, 2.25, "Kamar"), (0.9, 5.25, "Dapur (A)"), (2.7, 5.25, "Ruang makan (B)")]:
        ax.text(tx, ty, s, ha="center", va="center", fontsize=15, weight="bold", color="#1f4e9a", zorder=9,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=2))
    urut = sorted(objek, key=lambda o: -o["panjang"] * o["lebar"])
    for o in urut:
        xy = [(b, a) for a, b in o["sudut_tampil"]]                    # (Y, X) di layar
        meja = o["label"] == "latar-meja"
        ls = (0, (2, 1.5)) if meja else ((0, (5, 2.5)) if o["dinamis"] else "-")
        ax.add_patch(Polygon(xy, closed=True, fc=o["warna"], alpha=0.55 if meja else 0.75, zorder=5))
        ax.add_patch(Polygon(xy, closed=True, fill=False, ec="#202020" if not meja else "#30465e", lw=3, ls=ls, zorder=6))
    taruh = []                                              # kotak label (y0, y1, x0, x1) dalam meter, hindari tumpang
    for o in urut:
        t = f"{o['kelas']}{' *' if o['kecil'] else ''}\n{o['tinggi'] * 100:.0f} cm" + ("  dinamis" if o["dinamis"] else "")
        lw = 0.062 * max(len(x) for x in t.split("\n")) / 2 + 0.05; lh = 0.17
        px = o["x"]
        for dx in [0, 0.36, -0.36, 0.72, -0.72, 1.08, -1.08]:
            if not any(abs(o["y"] - b[0]) < lw + b[2] and abs(o["x"] + dx - b[1]) < lh + b[3] for b in taruh):
                px = o["x"] + dx; break
        taruh.append((o["y"], px, lw, lh))
        if px != o["x"]:
            ax.plot([o["y"], o["y"]], [o["x"], px], color="black", lw=1.5, zorder=7)
        ax.text(o["y"], px, t, ha="center", va="center", fontsize=12, weight="bold", color="white", zorder=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="none", alpha=0.6))
    ax.set_xlim(-MARGIN, BY + MARGIN); ax.set_ylim(BX + MARGIN, -MARGIN); ax.set_aspect("equal")
    ax.set_xlabel("Y (m)", fontsize=13); ax.set_ylabel("X (m)", fontsize=13)
    ax.xaxis.set_label_position("top"); ax.xaxis.tick_top(); ax.tick_params(labelsize=11)
    ax.set_xticks(np.arange(0, BY + 0.01, 0.6)); ax.set_yticks(np.arange(0, BX + 0.01, 0.6))
    fig.suptitle(f"Peta semantik 2D {sesi} ({KET})", fontsize=18, weight="bold", x=0.06, ha="left", y=0.985)
    fig.text(0.06, 0.945, judul_ext, fontsize=11, color="#444")
    # legenda
    h = []
    for k in dict.fromkeys(o["kelas"] for o in urut):
        meja = k == "meja (belum berkelas)"
        h.append(Patch(fc=WARNA_KELAS[k], ec="#202020", lw=2, ls="--" if meja else "-", label=k))
    h += [Patch(fc="#2b2b2b", label="terisi (tembok/perabot)"), Patch(fc="#dbdbdb", ec="#999", label="bebas (dalam ruangan)"),
          Patch(fc="#5f5f5f", label="luar ruangan (tidak ada data)"),
          Line2D([], [], color="#202020", lw=3, ls="-", label="statis: garis penuh"),
          Line2D([], [], color="#202020", lw=3, ls=(0, (5, 2.5)), label="dinamis: garis putus-putus"),
          Line2D([], [], color="#1f4e9a", lw=2, ls="--", label="batas zona x=2,4; y=1,8")]
    lg = fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.645, 0.9), fontsize=12, frameon=True,
                    title="Legenda", title_fontsize=13)
    cat = ["Label: kelas, tinggi (cm).", "Objek < 20 cm: ukuran tampilan", "minimum 20 cm (tanda *).",
           "Hanya objek hasil deteksi.", "Benda tak terdeteksi tidak digambar."]
    kecil = [o for o in urut if o["kecil"]]
    if kecil: cat += ["", "* ukuran asli objek kecil:"] + [f"  {o['kelas']} {o['panjang']*100:.0f} x {o['lebar']*100:.0f} cm" for o in kecil]
    fig.text(0.65, 0.30, "\n".join(cat), fontsize=11.5, va="top", color="#222")
    fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.expanduser("~/ta/hasil/peta_3d_20261118"))
    a = ap.parse_args(); d = a.dir; out = os.path.join(d, "semantik"); os.makedirs(out, exist_ok=True)
    st = baca_ply(os.path.join(d, "statis", "peta_statis.ply"))
    dyn = {s: baca_ply(os.path.join(d, "gabungan", f"peta_gabungan_{s}.ply"))[len(st):] for s in ["S03b", "S04"]}
    det = ringkas_det(os.path.join(d, "deteksi_ringkas.csv"))
    lat = st[(st["l"] == 0) & (st["z"] < ZLANTAI_MAKS)]
    z_lantai = float(np.median(lat["z"])) - VOX / 2                    # tepi bawah voxel lantai
    # 1. hunian bersih
    h0 = np.load(os.path.join(d, "statis", "hunian_statis.npy"))
    hb, n_hapus, n_tutup = bersihkan(h0)
    np.save(os.path.join(out, "hunian_bersih.npy"), hb)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(7, 9.5), dpi=150); ax.set_facecolor("#5f5f5f")
    rgb = np.empty((GX, GY, 3)); rgb[:] = (0.86, 0.86, 0.86); rgb[hb] = (0.17, 0.17, 0.17)
    ax.imshow(rgb, extent=[0, BY, BX, 0], interpolation="nearest")
    ax.plot([0, BY], [2.4, 2.4], color="#1f4e9a", lw=1.5, ls="--"); ax.plot([1.8, 1.8], [2.4, BX], color="#1f4e9a", lw=1.5, ls="--")
    ax.set_xlim(-MARGIN, BY + MARGIN); ax.set_ylim(BX + MARGIN, -MARGIN); ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_xlabel("Y (m)"); ax.set_ylabel("X (m)")
    ax.set_title(f"Hunian statis S02b dibersihkan ({KET})\n{int(h0.sum())} -> {int(hb.sum())} sel terisi; "
                 f"hapus {n_hapus} (tetangga < {TETANGGA_MIN}), tutup {n_tutup} (closing {KERNEL_TUTUP}x{KERNEL_TUTUP})", fontsize=9)
    ax.legend(handles=[Patch(fc="#2b2b2b", label="terisi"), Patch(fc="#dbdbdb", label="bebas (dalam ruangan)"),
                       Patch(fc="#5f5f5f", label="luar ruangan")], loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
    fig.savefig(os.path.join(out, "hunian_bersih.png"), bbox_inches="tight"); plt.close(fig)
    # 2. objek
    stat_obj, buang = [], {}
    for lab in ["latar-meja", "kasur", "rak_piring", "galon"]:
        o, b = objek_dari_titik(st[st["l"] == LABEL.index(lab)], lab, "S02b", "statis", z_lantai, det, "semua")
        stat_obj += o; buang[("statis", lab)] = b
    dyn_obj = {"S02b": []}
    for s in ["S03b", "S04"]:
        dyn_obj[s] = []
        for lab in sorted(DINAMIS):
            o, b = objek_dari_titik(dyn[s][dyn[s]["l"] == LABEL.index(lab)], lab, s, "dinamis", z_lantai, det, s)
            dyn_obj[s] += o; buang[(s, lab)] = b
    for i, o in enumerate(stat_obj + sum(dyn_obj.values(), [])): o["id"] = i
    kol = ["id", "sesi", "lapisan", "label", "kelas", "dinamis", "x", "y", "panjang", "lebar", "tinggi", "z_maks", "n_voxel",
           "kecil", "confidence", "frame", "catatan"]
    with open(os.path.join(out, "objek_semantik.csv"), "w", newline="") as f:
        f.write(f"# {KET}; x,y = pusat min-area rectangle (m); panjang/lebar = sisi persegi (m, + 1 voxel); "
                f"tinggi = z maks - z lantai ({z_lantai:.3f} m); lapisan statis dari S02b berlaku untuk semua sesi\n")
        w = csv.writer(f); w.writerow(kol)
        for o in stat_obj + sum(dyn_obj.values(), []): w.writerow([o[k] for k in kol])
    # 3/5. PNG per sesi
    for s in SESI:
        ob = stat_obj + dyn_obj[s]
        ext = (f"Lapisan statis: S02b. Lapisan dinamis: {s if dyn_obj[s] else 'tidak ada voxel dinamis tersimpan'}. "
               f"Latar: hunian S02b dibersihkan (sel 5 cm). Kalibrasi kalibrasi_20261117.json.")
        gambar_png(os.path.join(out, f"semantic_2d_{s}.png"), hb, ob, s, ext)
    # 4. HTML
    data = dict(ket=KET, hunian=hb.astype(np.uint8).flatten().tolist(), gx=GX, gy=GY, sel=SEL, bx=BX, by=BY, margin=MARGIN,
                statis=stat_obj, dinamis=dyn_obj, min_tampil=MIN_TAMPIL)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "semantic_2d_template.html")).read()
    html = tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    open(os.path.join(out, "semantic_2d.html"), "w").write(html)
    # ringkasan
    rk = dict(z_lantai=round(z_lantai, 4), n_lantai=int(len(lat)), hunian_awal=int(h0.sum()), dihapus=n_hapus, ditutup=n_tutup,
              hunian_bersih=int(hb.sum()), buang={f"{k[0]}:{k[1]}": v for k, v in buang.items() if v},
              n_objek={"statis": len(stat_obj), **{s: len(v) for s, v in dyn_obj.items()}},
              html_byte=os.path.getsize(os.path.join(out, "semantic_2d.html")))
    json.dump(rk, open(os.path.join(out, "ringkasan_semantik.json"), "w"), indent=1)
    print(json.dumps(rk, indent=1))
    for o in stat_obj + sum(dyn_obj.values(), []):
        print(o["id"], o["sesi"], o["label"], o["x"], o["y"], o["panjang"], o["lebar"], o["tinggi"], o["n_voxel"], o["confidence"], o["frame"], o["catatan"])


if __name__ == "__main__":
    main()
