#!/usr/bin/env python3
"""Peta 3D dua lapis (statis dari S02b + dinamis S03b/S04), point cloud, peta hunian, viewer 3D.
MODEL BANTU, PENDAHULUAN (RM3). Bukan hasil resmi.

  python peta_3d.py --out ~/ta/hasil/peta_3d_20261118

- Frame SVO dibaca BERURUTAN dari frame 0 (tanpa seek).
- Depth NEURAL, XYZ kamera (sistem IMAGE, meter) -> global: g = R p + t.
- Deteksi: best.pt (model bantu, 20 kelas, conf >= 0,25). Orang dan meja: yolov8n-seg.pt (COCO person / dining table),
  karena best.pt tidak punya kelas itu. Meja tidak diberi kelas terlatih (label "latar-meja").
"""
import argparse, base64, csv, datetime, json, os, time
import numpy as np, cv2

KET = "model bantu, pendahuluan"
VOX = 0.02                              # voxel peta (m)
BX = (0.0, 5.4); BY = (0.0, 3.6); BZ = (0.0, 2.5)
NX, NY, NZ = 270, 180, 125              # 5,4/0,02, 3,6/0,02, 2,5/0,02
SEL = 0.05; GX, GY = 108, 72            # peta hunian 5 cm
HZ = (0.05, 1.8)                        # rentang tinggi hunian
AMBANG_SEL = 3                          # sel terisi bila >= 3 voxel 2 cm di kolom sel (z 0,05-1,8)
MIN_FRAME_VOXEL = 10                    # voxel dipakai bila terlihat di >= 10 dari 30 frame
TOL_STATIS = 2                          # toleransi selisih ke statis: +-2 voxel (4 cm)
CONF = 0.25
MIN_TITIK_DET = 20                      # posisi deteksi dihitung bila >= 20 titik depth valid di mask
VOX_VIEWER = 0.04

LABEL = ["latar", "latar-meja", "kasur", "rak_piring", "galon", "boneka", "taperwer", "piring", "orang", "berubah"]
LID = {n: i for i, n in enumerate(LABEL)}
PETA_BEST = {"bed": "kasur", "dish_rack": "rak_piring", "water_gallon": "galon",
             "doll": "boneka", "tupperware": "taperwer", "plate": "piring"}
STATIS = ["kasur", "rak_piring", "galon"]
DINAMIS = ["boneka", "taperwer", "piring", "orang"]
WARNA = {"latar": (180, 180, 180), "latar-meja": (160, 130, 90), "kasur": (42, 120, 214), "rak_piring": (235, 104, 52),
         "galon": (27, 175, 122), "boneka": (237, 161, 0), "taperwer": (232, 123, 164), "piring": (0, 131, 0),
         "orang": (98, 80, 214), "berubah": (227, 73, 72)}
WARNA_ARR = np.array([WARNA[n] for n in LABEL], np.uint8)

SESI = {
    "S02b": dict(svo="~/ta/scan_20261117/S02b/S02b.svo2", f0=60, peran="statis", harap=[]),
    "S03b": dict(svo="~/ta/scan_20261117/S03b/S03b.svo2", f0=450, peran="dinamis", harap=["orang"]),
    "S04":  dict(svo="~/ta/scan_20261117/S04/S04.svo2",  f0=60, peran="dinamis", harap=["boneka", "taperwer", "piring"]),
}
_xc = (np.arange(GX) + 0.5)[:, None] * SEL; _yc = (np.arange(GY) + 0.5)[None, :] * SEL
ZONA_SEL = {"kamar": np.broadcast_to(_xc < 2.4, (GX, GY)),
            "dapur (A)": (_xc >= 2.4) & (_yc < 1.8), "ruang makan (B)": (_xc >= 2.4) & (_yc >= 1.8)}
ACUAN = os.path.expanduser("~/ta/scan_20261117/S04/S04_posisi_ukur_koreksi.csv")


def zona(x, y):
    if not (np.isfinite(x) and np.isfinite(y)): return ""
    if not (BX[0] <= x <= BX[1] and BY[0] <= y <= BY[1]): return "luar ruangan"
    if x < 2.4: return "kamar"
    return "dapur (A)" if y < 1.8 else "ruang makan (B)"


def kode(i, j, k): return (i.astype(np.int64) * NY + j) * NZ + k


def dekode(c):
    k = c % NZ; c = c // NZ; j = c % NY; i = c // NY
    return i, j, k


def pusat_voxel(c):
    i, j, k = dekode(c)
    return np.stack([(i + 0.5) * VOX, (j + 0.5) * VOX, (k + 0.5) * VOX], 1).astype(np.float32)


def baca_sesi(nama, cfg, R, t, best, coco, n_frame, log):
    """Baca n_frame berurutan dari cfg['f0']; kembalikan voxel + daftar deteksi (posisi global per deteksi)."""
    import pyzed.sl as sl
    svo = os.path.expanduser(cfg["svo"])
    init = sl.InitParameters(); init.set_from_svo_file(svo); init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NEURAL; init.coordinate_units = sl.UNIT.METER
    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS: raise SystemExit(f"Gagal buka {svo}")
    img, pc = sl.Mat(), sl.Mat()
    boleh = set(STATIS) | (set(DINAMIS) if cfg["peran"] == "dinamis" else set())
    kunci_l, warna_l, pasang_l, det = [], [], [], []
    f_akhir = cfg["f0"] + n_frame - 1
    Rf, tf = R.astype(np.float32), t.astype(np.float32)
    urut = 0; contoh = None
    while True:
        if cam.grab() != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"{nama}: SVO habis sebelum frame {f_akhir}")
        posisi = cam.get_svo_position()
        if posisi != urut: raise SystemExit(f"{nama}: posisi {posisi} != urutan {urut} (bukan berurutan)")
        urut += 1
        if posisi < cfg["f0"]: continue
        if posisi > f_akhir: break
        cam.retrieve_image(img, sl.VIEW.LEFT); cam.retrieve_measure(pc, sl.MEASURE.XYZ)
        bgr = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR)
        xyz = pc.get_data()[:, :, :3]
        H, W = bgr.shape[:2]
        valid = np.isfinite(xyz).all(2)
        g = np.full((H, W, 3), np.nan, np.float32)
        g[valid] = xyz[valid] @ Rf.T + tf
        lab = np.zeros((H, W), np.uint8)

        def catat(kelas, tipe, cf, m):
            mv = m & valid
            n = int(mv.sum())
            if n >= MIN_TITIK_DET:
                p = np.median(g[mv], 0); det.append((posisi, kelas, tipe, cf, float(p[0]), float(p[1]), float(p[2]), n))
            else:
                det.append((posisi, kelas, tipe, cf, np.nan, np.nan, np.nan, n))

        rc = coco.predict(bgr, classes=[0, 60], conf=CONF, device="cpu", retina_masks=True, verbose=False)[0]
        meja = np.zeros((H, W), bool); masks = []
        if rc.masks is not None:
            for m, c, cf in zip(rc.masks.data.cpu().numpy() > 0.5, rc.boxes.cls.cpu().numpy(), rc.boxes.conf.cpu().numpy()):
                if int(c) == 60:
                    meja |= m; catat("meja (COCO)", "latar-meja", float(cf), m)
                else:
                    catat("orang", "dinamis", float(cf), m); masks.append(("orang", m))
        lab[meja] = LID["latar-meja"]
        rb = best.predict(bgr, conf=CONF, device="cpu", retina_masks=True, verbose=False)[0]
        if rb.masks is not None:
            for m, c, cf in zip(rb.masks.data.cpu().numpy() > 0.5, rb.boxes.cls.cpu().numpy(), rb.boxes.conf.cpu().numpy()):
                asli = best.names[int(c)]; k = PETA_BEST.get(asli, asli)
                if k == "kasur" and m.sum() and (m & meja).sum() / m.sum() > 0.5:
                    catat("bed->meja", "diabaikan (mask bed >50% di dalam meja COCO)", float(cf), m); continue
                tipe = "statis" if k in STATIS else ("dinamis" if k in DINAMIS else "lain (tidak dipetakan)")
                catat(k, tipe, float(cf), m)
                if k in STATIS or k in DINAMIS: masks.append((k, m))
        masks.sort(key=lambda km: km[0] in DINAMIS)   # statis dulu, dinamis ditulis terakhir (di atas)
        for k, m in masks:
            if k in boleh: lab[m] = LID[k]
        if contoh is None:
            v = bgr.copy(); ov = WARNA_ARR[lab][:, :, ::-1]; nz = lab > 0
            v[nz] = (0.45 * v[nz] + 0.55 * ov[nz]).astype(np.uint8); contoh = (posisi, v)

        P = g[valid]; C = bgr[valid][:, ::-1]; L = lab[valid]
        di = ((P[:, 0] >= BX[0]) & (P[:, 0] < BX[1]) & (P[:, 1] >= BY[0]) & (P[:, 1] < BY[1]) &
              (P[:, 2] >= BZ[0]) & (P[:, 2] < BZ[1]))
        P, C, L = P[di], C[di], L[di]
        ijk = np.floor(P / VOX).astype(np.int64)
        kk = kode(ijk[:, 0], ijk[:, 1], ijk[:, 2])
        uk, inv = np.unique(kk, return_inverse=True)
        n = np.bincount(inv)
        warna = np.stack([np.bincount(inv, weights=C[:, c].astype(np.float64)) / n for c in range(3)], 1)
        kunci_l.append(uk); warna_l.append(warna.astype(np.float32))
        pasang_l.append(np.unique(kk * len(LABEL) + L))
        if (posisi - cfg["f0"]) % 10 == 0:
            log(f"  {nama} frame {posisi}: {int(valid.sum())} titik valid, {int(di.sum())} di ruangan, {len(uk)} voxel")
    cam.close()
    allk = np.concatenate(kunci_l); allw = np.concatenate(warna_l)
    uk, inv, cnt = np.unique(allk, return_inverse=True, return_counts=True)
    col = np.stack([np.bincount(inv, weights=allw[:, c]) / cnt for c in range(3)], 1)
    pas, pcn = np.unique(np.concatenate(pasang_l), return_counts=True)
    pk, pl = pas // len(LABEL), pas % len(LABEL)
    o = np.lexsort((pl, pcn, pk)); pk, pl = pk[o], pl[o]
    akhir = np.r_[pk[1:] != pk[:-1], True]         # label dengan jumlah frame terbanyak per voxel
    lab_v = np.zeros(len(uk), np.uint8); lab_v[np.searchsorted(uk, pk[akhir])] = pl[akhir]
    keep = cnt >= MIN_FRAME_VOXEL
    return dict(kunci=uk[keep], warna=np.clip(col[keep], 0, 255).astype(np.uint8), label=lab_v[keep],
                nframe=cnt[keep], n_voxel_semua=len(uk)), det, contoh


def grid3(kunci):
    G = np.zeros((NX, NY, NZ), bool); i, j, k = dekode(kunci); G[i, j, k] = True; return G


def dilasi(G, r):
    out = G.copy()
    for ax in range(3):                            # dilasi kotak = dilasi 1D berturut tiap sumbu
        base = out.copy()
        for d in range(1, r + 1):
            for s in (d, -d):
                sh = np.roll(base, s, ax)
                sl_ = [slice(None)] * 3
                sl_[ax] = slice(0, s) if s > 0 else slice(s, None)
                sh[tuple(sl_)] = False
                out |= sh
    return out


def jumlah_sel(P, z_min=HZ[0], z_max=HZ[1]):
    m = (P[:, 2] >= z_min) & (P[:, 2] <= z_max)
    i = np.clip((P[m, 0] / SEL).astype(int), 0, GX - 1); j = np.clip((P[m, 1] / SEL).astype(int), 0, GY - 1)
    n = np.zeros((GX, GY), np.int32); np.add.at(n, (i, j), 1)
    return n


def gambar_hunian(path, lapis, judul):
    """lapis: list (grid bool, warna RGB 0-1, nama). Baris = X (turun), kolom = Y (ke kanan)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    rgb = np.ones((GX, GY, 3))
    for g, w, _ in lapis: rgb[g] = w
    fig, ax = plt.subplots(figsize=(5.2, 7.4), facecolor="#fcfcfb")
    ax.imshow(rgb, extent=[0, 3.6, 5.4, 0], interpolation="nearest")
    ax.plot([0, 3.6], [2.4, 2.4], color="#52514e", lw=1, ls="--")
    ax.plot([1.8, 1.8], [2.4, 5.4], color="#52514e", lw=1, ls="--")
    for tx, ty, s in [(1.8, 0.25, "kamar (x<2,4)"), (0.9, 5.2, "dapur A (y<1,8)"), (2.7, 5.2, "ruang makan B")]:
        ax.text(tx, ty, s, ha="center", va="center", fontsize=8, color="#52514e")
    ax.set_xlabel("Y (m)"); ax.set_ylabel("X (m)"); ax.set_xlim(0, 3.6); ax.set_ylim(5.4, 0)
    ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
    ax.legend(handles=[Patch(facecolor=w, edgecolor="#52514e", label=n) for _, w, n in lapis], loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)
    ax.set_title(judul + f"\n{KET}; sel 5 cm; z {HZ[0]}-{HZ[1]} m; terisi >= {AMBANG_SEL} voxel 2 cm/sel",
                 fontsize=8.5, color="#0b0b0b")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def tulis_ply(path, P, RGB, lab, komentar):
    hdr = ["ply", "format binary_little_endian 1.0", f"comment {KET}"] + [f"comment {c}" for c in komentar] + \
          [f"comment label {i} = {n}" for i, n in enumerate(LABEL)] + \
          [f"element vertex {len(P)}", "property float x", "property float y", "property float z",
           "property uchar red", "property uchar green", "property uchar blue", "property uchar label", "end_header"]
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("l", "u1")])
    a = np.empty(len(P), dt); a["x"], a["y"], a["z"] = P[:, 0], P[:, 1], P[:, 2]
    a["r"], a["g"], a["b"] = RGB[:, 0], RGB[:, 1], RGB[:, 2]; a["l"] = lab
    with open(path, "wb") as f:
        f.write(("\n".join(hdr) + "\n").encode()); f.write(a.tobytes())


def tulis_csv(path, kolom, rows, komentar=None):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        if komentar:
            for c in komentar: f.write(f"# {c}\n")
        w = csv.writer(f); w.writerow(kolom); w.writerows(rows)


def bulat(v, n=4): return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--kal", default=os.path.expanduser("~/ta/seg_3d_map/kalibrasi_20261117.json"))
    ap.add_argument("--frames", type=int, default=30)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    for d in ["statis", "dinamis", "gabungan", "contoh_label"]: os.makedirs(os.path.join(out, d), exist_ok=True)
    logf = open(os.path.join(out, "log_proses.txt"), "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    T0 = time.time()
    log(f"=== {datetime.datetime.now().isoformat(timespec='seconds')} peta_3d.py ({KET}); kalibrasi {a.kal}")
    kal = json.load(open(a.kal)); R = np.array(kal["R"]); t = np.array(kal["t"])
    from ultralytics import YOLO
    best = YOLO(os.path.expanduser("~/ta/best.pt")); coco = YOLO(os.path.expanduser("~/ta/yolov8n-seg.pt"))

    H, DET, WAKTU = {}, [], {}
    for nama, cfg in SESI.items():
        t0 = time.time()
        log(f"{nama}: frame {cfg['f0']}-{cfg['f0'] + a.frames - 1} (dibaca berurutan dari frame 0)")
        v, det, contoh = baca_sesi(nama, cfg, R, t, best, coco, a.frames, log)
        H[nama] = v; WAKTU[nama] = time.time() - t0
        DET += [(nama,) + d for d in det]
        if contoh:
            cv2.putText(contoh[1], f"{nama} frame {contoh[0]} - {KET}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(out, "contoh_label", f"label_{nama}_f{contoh[0]:04d}.png"), contoh[1])
        log(f"{nama}: {len(v['kunci'])} voxel dipakai (>= {MIN_FRAME_VOXEL} frame) dari {v['n_voxel_semua']}; "
            f"{WAKTU[nama]:.0f} dtk")

    # ---------------- AREA MEJA 3D (gabungan voxel meja COCO dari semua sesi; kamera & meja tidak bergeser) -------
    Gm = np.zeros((NX, NY, NZ), bool)
    for v in H.values():
        i, j, k = dekode(v["kunci"][v["label"] == LID["latar-meja"]]); Gm[i, j, k] = True
    Gm = dilasi(Gm, 1)
    MEJA_FOOT = Gm.any(2)                                   # jejak meja 2 cm (x,y)
    terlatih = [LID[n] for n in STATIS + DINAMIS]
    MEJA_GANTI = {}
    for nama, v in H.items():
        i, j, k = dekode(v["kunci"]); dim = Gm[i, j, k]
        ganti = dim & np.isin(v["label"], terlatih)
        MEJA_GANTI[nama] = {LABEL[l]: int((ganti & (v["label"] == l)).sum()) for l in terlatih if (ganti & (v["label"] == l)).any()}
        v["label"][dim & ((v["label"] == LID["latar"]) | ganti)] = LID["latar-meja"]
        log(f"{nama}: voxel kelas terlatih di area meja diganti latar-meja: {MEJA_GANTI[nama]}")

    def di_meja(x, y):
        if not (np.isfinite(x) and np.isfinite(y)): return ""
        i, j = int(x / VOX), int(y / VOX)
        return "ya" if 0 <= i < NX and 0 <= j < NY and MEJA_FOOT[i, j] else "tidak"

    # ---------------- LAPISAN STATIS (S02b) ----------------
    st = H["S02b"]; Pst = pusat_voxel(st["kunci"])
    tulis_ply(os.path.join(out, "statis", "peta_statis.ply"), Pst, st["warna"], st["label"],
              ["lapisan statis dari S02b frame 60-89", f"kalibrasi {os.path.basename(a.kal)}",
               f"voxel {VOX} m, voxel dipakai bila terlihat >= {MIN_FRAME_VOXEL}/30 frame", "warna = RGB kamera rata-rata"])
    n_st = jumlah_sel(Pst); hun_st = n_st >= AMBANG_SEL
    np.save(os.path.join(out, "statis", "hunian_statis.npy"), hun_st)
    lap = [(hun_st, (0.35, 0.35, 0.35), f"terisi statis ({int(hun_st.sum())} sel)")]
    for k in STATIS + ["latar-meja"]:
        m = st["label"] == LID[k]
        if m.any():
            g = (jumlah_sel(Pst[m]) >= 1) & hun_st
            lap.append((g, tuple(np.array(WARNA[k]) / 255), f"{k} ({int(g.sum())} sel)"))
    gambar_hunian(os.path.join(out, "statis", "hunian_statis.png"), lap, "Hunian statis S02b")
    log(f"hunian statis: {int(hun_st.sum())} sel terisi dari {GX * GY}")

    Gst = dilasi(grid3(st["kunci"]), TOL_STATIS)
    RINGKAS_SEL, DYN = {}, {}
    for nama in ["S03b", "S04"]:
        v = H[nama]; P = pusat_voxel(v["kunci"]); i, j, k = dekode(v["kunci"])
        beda = ~Gst[i, j, k]
        dyn_lab = np.isin(v["label"], [LID[x] for x in DINAMIS])
        pilih = beda | dyn_lab
        lab = v["label"][pilih].copy()
        lab[~np.isin(lab, [LID[x] for x in DINAMIS])] = LID["berubah"]
        Pd = P[pilih]; DYN[nama] = (Pd, lab)
        # hunian dinamis: titik berubah z 0,05-1,8; titik kelas dinamis z 0-1,8
        n_dyn = jumlah_sel(Pd[lab == LID["berubah"]]) + jumlah_sel(Pd[lab != LID["berubah"]], z_min=0.0)
        hun_dyn = n_dyn >= AMBANG_SEL
        np.save(os.path.join(out, "dinamis", f"hunian_dinamis_{nama}.npy"), hun_dyn)
        lapd = [(hun_dyn, (0.89, 0.29, 0.28), f"dinamis/berubah ({int(hun_dyn.sum())} sel)")]
        for kk in DINAMIS:
            m = lab == LID[kk]
            if m.any():
                g = (jumlah_sel(Pd[m], z_min=0.0) >= 1) & hun_dyn
                lapd.append((g, tuple(np.array(WARNA[kk]) / 255), f"{kk} ({int(g.sum())} sel)"))
        gambar_hunian(os.path.join(out, "dinamis", f"hunian_dinamis_{nama}.png"), lapd, f"Hunian dinamis {nama}")
        # gabungan
        Pg = np.vstack([Pst, Pd]); Lg = np.r_[st["label"], lab]
        tulis_ply(os.path.join(out, "gabungan", f"peta_gabungan_{nama}.ply"), Pg, WARNA_ARR[Lg], Lg,
                  [f"statis S02b + dinamis {nama}", f"kalibrasi {os.path.basename(a.kal)}", "warna = kelas"])
        hun_gab = hun_st | hun_dyn
        lapg = [(hun_st, (0.35, 0.35, 0.35), "statis"), (hun_dyn & ~hun_st, (0.89, 0.29, 0.28), "dinamis (baru)"),
                (hun_dyn & hun_st, (0.93, 0.63, 0.0), "dinamis di sel statis")]
        gambar_hunian(os.path.join(out, "gabungan", f"hunian_gabungan_{nama}.png"), lapg, f"Hunian gabungan S02b + {nama}")
        np.save(os.path.join(out, "gabungan", f"hunian_gabungan_{nama}.npy"), hun_gab)
        # selisih sesi penuh terhadap S02b (aturan hunian sama)
        hun_sesi = jumlah_sel(P) >= AMBANG_SEL
        tambah = hun_sesi & ~hun_st; hilang = hun_st & ~hun_sesi
        RINGKAS_SEL[nama] = dict(voxel=len(v["kunci"]), beda=int(beda.sum()), dyn_lab=int(dyn_lab.sum()),
                                 dinamis=int(pilih.sum()), hun_dyn=int(hun_dyn.sum()), hun_sesi=int(hun_sesi.sum()),
                                 tambah=int(tambah.sum()), hilang=int(hilang.sum()),
                                 per_kelas={kk: int((lab == LID[kk]).sum()) for kk in DINAMIS + ["berubah"]},
                                 tambah_zona={z: int((tambah & zm).sum()) for z, zm in ZONA_SEL.items()},
                                 hilang_zona={z: int((hilang & zm).sum()) for z, zm in ZONA_SEL.items()})
        lapsel = [(hun_st & hun_sesi, (0.8, 0.8, 0.8), f"sama ({int((hun_st & hun_sesi).sum())})"),
                  (tambah, (0.89, 0.29, 0.28), f"bertambah ({int(tambah.sum())})"),
                  (hilang, (0.16, 0.47, 0.84), f"hilang ({int(hilang.sum())})")]
        gambar_hunian(os.path.join(out, "gabungan", f"selisih_{nama}_dikurangi_S02b.png"), lapsel,
                      f"Selisih hunian {nama} - S02b")
        np.save(os.path.join(out, "gabungan", f"selisih_{nama}_dikurangi_S02b.npy"),
                tambah.astype(np.int8) - hilang.astype(np.int8))
        log(f"{nama}: dinamis {int(pilih.sum())} voxel; sel bertambah {int(tambah.sum())}, hilang {int(hilang.sum())}")

    # ---------------- DETEKSI PER FRAME ----------------
    kol = ["sesi", "frame", "kelas", "tipe", "confidence", "x_m", "y_m", "z_m", "zona", "di_area_meja", "n_titik_depth"]
    baris = [[s, f, k, tp, round(cf, 4), bulat(x), bulat(y), bulat(z), zona(x, y), di_meja(x, y), n]
             for (s, f, k, tp, cf, x, y, z, n) in DET]
    tulis_csv(os.path.join(out, "deteksi_per_frame.csv"), kol, baris,
              [f"{KET}; best.pt conf>={CONF}; orang & meja dari yolov8n-seg.pt COCO",
               f"posisi = median titik global di dalam mask (>= {MIN_TITIK_DET} titik depth valid); kalibrasi {os.path.basename(a.kal)}"])
    # terbaik per frame per kelas
    terbaik = {}
    for (s, f, k, tp, cf, x, y, z, n) in DET:
        if not np.isfinite(x): continue
        kk = (s, k, f)
        if kk not in terbaik or cf > terbaik[kk][0]: terbaik[kk] = (cf, x, y, z)
    RING = {}
    rows = []
    for s in SESI:
        kelas = STATIS + DINAMIS + sorted({k for (ss, k, f) in terbaik if ss == s} - set(STATIS + DINAMIS))
        for k in kelas:
            v = [terbaik[(s, k, f)] for f in range(SESI[s]["f0"], SESI[s]["f0"] + a.frames) if (s, k, f) in terbaik]
            if v:
                A = np.array(v); md = np.median(A[:, 1:], 0); sd = A[:, 1:].std(0)
                RING[(s, k)] = (len(v), md)
                rows.append([s, k, "statis" if k in STATIS else ("dinamis" if k in DINAMIS else "lain"), len(v), a.frames,
                             bulat(md[0]), bulat(md[1]), bulat(md[2]), bulat(sd[0]), bulat(sd[1]), bulat(sd[2]),
                             bulat(A[:, 0].mean(), 3), zona(md[0], md[1]), di_meja(md[0], md[1]), "terdeteksi"])
            else:
                RING[(s, k)] = (0, None)
                rows.append([s, k, "statis" if k in STATIS else "dinamis", 0, a.frames, "", "", "", "", "", "", "", "", "",
                             "tidak terdeteksi"])
    tulis_csv(os.path.join(out, "deteksi_ringkas.csv"),
              ["sesi", "kelas", "tipe", "frame_terdeteksi", "dari_frame", "median_x_m", "median_y_m", "median_z_m",
               "sd_x_m", "sd_y_m", "sd_z_m", "conf_rata", "zona", "di_area_meja", "status"], rows,
              [f"{KET}; per frame dipakai deteksi dengan confidence tertinggi per kelas; sd = simpangan baku antarframe"])
    # objek dinamis per sesi
    for s in ["S03b", "S04"]:
        rows = []
        for f in range(SESI[s]["f0"], SESI[s]["f0"] + a.frames):
            kel = set(SESI[s]["harap"]) | {k for (ss, k, ff) in terbaik if ss == s and ff == f and k in DINAMIS}
            for k in sorted(kel):
                if (s, k, f) in terbaik:
                    cf, x, y, z = terbaik[(s, k, f)]
                    rows.append([s, f, k, round(cf, 4), bulat(x), bulat(y), bulat(z), "terlihat"])
                else:
                    rows.append([s, f, k, "", "", "", "", "tidak terlihat"])
        tulis_csv(os.path.join(out, "dinamis", f"objek_dinamis_{s}.csv"),
                  ["sesi", "frame", "kelas", "confidence", "x_m", "y_m", "z_m", "status"], rows,
                  [f"{KET}; kelas dinamis: boneka/taperwer/piring (best.pt), orang (yolov8n-seg COCO)"])
    # galat S04
    acuan = {}
    with open(ACUAN, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f): acuan[r["benda"]] = (float(r["x_m"]), float(r["y_m"]))
    rows = []
    def dekat(b, ax_, ay_):
        hasil_ = []
        for (s, k), (n, md) in RING.items():
            if s == "S04" and k != b and md is not None and np.hypot(md[0] - ax_, md[1] - ay_) <= 0.5:
                hasil_.append(f"kelas '{k}' terdeteksi {n}/{a.frames} frame, median {np.hypot(md[0] - ax_, md[1] - ay_):.3f} m dari acuan")
        return "; ".join(hasil_)
    for b in ["boneka", "taperwer", "piring"]:
        ax_, ay_ = acuan[b]; n, md = RING[("S04", b)]
        d_ac = float(np.linalg.norm(np.array([ax_, ay_, 0.0]) - t)); cat = dekat(b, ax_, ay_)
        if md is None:
            rows.append([b, ax_, ay_, 0, a.frames, "", "", "", "", "", "", "", bulat(d_ac), "",
                         "tidak terdeteksi, galat tidak dihitung", cat])
            continue
        dx, dy = md[0] - ax_, md[1] - ay_; ep = float(np.hypot(dx, dy))
        d_hat = float(np.linalg.norm(np.array([md[0], md[1], 0.0]) - t))
        rows.append([b, ax_, ay_, n, a.frames, bulat(md[0]), bulat(md[1]), bulat(md[2]), bulat(dx), bulat(dy), bulat(ep),
                     bulat(d_hat), bulat(d_ac), bulat(abs(d_hat - d_ac)), "terdeteksi",
                     (f"median di area meja: {di_meja(md[0], md[1])}; " + cat).strip("; ")])
    tulis_csv(os.path.join(out, "galat_S04.csv"),
              ["benda", "acuan_x_m", "acuan_y_m", "frame_terdeteksi", "dari_frame", "median_x_m", "median_y_m", "median_z_m",
               "selisih_x_m", "selisih_y_m", "e_p_m", "jarak_sistem_m", "jarak_acuan_m", "e_d_m", "status", "catatan"], rows,
              [f"{KET}",
               "acuan = S04_posisi_ukur_koreksi.csv: ukuran ulang meteran ke garis solatip (x=2,4 / y=1,8 / y=3,6); ukuran asli S04_posisi_ukur.csv tidak diubah",
               "e_p = jarak bidang (x,y) median deteksi ke acuan; e_d = |jarak kamera->(x,y,0) deteksi - jarak kamera->(x,y,0) acuan|",
               "posisi deteksi = median titik di dalam mask (pusat benda, bukan titik sentuh lantai)"])

    # ---------------- VIEWER ----------------
    def kecil(P, L):
        q = np.floor(P / VOX_VIEWER).astype(np.int64)
        c = (q[:, 0] * 200 + q[:, 1]) * 200 + q[:, 2] + L.astype(np.int64) * 10**9
        _, idx = np.unique(c, return_index=True)
        return P[idx], L[idx]
    def b64(x): return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
    Pv, Lv = kecil(Pst, st["label"])
    data = {"ket": KET, "kal": os.path.basename(a.kal), "label": LABEL, "warna": [list(WARNA[n]) for n in LABEL],
            "statis": {"p": b64(Pv.astype(np.float32)), "l": b64(Lv.astype(np.uint8)), "n": int(len(Pv))},
            "dinamis": {"S02b": {"p": "", "l": "", "n": 0}}}
    for s, (Pd, Ld) in DYN.items():
        P2, L2 = kecil(Pd, Ld)
        data["dinamis"][s] = {"p": b64(P2.astype(np.float32)), "l": b64(L2.astype(np.uint8)), "n": int(len(P2))}
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer_3d_template.html"), encoding="utf-8").read()
    with open(os.path.join(out, "viewer_3d.html"), "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*DATA*/null", json.dumps(data)))
    json.dump(dict(waktu_dtk={k: round(v, 1) for k, v in WAKTU.items()}, total_dtk=round(time.time() - T0, 1),
                   voxel={k: len(v["kunci"]) for k, v in H.items()}, voxel_semua={k: v["n_voxel_semua"] for k, v in H.items()},
                   label_statis={n: int((st["label"] == LID[n]).sum()) for n in LABEL},
                   meja_ganti=MEJA_GANTI, voxel_area_meja=int(Gm.sum()),
                   hunian_statis=int(hun_st.sum()), sel=RINGKAS_SEL,
                   viewer_titik={"statis": int(len(Pv)), **{s: data["dinamis"][s]["n"] for s in data["dinamis"]}}),
              open(os.path.join(out, "ringkasan_proses.json"), "w"), indent=2, ensure_ascii=False)
    log(f"selesai, total {time.time() - T0:.0f} dtk")


if __name__ == "__main__":
    main()
