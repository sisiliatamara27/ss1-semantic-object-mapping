#!/usr/bin/env python3
"""Langkah 3-5: galat posisi, peta (grid statis + lapisan dinamis), gambar, kualitas peta, kecepatan.
Membaca hasil/peta_semantik_20261120/<sesi>/ dari peta_deteksi_3d.py. Aturan dari parameter_ditetapkan.json.

  source ~/ta/venv_gpu/bin/activate && python scripts/peta_analisis.py
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

TA = Path(__file__).resolve().parent.parent
OUT = TA / "hasil" / "peta_semantik_20261120"
P = json.load(open(OUT / "parameter_ditetapkan.json"))
STATIS = P["kelas_statis"]
SEL = P["ruang"]["sel_m"]
NX, NY = P["ruang"]["ukuran_grid"]
LX, LY = P["ruang"]["x"][1], P["ruang"]["y"][1]
BATAS = 0.15
GATE_GALAT = 1.0
GATE_PETA = 0.5
R_KLASTER = 0.30
KAL = json.load(open(TA / "seg_3d_map" / "kalibrasi_20261117.json"))
T_KAM = np.array(KAL["t"])

NAMA = {"boneka": "doll", "jepit rambut": "hair_clip", "panci": "pot", "taperwer": "tupperware", "mangkuk": "bowl",
        "sendok": "spoon", "piring": "plate", "garpu": "fork", "pisau": "knife", "buku": "book", "sisir": "comb",
        "gelas": "cup", "senduk nasi": "rice_ladle", "hanger": "hanger", "kursi": "chair"}
SESI = {"S04": "terang", "L11_terang": "terang", "L12_terang": "terang", "L11_redup": "redup", "L12_redup": "redup"}
KELOMPOK = {"terang S04 lab": ["S04"], "terang L11+L12": ["L11_terang", "L12_terang"], "redup L11+L12": ["L11_redup", "L12_redup"]}
WARNA = {"table": "#8c6d46", "bed": "#3b4cc0", "dish_rack": "#7a7a2e", "water_gallon": "#2c7fb8",
         "doll": "#e7298a", "tupperware": "#1b9e77", "plate": "#d95f02", "pot": "#66a61e", "bowl": "#e6ab02",
         "cup": "#a6761d", "spoon": "#666666", "fork": "#7570b3", "knife": "#e31a1c", "book": "#fb9a99",
         "comb": "#b15928", "hair_clip": "#cab2d6", "hanger": "#6a3d9a", "rice_ladle": "#ff7f00", "chair": "#b2182b"}


def f(x, n=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}".replace(".", ",")


def acuan(sesi):
    """(daftar acuan sah, kelas di susunan). Acuan: nama, kelas, x, y, z_alas."""
    if sesi == "S04":
        rows = list(csv.DictReader(open(TA / "scan_20261117/S04/S04_posisi_ukur_koreksi.csv", encoding="utf-8-sig")))
        ac = [dict(nama=r["benda"], kelas=NAMA[r["benda"]], x=float(r["x_m"]), y=float(r["y_m"]), z=0.0) for r in rows]
        return ac, {a["kelas"] for a in ac}
    s = sesi.split("_")[0]
    rows = list(csv.DictReader(open(TA / f"data_L01-L12/{s}/posisi_ukur.csv", encoding="utf-8-sig")))
    sah_zona = {"L11": ("Dapur (A)", "Ruang makan (B)"), "L12": ("Ruang makan (B)",)}[s]
    ac = [dict(nama=r["benda"], kelas=NAMA[r["benda"]], x=float(r["x_m"]), y=float(r["y_m"]), z=float(r["tinggi_alas_m"] or 0),
               zona=r["zona"]) for r in rows if r["zona"] in sah_zona]
    return ac, {NAMA[r["benda"]] for r in rows}


def baca(sesi):
    d = OUT / sesi
    det = [r for r in csv.DictReader(open(d / "deteksi.csv")) if r["x"] != ""]
    for r in det:
        for k in ("x", "y", "z", "d_hat_m", "confidence", "ukuran_x", "ukuran_y", "ukuran_z", "rasio_kedalaman_valid"):
            r[k] = float(r[k])
        r["frame"] = int(r["frame"])
    z = np.load(d / "hitung_grid.npz")
    info = json.load(open(d / "info.json"))
    waktu = list(csv.DictReader(open(d / "waktu.csv")))
    return det, z, info, waktu


def ringkas(ep, ed):
    ep, ed = np.array(ep), np.array(ed)
    if len(ep) == 0:
        return dict(n=0)
    return dict(n=len(ep), mae_ep=ep.mean(), rmse_ep=math.sqrt((ep ** 2).mean()), maks_ep=ep.max(), pct_ep=100 * (ep <= BATAS).mean(),
                mae_ed=ed.mean(), rmse_ed=math.sqrt((ed ** 2).mean()), maks_ed=ed.max(), pct_ed=100 * (ed <= BATAS).mean())


def klaster(det):
    """Greedy per kelas: pusat = rata pengamatan; gabung bila <= R_KLASTER."""
    cl = []
    for r in sorted(det, key=lambda r: (r["frame"], -r["confidence"])):
        best, bd = None, R_KLASTER
        for c in cl:
            if c["kelas"] != r["kelas"]:
                continue
            dd = math.hypot(c["sx"] / c["n"] - r["x"], c["sy"] / c["n"] - r["y"])
            if dd <= bd:
                best, bd = c, dd
        if best is None:
            best = dict(kelas=r["kelas"], n=0, sx=0.0, sy=0.0, obs=[], frames=set())
            cl.append(best)
        best["n"] += 1; best["sx"] += r["x"]; best["sy"] += r["y"]; best["obs"].append(r); best["frames"].add(r["frame"])
    out = []
    for c in cl:
        o = c["obs"]
        out.append(dict(kelas=c["kelas"], x=float(np.median([r["x"] for r in o])), y=float(np.median([r["y"] for r in o])),
                        z=float(np.median([r["z"] for r in o])), ukuran_x=float(np.median([r["ukuran_x"] for r in o])),
                        ukuran_y=float(np.median([r["ukuran_y"] for r in o])), ukuran_z=float(np.median([r["ukuran_z"] for r in o])),
                        jumlah_pengamatan=len(c["frames"]), conf_median=float(np.median([r["confidence"] for r in o]))))
    return out


def tulis_ply(p, pts, cols):
    with open(p, "w") as fo:
        fo.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(pts, cols):
            fo.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def gambar(sesi, lab, cnt, N, names, dyn, ac, pth, tinjau):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(10.8, 7.8), dpi=110)
    img = np.ones((NY, NX, 3))
    for k, nm in enumerate(names):
        if nm in STATIS:
            m = (lab == k).T
            img[m] = np.array(hex_rgb(WARNA[nm])) / 255
    ax.imshow(img, extent=[0, LX, LY, 0], interpolation="nearest")
    ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], "k-", lw=1.5)
    ax.plot([2.4, 2.4], [0, LY], "k--", lw=0.8); ax.plot([2.4, LX], [1.8, 1.8], "k--", lw=0.8)
    hand = [Patch(color=WARNA[s], label=f"{s} (statis, sel >= {N} frame)") for s in STATIS if (lab == list(names).index(s)).any()]
    for o in dyn:
        if not o["di_dalam_ruang"]:
            continue
        mk = "o" if o["status"].startswith("cocok") else ("s" if o["status"] == "PALSU" else "^")
        ax.plot(o["x"], o["y"], mk, color=WARNA.get(o["kelas"], "k"), ms=8, mec="k")
        ax.annotate(o["kelas"], (o["x"], o["y"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    if tinjau:
        for a in ac:
            ax.plot(a["x"], a["y"], "x", color="k", ms=10, mew=2)
            ax.annotate(f"acuan {a['nama']}", (a["x"], a["y"]), xytext=(4, -10), textcoords="offset points", fontsize=7, color="k")
        hand.append(plt.Line2D([], [], marker="x", color="k", ls="", ms=9, mew=2, label="ukuran manual (acuan)"))
    hand += [plt.Line2D([], [], marker="o", color="w", mec="k", ls="", label="dinamis cocok acuan"),
             plt.Line2D([], [], marker="^", color="w", mec="k", ls="", label="dinamis: kelas ada di susunan, tak cocok/tak sah"),
             plt.Line2D([], [], marker="s", color="w", mec="k", ls="", label="dinamis PALSU (kelas tak ada di susunan)")]
    ax.plot([0.2, 1.2], [3.45, 3.45], "k-", lw=3); ax.text(0.7, 3.4, "1 m", ha="center", fontsize=8)
    ax.set_xlim(-0.1, LX + 0.1); ax.set_ylim(LY + 0.1, -0.1)
    ax.set_xlabel("x (m) dari O=K1"); ax.set_ylabel("y (m)")
    ax.set_title(f"Peta semantik {sesi} ({SESI[sesi]}) - sel {int(SEL*100)} cm" + (" + ukuran manual" if tinjau else ""))
    ax.legend(handles=hand, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(pth); plt.close(fig)


def main():
    hasil_galat, sampel = [], defaultdict(list)
    kualitas_acuan, palsu_rows, cepat = [], [], []
    peta_info = {}
    for sesi in SESI:
        det, z, info, waktu = baca(sesi)
        nf = int(z["n_frame"]); names = list(z["names"])
        N = math.ceil(0.10 * nf)
        ac, susunan = acuan(sesi)
        od = OUT / sesi
        # ---- Langkah 3: galat ----
        byf = defaultdict(list)
        for r in det:
            byf[r["frame"]].append(r)
        for a in ac:
            ep, ed, eda, nmat = [], [], [], 0
            d_ref = float(np.linalg.norm(np.array([a["x"], a["y"], 0.0]) - T_KAM))
            d_ref_alas = float(np.linalg.norm(np.array([a["x"], a["y"], a["z"]]) - T_KAM))
            for fr in range(nf):
                cand = [r for r in byf.get(fr, []) if r["kelas"] == a["kelas"]]
                if not cand:
                    continue
                r = min(cand, key=lambda r: math.hypot(r["x"] - a["x"], r["y"] - a["y"]))
                e = math.hypot(r["x"] - a["x"], r["y"] - a["y"])
                if e > GATE_GALAT:
                    continue
                nmat += 1; ep.append(e); ed.append(abs(r["d_hat_m"] - d_ref)); eda.append(abs(r["d_hat_m"] - d_ref_alas))
            s = ringkas(ep, ed)
            s.update(sesi=sesi, cahaya=SESI[sesi], benda=a["nama"], kelas=a["kelas"], x_acuan=a["x"], y_acuan=a["y"],
                     z_alas=a["z"], n_frame=nf, frame_terdeteksi=nmat, persen_terdeteksi=100 * nmat / nf,
                     mae_ed_alas_tambahan=float(np.mean(eda)) if eda else None)
            hasil_galat.append(s)
            sampel[(sesi, a["kelas"])].append((ep, ed))
        # ---- Langkah 4: peta ----
        grid = z["grid"]
        st_idx = [names.index(s) for s in STATIS]
        st = grid[st_idx]
        best = st.argmax(0); mx = st.max(0)
        lab = np.where(mx >= N, np.array(st_idx)[best], -1).astype(np.int16)
        jml = np.where(mx >= N, mx, 0).astype(np.int32)
        np.save(od / "grid_label.npy", lab); np.save(od / "grid_jumlah.npy", jml)
        dyn = [o for o in klaster([r for r in det if r["kelas"] not in STATIS]) if o["jumlah_pengamatan"] >= N]
        stat_obj = [o for o in klaster([r for r in det if r["kelas"] in STATIS]) if o["jumlah_pengamatan"] >= N]
        dipakai = set()
        for a in ac:
            cands = [(math.hypot(o["x"] - a["x"], o["y"] - a["y"]), i) for i, o in enumerate(dyn) if o["kelas"] == a["kelas"]]
            cands = [c for c in cands if c[0] <= GATE_PETA]
            hit = min(cands)[1] if cands else None
            if hit is not None:
                dipakai.add(hit); dyn[hit]["status"] = f"cocok acuan {a['nama']}"
            kualitas_acuan.append(dict(sesi=sesi, cahaya=SESI[sesi], benda=a["nama"], kelas=a["kelas"], muncul=hit is not None,
                                       jarak_m=min(cands)[0] if cands else None))
        for i, o in enumerate(dyn):
            o["di_dalam_ruang"] = 0 <= o["x"] <= LX and 0 <= o["y"] <= LY
            if i in dipakai:
                continue
            if not o["di_dalam_ruang"]:
                o["status"] = "di luar ruang (tidak dinilai)"
            elif o["kelas"] in susunan:
                o["status"] = "kelas ada di susunan, posisi tidak sah/tidak cocok"
            else:
                o["status"] = "PALSU"
            palsu_rows.append(dict(sesi=sesi, cahaya=SESI[sesi], kelas=o["kelas"], status=o["status"], x=o["x"], y=o["y"],
                                   n=o["jumlah_pengamatan"]))
        for o in stat_obj:
            o["status"] = "statis (tidak dinilai: posisi perabot tidak diukur)"
            o["di_dalam_ruang"] = 0 <= o["x"] <= LX and 0 <= o["y"] <= LY
        json.dump({"sesi": sesi, "cahaya": SESI[sesi], "N_frame": nf, "N_ambang": N, "kelas_statis": STATIS,
                   "benda_dinamis": dyn, "klaster_statis": stat_obj,
                   "sel_terisi_per_kelas": {s: int((lab == names.index(s)).sum()) for s in STATIS}},
                  open(od / "benda.json", "w"), indent=1)
        # awan titik voxel
        kv, vj = z["vox_kunci"], z["vox_jumlah"]
        ok = vj >= N
        pts = (kv[ok, 1:] + 0.5) * SEL
        cols = [hex_rgb(WARNA.get(names[c], "#000000")) for c in kv[ok, 0]]
        tulis_ply(od / "awan_titik_kelas.ply", pts, cols)
        gambar(sesi, lab, jml, N, names, dyn, ac, od / "peta_atas.png", False)
        gambar(sesi, lab, jml, N, names, dyn, ac, od / "peta_tinjauan.png", True)
        peta_info[sesi] = dict(N_frame=nf, N=N, sel_statis=int((lab >= 0).sum()), n_dinamis=len(dyn), voxel=int(ok.sum()))
        # ---- kecepatan ----
        w = waktu[10:]
        col = lambda k: np.array([float(r[k]) for r in w])
        cepat.append(dict(sesi=sesi, n=len(w), baca=col("baca_zed_ms").mean(), inf=col("inferensi_ms").mean(),
                          proy=col("proyeksi_ms").mean(), peta=col("peta_ms").mean(), total=col("total_ms").mean(),
                          total_med=float(np.median(col("total_ms"))), fps=1000 / col("total_ms").mean()))

    # ---- simpan CSV ----
    with open(OUT / "galat_per_benda.csv", "w", newline="") as fo:
        keys = ["sesi", "cahaya", "benda", "kelas", "x_acuan", "y_acuan", "z_alas", "n_frame", "frame_terdeteksi", "persen_terdeteksi",
                "n", "mae_ep", "rmse_ep", "maks_ep", "pct_ep", "mae_ed", "rmse_ed", "maks_ed", "pct_ed", "mae_ed_alas_tambahan"]
        w = csv.DictWriter(fo, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(hasil_galat)
    per_kelas = []
    for g, ss in KELOMPOK.items():
        kls = sorted({k for (s, k) in sampel if s in ss})
        for k in kls:
            ep = [e for s in ss for (a, b) in sampel.get((s, k), []) for e in a]
            ed = [e for s in ss for (a, b) in sampel.get((s, k), []) for e in b]
            r = ringkas(ep, ed); r.update(kelompok=g, kelas=k); per_kelas.append(r)
        ep = [e for s in ss for (s2, k), L in sampel.items() if s2 == s for (a, b) in L for e in a]
        ed = [e for s in ss for (s2, k), L in sampel.items() if s2 == s for (a, b) in L for e in b]
        r = ringkas(ep, ed); r.update(kelompok=g, kelas="SEMUA"); per_kelas.append(r)
    with open(OUT / "galat_per_kelas.csv", "w", newline="") as fo:
        keys = ["kelompok", "kelas", "n", "mae_ep", "rmse_ep", "maks_ep", "pct_ep", "mae_ed", "rmse_ed", "maks_ed", "pct_ed"]
        w = csv.DictWriter(fo, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(per_kelas)
    for nm, rows in [("kualitas_acuan.csv", kualitas_acuan), ("objek_tidak_cocok.csv", palsu_rows), ("kecepatan_pipeline.csv", cepat)]:
        with open(OUT / nm, "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(dict(peta=peta_info, galat_per_benda=hasil_galat, galat_per_kelas=per_kelas, kualitas_acuan=kualitas_acuan,
                   objek_tidak_cocok=palsu_rows, kecepatan=cepat), open(OUT / "ringkasan_analisis.json", "w"), indent=1, default=float)
    print(json.dumps(peta_info, indent=1))
    for r in per_kelas:
        if r["kelas"] == "SEMUA":
            print(r["kelompok"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for c in cepat:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in c.items()})


if __name__ == "__main__":
    main()
