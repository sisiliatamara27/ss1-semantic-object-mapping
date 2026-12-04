#!/usr/bin/env python3
"""Telusuri blok oranye ("dinamis di sel statis") pada hunian_gabungan_S04.png, kotak x 3,5-4,7 m, y 1,8-2,6 m.
MODEL BANTU, PENDAHULUAN. Hanya membaca file hasil peta_3d.py (tidak membaca SVO).

  python telusuri_blok_oranye.py   -> <dir>/semantik/blok_oranye_S04.csv (+ cetak ringkasan)
"""
import argparse, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from peta_semantik_2d import baca_ply, LABEL

X0, X1, Y0, Y1 = 3.5, 4.7, 1.8, 2.6
PITA = [(0.0, 0.05), (0.05, 0.6), (0.6, 0.9), (0.9, 2.5)]


def hitung_sel(a, zmin, zmax):
    m = (a["z"] >= zmin) & (a["z"] <= zmax); n = np.zeros((108, 72), int)
    np.add.at(n, (np.clip((a["x"][m] / 0.05).astype(int), 0, 107), np.clip((a["y"][m] / 0.05).astype(int), 0, 71)), 1)
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.expanduser("~/ta/hasil/peta_3d_20261118"))
    d = ap.parse_args().dir
    st = baca_ply(os.path.join(d, "statis", "peta_statis.ply"))
    dy = baca_ply(os.path.join(d, "gabungan", "peta_gabungan_S04.ply"))[len(st):]
    hs = np.load(os.path.join(d, "statis", "hunian_statis.npy")); hd = np.load(os.path.join(d, "dinamis", "hunian_dinamis_S04.npy"))
    I = slice(int(X0 / 0.05), int(X1 / 0.05)); J = slice(int(Y0 / 0.05), int(Y1 / 0.05))
    oranye, merah = (hs & hd), (hd & ~hs)
    nt = hitung_sel(dy[dy["l"] == LABEL.index("taperwer")], 0, 1.8)
    nb = hitung_sel(dy[dy["l"] == LABEL.index("berubah")], 0.05, 1.8)
    ns = hitung_sel(st, 0.05, 1.8)
    rows = []
    def tambah(k, v): rows.append([k, v]); print(f"{k}: {v}")
    tambah("sel di kotak", oranye[I, J].size)
    tambah("sel oranye (dinamis di sel statis) di kotak", int(oranye[I, J].sum()))
    tambah("sel oranye seluruh peta", int(oranye.sum()))
    tambah("sel merah (dinamis baru) di kotak", int(merah[I, J].sum()))
    tambah("sel statis saja di kotak", int((hs & ~hd)[I, J].sum()))
    for nm, m in [("oranye", oranye[I, J]), ("merah", merah[I, J])]:
        tambah(f"sel {nm}: taperwer >= 3 voxel", int(((nt[I, J] >= 3) & m).sum()))
        tambah(f"sel {nm}: berubah >= 3 voxel (z 0,05-1,8)", int(((nb[I, J] >= 3) & m).sum()))
        tambah(f"sel {nm}: berubah = 0", int(((nb[I, J] == 0) & m).sum()))
    tambah("sel merah: median voxel statis per sel (z 0,05-1,8)", float(np.median(ns[I, J][merah[I, J]])))
    tambah("sel merah: maks voxel statis per sel", int(ns[I, J][merah[I, J]].max()))
    box = lambda a: (a["x"] >= X0) & (a["x"] < X1) & (a["y"] >= Y0) & (a["y"] < Y1)
    for nm, a in [("statis S02b", st), ("dinamis S04", dy)]:
        m = box(a)
        for L in np.unique(a["l"][m]):
            mm = m & (a["l"] == L); z = a["z"][mm]
            tambah(f"{nm} {LABEL[L]}: voxel", int(mm.sum()))
            tambah(f"{nm} {LABEL[L]}: z median / p5 / p95 (m)", f"{np.median(z):.3f} / {np.percentile(z, 5):.3f} / {np.percentile(z, 95):.3f}")
            for lo, hi in PITA:
                tambah(f"{nm} {LABEL[L]}: voxel z {lo}-{hi}", int(((z >= lo) & (z < hi)).sum()))
            if nm.startswith("statis"):
                for lo, hi in PITA:
                    k = mm & (a["z"] >= lo) & (a["z"] < hi)
                    if k.any():
                        tambah(f"{nm} RGB rata z {lo}-{hi}", " ".join(f"{v:.1f}" for v in np.c_[a["r"][k], a["g"][k], a["b"][k]].mean(0)))
    kode = lambda a: (np.round(a["x"] / 0.02 - 0.5).astype(np.int64) * 180 + np.round(a["y"] / 0.02 - 0.5).astype(np.int64)) * 125 \
        + np.round(a["z"] / 0.02 - 0.5).astype(np.int64)
    tp = dy[box(dy) & (dy["l"] == LABEL.index("taperwer"))]
    tambah("taperwer di kotak: voxel yang sama persis dengan voxel statis", int(np.isin(kode(tp), kode(st)).sum()))
    for nm, a in [("statis", st), ("taperwer S04", tp)]:
        k = box(a) & (a["z"] >= 0.6) & (a["z"] < 0.9)
        tambah(f"{nm} z 0,6-0,9: rentang x", f"{a['x'][k].min():.2f}-{a['x'][k].max():.2f}")
        tambah(f"{nm} z 0,6-0,9: rentang y", f"{a['y'][k].min():.2f}-{a['y'][k].max():.2f}")
    out = os.path.join(d, "semantik", "blok_oranye_S04.csv")
    with open(out, "w", newline="") as f:
        f.write(f"# model bantu, pendahuluan; kotak x {X0}-{X1}, y {Y0}-{Y1} m; sumber peta_statis.ply, peta_gabungan_S04.ply, hunian_*.npy\n")
        w = csv.writer(f); w.writerow(["besaran", "nilai"]); w.writerows(rows)
    print("->", out)


if __name__ == "__main__":
    main()
