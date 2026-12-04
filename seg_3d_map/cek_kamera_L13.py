#!/usr/bin/env python3
"""Cek kamera tidak bergeser: rekaman cek vs frame referensi L12 terang.
   python cek_kamera_L13.py --cek L13_cek_kamera
Cara (sama dengan cek_susunan.py):
- piksel penanda K1-K5 (dan V1, V2): piksel kalibrasi_20261117.json (S00) dipindah dengan ORB S00 -> L12_terang.
- geser per penanda: phase correlation patch 128 px (gambar abu-abu) L12 -> cek.
- geser global: phase correlation tepi Sobel gambar penuh + ORB/RANSAC (putar, skala, geser).
- kasur: tepi gelap (abu < 50) di kolom x=800, 850 dan baris y=500.
- solatip: patch 128 px pada titik V1, V2 (garis solatip lantai) dan patch tepi kasur.
Keluaran: <out>/cek/cek_kamera_<cek>.csv, tumpuk_L12_<cek>.png, penanda_L12_<cek>.png."""
import argparse, csv, json, os
import numpy as np, cv2

H = os.path.expanduser
ap = argparse.ArgumentParser()
ap.add_argument("--cek", default="L13_cek_kamera")
ap.add_argument("--out", default=H("~/ta/data_L01-L12/L13"))
ap.add_argument("--ref", default=H("~/ta/data_L01-L12/L12/L12_terang/L12_terang_awal.png"))
a = ap.parse_args()
OUT = f"{a.out}/cek"; os.makedirs(OUT, exist_ok=True)
NM = ["K1", "K2", "K3", "K4", "K5", "V1", "V2"]
PX = json.load(open(H("~/ta/seg_3d_map/kalibrasi_20261117.json")))["piksel"]
S00 = cv2.cvtColor(cv2.imread(H("~/ta/scan_20261117/S00/S00_awal.png")), cv2.COLOR_BGR2GRAY)
IR = cv2.imread(a.ref); IC = cv2.imread(f"{a.out}/{a.cek}/{a.cek}_awal.png")
GR, GC = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (IR, IC))
rows = []
add = lambda jenis, nilai: rows.append(dict(jenis=jenis, nilai=nilai))


def orb(A, B):
    o = cv2.ORB_create(5000); ka, da = o.detectAndCompute(A, None); kb, db = o.detectAndCompute(B, None)
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3)
    return M, int(inl.sum())


def patch(A, B, u, v, s=128):
    w = cv2.createHanningWindow((s, s), cv2.CV_32F)
    u0 = min(max(u - s // 2, 0), A.shape[1] - s); v0 = min(max(v - s // 2, 0), A.shape[0] - s)
    return cv2.phaseCorrelate(A[v0:v0+s, u0:u0+s].astype(np.float32), B[v0:v0+s, u0:u0+s].astype(np.float32), w)


add("ukuran_cek", f"{IC.shape[1]}x{IC.shape[0]}x{IC.shape[2]}")
add("kecerahan", f"L12_terang={GR.mean():.2f};{a.cek}={GC.mean():.2f}")
M0, n0 = orb(S00, GR)
PXR = [tuple(int(round(x)) for x in M0 @ np.array([u, v, 1.0])) for u, v in PX]
add("piksel_penanda_L12", ";".join(f"{n}=({u},{v})" for n, (u, v) in zip(NM, PXR)) + f";ORB_inlier={n0}")
t = lambda g: cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
(dx, dy), r = cv2.phaseCorrelate(t(GR.astype(np.float32)), t(GC.astype(np.float32)),
                                 cv2.createHanningWindow(GR.shape[::-1], cv2.CV_32F))
add("geser_penuh_fase", f"dx={dx:.2f};dy={dy:.2f};total={np.hypot(dx, dy):.2f};respons={r:.3f}")
M, ni = orb(GR, GC)
add("orb", f"inlier={ni};putar_deg={np.degrees(np.arctan2(M[1, 0], M[0, 0])):.3f};"
           f"skala={np.hypot(M[0, 0], M[1, 0]):.4f};tx={M[0, 2]:.2f};ty={M[1, 2]:.2f}")
maks = 0.0
for n, (u, v) in zip(NM, PXR):
    (dx, dy), r = patch(GR, GC, u, v)
    po = M @ np.array([u, v, 1.0]); go = float(np.hypot(po[0] - u, po[1] - v))
    add(f"geser_{n}", f"fase dx={dx:.2f};dy={dy:.2f};total={np.hypot(dx, dy):.2f};respons={r:.2f};"
                      f"ORB_di_titik={go:.2f}")
    if n.startswith("K"): maks = max(maks, float(np.hypot(dx, dy)), go)
for nama, (u, v) in {"kasur_tepi_kiri": (800, 450), "kasur_tepi_kanan": (850, 450), "kasur_baris500": (900, 500)}.items():
    (dx, dy), r = patch(GR, GC, u, v)
    add(f"geser_{nama}", f"dx={dx:.2f};dy={dy:.2f};total={np.hypot(dx, dy):.2f};respons={r:.2f}")
for nama, G in (("L12_terang", GR), (a.cek, GC)):
    for x in (800, 850):
        d = np.where(G[300:680, x] < 50)[0]
        add(f"kasur_tepi_kolom_x{x}", f"{nama};" + (f"{300+d.min()}-{300+d.max()}" if len(d) else "tidak ada"))
    d = np.where(G[500, 700:1050] < 50)[0]
    add("kasur_tepi_baris_y500", f"{nama};" + (f"{700+d.min()}-{700+d.max()}" if len(d) else "tidak ada"))
add("geser_maks_penanda_K_px", f"{maks:.2f}")
with open(f"{OUT}/cek_kamera_{a.cek}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["jenis", "nilai"]); w.writeheader(); w.writerows(rows)
cv2.imwrite(f"{OUT}/tumpuk_L12_{a.cek}.png", cv2.addWeighted(IR, 0.5, IC, 0.5, 0))
im = []
for n, (u, v) in zip(NM, PXR):
    u0 = min(max(u - 60, 0), 1160); v0 = min(max(v - 60, 0), 600); tt = []
    for I in (IR, IC):
        c = cv2.resize(I[v0:v0+120, u0:u0+120], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.drawMarker(c, ((u-u0)*2, (v-v0)*2), (0, 255, 0), cv2.MARKER_CROSS, 20, 1); tt.append(c)
    rr = np.hstack(tt); cv2.putText(rr, f"{n} kiri=L12 kanan=cek", (5, 25), 0, 0.7, (0, 0, 255), 2); im.append(rr)
cv2.imwrite(f"{OUT}/penanda_L12_{a.cek}.png", np.vstack(im))
for r_ in rows: print(r_["jenis"], r_["nilai"])
