#!/usr/bin/env python3
"""Pemeriksaan satu susunan (terang vs redup, vs susunan pembanding, orang di frame 0/terakhir).
   python cek_susunan.py --susunan L02 --banding L01
Keluaran di ~/ta/data_L01-L12/<susunan>/cek/: cek_<susunan>.csv, potongan penanda dan zona (untuk dilihat),
gambar tumpuk dengan susunan pembanding, *_f0000.png dan *_fakhir.png.
- Kecerahan: rata-rata abu-abu (0-255) _awal.png.
- Geser kamera: phase correlation gambar penuh (tepi Sobel) dan patch 128 px di penanda; ORB + RANSAC
  (ekualisasi histogram) untuk putar/geser.
- Piksel penanda: piksel kalibrasi_20261117.json (S00) dipindah dengan transformasi ORB S00 -> gambar ini.
- Kasur: tepi gelap (abu < 50) di kolom x = 800 dan 850 sebagai cek perabot.
- Orang: SVO dibaca BERURUTAN dari frame 0, yolov8n-seg COCO kelas 0, conf 0,25, CPU."""
import argparse, csv, json, os
import numpy as np, cv2

H = os.path.expanduser
ap = argparse.ArgumentParser()
ap.add_argument("--susunan", required=True); ap.add_argument("--banding", required=True)
ap.add_argument("--root", default=H("~/ta/data_L01-L12"))
a = ap.parse_args()
S, B = a.susunan, a.banding
D = f"{a.root}/{S}"; OUT = f"{D}/cek"; os.makedirs(OUT, exist_ok=True)
NM = ["K1", "K2", "K3", "K4", "K5", "V1", "V2"]
PX = json.load(open(H("~/ta/seg_3d_map/kalibrasi_20261117.json")))["piksel"]
S00 = H("~/ta/scan_20261117/S00/S00_awal.png")
P = {"T": f"{D}/{S}_terang/{S}_terang_awal.png", "D": f"{D}/{S}_redup/{S}_redup_awal.png",
     "B": f"{a.root}/{B}/{B}_terang/{B}_terang_awal.png"}
I = {k: cv2.imread(v) for k, v in P.items()}; G = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in I.items()}
rows = []
add = lambda jenis, a_, b_, nilai: rows.append(dict(jenis=jenis, a=a_, b=b_, nilai=nilai))


def orb(A, Bm, eq=False):
    if eq: A, Bm = cv2.equalizeHist(A), cv2.equalizeHist(Bm)
    o = cv2.ORB_create(5000); ka, da = o.detectAndCompute(A, None); kb, db = o.detectAndCompute(Bm, None)
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3)
    return M, int(inl.sum())


def fase_penuh(A, Bm):
    t = lambda g: cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    w = cv2.createHanningWindow(A.shape[::-1], cv2.CV_32F)
    return cv2.phaseCorrelate(t(A.astype(np.float32)), t(Bm.astype(np.float32)), w)


def fase_patch(A, Bm, pts):
    w = cv2.createHanningWindow((128, 128), cv2.CV_32F); out = []
    for n, (u, v) in zip(NM, pts):
        u0 = min(max(u - 64, 0), A.shape[1] - 128); v0 = min(max(v - 64, 0), A.shape[0] - 128)
        (dx, dy), r = cv2.phaseCorrelate(A[v0:v0+128, u0:u0+128].astype(np.float32),
                                         Bm[v0:v0+128, u0:u0+128].astype(np.float32), w)
        out.append((n, dx, dy, r))
    return out


M0, n0 = orb(cv2.cvtColor(cv2.imread(S00), cv2.COLOR_BGR2GRAY), G["T"])
PXT = [tuple(int(round(x)) for x in M0 @ np.array([u, v, 1.0])) for u, v in PX]
add("piksel_penanda_di_terang", "S00", f"{S}_terang",
    ";".join(f"{n}=({u},{v})" for n, (u, v) in zip(NM, PXT)) + f";ORB_inlier={n0}")

for k, nama in (("T", f"{S}_terang"), ("D", f"{S}_redup")):
    add("kecerahan_awal", nama, "", f"{G[k].mean():.2f}")

for ka_, kb_, na, nb, eq in (("T", "D", f"{S}_terang", f"{S}_redup", True), ("B", "T", f"{B}_terang", f"{S}_terang", False)):
    (dx, dy), r = fase_penuh(G[ka_], G[kb_])
    add("geser_penuh_fase", na, nb, f"dx={dx:.2f};dy={dy:.2f};respons={r:.3f}")
    for n, dx, dy, r in fase_patch(G[ka_], G[kb_], PXT):
        add("geser_penanda_fase", na, nb, f"{n};dx={dx:.2f};dy={dy:.2f};respons={r:.2f}")
    M, ni = orb(G[ka_], G[kb_], eq)
    add("orb", na, nb, f"inlier={ni};putar_deg={np.degrees(np.arctan2(M[1,0],M[0,0])):.3f};"
                       f"skala={np.hypot(M[0,0],M[1,0]):.4f};tx={M[0,2]:.2f};ty={M[1,2]:.2f}")

for k, nama in (("B", f"{B}_terang"), ("T", f"{S}_terang")):
    for x in (800, 850):
        d = np.where(G[k][300:680, x] < 50)[0]
        add("kasur_tepi_baris", nama, "", f"x={x};{300+d.min()}-{300+d.max()}" if len(d) else f"x={x};tidak ada")
    d = np.where(G[k][500, 700:1050] < 50)[0]
    add("kasur_tepi_kolom", nama, "", f"y=500;{700+d.min()}-{700+d.max()}" if len(d) else "y=500;tidak ada")

# gambar bantu untuk pengamatan mata
cv2.imwrite(f"{OUT}/tumpuk_{B}_{S}_terang.png", cv2.addWeighted(I["B"], 0.5, I["T"], 0.5, 0))
rows_img = []
for n, (u, v) in zip(NM, PXT):
    u0 = min(max(u - 60, 0), 1160); v0 = min(max(v - 60, 0), 600); t = []
    for k in ("T", "D"):
        c = cv2.resize(I[k][v0:v0+120, u0:u0+120], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.drawMarker(c, ((u-u0)*2, (v-v0)*2), (0, 255, 0), cv2.MARKER_CROSS, 20, 1); t.append(c)
    r = np.hstack(t); cv2.putText(r, n, (5, 25), 0, 0.8, (0, 0, 255), 2); rows_img.append(r)
cv2.imwrite(f"{OUT}/penanda_terang_redup.png", np.vstack(rows_img))
for nama, (x0, y0, x1, y1, f) in {"atas": (500, 90, 960, 350, 2), "bawah": (150, 330, 1000, 680, 1.4),
                                  "rak": (790, 60, 930, 200, 3), "kiri": (480, 180, 700, 330, 3)}.items():
    for k in ("T", "D"):
        cv2.imwrite(f"{OUT}/zona_{nama}_{'terang' if k == 'T' else 'redup'}.png",
                    cv2.resize(I[k][y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC))

# orang di frame 0 dan terakhir (baca berurutan)
import pyzed.sl as sl
from ultralytics import YOLO
model = YOLO(H("~/ta/yolov8n-seg.pt"))
for kond in ("terang", "redup"):
    s = f"{S}_{kond}"; i = sl.InitParameters(); i.set_from_svo_file(f"{D}/{s}/{s}.svo2")
    i.depth_mode = sl.DEPTH_MODE.NONE; i.svo_real_time_mode = False
    c = sl.Camera(); assert c.open(i) == sl.ERROR_CODE.SUCCESS; m = sl.Mat(); n = 0; f0 = fl = None; pl = -1
    while c.grab() == sl.ERROR_CODE.SUCCESS:
        c.retrieve_image(m, sl.VIEW.LEFT); img = m.get_data()[:, :, :3].copy()
        if n == 0: f0 = img
        fl, pl = img, c.get_svo_position(); n += 1
    c.close()
    cv2.imwrite(f"{OUT}/{s}_f0000.png", f0); cv2.imwrite(f"{OUT}/{s}_fakhir.png", fl)
    for lbl, img in (("frame0", f0), (f"frame_terakhir(pos {pl})", fl)):
        r = model.predict(img, classes=[0], conf=0.25, device="cpu", verbose=False)[0]
        add("orang", s, lbl, f"{len(r.boxes)} {[round(float(x), 2) for x in r.boxes.conf]}")

with open(f"{OUT}/cek_{S}.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["jenis", "a", "b", "nilai"]); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
