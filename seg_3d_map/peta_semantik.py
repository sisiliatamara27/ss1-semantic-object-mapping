#!/usr/bin/env python3
"""Peta semantik dari satu rekaman SVO (ZED 2 tetap, tanpa SLAM), koordinat global ruangan.

Langkah per frame: gambar kiri -> YOLOv8-seg (CPU) -> titik 3D di dalam mask (depth NEURAL)
-> R,t dari kalibrasi.json -> posisi global (x, y, z). Deteksi dari banyak frame digabung per
kelas (jarak < --gabung m) supaya satu benda = satu objek. Status statis/dinamis dari kelas_aktif.py.

Keluaran (folder --out):
  deteksi_f<frame>.jpg        gambar deteksi frame pertama
  deteksi_perframe.csv        semua deteksi semua frame
  objek.csv                   objek gabungan (median posisi, jumlah frame terdeteksi)
  occupancy.npy / .png        grid 108 x 72 (5 cm), kode 0..3 seperti semantic_utils
  peta_atas.png               peta atas 5,4 x 3,6 m: zona, sekat, occupancy, objek, titik manual
  unified_map.json            format build_payload (semantic_utils.py), frame_id "room"
  banding_manual.csv          posisi otomatis vs ukuran manual (bila --manual diberikan)

Contoh:
  python peta_semantik.py --svo ~/ta/scan_20261111/s04/s04.svo2 --kal kalibrasi.json \
     --model ~/ta/best.pt --frame 60 --frames 30 --out ~/ta/hasil/2026-11-15_peta_s04 \
     --manual doll=1.6,2.4 plate=3.6,3.3 tupperware=3.6,1.2
"""
import argparse, csv, datetime, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kelas_aktif import NAMES, STATIC, cek_names

RUANG_X, RUANG_Y, RES = 5.4, 3.6, 0.05
GW, GH = int(round(RUANG_X / RES)), int(round(RUANG_Y / RES))   # 108 x 72
SEKAT_X, SEKAT_Y = 2.4, 1.8
TITIK = {"K1": (0, 0), "K2": (5.4, 0), "K3": (5.2, 2.7), "K4": (2.4, 1.8), "K5": (2.4, 0),
         "V1": (1.2, 1.8), "V2": (3.9, 2.7)}
Z_LANTAI, Z_MAKS = 0.05, 1.8      # titik z < 5 cm = lantai; 5 cm..1,8 m = penghalang
MIN_TITIK_SEL = 3                 # titik penghalang per sel (per frame) agar sel dianggap terisi


def zona(x, y):
    if not (0 <= x <= RUANG_X and 0 <= y <= RUANG_Y):
        return "luar_ruangan"
    if x < SEKAT_X:
        return "kamar"
    return "bawah_y<1.8" if y < SEKAT_Y else "bawah_y>=1.8"


def sel(x, y):
    ix, iy = np.floor(np.asarray(x) / RES).astype(int), np.floor(np.asarray(y) / RES).astype(int)
    ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
    return ix, iy, ok


def titik_mask(xyz, mask, erode_px=3):
    import cv2
    m = mask.astype(np.uint8)
    er = cv2.erode(m, np.ones((2 * erode_px + 1,) * 2, np.uint8))
    if er.sum() >= 50:
        m = er
    p = xyz[m.astype(bool)]
    n_mask = len(p)
    p = p[np.isfinite(p).all(1)]
    return p, n_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svo", required=True)
    ap.add_argument("--kal", required=True)
    ap.add_argument("--model", default=os.path.expanduser("~/ta/best.pt"))
    ap.add_argument("--frame", type=int, default=60)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--gabung", type=float, default=0.4, help="jarak gabung deteksi antar-frame (m)")
    ap.add_argument("--min-frac", type=float, default=0.5,
                    help="objek masuk Unified Map bila terdeteksi di >= fraksi frame ini")
    ap.add_argument("--manual", nargs="*", default=[], help="kelas=x,y ukuran manual")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import cv2, torch, ultralytics
    import pyzed.sl as sl
    from ultralytics import YOLO

    os.makedirs(a.out, exist_ok=True)
    kal = json.load(open(a.kal))
    R, t = np.array(kal["R"]), np.array(kal["t"])
    model = YOLO(os.path.expanduser(a.model))
    cek_names(model.names, a.model)
    sesi = os.path.basename(os.path.dirname(os.path.abspath(a.svo)))

    init = sl.InitParameters()
    init.set_from_svo_file(os.path.expanduser(a.svo))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS:
        raise SystemExit("Gagal buka SVO")
    cam.set_svo_position(a.frame)
    img, pc = sl.Mat(), sl.Mat()

    rows = []
    occ_hit = np.zeros((GH, GW), np.int32)     # jumlah frame sel terisi penghalang
    free_hit = np.zeros((GH, GW), np.int32)    # jumlah frame sel terlihat sebagai lantai
    n_frame, t_inf = 0, []
    for k in range(a.frames):
        if cam.grab() != sl.ERROR_CODE.SUCCESS:
            print("grab gagal, berhenti"); break
        fr = cam.get_svo_position()
        cam.retrieve_image(img, sl.VIEW.LEFT)
        cam.retrieve_measure(pc, sl.MEASURE.XYZ)
        bgr = img.get_data()[:, :, :3].copy()
        xyz = pc.get_data()[:, :, :3].copy()
        H, W = bgr.shape[:2]

        # occupancy dari seluruh awan titik (dicuplik tiap 2 piksel)
        p = xyz[::2, ::2].reshape(-1, 3)
        p = p[np.isfinite(p).all(1)]
        g = p @ R.T + t
        ix, iy, ok = sel(g[:, 0], g[:, 1])
        lantai = ok & (np.abs(g[:, 2]) < Z_LANTAI)
        hal = ok & (g[:, 2] >= Z_LANTAI) & (g[:, 2] <= Z_MAKS)
        c_h = np.zeros((GH, GW), np.int32); np.add.at(c_h, (iy[hal], ix[hal]), 1)
        c_f = np.zeros((GH, GW), np.int32); np.add.at(c_f, (iy[lantai], ix[lantai]), 1)
        occ_hit += c_h >= MIN_TITIK_SEL
        free_hit += (c_f > 0) & (c_h < MIN_TITIK_SEL)

        t0 = time.time()
        res = model.predict(bgr, imgsz=a.imgsz, conf=a.conf, device="cpu", retina_masks=True, verbose=False)[0]
        t_inf.append(time.time() - t0)
        if k == 0:
            cv2.imwrite(os.path.join(a.out, f"deteksi_f{fr}.jpg"), res.plot(line_width=2, font_size=14))
        if res.masks is not None:
            masks = res.masks.data.cpu().numpy() > 0.5
            for j in range(len(res.boxes)):
                c = int(res.boxes.cls[j]); cf = float(res.boxes.conf[j])
                m = masks[j]
                if m.shape != (H, W):
                    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                pts, n_mask = titik_mask(xyz, m)
                x1, y1, x2, y2 = (float(v) for v in res.boxes.xyxy[j])
                row = dict(sesi=sesi, frame=fr, kelas=NAMES[c], conf=round(cf, 3),
                           status="statis" if NAMES[c] in STATIC else "dinamis",
                           bx1=round(x1), by1=round(y1), bx2=round(x2), by2=round(y2),
                           piksel_mask=int(m.sum()), titik_valid=len(pts),
                           persen_depth_valid_mask=round(100 * len(pts) / max(n_mask, 1), 1))
                if len(pts) >= 30:
                    gp = pts @ R.T + t
                    med = np.median(gp, 0)
                    lo, hi = np.percentile(gp, 5, 0), np.percentile(gp, 95, 0)
                    row.update(x=round(float(med[0]), 4), y=round(float(med[1]), 4), z=round(float(med[2]), 4),
                               dim_x=round(float(hi[0] - lo[0]), 3), dim_y=round(float(hi[1] - lo[1]), 3),
                               z_atas=round(float(hi[2]), 3),
                               jarak_kamera_m=round(float(np.linalg.norm(np.median(pts, 0))), 3))
                rows.append(row)
        n_frame += 1
        print(f"frame {fr}: {0 if res.boxes is None else len(res.boxes)} deteksi, inferensi {t_inf[-1]:.2f} s")
    cam.close()

    # ---------- simpan deteksi per frame ----------
    kolom = []
    for r in rows:
        for c in r:
            if c not in kolom: kolom.append(c)
    with open(os.path.join(a.out, "deteksi_perframe.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=kolom or ["sesi"]); w.writeheader(); w.writerows(rows)

    # ---------- gabung antar-frame: per kelas, greedy berdasar jarak xy ----------
    klaster = []
    for r in sorted([r for r in rows if "x" in r], key=lambda r: -r["conf"]):
        best = None
        for c in klaster:
            if c["kelas"] != r["kelas"]: continue
            d = math.hypot(np.median(c["xs"]) - r["x"], np.median(c["ys"]) - r["y"])
            if d < a.gabung and (best is None or d < best[0]): best = (d, c)
        if best is None:
            klaster.append(dict(kelas=r["kelas"], xs=[r["x"]], ys=[r["y"]], zs=[r["z"]], conf=[r["conf"]],
                                frames={r["frame"]}, dx=[r["dim_x"]], dy=[r["dim_y"]], zt=[r["z_atas"]]))
        else:
            c = best[1]
            for key, v in (("xs", "x"), ("ys", "y"), ("zs", "z"), ("conf", "conf"),
                           ("dx", "dim_x"), ("dy", "dim_y"), ("zt", "z_atas")):
                c[key].append(r[v])
            c["frames"].add(r["frame"])
    objek = []
    for i, c in enumerate(sorted(klaster, key=lambda c: (-len(c["frames"]), c["kelas"]))):
        x, y = float(np.median(c["xs"])), float(np.median(c["ys"]))
        objek.append(dict(id=i, kelas=c["kelas"], status="statis" if c["kelas"] in STATIC else "dinamis",
                          x=round(x, 4), y=round(y, 4), z=round(float(np.median(c["zs"])), 4),
                          sd_x=round(float(np.std(c["xs"])), 4), sd_y=round(float(np.std(c["ys"])), 4),
                          dim_x=round(float(np.median(c["dx"])), 3), dim_y=round(float(np.median(c["dy"])), 3),
                          tinggi=round(max(float(np.median(c["zt"])), 0.0), 3),
                          conf_rata=round(float(np.mean(c["conf"])), 3),
                          n_frame_terdeteksi=len(c["frames"]), n_frame_total=n_frame,
                          masuk_peta=len(c["frames"]) >= a.min_frac * n_frame, zona=zona(x, y)))
    with open(os.path.join(a.out, "objek.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(objek[0].keys()) if objek else ["id"]); w.writeheader(); w.writerows(objek)
    di_peta = [o for o in objek if o["masuk_peta"]]

    # ---------- occupancy grid: 0 tidak diketahui, 1 bebas, 2 terisi statis, 3 terisi dinamis ----------
    half = n_frame / 2
    st = np.zeros((GH, GW), np.uint8)
    st[free_hit > half] = 1
    terisi = occ_hit > half
    st[terisi] = 2                     # penghalang tanpa kelas (meja, kardus) dianggap statis
    for o in sorted(di_peta, key=lambda o: o["status"] != "statis"):   # dinamis digambar terakhir
        x0, x1 = o["x"] - o["dim_x"] / 2, o["x"] + o["dim_x"] / 2
        y0, y1 = o["y"] - o["dim_y"] / 2, o["y"] + o["dim_y"] / 2
        ix0, iy0 = max(int(x0 / RES), 0), max(int(y0 / RES), 0)
        ix1, iy1 = min(int(x1 / RES), GW - 1), min(int(y1 / RES), GH - 1)
        if ix1 >= ix0 and iy1 >= iy0:
            st[iy0:iy1 + 1, ix0:ix1 + 1] = 2 if o["status"] == "statis" else 3
    np.save(os.path.join(a.out, "occupancy.npy"), st)
    hitung = {k: int((st == v).sum()) for k, v in (("tidak_diketahui", 0), ("bebas", 1),
                                                    ("terisi_statis", 2), ("terisi_dinamis", 3))}

    # ---------- Unified Map JSON (format semantic_utils.build_payload) ----------
    payload = {
        "timestamp": round(time.time(), 3), "frame_id": "room", "frame_index": int(a.frame),
        "sumber": dict(sesi=sesi, svo=os.path.basename(a.svo), frame_awal=a.frame, n_frame=n_frame,
                       model=os.path.abspath(os.path.expanduser(a.model)),
                       catatan="MODEL BANTU, bukan hasil resmi"),
        "objects": [{
            "id": o["id"], "class": o["kelas"], "confidence": o["conf_rata"],
            "position": {"x": o["x"], "y": o["y"], "z": o["z"]},
            "yaw": 0.0, "yaw_reliable": False,
            "dimensions": {"l": o["dim_x"], "w": o["dim_y"], "h": o["tinggi"]},
            "state": o["status"], "type": o["status"], "moving": False, "zone": o["zona"],
            "visible": True, "last_seen": o["n_frame_terdeteksi"]} for o in di_peta],
        "occupancy_grid": {
            "resolution": RES, "origin": [0.0, 0.0], "width": GW, "height": GH, "frame": "room",
            "kode": "0=tidak diketahui,1=bebas,2=terisi statis,3=terisi dinamis; baris 0 = y 0..0,05 m, kolom 0 = x 0..0,05 m",
            "data": "".join(map(str, st.ravel().tolist()))},
    }
    with open(os.path.join(a.out, "unified_map.json"), "w") as f:
        json.dump(payload, f, indent=1)

    # ---------- banding dengan ukuran manual ----------
    banding = []
    for s in a.manual:
        kls, xy = s.split("=")
        mx, my = (float(v) for v in xy.split(","))
        cand = [o for o in objek if o["kelas"] == kls]
        r = dict(kelas=kls, manual_x=mx, manual_y=my)
        if cand:
            o = min(cand, key=lambda o: math.hypot(o["x"] - mx, o["y"] - my))
            r.update(id=o["id"], sistem_x=o["x"], sistem_y=o["y"], selisih_x=round(o["x"] - mx, 4),
                     selisih_y=round(o["y"] - my, 4), e_p_m=round(math.hypot(o["x"] - mx, o["y"] - my), 4),
                     n_frame_terdeteksi=o["n_frame_terdeteksi"], n_frame_total=n_frame, conf_rata=o["conf_rata"])
        else:
            r.update(id="", sistem_x="", sistem_y="", selisih_x="", selisih_y="", e_p_m="",
                     n_frame_terdeteksi=0, n_frame_total=n_frame, conf_rata="")
        banding.append(r)
    if banding:
        with open(os.path.join(a.out, "banding_manual.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(banding[0].keys())); w.writeheader(); w.writerows(banding)

    # ---------- gambar ----------
    gambar_peta(st, objek, banding, os.path.join(a.out, "peta_atas.png"), sesi, n_frame, a.min_frac, a.conf)
    ringkas = dict(sesi=sesi, n_frame=n_frame, n_deteksi=len(rows),
                   n_deteksi_dengan_posisi=sum("x" in r for r in rows), n_objek=len(objek),
                   n_objek_di_peta=len(di_peta), sel=hitung,
                   inferensi_cpu_rata_s=round(float(np.mean(t_inf)), 3) if t_inf else None,
                   versi=dict(ultralytics=ultralytics.__version__, torch=torch.__version__,
                              numpy=np.__version__, opencv=cv2.__version__),
                   argumen=vars(a))
    with open(os.path.join(a.out, "ringkas.json"), "w") as f:
        json.dump(ringkas, f, indent=1)
    print(json.dumps(ringkas, indent=1))


def gambar_peta(st, objek, banding, path, sesi, n_frame, min_frac, conf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    BIRU, ORANYE = "#2a78d6", "#eb6834"
    fig, ax = plt.subplots(figsize=(11, 7.8), dpi=130)
    cmap = ListedColormap(["#f2f2f0", "#ffffff", "#9a9a96", "#f6c3ad"])
    ax.imshow(st, cmap=cmap, vmin=0, vmax=3, origin="lower", extent=(0, RUANG_X, 0, RUANG_Y),
              interpolation="nearest")
    ax.plot([0, RUANG_X, RUANG_X, 0, 0], [0, 0, RUANG_Y, RUANG_Y, 0], color="#0b0b0b", lw=2)
    ax.plot([SEKAT_X, SEKAT_X], [0, RUANG_Y], color="#0b0b0b", lw=1.5, ls="--")
    ax.plot([SEKAT_X, RUANG_X], [SEKAT_Y, SEKAT_Y], color="#0b0b0b", lw=1.5, ls="--")
    for txt, (x, y) in (("kamar (x<2,4)", (1.2, -0.12)), ("zona bawah y<1,8", (3.9, -0.12)),
                        ("zona bawah y≥1,8", (3.9, 3.75))):
        ax.text(x, y, txt, ha="center", va="center", fontsize=10, color="#52514e", style="italic")
    for n, (x, y) in TITIK.items():
        ax.plot(x, y, marker="+", color="#52514e", ms=9, mew=1.5)
        ax.annotate(n, (x, y), xytext=(4, -11), textcoords="offset points", fontsize=8, color="#52514e")
    for o in objek:
        if not (0 <= o["x"] <= RUANG_X and 0 <= o["y"] <= RUANG_Y):
            continue
        s = o["status"] == "statis"; warna = BIRU if s else ORANYE
        if o["masuk_peta"]:
            ax.plot(o["x"], o["y"], marker="s" if s else "o", ms=9, color=warna, mec="white", mew=1.5, zorder=5)
            lbl = f'{o["id"]}:{o["kelas"]} ({o["status"]})'
        else:   # terdeteksi < min_frac frame: simbol berongga, tidak masuk Unified Map
            ax.plot(o["x"], o["y"], marker="s" if s else "o", ms=8, mfc="none", mec=warna, mew=1.8, zorder=5)
            lbl = f'{o["id"]}:{o["kelas"]} {o["n_frame_terdeteksi"]}/{o["n_frame_total"]} fr'
        ax.annotate(lbl, (o["x"], o["y"]), xytext=(7, 5),
                    textcoords="offset points", fontsize=8.5, color="#0b0b0b", zorder=6)
    for b in banding:
        ax.plot(b["manual_x"], b["manual_y"], marker="x", color="#0b0b0b", ms=9, mew=2, zorder=5)
        ax.annotate(f'manual {b["kelas"]}', (b["manual_x"], b["manual_y"]), xytext=(7, -12),
                    textcoords="offset points", fontsize=8, color="#52514e")
        if b["sistem_x"] != "":
            ax.plot([b["manual_x"], b["sistem_x"]], [b["manual_y"], b["sistem_y"]], color="#0b0b0b", lw=1, ls=":")
    ax.set_xlim(-0.2, RUANG_X + 0.2); ax.set_ylim(RUANG_Y + 0.3, -0.25)   # O di pojok kiri-atas
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_xticks(np.arange(0, RUANG_X + 0.01, 0.6)); ax.set_yticks(np.arange(0, RUANG_Y + 0.01, 0.6))
    for sp in ax.spines.values(): sp.set_color("#c3c2b7")
    ax.set_title(f"Peta semantik {sesi} ({n_frame} frame, conf {conf:.2f}) - MODEL BANTU, bukan hasil resmi", fontsize=11)
    leg = [Line2D([], [], marker="s", ls="", color=BIRU, ms=9, label="objek statis"),
           Line2D([], [], marker="o", ls="", color=ORANYE, ms=9, label="objek dinamis"),
           Line2D([], [], marker="o", ls="", mfc="none", mec="#52514e", mew=1.8, ms=8,
                  label=f"terdeteksi < {int(min_frac*100)}% frame\n(tidak masuk Unified Map)"),
           Line2D([], [], marker="x", ls="", color="#0b0b0b", ms=9, mew=2, label="ukuran manual"),
           Line2D([], [], ls="--", color="#0b0b0b", label="garis sekat"),
           Patch(fc="#ffffff", ec="#c3c2b7", label="sel bebas"),
           Patch(fc="#9a9a96", label="sel terisi statis / tanpa kelas"),
           Patch(fc="#f6c3ad", label="sel terisi dinamis"),
           Patch(fc="#f2f2f0", ec="#c3c2b7", label="tidak diketahui")]
    ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5, frameon=False)
    fig.text(0.01, 0.01, f"Grid {GW} x {GH} sel, 5 cm. Objek tampil bila terdeteksi di >= {int(min_frac*100)}% frame. "
             "Sel terisi = titik 5 cm-1,8 m di atas lantai pada > 50% frame.", fontsize=7.5, color="#52514e")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
