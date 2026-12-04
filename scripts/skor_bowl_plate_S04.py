#!/usr/bin/env python3
"""Skor kelas bowl DAN plate untuk setiap deteksi di S04 (semua 601 frame yang dipakai peta v2).

deteksi.csv peta v2 hanya menyimpan kelas teratas. Skrip ini menjalankan ulang model yang SAMA dengan parameter yang SAMA
(parameter_ditetapkan.json: best.pt, conf 0,25, iou 0,7, imgsz 640, retina_masks, max_det 300, GPU venv_gpu), membaca SVO
berurutan, dan menyimpan vektor skor kelas (sebelum NMS, pada anchor yang dipertahankan NMS) untuk tiap deteksi.
Deteksi dicocokkan ke deteksi.csv lewat (frame, urutan instance); kecocokan kelas dan confidence diperiksa dan dilaporkan.
Gambar SVO dibaca dengan depth NONE (gambar kiri tidak bergantung pada mode depth).

  source ~/ta/venv_gpu/bin/activate && python scripts/skor_bowl_plate_S04.py
Keluaran: hasil/peta_v2_tambahan_20261122/bowl_plate/
"""
import csv, json, time
from pathlib import Path
import numpy as np

TA = Path(__file__).resolve().parent.parent
V2 = TA / "hasil/peta_semantik_v2_20261120"
P1 = json.load(open(TA / "hasil/peta_semantik_20261120/parameter_ditetapkan.json"))
OUT = TA / "hasil/peta_v2_tambahan_20261122/bowl_plate"; OUT.mkdir(parents=True, exist_ok=True)

import pyzed.sl as sl
import torch
from ultralytics import YOLO
import ultralytics.models.yolo.detect.predict as DP

model = YOLO(str(TA / P1["model"]))
names = model.names; nc = len(names)
inv = {v: k for k, v in names.items()}
ID_BOWL, ID_PLATE = inv["bowl"], inv["plate"]
STASH = {}
_orig = DP.nms.non_max_suppression


def nms_simpan(prediction, *a, **k):
    p = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
    sk = p[:, 4:4 + nc].clone()                       # (B, nc, N) skor kelas sebelum NMS
    k["return_idxs"] = True
    out, keep = _orig(prediction, *a, **k)
    STASH["skor"] = sk[0][:, keep[0].view(-1).long()].T.float().cpu().numpy() if len(keep[0]) else np.zeros((0, nc))
    return out


DP.nms.non_max_suppression = nms_simpan

init = sl.InitParameters()
init.set_from_svo_file(str(TA / "scan_20261117/S04/S04.svo2"))
init.svo_real_time_mode = False
init.depth_mode = sl.DEPTH_MODE.NONE
cam = sl.Camera()
assert cam.open(init) == sl.ERROR_CODE.SUCCESS, "gagal buka SVO"
img = sl.Mat()
rows, fr, t0 = [], 0, time.time()
while cam.grab() == sl.ERROR_CODE.SUCCESS:
    cam.retrieve_image(img, sl.VIEW.LEFT)
    bgr = np.ascontiguousarray(img.get_data()[:, :, :3])
    r = model.predict(bgr, conf=P1["conf"], iou=P1["iou"], imgsz=P1["imgsz"], retina_masks=P1["retina_masks"],
                      max_det=P1["max_det"], device=0, verbose=False)[0]
    sk = STASH["skor"]
    cls = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy(); xy = r.boxes.xyxy.cpu().numpy()
    assert len(sk) == len(cls)
    for i in range(len(cls)):
        rows.append(dict(frame=fr, instance=i, kelas=names[cls[i]], confidence=round(float(cf[i]), 4),
                         skor_bowl=round(float(sk[i, ID_BOWL]), 4), skor_plate=round(float(sk[i, ID_PLATE]), 4),
                         kelas_skor_tertinggi_ke2=names[int(np.argsort(sk[i])[-2])], skor_ke2=round(float(np.sort(sk[i])[-2]), 4),
                         x1=round(float(xy[i, 0]), 1), y1=round(float(xy[i, 1]), 1), x2=round(float(xy[i, 2]), 1), y2=round(float(xy[i, 3]), 1)))
    fr += 1
    if fr % 100 == 0:
        print(f"frame {fr} ({time.time() - t0:.0f} dtk)", flush=True)
cam.close()

# cocokkan ke deteksi.csv peta v2
det = list(csv.DictReader(open(V2 / "S04/deteksi.csv")))
kunci = {(int(d["frame"]), int(d["instance"])): d for d in det}
baru = {(r["frame"], r["instance"]): r for r in rows}
cocok_kelas = sum(1 for k, d in kunci.items() if k in baru and baru[k]["kelas"] == d["kelas"])
selisih_conf = [abs(baru[k]["confidence"] - float(d["confidence"])) for k, d in kunci.items() if k in baru and baru[k]["kelas"] == d["kelas"]]
bowl = [dict(baru[(int(d["frame"]), int(d["instance"]))], x_ruang=float(d["x"]), y_ruang=float(d["y"]))
        for d in det if d["kelas"] == "bowl" and (int(d["frame"]), int(d["instance"])) in baru]
with open(OUT / "skor_semua_deteksi_S04.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(OUT / "skor_bowl_plate_deteksi_bowl_S04.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(bowl[0].keys())); w.writeheader(); w.writerows(bowl)


def st(v):
    v = np.array(v, float)
    return dict(n=len(v), min=round(float(v.min()), 4), median=round(float(np.median(v)), 4), rata=round(float(v.mean()), 4),
                maks=round(float(v.max()), 4)) if len(v) else dict(n=0)


acuan = (3.5, 3.04)
ring = dict(
    frame_dibaca=fr, frame_peta_v2=json.load(open(V2 / "S04/info.json"))["n_frame_diproses"],
    deteksi_ulang=len(rows), deteksi_peta_v2=len(det), cocok_frame_instance_kelas=cocok_kelas,
    selisih_conf_maks=round(max(selisih_conf), 5) if selisih_conf else None,
    bowl_deteksi_peta_v2=sum(d["kelas"] == "bowl" for d in det),
    bowl_frame_peta_v2=len({d["frame"] for d in det if d["kelas"] == "bowl"}),
    plate_deteksi_peta_v2=sum(d["kelas"] == "plate" for d in det),
    plate_frame_peta_v2=len({d["frame"] for d in det if d["kelas"] == "plate"}),
    plate_frame_jalan_ulang=len({r["frame"] for r in rows if r["kelas"] == "plate"}),
    bowl_frame_jalan_ulang=len({r["frame"] for r in rows if r["kelas"] == "bowl"}),
    bowl_jarak_ke_acuan_piring_m=st([np.hypot(b["x_ruang"] - acuan[0], b["y_ruang"] - acuan[1]) for b in bowl]),
    skor_bowl_pada_deteksi_bowl=st([b["skor_bowl"] for b in bowl]),
    skor_plate_pada_deteksi_bowl=st([b["skor_plate"] for b in bowl]),
    frame_skor_plate_ge_0_25=sum(b["skor_plate"] >= 0.25 for b in bowl),
    frame_skor_plate_gt_skor_bowl=sum(b["skor_plate"] > b["skor_bowl"] for b in bowl),
    kelas_ke2_pada_deteksi_bowl={k: sum(b["kelas_skor_tertinggi_ke2"] == k for b in bowl) for k in sorted({b["kelas_skor_tertinggi_ke2"] for b in bowl})},
    catatan="skor = skor kelas sigmoid YOLOv8 pada anchor yang dipertahankan NMS (bukan softmax; jumlah antar kelas tidak harus 1)",
    versi=dict(torch=torch.__version__, ultralytics=__import__("ultralytics").__version__, gpu=torch.cuda.get_device_name(0)))
json.dump(ring, open(OUT / "ringkasan_bowl_plate.json", "w"), indent=1)
print(json.dumps(ring, indent=1))
