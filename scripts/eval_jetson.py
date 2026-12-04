#!/usr/bin/env python3
"""Evaluasi ulang best.pt di Jetson (uji terang & uji redup terpisah) + ukur kecepatan. TIDAK melatih.

  source ~/ta/venv_ta/bin/activate
  python scripts/eval_jetson.py eval  --device 0      (bila CUBLAS gagal: --device cpu)
  python scripts/eval_jetson.py cepat --weights runs/.../weights/best.pt --device 0
  python scripts/eval_jetson.py cepat --weights runs/.../weights/best.engine --device 0

Keluaran: runs/L01-L13_seg_20261120/jetson_20261120/
"""
import argparse
import csv
import glob
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

TA = Path(__file__).resolve().parent.parent
RUN = TA / "runs" / "L01-L13_seg_20261120"
OUT = RUN / "jetson_20261120"
DS = TA / "data_L01-L12" / "yolo_seg_L01-L13_20261120"
UJI = {"uji_terang": "test_terang", "uji_redup": "test_redup"}


def yaml_lokal(sub):
    import runpy
    names = runpy.run_path(str(TA / "seg_3d_map" / "kelas_19.py"))["NAMES"]
    p = OUT / f"data_{sub}_lokal.yaml"
    p.write_text(f"path: {DS}\ntrain: images/train\nval: images/val\ntest: images/{sub}\nnc: {len(names)}\nnames:\n"
                 + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return p, names


def hitung_label(sub, nc):
    ng, no = [0] * nc, [0] * nc
    for f in glob.glob(str(DS / "labels" / sub / "*.txt")):
        ada = set()
        for ln in open(f):
            if ln.strip():
                c = int(ln.split()[0]); no[c] += 1; ada.add(c)
        for c in ada:
            ng[c] += 1
    return ng, no


def lingkungan():
    import torch, ultralytics, cv2, sys
    e = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
         "torch_file": torch.__file__, "opencv": cv2.__version__, "python_prefix": sys.prefix,
         "cuda_tersedia": torch.cuda.is_available(), "platform": platform.platform()}
    try:
        e["gpu"] = torch.cuda.get_device_name(0)
    except Exception as x:
        e["gpu"] = f"[gagal: {x}]"
    try:
        import tensorrt; e["tensorrt"] = tensorrt.__version__
    except Exception:
        e["tensorrt"] = None
    try:
        e["nvpmodel"] = os.popen("nvpmodel -q 2>/dev/null").read().strip().splitlines()[0]
    except Exception:
        e["nvpmodel"] = "[isi]"
    for k, p in [("gpu_max_hz", "/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/max_freq"),
                 ("cpu_max_khz", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
                 ("cpu_governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")]:
        try:
            e[k] = open(p).read().strip()
        except Exception:
            e[k] = "[isi]"
    e["jetson_clocks"] = "[isi] (perlu sudo untuk dicek)"
    e["beban_lain"] = os.popen("ps -eo pcpu,args --sort=-pcpu | sed -n 2,4p").read().strip()
    return e


def cmd_eval(a):
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    w = Path(a.weights).resolve()
    ringkas = {"weights": str(w.relative_to(TA)), "device": a.device, "label": a.label, "batch": a.batch, "half": a.half, "lingkungan": lingkungan()}
    colab = json.load(open(RUN / "hasil_uji.json"))
    for nama, sub in UJI.items():
        yml, names = yaml_lokal(sub)
        nc = len(names)
        m = YOLO(str(w), task="segment")
        kw = {"quantize": 16} if a.half else {}
        r = m.val(data=str(yml), split="test", imgsz=640, batch=a.batch, device=a.device, project=str(OUT),
                  name=f"{nama}_{a.label}", exist_ok=False, plots=True, verbose=False, **kw)
        tot = {k: float(v) for k, v in r.results_dict.items()}
        ringkas[nama] = {"total": tot, "speed_ms_val": r.speed,
                         "colab_total": colab[nama]["total"],
                         "selisih_jetson_minus_colab": {k: tot[k] - colab[nama]["total"][k] for k in tot if k in colab[nama]["total"]}}
        ng, no = hitung_label(sub, nc)
        rows = []
        for jenis, met in [("kotak", r.box), ("mask", r.seg)]:
            idx = {int(c): j for j, c in enumerate(met.ap_class_index)}
            for c in range(nc):
                j = idx.get(c)
                rows.append({"jenis": jenis, "id": c, "kelas": names[c], "gambar_uji": ng[c], "objek_uji": no[c],
                             "presisi": "" if j is None else round(float(met.p[j]), 4),
                             "recall": "" if j is None else round(float(met.r[j]), 4),
                             "mAP50": "" if j is None else round(float(met.ap50[j]), 4),
                             "mAP50-95": "" if j is None else round(float(met.ap[j]), 4),
                             "catatan": "tidak ada di subset uji" if no[c] == 0 else ""})
        p = OUT / f"per_kelas_{nama}_{a.label}.csv"
        with open(p, "w", newline="") as fo:
            wr = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
        print(nama, json.dumps(ringkas[nama]["total"], indent=1))
    json.dump(ringkas, open(OUT / f"hasil_uji_jetson_{a.label}.json", "w"), indent=1)


def cmd_cepat(a):
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = sorted(glob.glob(str(DS / "images" / "test_terang" / "*.png")) + glob.glob(str(DS / "images" / "test_redup" / "*.png")))
    m = YOLO(a.weights, task="segment")
    kw = dict(imgsz=640, device=a.device, verbose=False)
    if a.half:
        kw["quantize"] = 16
    for i in range(a.warmup):
        m.predict(imgs[i % len(imgs)], **kw)
    pre, inf, post, wall = [], [], [], []
    for _ in range(a.putaran):
        for f in imgs:
            t0 = time.perf_counter()
            r = m.predict(f, **kw)[0]
            wall.append(1000 * (time.perf_counter() - t0))
            pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    st = lambda v: {"rata": float(np.mean(v)), "median": float(np.median(v)), "sd": float(np.std(v)), "min": float(np.min(v)), "maks": float(np.max(v))}
    total = [p + i + q for p, i, q in zip(pre, inf, post)]
    h = {"weights": str(Path(a.weights).resolve().relative_to(TA)), "device": a.device, "half": a.half, "imgsz": 640,
         "gambar": len(imgs), "putaran": a.putaran, "n_ukur": len(wall), "pemanasan": a.warmup,
         "praproses_ms": st(pre), "inferensi_ms": st(inf), "pascaproses_ms": st(post), "total_3_tahap_ms": st(total),
         "FPS_dari_rata_total_3_tahap": 1000 / float(np.mean(total)),
         "wall_ms_predict": st(wall), "FPS_wall": 1000 / float(np.mean(wall)),
         "lingkungan": lingkungan(), "waktu": time.strftime("%Y-%m-%d %H:%M:%S")}
    nama = f"kecepatan_{Path(a.weights).suffix.strip('.')}_{a.label}.json"
    json.dump(h, open(OUT / nama, "w"), indent=1)
    print(nama, json.dumps({k: h[k] for k in ["praproses_ms", "inferensi_ms", "pascaproses_ms", "total_3_tahap_ms",
                                              "FPS_dari_rata_total_3_tahap", "FPS_wall"]}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("perintah", choices=["eval", "cepat"])
    ap.add_argument("--weights", default=str(RUN / "weights" / "best.pt"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--putaran", type=int, default=5)
    ap.add_argument("--label", default=None, help="akhiran nama berkas; bawaan cpu/gpu")
    a = ap.parse_args()
    a.label = a.label or ("cpu" if a.device == "cpu" else "gpu")
    cmd_eval(a) if a.perintah == "eval" else cmd_cepat(a)


if __name__ == "__main__":
    main()
