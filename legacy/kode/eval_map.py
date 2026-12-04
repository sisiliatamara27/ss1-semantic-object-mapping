#!/usr/bin/env python3
"""
eval_map.py -- Hitung mAP model YOLOv8-seg pada dataset berlabel dan SIMPAN SEMUA hasilnya.

Contoh:
  python3 eval_map.py --model ~/yolov8n-seg.pt  --data ~/dataset/data.yaml --split val --note "COCO baseline"
  python3 eval_map.py --model ~/best.engine --data ~/dataset/data.yaml --imgsz 640 --note "model 23 kelas v1"

Catatan: mAP butuh gambar + label (format YOLO-seg) buatanmu sendiri. Model .pt paling mudah;
.engine (TensorRT) bisa, tapi imgsz harus sama dengan saat export.

Keluaran di <out>/map_<tanggal_jam>/ :
  hasil_per_kelas.csv    tiap kelas: jumlah gambar, jumlah objek (label), jumlah prediksi, P, R, mAP50, mAP50-95 (kotak & mask)
  ringkasan.json / .txt  mAP keseluruhan, kecepatan, parameter, daftar kelas tanpa data, kelas terlemah
  daftar_objek.txt       semua kelas yang ada/tidak ada di dataset dan objek yang terdeteksi
  (+ kurva PR, confusion matrix, gambar prediksi bawaan ultralytics)
dan satu baris ditambahkan ke <out>/log_map.csv (riwayat semua percobaan mAP).
"""
import argparse, csv, glob, json, os, sys, time
from collections import Counter


def _get(o, name, default=None):
    return getattr(o, name, default)


def _class_row(m, k):
    """(P, R, AP50, AP50-95) kelas ke-k pada satu objek metrik ultralytics, atau None."""
    try:
        p, r, a50, a = m.class_result(k)
        return float(p), float(r), float(a50), float(a)
    except Exception:
        return None


def count_labels(data_yaml_dict, split, names):
    """Hitung gambar & objek per kelas dari file label YOLO pada split yang dievaluasi."""
    import yaml
    root = data_yaml_dict.get("path") or os.path.dirname(data_yaml_dict["_file"])
    rel = data_yaml_dict[split]
    imgs = rel if os.path.isabs(rel) else os.path.join(root, rel)
    lab = imgs.replace(os.sep + "images", os.sep + "labels") if os.sep + "images" in imgs else imgs
    n_obj, n_img = Counter(), Counter()
    files = glob.glob(os.path.join(lab, "**", "*.txt"), recursive=True)
    for f in files:
        seen = set()
        for line in open(f):
            parts = line.split()
            if parts:
                c = int(float(parts[0])); n_obj[c] += 1; seen.add(c)
        for c in seen: n_img[c] += 1
    return n_obj, n_img, len(files)


def count_predictions(save_dir, names):
    p = os.path.join(save_dir, "predictions.json")
    out = Counter()
    if os.path.exists(p):
        ids = [int(d["category_id"]) for d in json.load(open(p))]
        # sebagian versi ultralytics menulis category_id mulai dari 1 (bukan 0)
        off = 1 if ids and min(ids) >= 1 and max(ids) >= len(names) else 0
        for i in ids:
            out[i - off] += 1
    return out


def build_rows(res, names, n_obj, n_img, n_pred):
    box, seg = _get(res, "box"), _get(res, "seg")
    idx = [int(i) for i in (_get(box, "ap_class_index", []) if box is not None else [])]
    pos = {c: k for k, c in enumerate(idx)}
    rows = []
    for c in sorted(names):
        k = pos.get(c)
        b = _class_row(box, k) if (box is not None and k is not None) else None
        s = _class_row(seg, k) if (seg is not None and k is not None) else None
        rows.append({
            "id": c, "kelas": names[c],
            "gambar": n_img.get(c, 0), "objek_label": n_obj.get(c, 0), "prediksi": n_pred.get(c, 0),
            "box_P": b[0] if b else None, "box_R": b[1] if b else None, "box_mAP50": b[2] if b else None, "box_mAP50_95": b[3] if b else None,
            "mask_P": s[0] if s else None, "mask_R": s[1] if s else None, "mask_mAP50": s[2] if s else None, "mask_mAP50_95": s[3] if s else None,
            "ada_data": b is not None or n_obj.get(c, 0) > 0,
        })
    return rows


def fmt(v):
    return "" if v is None else f"{v:.4f}"


def save_all(out_dir, root, rows, summary, args):
    os.makedirs(out_dir, exist_ok=True)
    cols = ["id", "kelas", "gambar", "objek_label", "prediksi", "box_P", "box_R", "box_mAP50", "box_mAP50_95",
            "mask_P", "mask_R", "mask_mAP50", "mask_mAP50_95", "ada_data"]
    with open(os.path.join(out_dir, "hasil_per_kelas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r[c]) if isinstance(r[c], float) or r[c] is None and c not in ("kelas",) else r[c] for c in cols])
    json.dump({"ringkasan": summary, "per_kelas": rows}, open(os.path.join(out_dir, "ringkasan.json"), "w"), indent=2, ensure_ascii=False)

    ada = [r for r in rows if r["objek_label"] > 0]
    tanpa = [r["kelas"] for r in rows if r["objek_label"] == 0]
    lemah = sorted([r for r in ada if r["box_mAP50_95"] is not None], key=lambda r: r["box_mAP50_95"])[:5]
    L = [f"EVALUASI mAP  {summary['waktu']}", f"model  : {summary['model']}", f"data   : {summary['data']} (split {summary['split']})",
         f"gambar : {summary['n_gambar']}   objek berlabel: {summary['n_objek']}   imgsz={summary['imgsz']}   conf={summary['conf']}",
         f"catatan: {summary['catatan']}", "",
         f"KOTAK : mAP50={fmt(summary['box_mAP50'])}  mAP50-95={fmt(summary['box_mAP50_95'])}  P={fmt(summary['box_P'])}  R={fmt(summary['box_R'])}",
         f"MASK  : mAP50={fmt(summary['mask_mAP50'])}  mAP50-95={fmt(summary['mask_mAP50_95'])}  P={fmt(summary['mask_P'])}  R={fmt(summary['mask_R'])}",
         f"kecepatan (ms/gambar): praproses {summary['ms_pre']:.1f}  inferensi {summary['ms_inf']:.1f}  pascaproses {summary['ms_post']:.1f}", "",
         "Kelas terlemah (mAP50-95 kotak): " + ", ".join(f"{r['kelas']} ({r['box_mAP50_95']:.2f})" for r in lemah),
         "Kelas TANPA data di split ini (tidak bisa dinilai): " + (", ".join(tanpa) if tanpa else "-"), ""]
    L.append(f"{'kelas':<16}{'gbr':>5}{'obj':>6}{'pred':>6}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}   mask mAP50-95")
    for r in rows:
        L.append(f"{r['kelas']:<16}{r['gambar']:>5}{r['objek_label']:>6}{r['prediksi']:>6}{fmt(r['box_P']):>8}{fmt(r['box_R']):>8}{fmt(r['box_mAP50']):>8}{fmt(r['box_mAP50_95']):>10}   {fmt(r['mask_mAP50_95'])}")
    open(os.path.join(out_dir, "ringkasan.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    D = ["DAFTAR OBJEK", "", "Ada di dataset (jumlah objek berlabel -> jumlah prediksi model):"]
    D += [f"  {r['kelas']}: {r['objek_label']} -> {r['prediksi']}" for r in ada]
    D += ["", "Ada di daftar kelas tetapi TIDAK ada label di split ini:"] + [f"  {k}" for k in tanpa]
    D += ["", "Diprediksi model padahal tidak ada labelnya (kemungkinan salah deteksi atau label kurang):"]
    D += [f"  {r['kelas']}: {r['prediksi']} prediksi" for r in rows if r["objek_label"] == 0 and r["prediksi"] > 0] or ["  -"]
    open(os.path.join(out_dir, "daftar_objek.txt"), "w", encoding="utf-8").write("\n".join(D) + "\n")

    log = os.path.join(root, "log_map.csv")
    head = ["tanggal_jam", "folder", "model", "data", "split", "imgsz", "conf", "n_gambar", "n_objek",
            "box_mAP50", "box_mAP50_95", "mask_mAP50", "mask_mAP50_95", "box_P", "box_R", "ms_inferensi", "catatan"]
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(head)
        w.writerow([summary["waktu"], os.path.basename(out_dir), summary["model"], summary["data"], summary["split"],
                    summary["imgsz"], summary["conf"], summary["n_gambar"], summary["n_objek"],
                    fmt(summary["box_mAP50"]), fmt(summary["box_mAP50_95"]), fmt(summary["mask_mAP50"]), fmt(summary["mask_mAP50_95"]),
                    fmt(summary["box_P"]), fmt(summary["box_R"]), f"{summary['ms_inf']:.1f}", summary["catatan"]])
    return os.path.join(out_dir, "ringkasan.txt")


def evaluate(args, YOLO=None):
    import yaml
    if YOLO is None:
        from ultralytics import YOLO
    data = yaml.safe_load(open(os.path.expanduser(args.data))); data["_file"] = os.path.expanduser(args.data)
    names = data["names"]; names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    root = os.path.expanduser(args.out); stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(root, f"map_{stamp}"); os.makedirs(out_dir, exist_ok=True)

    model = YOLO(os.path.expanduser(args.model), task=getattr(args, "task", "segment"))
    res = model.val(data=data["_file"], split=args.split, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                    batch=args.batch, device=args.device, plots=True, save_json=True,
                    project=out_dir, name="ultralytics", exist_ok=True, verbose=False)
    n_obj, n_img, n_files = count_labels(data, args.split, names)
    n_pred = count_predictions(str(_get(res, "save_dir", os.path.join(out_dir, "ultralytics"))), names)
    rows = build_rows(res, names, n_obj, n_img, n_pred)
    box, seg = _get(res, "box"), _get(res, "seg")
    sp = _get(res, "speed", {}) or {}
    g = lambda m, a: float(_get(m, a)) if m is not None and _get(m, a) is not None else None
    summary = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "model": os.path.expanduser(args.model), "data": data["_file"],
               "split": args.split, "imgsz": args.imgsz, "conf": args.conf, "catatan": args.note,
               "n_gambar": n_files, "n_objek": int(sum(n_obj.values())),
               "box_mAP50": g(box, "map50"), "box_mAP50_95": g(box, "map"), "box_P": g(box, "mp"), "box_R": g(box, "mr"),
               "mask_mAP50": g(seg, "map50"), "mask_mAP50_95": g(seg, "map"), "mask_P": g(seg, "mp"), "mask_R": g(seg, "mr"),
               "ms_pre": float(sp.get("preprocess", 0)), "ms_inf": float(sp.get("inference", 0)), "ms_post": float(sp.get("postprocess", 0))}
    path = save_all(out_dir, root, rows, summary, args)
    return out_dir, path, summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".pt atau .engine")
    ap.add_argument("--data", required=True, help="data.yaml dataset berlabel (format YOLO-seg)")
    ap.add_argument("--split", default="val", help="val atau test")
    ap.add_argument("--task", default="segment", choices=["segment", "detect"], help="detect untuk model kotak biasa (mis. deteksi jatuh)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001, help="ambang rendah standar untuk hitung mAP (jangan dinaikkan)")
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--batch", type=int, default=1, help="engine TensorRT biasanya batch 1")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="~/ros2_ws/bukti")
    ap.add_argument("--note", default="evaluasi mAP")
    a = ap.parse_args()
    out_dir, txt, *_ = evaluate(a)
    print(open(txt, encoding="utf-8").read())
    print("Semua hasil tersimpan di:", out_dir)


if __name__ == "__main__":
    main()
