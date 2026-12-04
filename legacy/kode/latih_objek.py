#!/usr/bin/env python3
"""
latih_objek.py -- Latih YOLOv8-seg untuk 20 kelas (jalankan di Colab GPU T4).

Dua tahap:
  tahap 1  data sendiri + publik, dari bobot COCO (yolov8s-seg.pt)      -> model belajar bentuk umum benda
  tahap 2  fine-tune HANYA data sendiri, dari best.pt tahap 1, lr kecil  -> menyesuaikan ke kamar kos/ZED 2

Contoh:
  python latih_objek.py --tahap 1 --data /content/dataset/data.yaml --name objek19_v1
  python latih_objek.py --tahap 2 --data /content/dataset/data_own.yaml --model ta_runs/objek19_v1/weights/best.pt --name objek19_v1_ft
Setelah selesai, skrip mencetak perintah eval_map.py untuk val DAN test (angka laporan = test).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tahap", type=int, choices=[1, 2], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=None, help="bawaan: yolov8s-seg.pt (tahap 1)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="ta_runs")
    ap.add_argument("--epochs", type=int, default=None, help="bawaan 100 (tahap 1) atau 40 (tahap 2)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--patience", type=int, default=25)
    a = ap.parse_args(argv)
    import yaml
    y = yaml.safe_load(open(a.data))
    K.cek_names(y["names"], a.data)
    if a.tahap == 2 and not a.model:
        raise SystemExit("Tahap 2 butuh --model (best.pt hasil tahap 1).")
    model = a.model or "yolov8s-seg.pt"
    ep = a.epochs or (100 if a.tahap == 1 else 40)
    extra = {} if a.tahap == 1 else {"lr0": 0.002, "warmup_epochs": 1, "close_mosaic": 5}
    from ultralytics import YOLO
    m = YOLO(model)
    m.train(data=a.data, epochs=ep, imgsz=a.imgsz, batch=a.batch, patience=a.patience, project=a.project,
            name=a.name, seed=0, **extra)
    best = os.path.join(a.project, a.name, "weights", "best.pt")
    print("\nSELESAI. Model terbaik:", best)
    d = os.path.dirname(os.path.abspath(a.data))
    for sp in ("val", "test"):
        print(f"python eval_map.py --model {best} --data {os.path.join(d, 'data.yaml')} --split {sp} --out {a.project}/bukti --note \"{a.name} {sp}\"")


if __name__ == "__main__":
    main()
