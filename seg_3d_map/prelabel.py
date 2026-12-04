#!/usr/bin/env python3
"""
prelabel.py -- Pra-label foto BARU dengan model yang sudah dilatih, supaya di Label Studio kamu tinggal
MEMPERBAIKI mask (bukan menggambar dari nol).

Keluaran (<out>/):
  labels/*.txt            poligon YOLO-seg tiap foto (cadangan, bisa dipakai langsung bila sudah dicek)
  tasks_prelabel.json     impor ke Label Studio: tiap foto sudah berisi "prediksi" poligon
  laporan_prelabel.txt    jumlah objek terdeteksi per kelas

PENTING:
  * Impor ke proyek Label Studio BARU (konfigurasi PolygonLabels 20 kelas yang sama), berisi foto yang belum dilabeli.
    Jangan impor ke proyek yang sudah berisi foto yang sama (akan terduplikasi).
  * --url-prefix harus sama dengan isi data.image tugas yang sudah ada. Cara cek: di Label Studio, Export -> JSON,
    lihat nilai "image" salah satu tugas (mis. "/data/local-files/?d=foto_baru/"). Isi awalannya tanpa nama file.
  * --from-name = nama tag PolygonLabels pada konfigurasi (bawaan "label"); --to-name = nama tag Image (bawaan "image").
  * Pra-label bukan label final: setiap foto tetap harus diperiksa dan diperbaiki sebelum dipakai melatih.

Contoh:
  python prelabel.py --model best.pt --images ~/foto_baru --out ~/prelabel --conf 0.30 \\
      --url-prefix "/data/local-files/?d=foto_baru/" --skip-labeled ~/dataset/labels/train
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def sederhanakan(poly_xy_norm, W, H, eps_px=1.5):
    """poly (N,2) ternormalisasi -> poligon lebih sedikit titik (tetap ternormalisasi) atau None."""
    import cv2
    pts = (np.asarray(poly_xy_norm, dtype=np.float32) * [W, H]).astype(np.float32).reshape(-1, 1, 2)
    if len(pts) < 3:
        return None
    ap = cv2.approxPolyDP(pts, eps_px, True).reshape(-1, 2)
    if len(ap) < 3:
        return None
    return np.clip(ap / [W, H], 0, 1)


def ke_label_yolo(instances):
    """instances: list (nama_kelas, skor, poly(N,2) ternormalisasi) -> isi file label YOLO-seg."""
    out = []
    for nama, _, poly in instances:
        out.append(f"{K.ID_OF[nama]} " + " ".join(f"{v:.6f}" for v in np.asarray(poly).reshape(-1)))
    return "\n".join(out) + ("\n" if out else "")


def ke_tugas_ls(ref_gambar, W, H, instances, from_name="label", to_name="image", versi="prelabel-v1"):
    """Satu tugas Label Studio dengan prediksi poligon (koordinat dalam persen)."""
    hasil = []
    for i, (nama, skor, poly) in enumerate(instances):
        pts = (np.asarray(poly) * 100.0).round(3).tolist()
        hasil.append({"id": f"p{i}", "type": "polygonlabels", "from_name": from_name, "to_name": to_name,
                      "original_width": int(W), "original_height": int(H), "image_rotation": 0,
                      "value": {"points": pts, "closed": True, "polygonlabels": [nama]}, "score": round(float(skor), 4)})
    rata = float(np.mean([h["score"] for h in hasil])) if hasil else 0.0
    return {"data": {"image": ref_gambar},
            "predictions": [{"model_version": versi, "score": round(rata, 4), "result": hasil}]}


def prediksi_gambar(model, path, conf, imgsz, device=None):
    import cv2
    img = cv2.imread(path)
    H, W = img.shape[:2]
    r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False, device=device)[0]
    inst = []
    if r.masks is not None:
        names = r.names
        for poly, c, s in zip(r.masks.xyn, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            nm = names[int(c)]
            if nm not in K.ID_OF:
                continue
            p = sederhanakan(poly, W, H)
            if p is not None:
                inst.append((nm, s, p))
    return W, H, inst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.30, help="rendah sedikit agar objek tidak terlewat; kelebihan tinggal dihapus")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--url-prefix", default="", help="awalan data.image Label Studio (lihat bantuan di atas)")
    ap.add_argument("--from-name", default="label")
    ap.add_argument("--to-name", default="image")
    ap.add_argument("--skip-labeled", default=None, help="folder labels yang sudah ada; foto bernama sama dilewati")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    model = YOLO(a.model)
    K.cek_names(model.names, "model " + a.model)
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    sudah = set(os.path.splitext(f)[0] for f in os.listdir(a.skip_labeled)) if a.skip_labeled else set()
    files = sorted(f for f in os.listdir(a.images) if os.path.splitext(f)[1].lower() in IMG)
    tugas, per_kelas, dilewati, kosong = [], {n: 0 for n in K.NAMES}, 0, 0
    for f in files:
        stem = os.path.splitext(f)[0]
        if stem in sudah:
            dilewati += 1
            continue
        W, H, inst = prediksi_gambar(model, os.path.join(a.images, f), a.conf, a.imgsz, a.device)
        open(os.path.join(a.out, "labels", stem + ".txt"), "w").write(ke_label_yolo(inst))
        tugas.append(ke_tugas_ls(a.url_prefix + f, W, H, inst, a.from_name, a.to_name))
        kosong += 0 if inst else 1
        for nm, _, _ in inst:
            per_kelas[nm] += 1
    json.dump(tugas, open(os.path.join(a.out, "tasks_prelabel.json"), "w"), ensure_ascii=False)
    L = ["LAPORAN PRA-LABEL", f"foto diproses={len(tugas)} dilewati(sudah berlabel)={dilewati} tanpa deteksi={kosong}", "",
         f"{'id':>3} {'kelas':<12}{'objek':>7}"]
    L += [f"{i:>3} {n:<12}{per_kelas[n]:>7}" + ("   <- tidak terdeteksi sama sekali: periksa manual" if per_kelas[n] == 0 else "")
          for i, n in enumerate(K.NAMES)]
    open(os.path.join(a.out, "laporan_prelabel.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
