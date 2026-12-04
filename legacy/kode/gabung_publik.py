#!/usr/bin/env python3
"""
gabung_publik.py -- Tambahkan data publik (COCO 2017 dan Open Images V7, label segmentasi) ke dataset 20 kelas,
HANYA ke folder train. Val/test tetap data kamar sendiri (supaya angka mAP jujur).

Jalankan di Colab (perlu internet), SETELAH siapkan_dataset.py membuat <ds>/ :
  pip install fiftyone opencv-python-headless
  python gabung_publik.py --ds /content/dataset --per-kelas 250

Aturan penting yang dipasang di skrip ini:
  * Hanya kelas AKTIF (kelas_aktif.py) yang punya padanan jelas yang diambil. Kelas yang tidak ada di data publik
    (hair_clip, bolster, water_gallon, dish_rack) dilaporkan sebagai "TIDAK ADA" -> harus dari foto sendiri.
  * "pillow" publik kadang memuat bantal guling; sesudah pra-label, periksa pillow vs bolster.
  * Gambar publik diberi awalan pub_ sehingga bisa dipisahkan (data_own.yaml untuk tahap fine-tune data sendiri).
  * Label publik hanya memuat kelas yang dipetakan; objek lain di gambar yang sama dianggap latar. Karena itu
    jumlah gambar publik dibatasi (--per-kelas) supaya tidak mendominasi data sendiri.
Keluaran: gambar+label di <ds>/{images,labels}/train/pub_*, data_own.yaml, train_own.txt,
          laporan_publik.txt, ATRIBUSI_PUBLIK.txt
"""
import argparse, os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K

# ---- padanan nama dataset publik -> kelas kita -------------------------------------------------------------
COCO_MAP = {
    "bed": "bed", "dining table": "table", "chair": "chair", "person": "person", "bottle": "bottle",
    "cup": "cup", "book": "book", "laptop": "laptop", "cell phone": "cell_phone",
    "backpack": "bag", "handbag": "bag", "fork": "fork", "knife": "knife", "spoon": "spoon",
    "bowl": "bowl", "teddy bear": "doll",
}
# Open Images: nama kandidat per kelas kita. Hanya nama yang benar-benar ada di daftar segmentasi OI yang dipakai
# (dicek saat dijalankan, lihat laporan_publik.txt).
OI_CANDIDATES = {
    "wardrobe": ["Wardrobe"], "door": ["Door"], "sandal": ["Sandal"], "shoe": ["Footwear", "Boot", "High heels"],
    "hanger": ["Clothes hanger", "Hanger", "Coat hanger"], "plate": ["Plate"], "bowl": ["Bowl", "Mixing bowl"],
    "pot": ["Saucepan", "Slow cooker", "Pressure cooker"], "frying_pan": ["Frying pan", "Wok"],
    "spoon": ["Spoon", "Tablespoon"], "spatula": ["Spatula"], "rice_ladle": ["Ladle"], "comb": ["Comb"],
    "doll": ["Doll"], "pillow": ["Pillow", "Cushion"], "tupperware": ["Lunch box", "Food storage containers"],
    "cup": ["Mug", "Coffee cup", "Teacup"], "bed": ["Bed"], "chair": ["Chair"], "bottle": ["Bottle"],
    "book": ["Book"], "laptop": ["Laptop"], "knife": ["Knife", "Kitchen knife"], "fork": ["Fork"],
    "bag": ["Backpack", "Handbag"], "cell_phone": ["Mobile phone"], "table": ["Table", "Desk", "Kitchen & dining room table"],
}
TIDAK_ADA_PUBLIK = ["hair_clip", "bolster", "water_gallon", "dish_rack"]  # tidak ada padanan yang layak: wajib foto sendiri


def _aktif(peta):
    """Buang padanan ke kelas yang tidak ada di daftar kelas aktif."""
    return {k: v for k, v in peta.items() if (v in K.ID_OF if isinstance(v, str) else True)}


COCO_MAP = _aktif(COCO_MAP)
OI_CANDIDATES = {k: v for k, v in OI_CANDIDATES.items() if k in K.ID_OF}


# ---- konversi mask -> poligon (dapat diuji tanpa fiftyone) -------------------------------------------------
def mask_ke_poligon(mask, bbox_rel, W, H, min_area_frac=1e-4, eps_px=1.5):
    """mask: array 2D bool/0-1 yang menutupi KOTAK objek (gaya fiftyone Detection.mask).
    bbox_rel: [x, y, w, h] relatif 0..1. Mengembalikan [x1,y1,x2,y2,...] ternormalisasi, atau None."""
    import cv2
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.ndim != 2 or m.sum() == 0:
        return None
    mh, mw = m.shape
    bx, by, bw, bh = bbox_rel
    sx, sy = bw * W / mw, bh * H / mh
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) * sx * sy < min_area_frac * W * H:
        return None
    c = cv2.approxPolyDP(c, eps_px / max(sx, sy, 1e-9), True).reshape(-1, 2)
    if len(c) < 3:
        return None
    xs = np.clip((bx * W + c[:, 0] * sx) / W, 0, 1)
    ys = np.clip((by * H + c[:, 1] * sy) / H, 0, 1)
    return [float(v) for p in zip(xs, ys) for v in p]


def baris_label(cls_id, poly):
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in poly)


# ---- pengambilan dari fiftyone -----------------------------------------------------------------------------
def _ukuran(sample):
    import cv2
    md = getattr(sample, "metadata", None)
    if md is not None and getattr(md, "width", None):
        return int(md.width), int(md.height)
    h, w = cv2.imread(sample.filepath).shape[:2]
    return w, h


def _simpan(sample, field, peta, ds, awalan, dipakai, hitung, maks_sisi=960):
    import cv2
    if sample.filepath in dipakai:
        return False
    dets = getattr(sample, field, None)
    if dets is None:
        return False
    W, H = _ukuran(sample)
    baris = []
    for d in dets.detections:
        nama = peta.get(str(d.label).lower())
        if nama is None or getattr(d, "mask", None) is None:
            continue
        if bool(getattr(d, "IsGroupOf", False)) or bool(getattr(d, "iscrowd", 0)):
            continue
        poly = mask_ke_poligon(d.mask, d.bounding_box, W, H)
        if poly:
            baris.append((K.ID_OF[nama], poly))
    if not baris:
        return False
    nm = f"pub_{awalan}_{os.path.splitext(os.path.basename(sample.filepath))[0]}"
    img = cv2.imread(sample.filepath)
    s = maks_sisi / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(ds, "images", "train", nm + ".jpg"), img)
    with open(os.path.join(ds, "labels", "train", nm + ".txt"), "w") as f:
        f.write("\n".join(baris_label(c, p) for c, p in baris) + "\n")
    dipakai.add(sample.filepath)
    for c, _ in baris:
        hitung[K.NAMES[c]] = hitung.get(K.NAMES[c], 0) + 1
    return True


def ambil_publik(ds, per_kelas):
    import fiftyone.zoo as foz
    from fiftyone.utils.openimages import get_segmentation_classes
    os.makedirs(os.path.join(ds, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(ds, "labels", "train"), exist_ok=True)
    hitung_coco, hitung_oi, catatan = {}, {}, []
    # COCO: satu putaran per kelas kita agar seimbang
    kelas_coco = {}
    for ck, ours in COCO_MAP.items():
        kelas_coco.setdefault(ours, []).append(ck)
    dipakai = set()
    for ours, daftar in kelas_coco.items():
        d = foz.load_zoo_dataset("coco-2017", split="train", label_types=["segmentations"], classes=daftar,
                                 max_samples=per_kelas, only_matching=False, shuffle=True, seed=51)
        n = sum(_simpan(s, "ground_truth", COCO_MAP, ds, "coco", dipakai, hitung_coco) for s in d)
        catatan.append(f"COCO {ours}: {n} gambar ditambahkan")
    # Open Images
    ada = {c.lower(): c for c in get_segmentation_classes()}
    peta_oi, tdk_oi, pakai_per_kelas = {}, [], {}
    sumber = dict(OI_CANDIDATES)
    for ours, cands in sumber.items():          # peta lengkap dibuat dulu agar label kelas lain di gambar yang sama ikut terambil
        pakai = [c for c in cands if c.lower() in ada]
        if not pakai:
            tdk_oi.append(ours)
            continue
        pakai_per_kelas[ours] = pakai
        for c in pakai:
            peta_oi[c.lower()] = ours
    for ours, pakai in pakai_per_kelas.items():
        d = foz.load_zoo_dataset("open-images-v7", split="train", label_types=["segmentations"], classes=pakai,
                                 max_samples=per_kelas, only_matching=False, shuffle=True, seed=51)
        n = sum(_simpan(s, "segmentations", peta_oi, ds, "oi", dipakai, hitung_oi) for s in d)
        catatan.append(f"OpenImages {ours} ({', '.join(pakai)}): {n} gambar ditambahkan")
    return hitung_coco, hitung_oi, catatan, tdk_oi


# ---- berkas pendamping -------------------------------------------------------------------------------------
def tulis_yaml_dan_daftar(ds):
    import yaml
    y = yaml.safe_load(open(os.path.join(ds, "data.yaml")))
    K.cek_names(y["names"], os.path.join(ds, "data.yaml"))
    tr = os.path.join(ds, "images", "train")
    own = sorted(os.path.join(os.path.abspath(tr), f) for f in os.listdir(tr)
                 if not f.startswith("pub_") and os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    open(os.path.join(ds, "train_own.txt"), "w").write("\n".join(own) + "\n")
    y2 = dict(y)
    y2["train"] = "train_own.txt"
    yaml.safe_dump(y2, open(os.path.join(ds, "data_own.yaml"), "w"), sort_keys=False, allow_unicode=True)
    return len(own)


def tulis_laporan(ds, hitung_coco, hitung_oi, catatan, tdk_oi, n_own):
    n_pub = len([f for f in os.listdir(os.path.join(ds, "images", "train")) if f.startswith("pub_")])
    L = ["LAPORAN DATA PUBLIK", f"gambar train sendiri={n_own}  gambar train publik={n_pub}", ""]
    L += catatan + [""]
    L.append(f"{'id':>3} {'kelas':<12}{'COCO':>6}{'OI':>6}   sumber")
    for i, n in enumerate(K.NAMES):
        c, o = hitung_coco.get(n, 0), hitung_oi.get(n, 0)
        ket = "" if (c or o) else ("TIDAK ADA di data publik -> wajib foto sendiri" if n in TIDAK_ADA_PUBLIK or n in tdk_oi
                                    else "belum ada (nama kelas tidak ditemukan di data publik)")
        L.append(f"{i:>3} {n:<12}{c:>6}{o:>6}   {ket}")
    L += ["", "Catatan: angka = jumlah gambar yang memuat kelas itu dan dimasukkan ke train."]
    open(os.path.join(ds, "laporan_publik.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    open(os.path.join(ds, "ATRIBUSI_PUBLIK.txt"), "w", encoding="utf-8").write(
        "Data publik tambahan (hanya untuk train):\n"
        "- COCO 2017: Lin dkk. (2014). Microsoft COCO: Common Objects in Context. Anotasi CC BY 4.0; gambar berlisensi Flickr masing-masing.\n"
        "- Open Images V7: Kuznetsova dkk. (2020). The Open Images Dataset V4. IJCV. Anotasi CC BY 4.0; gambar CC BY 2.0.\n"
        "Perubahan: hanya kelas terpetakan ke 20 kelas penelitian; mask diubah ke poligon; gambar diperkecil maks 960 piksel.\n")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", required=True, help="dataset hasil siapkan_dataset.py")
    ap.add_argument("--per-kelas", type=int, default=250, help="maks gambar publik per kelas per sumber")
    ap.add_argument("--hanya-daftar", action="store_true", help="tidak mengunduh; hanya membuat data_own.yaml/train_own.txt")
    a = ap.parse_args(argv)
    if a.hanya_daftar:
        n = tulis_yaml_dan_daftar(a.ds)
        print("train_own.txt:", n, "gambar")
        return
    hc, ho, cat, tdk = ambil_publik(a.ds, a.per_kelas)
    n_own = tulis_yaml_dan_daftar(a.ds)
    tulis_laporan(a.ds, hc, ho, cat, tdk, n_own)


if __name__ == "__main__":
    main()
