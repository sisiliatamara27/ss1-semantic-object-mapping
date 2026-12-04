#!/usr/bin/env python3
"""
gabung_lvis.py -- Tambahkan data publik LVIS (anotasi poligon pada gambar COCO) ke folder train dataset.
Melengkapi gabung_publik.py untuk kelas yang tidak ada di COCO: frying_pan, rice_ladle, pot, plate, pillow, hanger, dll.

Siapkan dulu berkas anotasi LVIS v1 (unduh dari https://www.lvisdataset.org/dataset, berkas "lvis_v1_val.json.zip"
cukup dan jauh lebih kecil daripada train). Lalu jalankan di Colab (perlu internet untuk mengunduh gambar):
  python gabung_lvis.py --ds /content/dataset_t1 --json /content/drive/MyDrive/lvis_v1_val.json.zip --per-kelas 20

Catatan penting:
  * LVIS memberi label "tidak lengkap" (not exhaustive): benda dari kelas lain pada gambar yang sama bisa tidak berlabel.
    Karena itu jumlahnya dibatasi (--per-kelas) dan hanya masuk train.
  * Gambar diunduh satu per satu dari coco_url dalam berkas anotasi (gambar COCO, lisensi Flickr masing-masing).
  * Gambar bernama pub_lvis_<id>; data_own.yaml/train_own.txt tidak memuatnya (aman untuk fine-tune data sendiri).
  * Satu benda dengan beberapa potongan poligon: dipakai potongan terbesar bila >= 60% luas total, kalau tidak dilewati.
"""
import argparse, json, os, random, sys, urllib.request, zipfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K

# nama kategori LVIS -> kelas kita (hanya yang ada di kelas_aktif). 'jug' sengaja tidak dipakai (bukan galon pasti).
LVIS_MAP = {
    "bed": "bed", "book": "book", "bowl": "bowl", "soup_bowl": "bowl", "cup": "cup", "mug": "cup",
    "doll": "doll", "rag_doll": "doll", "teddy_bear": "doll", "fork": "fork", "knife": "knife", "steak_knife": "knife",
    "frying_pan": "frying_pan", "hairpin": "hair_clip", "barrette": "hair_clip", "coat_hanger": "hanger",
    "pillow": "pillow", "plate": "plate", "salad_plate": "plate", "saucepan": "pot", "pot": "pot",
    "ladle": "rice_ladle", "spoon": "spoon", "soupspoon": "spoon", "wooden_spoon": "spoon",
    "water_jug": "water_gallon",   # periksa visual: water_jug LVIS bisa berupa kendi/teko biasa, bukan galon
}
LVIS_MAP = {k: v for k, v in LVIS_MAP.items() if v in K.ID_OF}


def luas(poly_xy):
    a = np.asarray(poly_xy, dtype=float).reshape(-1, 2)
    x, y = a[:, 0], a[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def poligon_dari_segmentasi(seg, W, H, min_frac=1e-4, dominan=0.6):
    """seg: daftar poligon piksel [[x1,y1,x2,y2,...], ...] (format COCO/LVIS). -> [x1,y1,...] 0..1 atau None."""
    if not isinstance(seg, list) or not seg:          # RLE (dict) tidak dipakai
        return None
    bagian = [p for p in seg if len(p) >= 6]
    if not bagian:
        return None
    ls = [luas(p) for p in bagian]
    tot = sum(ls)
    i = int(np.argmax(ls))
    if tot <= 0 or ls[i] / tot < dominan or ls[i] < min_frac * W * H:
        return None
    p = np.asarray(bagian[i], dtype=float).reshape(-1, 2)
    p[:, 0] = np.clip(p[:, 0] / W, 0, 1)
    p[:, 1] = np.clip(p[:, 1] / H, 0, 1)
    return [float(v) for v in p.reshape(-1)]


def muat_json(path):
    path = os.path.expanduser(path)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            nm = [n for n in z.namelist() if n.endswith(".json")][0]
            return json.load(z.open(nm))
    return json.load(open(path, encoding="utf-8"))


def pilih_gambar(data, per_kelas, seed=51):
    """-> {image_id: [(nama_kelas_kita, poligon_pixel)]} dengan kuota per kelas kita."""
    cat = {c["id"]: c["name"] for c in data["categories"]}
    images = {im["id"]: im for im in data["images"]}
    per_img = {}
    for a in data["annotations"]:
        nm = LVIS_MAP.get(cat.get(a["category_id"]))
        if nm is None:
            continue
        im = images[a["image_id"]]
        p = poligon_dari_segmentasi(a.get("segmentation"), im["width"], im["height"])
        if p:
            per_img.setdefault(a["image_id"], []).append((nm, p))
    rng = random.Random(seed)
    ids = sorted(per_img)
    rng.shuffle(ids)
    kuota, dipilih = {}, {}
    for iid in ids:                       # ambil gambar selama masih ada kelas yang kuotanya belum penuh
        kelas = {n for n, _ in per_img[iid]}
        if any(kuota.get(n, 0) < per_kelas for n in kelas):
            dipilih[iid] = per_img[iid]
            for n in kelas:
                kuota[n] = kuota.get(n, 0) + 1
    return dipilih, kuota, images


def unduh(url, tujuan, coba=3):
    for _ in range(coba):
        try:
            urllib.request.urlretrieve(url, tujuan)
            return True
        except Exception:
            pass
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--json", required=True, help="lvis_v1_val.json atau .zip-nya")
    ap.add_argument("--per-kelas", type=int, default=20)
    a = ap.parse_args(argv)
    data = muat_json(a.json)
    dipilih, kuota, images = pilih_gambar(data, a.per_kelas)
    for d in ("images", "labels"):
        os.makedirs(os.path.join(a.ds, d, "train"), exist_ok=True)
    hitung_img, hitung_obj, gagal = {}, {}, 0
    for iid, objs in dipilih.items():
        nm = f"pub_lvis_{iid}"
        dst = os.path.join(a.ds, "images", "train", nm + ".jpg")
        if not unduh(images[iid]["coco_url"], dst):
            gagal += 1
            continue
        W, H = images[iid]["width"], images[iid]["height"]
        baris = []
        for kelas, p in objs:
            baris.append(f"{K.ID_OF[kelas]} " + " ".join(f"{v:.6f}" for v in p))
            hitung_obj[kelas] = hitung_obj.get(kelas, 0) + 1
        for kelas in {k for k, _ in objs}:
            hitung_img[kelas] = hitung_img.get(kelas, 0) + 1
        open(os.path.join(a.ds, "labels", "train", nm + ".txt"), "w").write("\n".join(baris) + "\n")
    L = ["LAPORAN LVIS", f"gambar dipilih={len(dipilih)} gagal diunduh={gagal}", f"{'id':>3} {'kelas':<14}{'gambar':>7}{'objek':>7}"]
    for i, n in enumerate(K.NAMES):
        L.append(f"{i:>3} {n:<14}{hitung_img.get(n, 0):>7}{hitung_obj.get(n, 0):>7}" + ("" if hitung_img.get(n) else "   (tidak ada di LVIS / tidak terpilih)"))
    L.append("\nKredit: LVIS (Gupta dkk., 2019), anotasi CC BY 4.0; gambar COCO dengan lisensi Flickr masing-masing. "
             "Perubahan: hanya kelas terpetakan, poligon terbesar per benda, hanya train.")
    open(os.path.join(a.ds, "laporan_lvis.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
