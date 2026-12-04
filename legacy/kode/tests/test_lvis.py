import sys, os, tempfile, json, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
import gabung_lvis as L, kelas_aktif as K
F = []
def check(n, ok, x=""):
    print(("LULUS " if ok else "GAGAL ") + n + ("" if ok else f" | {x}"))
    if not ok: F.append(n)
check("pemetaan hanya ke kelas aktif", all(v in K.ID_OF for v in L.LVIS_MAP.values()) and "frying_pan" in L.LVIS_MAP and "ladle" in L.LVIS_MAP)
sq = [10, 10, 50, 10, 50, 50, 10, 50]; kecil = [60, 60, 62, 60, 62, 62]
check("poligon tunggal dinormalkan", L.poligon_dari_segmentasi([sq], 100, 100) == [0.1, 0.1, 0.5, 0.1, 0.5, 0.5, 0.1, 0.5])
check("beberapa potongan: terbesar dominan dipakai", L.poligon_dari_segmentasi([sq, kecil], 100, 100) is not None)
sq2 = [60, 60, 98, 60, 98, 98, 60, 98]
check("dua potongan sebanding -> dilewati", L.poligon_dari_segmentasi([sq, sq2], 100, 100) is None)
check("RLE dan kosong -> None", L.poligon_dari_segmentasi({"counts": "x"}, 100, 100) is None and L.poligon_dari_segmentasi([], 100, 100) is None)
check("terlalu kecil -> None", L.poligon_dari_segmentasi([[1, 1, 2, 1, 2, 2]], 1000, 1000) is None)
t = tempfile.mkdtemp()
cats = [{"id": 1, "name": "frying_pan"}, {"id": 2, "name": "ladle"}, {"id": 3, "name": "zebra"}, {"id": 4, "name": "water_jug"}]
src = f"{t}/src"; os.makedirs(src)
images, anns = [], []
for i in range(1, 7):
    cv2.imwrite(f"{src}/{i}.jpg", np.zeros((100, 100, 3), np.uint8))
    images.append({"id": i, "width": 100, "height": 100, "coco_url": f"file://{src}/{i}.jpg"})
    anns.append({"image_id": i, "category_id": 1 if i <= 4 else 2, "segmentation": [sq]})
anns.append({"image_id": 6, "category_id": 3, "segmentation": [sq]})   # zebra: tidak dipetakan
data = {"categories": cats, "images": images, "annotations": anns}
zp = f"{t}/lvis.zip"
with zipfile.ZipFile(zp, "w") as z: z.writestr("lvis_v1_val.json", json.dumps(data))
check("zip dibaca", L.muat_json(zp)["categories"][0]["name"] == "frying_pan")
dip, kuota, _ = L.pilih_gambar(data, per_kelas=2)
check("kuota per kelas: frying_pan 2, rice_ladle 2 (4 gambar maks)", kuota.get("frying_pan") == 2 and kuota.get("rice_ladle") == 2 and len(dip) <= 4, (kuota, len(dip)))
ds = f"{t}/ds"
L.main(["--ds", ds, "--json", zp, "--per-kelas", "2"])
im = os.listdir(f"{ds}/images/train"); lb = os.listdir(f"{ds}/labels/train")
check("gambar & label ditulis berawalan pub_lvis_", len(im) == len(lb) >= 2 and all(f.startswith("pub_lvis_") for f in im), im)
lab = open(f"{ds}/labels/train/{lb[0]}").read().split()
check("ID kelas benar", int(lab[0]) in (K.ID_OF["frying_pan"], K.ID_OF["rice_ladle"]))
check("laporan_lvis.txt ada", os.path.exists(f"{ds}/laporan_lvis.txt"))
print("\nRINGKASAN:", "SEMUA LULUS" if not F else F); sys.exit(1 if F else 0)
