import sys, os, tempfile, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
import ls_json_ke_yolo as C, kelas_aktif as K, siapkan_dataset as SD
F = []
def check(n, ok, x=""):
    print(("LULUS " if ok else "GAGAL ") + n + ("" if ok else f" | {x}"))
    if not ok: F.append(n)
t = tempfile.mkdtemp()
rng = np.random.default_rng(1)
def foto(path, seed):
    cv2.imwrite(path, (np.random.default_rng(seed).random((20, 20, 3)) * 255).astype(np.uint8))
for d in ("SS1", "SS2", "exp"): os.makedirs(f"{t}/{d}")
foto(f"{t}/SS1/foto_0001.jpg", 1); foto(f"{t}/SS2/foto_0001.jpg", 2); foto(f"{t}/SS2/foto_0002.jpg", 3)
# 'export' berisi salinan dengan awalan acak Label Studio
import shutil
shutil.copy(f"{t}/SS1/foto_0001.jpg", f"{t}/exp/ab12cd34-foto_0001.jpg")
shutil.copy(f"{t}/SS2/foto_0001.jpg", f"{t}/exp/ef56ab78-foto_0001.jpg")
shutil.copy(f"{t}/SS2/foto_0002.jpg", f"{t}/exp/99aa88bb-foto_0002.jpg")
foto(f"{t}/exp/00000000-belum.jpg", 9)
def poly(lbl, pts): return {"value": {"points": pts, "polygonlabels": [lbl]}, "type": "polygonlabels"}
tasks = [
 {"data": {"image": "/data/upload/3/ab12cd34-foto_0001.jpg"}, "annotations": [{"was_cancelled": False, "result": [
     poly("plate", [[10, 10], [30, 10], [30, 30], [10, 30]]), poly("bowl", [[50, 50], [70, 50], [60, 80]]), poly("bukan_kelas", [[1, 1], [2, 2], [3, 1]])]}]},
 {"data": {"image": "/data/local-files/?d=TA_SS2/ef56ab78-foto_0001.jpg"}, "annotations": [{"was_cancelled": False, "result": [
     {"value": {"x": 10, "y": 20, "width": 30, "height": 40, "rectanglelabels": ["fork"]}, "type": "rectanglelabels"}]}]},
 {"data": {"image": "/data/upload/3/99aa88bb-foto_0002.jpg"}, "annotations": [{"was_cancelled": False, "result": []}]},
 {"data": {"image": "/data/upload/3/00000000-belum.jpg"}, "annotations": []},
]
json.dump(tasks, open(f"{t}/p.json", "w"))
C.main(["--json", f"{t}/p.json", "--images", f"{t}/exp", "--out", f"{t}/out", "--sesi", f"s01={t}/SS1", f"s02={t}/SS2"])
im = sorted(os.listdir(f"{t}/out/images")); lb = sorted(os.listdir(f"{t}/out/labels"))
check("3 foto, nama berkode sesi dari isi file", im == ["s01_foto_0001.jpg", "s02_foto_0001.jpg", "s02_foto_0002.jpg"], im)
check("foto belum dilabeli dilewati", not any("belum" in f for f in im))
l1 = open(f"{t}/out/labels/s01_foto_0001.txt").read().strip().split("\n")
check("poligon: ID dari NAMA kelas, koordinat 0..1", l1[0].startswith(f"{K.ID_OF['plate']} 0.100000 0.100000 0.300000") and l1[1].startswith(f"{K.ID_OF['bowl']} ") and len(l1) == 2, l1)
l2 = open(f"{t}/out/labels/s02_foto_0001.txt").read().strip()
check("kotak jadi 4 titik (9 kolom)", len(l2.split()) == 9 and l2.startswith(f"{K.ID_OF['fork']} 0.100000 0.200000"), l2)
check("label kosong untuk foto tanpa objek", open(f"{t}/out/labels/s02_foto_0002.txt").read() == "")
rep = open(f"{t}/out/laporan_konversi.txt").read()
check("laporan: peringatan kotak & kelas tak dikenal", "KOTAK" in rep and "bukan_kelas" in rep and "belum dilabeli (dilewati)=1" in rep)
check("classes.txt = urutan kelas_aktif", open(f"{t}/out/classes.txt").read().split() == K.NAMES)
ci, co, box, tl = SD.main(["--src", f"{t}/out", "--out", f"{t}/ds", "--val", "s02"])
check("hasil langsung bisa dipakai siapkan_dataset (train s01, val s02)", ci["train"] == 1 and ci["val"] == 2, dict(ci))
print("\nRINGKASAN:", "SEMUA LULUS" if not F else F); sys.exit(1 if F else 0)
