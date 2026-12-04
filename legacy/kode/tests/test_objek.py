import sys, os, tempfile, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, yaml
import kelas_aktif as K, gabung_publik as G, prelabel as P, rekap_kelas as R
F = []
def check(n, ok, x=""):
    print(("LULUS " if ok else "GAGAL ") + n + ("" if ok else f" | {x}"))
    if not ok: F.append(n)

# --- daftar kelas
check("20 kelas; statis = bed, water_gallon, dish_rack; sisanya dinamis", len(K.NAMES) == 20 and K.STATIC == {"bed", "water_gallon", "dish_rack"})
check("urutan ID = classes.txt export 27 Okt (abjad)", K.NAMES[0] == "bed" and K.NAMES[8] == "fork" and K.NAMES[9] == "frying_pan" and K.NAMES[16] == "rice_ladle" and K.NAMES[18] == "tupperware" and K.NAMES[19] == "water_gallon" and K.NAMES == sorted(K.NAMES))
check("cek_names menerima dict benar", K.cek_names({i: n for i, n in enumerate(K.NAMES)}))
try:
    K.cek_names(K.NAMES[:-1]); ok = False
except SystemExit: ok = True
check("cek_names menolak daftar yang bergeser", ok)
check("padanan COCO/OI hanya ke kelas yang ada", all(v in K.ID_OF for v in G.COCO_MAP.values())
      and all(k in K.ID_OF for k in G.OI_CANDIDATES))
check("kelas tanpa padanan publik tidak dipetakan", not any(k in G.OI_CANDIDATES or k in G.COCO_MAP.values() for k in G.TIDAK_ADA_PUBLIK))

# --- mask -> poligon: persegi 20x10 piksel pada kotak yang mulai di (0.5,0.25) di gambar 200x100
m = np.zeros((10, 20), np.uint8); m[2:8, 4:16] = 1           # mask menutup kotak 100x50 px, skala 5 px/sel
poly = G.mask_ke_poligon(m, [0.5, 0.25, 0.5, 0.5], 200, 100)
xs, ys = np.array(poly[0::2]), np.array(poly[1::2])
check("poligon dalam gambar", poly is not None and xs.min() >= 0.5 and xs.max() <= 1 and ys.min() >= 0.25 and ys.max() <= 0.75, (xs.min(), xs.max()))
check("poligon kira-kira persegi: x 0.60-0.875, y 0.35-0.60 (piksel 4..15 x 2..7, skala 5 px)", abs(xs.min() - 0.60) < 0.02 and abs(xs.max() - 0.875) < 0.02 and abs(ys.min() - 0.35) < 0.02 and abs(ys.max() - 0.60) < 0.02, (xs.min(), xs.max(), ys.min(), ys.max()))
check("mask kosong -> None", G.mask_ke_poligon(np.zeros((5, 5)), [0, 0, 1, 1], 100, 100) is None)
check("mask terlalu kecil -> None", G.mask_ke_poligon(np.pad(np.ones((1, 1)), 20), [0, 0, 1, 1], 1000, 1000) is None)

# --- prelabel: format label & tugas Label Studio
sq = np.array([[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]])
inst = [("plate", 0.9, sq), ("bowl", 0.5, sq)]
txt = P.ke_label_yolo(inst).strip().split("\n")
check("label yolo: id benar dan 8 koordinat", txt[0].startswith(f"{K.ID_OF['plate']} ") and txt[1].startswith(f"{K.ID_OF['bowl']} ") and len(txt[0].split()) == 9, txt)
t = P.ke_tugas_ls("/data/local-files/?d=baru/a.jpg", 1280, 720, inst)
r0 = t["predictions"][0]["result"][0]
check("tugas LS: tipe, nama, persen", r0["type"] == "polygonlabels" and r0["value"]["polygonlabels"] == ["plate"]
      and abs(r0["value"]["points"][0][0] - 10.0) < 1e-6 and r0["original_width"] == 1280)
check("tugas LS: image & skor rata-rata", t["data"]["image"].endswith("baru/a.jpg") and abs(t["predictions"][0]["score"] - 0.7) < 1e-6)
big = np.array([[0.5 + 0.2 * np.cos(a), 0.5 + 0.2 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 400, endpoint=False)])
sd = P.sederhanakan(big, 1000, 1000)
check("penyederhanaan poligon: 400 -> jauh lebih sedikit titik", sd is not None and 8 <= len(sd) < 120, None if sd is None else len(sd))

# --- dataset + rekap + data_own.yaml
tmp = tempfile.mkdtemp(); ds = f"{tmp}/ds"
for sp in ("train", "val", "test"):
    os.makedirs(f"{ds}/images/{sp}"); os.makedirs(f"{ds}/labels/{sp}")
def buat(sp, nm, kelas):
    cv2.imwrite(f"{ds}/images/{sp}/{nm}.jpg", np.zeros((8, 8, 3), np.uint8))
    open(f"{ds}/labels/{sp}/{nm}.txt", "w").write("".join(f"{c} 0.1 0.1 0.3 0.1 0.3 0.3\n" for c in kelas))
CUP, SPOON, COMB, BOOK = (K.ID_OF[n] for n in ("cup", "spoon", "comb", "book"))
for i in range(30): buat("train", f"s01_{i}", [CUP, SPOON])                 # cup, spoon (sendiri)
for i in range(3): buat("train", f"s02_{i}", [COMB])                     # comb (sendiri, kurang)
for i in range(5): buat("train", f"pub_coco_{i}", [BOOK, SPOON])            # book, spoon (publik)
buat("val", "s03_0", [CUP]); buat("test", "s04_0", [CUP, SPOON])
yaml.safe_dump({"path": ds, "train": "images/train", "val": "images/val", "test": "images/test",
                "names": {i: n for i, n in enumerate(K.NAMES)}}, open(f"{ds}/data.yaml", "w"))
n_own = G.tulis_yaml_dan_daftar(ds)
check("train_own.txt hanya gambar sendiri (33)", n_own == 33 and not any("pub_" in l for l in open(f"{ds}/train_own.txt")), n_own)
yo = yaml.safe_load(open(f"{ds}/data_own.yaml"))
check("data_own.yaml menunjuk train_own.txt", yo["train"] == "train_own.txt" and yo["val"] == "images/val")
rows, img = R.susun(ds)
by = {r["kelas"]: r for r in rows}
check("rekap: cup 30 sendiri, val 1, test 1, status KURANG (<50)", by["cup"]["train_sendiri"] == 30 and by["cup"]["val"] == 1 and by["cup"]["test"] == 1 and by["cup"]["status"] == "KURANG", by["cup"])
check("rekap: comb KURANG, book PUBLIK SAJA, hair_clip BELUM ADA",
      by["comb"]["status"] == "KURANG" and by["book"]["status"] == "PUBLIK SAJA" and by["hair_clip"]["status"] == "BELUM ADA")
check("rekap: spoon sendiri 30 dan publik 5", by["spoon"]["train_sendiri"] == 30 and by["spoon"]["train_publik"] == 5)
check("rekap: dilatih ya/tidak", by["book"]["dilatih"] == "ya" and by["frying_pan"]["dilatih"] == "tidak")
check("rekap: jumlah gambar", img["train"]["own"] == 33 and img["train"]["pub"] == 5 and img["val"]["own"] == 1)
R.tulis(rows, img, f"{tmp}/rekap")
check("rekap .md dan .csv ditulis", os.path.exists(f"{tmp}/rekap.md") and os.path.exists(f"{tmp}/rekap.csv"))
csvp = f"{tmp}/h.csv"
open(csvp, "w").write(f"id,kelas,mask_mAP50\n{CUP},cup,0.8123\n")
rows2, _ = R.susun(ds, csvp, csvp)
check("rekap membaca mAP dari csv", {r["kelas"]: r for r in rows2}["cup"]["mask_mAP50_val"] == "0.8123")

print("\nRINGKASAN:", "SEMUA LULUS" if not F else F); sys.exit(1 if F else 0)
