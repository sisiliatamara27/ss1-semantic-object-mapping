import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, yaml
import siapkan_dataset as sd
F = []
def check(n, ok, x=""):
    print(("LULUS " if ok else "GAGAL ") + n + ("" if ok else f" | {x}"))
    if not ok: F.append(n)
t = tempfile.mkdtemp(); src = f"{t}/ls"; os.makedirs(f"{src}/images"); os.makedirs(f"{src}/labels")
open(f"{src}/classes.txt", "w").write("bottle\nchair\nbed\n")
poly = "0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3"
for s, n in (("s01", 3), ("s02", 2), ("s03", 2)):
    for i in range(n):
        cv2.imwrite(f"{src}/images/ab12-{s}_{i:04d}.jpg", np.zeros((8, 8, 3), np.uint8))
        open(f"{src}/labels/ab12-{s}_{i:04d}.txt", "w").write(f"0 {poly}\n1 {poly}\n")
cv2.imwrite(f"{src}/images/tanpa.jpg", np.zeros((8, 8, 3), np.uint8))
os.remove(f"{src}/labels/ab12-s03_0001.txt")
open(f"{src}/labels/ab12-s02_0000.txt", "w").write("0 0.5 0.5 0.1 0.1\n")        # kotak saja
ci, co, box, tl = sd.main(["--src", src, "--out", f"{t}/ds", "--val", "s02", "--test", "s03"])
check("pembagian per sesi: 3/2/2", (ci["train"], ci["val"], ci["test"]) == (3, 2, 2), dict(ci))
check("gambar tanpa sesi dilewati", not os.path.exists(f"{t}/ds/images/train/tanpa.jpg"))
check("tanpa label terdeteksi", len(tl) == 1 and os.path.exists(f"{t}/ds/labels/test/ab12-s03_0001.txt"))
check("label kotak terdeteksi", len(box) == 1)
y = yaml.safe_load(open(f"{t}/ds/data.yaml"))
check("data.yaml benar", y["names"] == {0: "bottle", 1: "chair", 2: "bed"} and y["test"] == "images/test" and y["val"] == "images/val", y)
check("jumlah objek train bottle=3", co["train"][0] == 3, co["train"])
check("laporan menyebut bed tidak ada", "TIDAK ADA di train" in open(f"{t}/ds/laporan_dataset.txt").read())
print("\nRINGKASAN:", "SEMUA LULUS" if not F else F); sys.exit(1 if F else 0)
