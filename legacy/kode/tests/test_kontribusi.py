import sys, os, tempfile, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
import olah_kontribusi as OK
F = []
def check(n, ok, x=""):
    print(("LULUS " if ok else "GAGAL ") + n + ("" if ok else f" | {x}"))
    if not ok: F.append(n)
rng = np.random.default_rng(0)
def tekstur(seed, w=2000, h=1500):
    r = np.random.default_rng(seed); return cv2.GaussianBlur((r.random((h // 8, w // 8, 3)) * 255).astype(np.uint8), (3, 3), 0).repeat(8, 0).repeat(8, 1)
t = tempfile.mkdtemp(); src = f"{t}/mentah"
for d in ("Andi", "Budi"): os.makedirs(f"{src}/{d}")
A, B, C = tekstur(1), tekstur(2), tekstur(3)
def noise(im): return np.clip(im.astype(int) + rng.integers(-2, 3, im.shape), 0, 255).astype(np.uint8)
cv2.imwrite(f"{src}/Andi/a1.jpg", A); cv2.imwrite(f"{src}/Andi/a2.jpg", noise(A)); cv2.imwrite(f"{src}/Andi/a3.jpg", B)
cv2.imwrite(f"{src}/Andi/a4.jpg", cv2.GaussianBlur(C, (51, 51), 0)); open(f"{src}/Andi/f.heic", "w").write("x")
cv2.imwrite(f"{src}/Budi/b1.png", C)
rows = OK.main(["--src", src, "--out", f"{t}/siap", "--mulai", "11"])
check("Andi -> s11: 2 masuk (kembar & buram dibuang), 1 HEIC dilaporkan", rows[0]["kode_sesi"] == "s11" and rows[0]["masuk"] == 2 and rows[0]["kembar"] == 1 and rows[0]["buram"] == 1 and rows[0]["heic"] == 1, rows[0])
check("Budi -> s12: 1 masuk", rows[1]["kode_sesi"] == "s12" and rows[1]["masuk"] == 1)
check("nama berkode sesi & jpg", sorted(os.listdir(f"{t}/siap/s11")) == ["s11_0001.jpg", "s11_0002.jpg"] and os.listdir(f"{t}/siap/s12") == ["s12_0001.jpg"])
im = cv2.imread(f"{t}/siap/s11/s11_0001.jpg")
check("sisi panjang <= 1280", max(im.shape[:2]) == 1280, im.shape)
rd = list(csv.DictReader(open(f"{t}/siap/pemetaan_sesi.csv")))
check("pemetaan_sesi.csv terisi", len(rd) == 2 and rd[0]["folder_teman"] == "Andi" and rd[1]["kode_sesi"] == "s12", rd)
print("\nRINGKASAN:", "SEMUA LULUS" if not F else F); sys.exit(1 if F else 0)
