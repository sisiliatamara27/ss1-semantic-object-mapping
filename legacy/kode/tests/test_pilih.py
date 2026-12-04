import sys, os, tempfile, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
import pilih_foto as PF, buat_config_ls as B, kelas_aktif as K
F = []
def check(n, ok, x=""):
    print(("LULUS " if ok else "GAGAL ") + n + ("" if ok else f" | {x}"))
    if not ok: F.append(n)
rng = np.random.default_rng(0)
def tekstur(seed):
    r = np.random.default_rng(seed); return cv2.GaussianBlur((r.random((96, 128, 3)) * 255).astype(np.uint8), (3, 3), 0)
A, Bm = tekstur(1), tekstur(2)
def noise(im): return np.clip(im.astype(int) + rng.integers(-2, 3, im.shape), 0, 255).astype(np.uint8)
buram = cv2.GaussianBlur(tekstur(3), (31, 31), 0)
t = tempfile.mkdtemp(); src = f"{t}/m"; os.makedirs(src)
seq = [A, noise(A), noise(A), Bm, noise(Bm), buram, tekstur(4)]
for i, im in enumerate(seq): cv2.imwrite(f"{src}/foto_{i+1:04d}.png", im)
PF.main(["--src", src, "--out", f"{t}/o", "--sesi", "s02"])
out = sorted(os.listdir(f"{t}/o"))
check("hasil: A, B, tekstur4 dipertahankan (3), kembar & buram dibuang", [f for f in out if f.endswith(".png")] == ["s02_0001.png", "s02_0002.png", "s02_0003.png"], out)
check("laporan ditulis", "dibuang=4" in open(f"{t}/o/laporan_pilih.txt").read())
try: PF.main(["--src", src, "--out", f"{t}/x", "--sesi", "kos"]); ok = False
except SystemExit: ok = True
check("kode sesi salah ditolak", ok)
x = B.buat_xml()
labs = re.findall(r'<Label value="([^"]+)"', x)
check("config: 20 label berurutan = ID", labs == K.NAMES, labs[:3])
check("config: nama tag image/label", 'name="image"' in x and 'PolygonLabels name="label"' in x)
import bagi_bantu as BB, yaml
ls = f"{t}/ls"; os.makedirs(f"{ls}/images"); os.makedirs(f"{ls}/labels")
open(f"{ls}/classes.txt", "w").write("\n".join(K.NAMES) + "\n")
for i in range(12):
    cv2.imwrite(f"{ls}/images/s02_{i:04d}.jpg", A)
    if i != 5: open(f"{ls}/labels/s02_{i:04d}.txt", "w").write("14 0.1 0.1 0.3 0.1 0.3 0.3\n")
BB.main(["--src", ls, "--out", f"{t}/b", "--tiap", "6"])
check("bagi_bantu: 10 train + 2 val", len(os.listdir(f"{t}/b/images/train")) == 10 and len(os.listdir(f"{t}/b/images/val")) == 2)
check("bagi_bantu: label kosong dibuat untuk foto tanpa label", len(os.listdir(f"{t}/b/labels/train")) + len(os.listdir(f"{t}/b/labels/val")) == 12)
check("bagi_bantu: data.yaml 20 kelas", list(yaml.safe_load(open(f"{t}/b/data.yaml"))["names"].values()) == K.NAMES)
open(f"{ls}/classes.txt", "w").write("bottle\nchair\n")
try: BB.main(["--src", ls, "--out", f"{t}/b2"]); ok = False
except SystemExit: ok = True
check("bagi_bantu: classes.txt salah ditolak", ok)

print("\nRINGKASAN:", "SEMUA LULUS" if not F else F); sys.exit(1 if F else 0)
