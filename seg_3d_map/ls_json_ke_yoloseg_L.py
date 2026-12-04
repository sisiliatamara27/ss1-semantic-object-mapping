#!/usr/bin/env python3
"""ls_json_ke_yoloseg_L.py -- export JSON Label Studio (laptop) -> dataset YOLO-seg per bagian (latih/validasi/uji)
untuk 21 frame label L01-L13 (split_data.csv, baris sumber 'frame label').

  source ~/ta/venv_ta/bin/activate && cd ~/ta/seg_3d_map
  python ls_json_ke_yoloseg_L.py --json ~/Downloads/project-1-at-....json
  (tanpa --json: dipakai file .json TERBARU di ~/Downloads, nama dicetak di layar dan di laporan)

Aturan:
- Export Label Studio harus "JSON" (lengkap, berisi annotations), BUKAN "JSON-MIN".
- Gambar dicocokkan lewat AKHIRAN nama file: Label Studio menambah awalan acak ("1a2b3c4d-L09_terang_f0600.png").
  Satu tugas harus cocok dengan tepat satu nama di split_data.csv; ganda/tidak cocok -> dilaporkan.
- Nomor kelas lewat NAMA label (kelas_19.py: 0 bed ... 17 table, 18 chair). Nama asing -> berhenti.
- Per tugas dipakai SATU anotasi: yang tidak dibatalkan dan paling baru (updated_at). Prediksi diabaikan.
- Bentuk hasil:
    polygonlabels -> poligon langsung;
    brushlabels (masker SAM/kuas) -> kontur terbesar per objek (bagian lain > 5% luas dilaporkan);
    rectanglelabels -> diabaikan bila ada masker/poligon label sama dengan IoU kotak >= --iou (kotak itu pemicu SAM);
                       bila tidak ada pasangannya: dengan --sam BOBOT (mis. sam_b.pt / mobile_sam.pt) diubah jadi
                       masker oleh SAM ultralytics (CPU); tanpa --sam TIDAK ditulis dan dicatat di kotak_tanpa_masker.csv.
Keluaran (folder BARU, tidak menimpa): <out>/images/<bagian>/, <out>/labels/<bagian>/, data.yaml,
  laporan_konversi.txt, jumlah_objek.csv (kelas x bagian x cahaya), kotak_tanpa_masker.csv."""
import argparse, csv, glob, json, os, shutil, sys, urllib.parse, datetime
from collections import Counter, defaultdict
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_19 as K

H = os.path.expanduser
ap = argparse.ArgumentParser()
ap.add_argument("--json", default=None)
ap.add_argument("--split", default=H("~/ta/data_L01-L12/split_data.csv"))
ap.add_argument("--root", default=H("~/ta"), help="awal jalur kolom 'file' split_data.csv")
ap.add_argument("--out", default=H("~/ta/data_L01-L12/yolo_seg_L01-L13"))
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--sam", default=None, help="bobot SAM ultralytics untuk kotak tanpa masker")
a = ap.parse_args()

if a.json is None:
    c = sorted(glob.glob(H("~/Downloads/*.json")), key=os.path.getmtime)
    if not c: sys.exit("Tidak ada .json di ~/Downloads")
    a.json = c[-1]
out = a.out
if os.path.exists(out):
    out = f"{a.out}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
print("JSON :", a.json); print("Keluar:", out)

# ---- split: hanya baris frame label ----
SPL = {}
for r in csv.DictReader(open(a.split)):
    if r["sumber"].startswith("frame label"):
        SPL[os.path.basename(r["file"])] = dict(r, path=os.path.join(a.root, r["file"]))
if not SPL: sys.exit("split_data.csv tidak punya baris 'frame label'")

tugas = json.load(open(a.json))
if isinstance(tugas, dict): tugas = [tugas]
lap = [f"json={a.json}", f"split={a.split}", f"tugas={len(tugas)}", f"gambar di split={len(SPL)}"]
masalah = []


def cocok(ref):
    n = os.path.basename(urllib.parse.unquote(ref).split("?d=")[-1].split("?")[0])
    hit = [b for b in SPL if n == b or n.endswith("-" + b) or n.endswith("_" + b) or n.endswith(b)]
    return n, hit


def rle_ke_masker(rle, h, w):
    try:
        from label_studio_converter.brush import decode_rle
        arr = decode_rle(rle)
    except ImportError:  # salinan algoritma label_studio_converter.brush.decode_rle
        bits = "".join(f"{x:08b}" for x in rle); pos = [0]
        def rd(n):
            v = int(bits[pos[0]:pos[0] + n], 2); pos[0] += n; return v
        num = rd(32); ws = rd(5) + 1; rs = [rd(4) + 1 for _ in range(4)]
        arr = np.zeros(num, np.uint8); i = 0
        while i < num:
            x = rd(1); j = i + 1 + rd(rs[rd(2)])
            if x:
                arr[i:j] = rd(ws); i = j
            else:
                while i < j: arr[i] = rd(ws); i += 1
    return (arr.reshape(h, w, 4)[:, :, 3] > 127).astype(np.uint8)


def masker_ke_poli(m, ket):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted([c for c in cs if len(c) >= 3], key=cv2.contourArea, reverse=True)
    if not cs: return None
    lain = [cv2.contourArea(c) for c in cs[1:] if cv2.contourArea(c) > 0.05 * cv2.contourArea(cs[0])]
    if lain: masalah.append(f"{ket}: masker {len(lain)+1} bagian, dipakai yang terbesar")
    c = cv2.approxPolyDP(cs[0], 1.0, True).reshape(-1, 2).astype(float)
    hh, ww = m.shape
    return [(x / ww, y / hh) for x, y in c] if len(c) >= 3 else None


def kotak_dari_poli(p):
    xs, ys = [x for x, _ in p], [y for _, y in p]; return min(xs), min(ys), max(xs), max(ys)


def iou(A, B):
    ix = max(0, min(A[2], B[2]) - max(A[0], B[0])); iy = max(0, min(A[3], B[3]) - max(A[1], B[1]))
    u = (A[2]-A[0])*(A[3]-A[1]) + (B[2]-B[0])*(B[3]-B[1]) - ix*iy
    return ix * iy / u if u > 0 else 0


hasil = {}; kotak_sisa = []; dipakai = Counter()
for t in tugas:
    ref = (t.get("data") or {}).get("image", "")
    n, hit = cocok(ref)
    if len(hit) != 1:
        masalah.append(f"tugas {t.get('id')}: '{n}' cocok dengan {hit or 'tidak ada'} -> dilewati"); continue
    b = hit[0]
    ann = [x for x in t.get("annotations", []) if not x.get("was_cancelled")]
    if not ann:
        masalah.append(f"{b}: belum ada anotasi (Submit) -> dilewati"); continue
    if len(ann) > 1: masalah.append(f"{b}: {len(ann)} anotasi, dipakai yang terbaru")
    an = max(ann, key=lambda x: x.get("updated_at") or x.get("created_at") or "")
    if b in hasil:
        masalah.append(f"{b}: muncul di >1 tugas (tugas {t.get('id')}); dipakai yang terakhir")
    obj, kotak = [], []
    for r in an.get("result", []):
        tp = r.get("type"); v = r.get("value", {}); labs = v.get(tp, [])
        if not labs: continue
        nm = labs[0]
        if nm not in K.ID_OF: sys.exit(f"{b}: label '{nm}' bukan 19 kelas resmi (kelas_19.py)")
        if len(labs) > 1: masalah.append(f"{b}: objek berlabel ganda {labs}, dipakai '{nm}'")
        ket = f"{b} {nm} id={r.get('id')}"
        if tp == "polygonlabels":
            p = [(x / 100, y / 100) for x, y in v["points"]]
            if len(p) >= 3: obj.append((nm, p, "poligon"))
        elif tp == "brushlabels":
            m = rle_ke_masker(v["rle"], r["original_height"], r["original_width"])
            p = masker_ke_poli(m, ket)
            if p: obj.append((nm, p, "masker"))
            else: masalah.append(f"{ket}: masker kosong")
        elif tp == "rectanglelabels":
            if abs(v.get("rotation", 0)) > 0.5: masalah.append(f"{ket}: kotak diputar {v['rotation']} derajat, putaran diabaikan")
            x, y, w, h = v["x"] / 100, v["y"] / 100, v["width"] / 100, v["height"] / 100
            kotak.append((nm, (x, y, x + w, y + h), ket))
    for nm, bx, ket in kotak:
        if any(o[0] == nm and iou(bx, kotak_dari_poli(o[1])) >= a.iou for o in obj):
            dipakai["kotak_berpasangan_masker"] += 1; continue
        kotak_sisa.append((b, nm, bx, ket))
    hasil[b] = obj

# ---- kotak tanpa masker ----
if kotak_sisa and a.sam:
    from ultralytics import SAM
    sam = SAM(a.sam)
    for b, nm, bx, ket in kotak_sisa:
        img = cv2.imread(SPL[b]["path"]); hh, ww = img.shape[:2]
        r = sam(img, bboxes=[[bx[0]*ww, bx[1]*hh, bx[2]*ww, bx[3]*hh]], device="cpu", verbose=False)[0]
        m = r.masks.data[0].cpu().numpy().astype(np.uint8) if r.masks is not None else None
        p = masker_ke_poli(m, ket + " (SAM)") if m is not None else None
        if p: hasil[b].append((nm, p, "SAM_skrip")); dipakai["kotak_diubah_SAM_skrip"] += 1
        else: masalah.append(f"{ket}: SAM gagal, objek TIDAK ditulis")
    kotak_sisa = []  # yang gagal sudah dicatat di MASALAH
os.makedirs(out)
with open(f"{out}/kotak_tanpa_masker.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "kelas", "x1", "y1", "x2", "y2", "keterangan"])
    for b, nm, bx, ket in kotak_sisa: w.writerow([b, nm, *[f"{v:.5f}" for v in bx], ket])

# ---- tulis dataset ----
jml = Counter(); bentuk = Counter()
for b, obj in sorted(hasil.items()):
    s = SPL[b]; bag = s["bagian"]
    for d in ("images", "labels"): os.makedirs(f"{out}/{d}/{bag}", exist_ok=True)
    src = s["path"]
    if not os.path.exists(src): masalah.append(f"{b}: gambar asli tidak ada di {src}"); continue
    im = cv2.imread(src)
    if im is None or im.shape != (720, 1280, 3): masalah.append(f"{b}: gambar bukan 1280x720 berwarna")
    shutil.copy2(src, f"{out}/images/{bag}/{b}")
    with open(f"{out}/labels/{bag}/{os.path.splitext(b)[0]}.txt", "w") as f:
        for nm, p, bt in obj:
            p = [(min(max(x, 0), 1), min(max(y, 0), 1)) for x, y in p]
            f.write(f"{K.ID_OF[nm]} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p) + "\n")
            jml[(nm, bag, s["cahaya"])] += 1; bentuk[bt] += 1
with open(f"{out}/data.yaml", "w") as f:
    f.write(f"path: {out}\ntrain: images/latih\nval: images/validasi\ntest: images/uji\nnames:\n")
    for i, n in enumerate(K.NAMES): f.write(f"  {i}: {n}\n")
with open(f"{out}/jumlah_objek.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kelas_id", "kelas", "bagian", "cahaya", "jumlah"])
    for (nm, bag, ch), n in sorted(jml.items(), key=lambda z: (K.ID_OF[z[0][0]], z[0][1], z[0][2])):
        w.writerow([K.ID_OF[nm], nm, bag, ch, n])
blm = sorted(set(SPL) - set(hasil))
per = Counter((SPL[b]["bagian"], SPL[b]["cahaya"]) for b in hasil)
lap += [f"gambar dikonversi={len(hasil)}", f"gambar per bagian/cahaya={dict(per)}",
        f"objek ditulis={sum(jml.values())} bentuk={dict(bentuk)} {dict(dipakai)}",
        f"kotak tanpa masker (TIDAK ditulis)={len(kotak_sisa)}", f"gambar split belum dilabeli={blm}",
        "kelas tanpa objek per bagian: " + "; ".join(
            f"{bag}: " + ",".join(n for n in K.NAMES if not any(k[0] == n and k[1] == bag for k in jml))
            for bag in ("latih", "validasi", "uji")),
        "", "MASALAH:"] + (masalah or ["(tidak ada)"])
open(f"{out}/laporan_konversi.txt", "w").write("\n".join(lap) + "\n")
print("\n".join(lap))
if kotak_sisa: print(f"\nPERINGATAN: {len(kotak_sisa)} kotak belum jadi masker -> lihat kotak_tanpa_masker.csv atau ulangi dengan --sam")
