#!/usr/bin/env python3
"""
rekap_kelas.py -- Daftar SEMUA 20 kelas: sudah dilabeli berapa (sendiri vs publik, per subset),
sudah ikut dilatih atau belum, dan hasil mAP (bila ada). Angka diambil dari berkas sungguhan, tidak diketik tangan.

  python rekap_kelas.py --ds /content/dataset --val-csv ta_runs/bukti/map_.../hasil_per_kelas.csv \\
        --test-csv ta_runs/bukti/map_.../hasil_per_kelas.csv --out rekap_kelas

Keluaran: rekap_kelas.md (tempel ke BAB IV / presentasi), rekap_kelas.csv
Kolom status:
  BELUM ADA      tidak ada satu pun label sendiri maupun publik
  PUBLIK SAJA    hanya data publik (belum ada foto sendiri) -> belum bisa dinilai di kamar kos
  KURANG         label sendiri di train < 50 objek
  CUKUP          label sendiri di train >= 50 objek (patokan awal; target akhir ada di dokumen kelas, 150-300)
"""
import argparse, csv, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kelas_aktif as K

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def hitung_label(ds):
    """-> {split: {'own': Counter, 'pub': Counter}} jumlah objek per id kelas; juga jumlah gambar."""
    out = {sp: {"own": Counter(), "pub": Counter()} for sp in ("train", "val", "test")}
    img = {sp: {"own": 0, "pub": 0} for sp in out}
    for sp in out:
        ld = os.path.join(ds, "labels", sp)
        if not os.path.isdir(ld):
            continue
        for f in os.listdir(ld):
            if not f.endswith(".txt"):
                continue
            src = "pub" if f.startswith("pub_") else "own"
            img[sp][src] += 1
            for line in open(os.path.join(ld, f), encoding="utf-8"):
                p = line.split()
                if p:
                    out[sp][src][int(float(p[0]))] += 1
    return out, img


def baca_csv(path):
    if not path or not os.path.exists(path):
        return {}
    r = {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        r[row["kelas"]] = row
    return r


def status(own_train, pub_train):
    if own_train == 0 and pub_train == 0:
        return "BELUM ADA"
    if own_train == 0:
        return "PUBLIK SAJA"
    return "KURANG" if own_train < 50 else "CUKUP"


def susun(ds, val_csv=None, test_csv=None):
    cnt, img = hitung_label(ds)
    v, t = baca_csv(val_csv), baca_csv(test_csv)
    rows = []
    for i, (nm, nama, kat) in enumerate(K.KELAS):
        ot, pt = cnt["train"]["own"][i], cnt["train"]["pub"][i]
        rows.append({"id": i, "kelas": nm, "nama": nama, "kategori": kat,
                     "train_sendiri": ot, "train_publik": pt, "val": cnt["val"]["own"][i], "test": cnt["test"]["own"][i],
                     "status": status(ot, pt),
                     "dilatih": "ya" if (ot + pt) > 0 else "tidak",
                     "mask_mAP50_val": (v.get(nm) or {}).get("mask_mAP50", ""),
                     "mask_mAP50_test": (t.get(nm) or {}).get("mask_mAP50", "")})
    return rows, img


def tulis(rows, img, out):
    cols = list(rows[0].keys())
    with open(out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    L = [f"Gambar: train sendiri={img['train']['own']} publik={img['train']['pub']}; val={img['val']['own']}; test={img['test']['own']}", "",
         "| ID | Kelas | Nama | Kategori | Train sendiri | Train publik | Val | Test | Dilatih | mAP50 mask val | mAP50 mask test | Status |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['kelas']} | {r['nama']} | {r['kategori']} | {r['train_sendiri']} | {r['train_publik']} | "
                 f"{r['val']} | {r['test']} | {r['dilatih']} | {r['mask_mAP50_val'] or '-'} | {r['mask_mAP50_test'] or '-'} | {r['status']} |")
    n = Counter(r["status"] for r in rows)
    L += ["", "Ringkasan status: " + ", ".join(f"{k}={v}" for k, v in sorted(n.items()))]
    open(out + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--val-csv")
    ap.add_argument("--test-csv")
    ap.add_argument("--out", default="rekap_kelas")
    a = ap.parse_args(argv)
    rows, img = susun(a.ds, a.val_csv, a.test_csv)
    tulis(rows, img, a.out)


if __name__ == "__main__":
    main()
