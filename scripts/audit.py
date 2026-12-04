#!/usr/bin/env python3
"""Audit ekspor JSON Label Studio (L01-L13, 19 kelas) terhadap label_config_19.xml dan split_data.csv.

Hanya membaca data asli di data_L01-L12/raw/. Menulis docs/audit_<tgl>.md dan docs/audit_<tgl>.csv.
Semua angka dihitung dari file; tidak ada angka dari catatan lama.

  python3 scripts/audit.py
  python3 scripts/audit.py --json data_L01-L12/raw/project-4-....json --tgl 20261120
"""
import argparse
import collections as C
import csv
import json
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

TA = Path(__file__).resolve().parent.parent
RAW = TA / "data_L01-L12" / "raw"
PAKET = RAW / "paket_laptop"
MIN_SISI_PX = 5      # kotak dengan sisi < 5 piksel dianggap terlalu kecil
TOL_PERSEN = 0.01    # toleransi pembulatan koordinat (%)
POLA = re.compile(r"^L\d{2}[a-d]?_(terang|redup)_f\d{4}\.png$")
SUBSETS = ["latih", "validasi", "uji terang", "uji redup"]


def baca_config(p):
    root = ET.parse(p).getroot()
    blok = {}
    for tag in ("RectangleLabels", "BrushLabels", "PolygonLabels"):
        for el in root.iter(tag):
            blok[el.get("name")] = (tag, [lb.get("value") for lb in el.iter("Label")])
    return blok


def ukuran_png(p):
    with open(p, "rb") as f:
        h = f.read(24)
    return struct.unpack(">II", h[16:24])


def nama_asli(path_ls):
    base = Path(path_ls).name
    m = re.match(r"^[0-9a-f]{8}-(.+)$", base)
    return m.group(1) if m else base


def baca_split(p):
    peta = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["sumber"].startswith("frame label"):
            b = r["bagian"]
            if b == "uji":
                b = "uji " + r["cahaya"]
            peta[Path(r["file"]).name] = b
    return peta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(RAW / "project-4-at-2026-11-20-02-53-01919d53.json"))
    ap.add_argument("--config", default=str(PAKET / "label_config_19.xml"))
    ap.add_argument("--split", default=str(PAKET / "split_data.csv"))
    ap.add_argument("--gambar", default=str(PAKET / "gambar"))
    ap.add_argument("--tgl", default="20261120")
    a = ap.parse_args()

    cfg = baca_config(a.config)
    kelas = cfg["kotak"][1]
    for n, (tag, lb) in cfg.items():
        if lb != kelas:
            print(f"PERINGATAN: urutan label blok {n} berbeda dengan blok kotak")
    blok_mask = [n for n, (t, _) in cfg.items() if t == "BrushLabels"]
    blok_poli = [n for n, (t, _) in cfg.items() if t == "PolygonLabels"]
    split = baca_split(a.split)
    folder = {p.name: p for p in Path(a.gambar).glob("*") if p.is_file()}
    tasks = json.load(open(a.json, encoding="utf-8"))

    masalah = []          # (jenis, file, detail)
    def M(j, f, d=""):
        masalah.append((j, f, d))

    hit = C.defaultdict(C.Counter)          # (subset, kelas) -> Counter(kotak/masker/poligon)
    per_gambar = {}
    nama_json = C.Counter()
    for t in tasks:
        f = nama_asli(t["data"].get("image", ""))
        nama_json[f] += 1
        sub = split.get(f)
        if not POLA.match(f):
            M("nama file tidak cocok pola", f, t["data"].get("image", ""))
        if sub is None:
            M("gambar tidak ada di split_data.csv", f)
            sub = "(tanpa subset)"
        if f not in folder:
            M("gambar di JSON tidak ada di folder gambar/", f)
        anns = [x for x in t["annotations"] if not x.get("was_cancelled")]
        if len(t["annotations"]) - len(anns):
            M("anotasi dibatalkan (tidak dihitung)", f, f"{len(t['annotations'])-len(anns)} anotasi")
        if len(anns) > 1:
            M("lebih dari 1 anotasi (semua dihitung)", f, f"{len(anns)} anotasi")
        if t.get("drafts"):
            nd = sum(len(d.get("result", [])) for d in t["drafts"])
            M("ada draf belum di-submit (tidak dihitung)", f, f"{len(t['drafts'])} draf, {nd} region")
        if t.get("predictions"):
            M("ada prediksi (tidak dihitung)", f, f"{len(t['predictions'])}")
        cnt = C.defaultdict(C.Counter)
        nobj = 0
        for an in anns:
            for r in an["result"]:
                fn, tp, v = r.get("from_name"), r.get("type"), r.get("value", {})
                labs = v.get("rectanglelabels") or v.get("brushlabels") or v.get("polygonlabels") or []
                if fn not in cfg:
                    M("from_name tidak ada di config", f, f"{fn} ({tp})")
                    continue
                for lb in labs:
                    if lb not in kelas:
                        M("nama kelas tidak ada di config", f, f"{lb} ({fn})")
                if len(labs) != 1:
                    M("region dengan jumlah label != 1", f, f"{fn} {labs} id={r.get('id')}")
                    if not labs:
                        continue
                lb = labs[0]
                jenis = "kotak" if fn == "kotak" else ("masker" if fn in blok_mask else "poligon")
                cnt[lb][jenis] += 1
                hit[(sub, lb)][jenis] += 1
                if jenis == "kotak":
                    nobj += 1
                    W, H = r.get("original_width"), r.get("original_height")
                    if f in folder and (W, H) != ukuran_png(folder[f]):
                        M("ukuran gambar di JSON beda dengan file", f, f"JSON {W}x{H}, file {ukuran_png(folder[f])}")
                    if v.get("rotation", 0) or r.get("image_rotation", 0):
                        M("kotak/gambar berotasi", f, f"{lb} id={r.get('id')}")
                    x, y, w, h = v["x"], v["y"], v["width"], v["height"]
                    if x < -TOL_PERSEN or y < -TOL_PERSEN or x + w > 100 + TOL_PERSEN or y + h > 100 + TOL_PERSEN:
                        M("kotak di luar gambar", f, f"{lb} x={x:.2f} y={y:.2f} w={w:.2f} h={h:.2f} (%) id={r.get('id')}")
                    wp, hp = w / 100 * W, h / 100 * H
                    if min(wp, hp) < MIN_SISI_PX:
                        M(f"kotak terlalu kecil (sisi < {MIN_SISI_PX} px)", f, f"{lb} {wp:.1f}x{hp:.1f} px id={r.get('id')}")
        if nobj == 0 and not any(sum(c.values()) for c in cnt.values()):
            M("gambar tanpa anotasi", f)
        for lb, c in cnt.items():
            kurang = c["kotak"] - c["masker"] - c["poligon"]
            if kurang > 0:
                M("kotak tanpa mask (masker/poligon)", f, f"{lb}: {c['kotak']} kotak, {c['masker']} masker, {c['poligon']} poligon")
            elif kurang < 0:
                M("mask/poligon lebih banyak dari kotak", f, f"{lb}: {c['kotak']} kotak, {c['masker']} masker, {c['poligon']} poligon")
        per_gambar[f] = (sub, nobj, sum(c["masker"] for c in cnt.values()), sum(c["poligon"] for c in cnt.values()))

    for f, n in nama_json.items():
        if n > 1:
            M("gambar ganda di JSON", f, f"{n} tugas")
    for f in sorted(set(folder) - set(nama_json)):
        M("gambar di folder gambar/ tidak ada di JSON", f)
    for f in sorted(set(split) - set(nama_json)):
        M("gambar di split_data.csv (frame label) tidak ada di JSON", f, split[f])

    # ---------- tabel ----------
    def jum(sub, lb, j):
        return hit[(sub, lb)][j]
    tabA = []
    for s in SUBSETS:
        g = [v for v in per_gambar.values() if v[0] == s]
        tabA.append((s, len(g), sum(v[1] for v in g), sum(v[2] for v in g), sum(v[3] for v in g)))
    lain = [v for v in per_gambar.values() if v[0] not in SUBSETS]
    if lain:
        tabA.append(("(tanpa subset)", len(lain), sum(v[1] for v in lain), sum(v[2] for v in lain), sum(v[3] for v in lain)))
    subs_all = [s for s in SUBSETS] + (["(tanpa subset)"] if lain else [])
    tabB = []
    for i, lb in enumerate(kelas):
        k = sum(jum(s, lb, "kotak") for s in subs_all)
        m = sum(jum(s, lb, "masker") for s in subs_all)
        p = sum(jum(s, lb, "poligon") for s in subs_all)
        tabB.append((i, lb, k, m, p, k - m - p))

    # ---------- CSV ----------
    out_csv = TA / "docs" / f"audit_{a.tgl}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["tabel", "subset", "id_kelas", "kelas", "file", "gambar", "kotak", "masker", "poligon", "selisih_kotak_minus_mask", "jenis_masalah", "detail"])
        for s, ng, k, m, p in tabA:
            w.writerow(["A", s, "", "", "", ng, k, m, p, k - m - p, "", ""])
        for i, lb, k, m, p, d in tabB:
            w.writerow(["B", "semua", i, lb, "", "", k, m, p, d, "kelas 0 objek" if k == 0 else "", ""])
        for s in subs_all:
            for i, lb in enumerate(kelas):
                k, m, p = jum(s, lb, "kotak"), jum(s, lb, "masker"), jum(s, lb, "poligon")
                w.writerow(["C", s, i, lb, "", "", k, m, p, k - m - p, "", ""])
        for f in sorted(per_gambar):
            s, k, m, p = per_gambar[f]
            w.writerow(["gambar", s, "", "", f, 1, k, m, p, k - m - p, "", ""])
        for j, f, d in masalah:
            w.writerow(["masalah", split.get(f, ""), "", "", f, "", "", "", "", "", j, d])

    # ---------- Markdown ----------
    L = []
    L.append(f"# Audit anotasi L01-L13 ({a.tgl})\n")
    L.append("Dibuat oleh `scripts/audit.py`; semua angka dihitung dari file asli berikut:\n")
    L.append(f"- JSON: `{Path(a.json).relative_to(TA)}` ({len(tasks)} tugas)")
    L.append(f"- Config: `{Path(a.config).relative_to(TA)}` (blok: " + ", ".join(f"{n}={t}" for n, (t, _) in cfg.items()) + ")")
    L.append(f"- Split: `{Path(a.split).relative_to(TA)}` (baris sumber 'frame label')")
    L.append(f"- Folder gambar: `{Path(a.gambar).relative_to(TA)}` ({len(folder)} file)")
    L.append(f"- Hanya anotasi yang di-submit dan tidak dibatalkan yang dihitung (draf dan prediksi tidak). "
             f"Objek = region kotak. Kotak terlalu kecil = sisi < {MIN_SISI_PX} px.\n")
    L.append("## Tabel A. Gambar dan objek per subset\n")
    L.append("| Subset | Gambar | Objek (kotak) | Masker | Poligon |\n|---|---:|---:|---:|---:|")
    for s, ng, k, m, p in tabA:
        L.append(f"| {s} | {ng} | {k} | {m} | {p} |")
    L.append(f"| **Total** | **{sum(r[1] for r in tabA)}** | **{sum(r[2] for r in tabA)}** | **{sum(r[3] for r in tabA)}** | **{sum(r[4] for r in tabA)}** |\n")
    L.append("## Tabel B. Objek per kelas (urutan label_config_19.xml)\n")
    L.append("| ID | Kelas | Kotak | Masker | Poligon | Selisih (kotak - masker - poligon) | Catatan |\n|---:|---|---:|---:|---:|---:|---|")
    for i, lb, k, m, p, d in tabB:
        cat = "**0 objek**" if k == 0 else ("< 5 objek" if k < 5 else "")
        L.append(f"| {i} | {lb} | {k} | {m} | {p} | {d} | {cat} |")
    L.append("")
    L.append("## Tabel C. Objek (kotak) per kelas per subset\n")
    L.append("| ID | Kelas | " + " | ".join(subs_all) + " | Total |\n|---:|---|" + "---:|" * (len(subs_all) + 1))
    for i, lb in enumerate(kelas):
        v = [jum(s, lb, "kotak") for s in subs_all]
        L.append(f"| {i} | {lb} | " + " | ".join(("**0**" if x == 0 else str(x)) for x in v) + f" | {sum(v)} |")
    L.append("")
    L.append("## Objek per gambar\n")
    L.append("| File | Subset | Kotak | Masker | Poligon |\n|---|---|---:|---:|---:|")
    for f in sorted(per_gambar):
        s, k, m, p = per_gambar[f]
        L.append(f"| {f} | {s} | {k} | {m} | {p} |")
    L.append("")
    L.append("## Daftar masalah\n")
    jenis = C.Counter(j for j, _, _ in masalah)
    semua_jenis = ["gambar tanpa anotasi", "nama kelas tidak ada di config", "kotak di luar gambar",
                   f"kotak terlalu kecil (sisi < {MIN_SISI_PX} px)", "kotak tanpa mask (masker/poligon)",
                   "gambar di JSON tidak ada di folder gambar/", "gambar di folder gambar/ tidak ada di JSON",
                   "nama file tidak cocok pola"]
    L.append("| Jenis | Jumlah |\n|---|---:|")
    for j in semua_jenis + sorted(set(jenis) - set(semua_jenis)):
        L.append(f"| {j} | {jenis.get(j, 0)} |")
    L.append("")
    for j in semua_jenis + sorted(set(jenis) - set(semua_jenis)):
        rows = [(f, d) for jj, f, d in masalah if jj == j]
        if rows:
            L.append(f"### {j} ({len(rows)})\n")
            for f, d in rows:
                L.append(f"- `{f}`" + (f": {d}" if d else ""))
            L.append("")
    out_md = TA / "docs" / f"audit_{a.tgl}.md"
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"tulis {out_md}\ntulis {out_csv}")
    for r in tabA:
        print("A", r)
    print("masalah:", dict(jenis))


if __name__ == "__main__":
    main()
