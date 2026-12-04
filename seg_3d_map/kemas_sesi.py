#!/usr/bin/env python3
"""Kemas keterangan satu susunan (L01-L12) di ~/ta/data_L01-L12/<susunan>/.
   python kemas_sesi.py --susunan L02
   python kemas_sesi.py --susunan L05 --usb 5000M      (USB yang dicek sebelum merekam)
   python kemas_sesi.py --sesi L11 --xlsx ~/ta/data_L01-L12/Susunan_L01-L12_18kelas_campuran_ukur.xlsx
       (--sesi = --susunan; --xlsx: posisi_ukur.csv diisi dari lembar "Ukur posisi" Excel, hasil ukur manual,
        lalu dicek: x/y terisi, 0<=x<=5,4, 0<=y<=3,6, zona cocok, tinggi alas angka. Pelanggaran hanya dilaporkan.)

Untuk setiap folder rekaman <susunan>_<kondisi>/ yang berisi <sesi>_meta.json:
  - baca _meta.json (mulai, resolusi, eksposur, catatan);
  - baca SVO BERURUTAN dari frame 0 sampai habis (tanpa lompat): jumlah frame menurut kepala SVO (frame_svo)
    dan yang terbaca (frame_dibaca; SDK kadang tidak menyerahkan frame terakhir), cap waktu frame pertama
    dan terakhir -> jam mulai/selesai rekaman, fps nyata = (frame-1)/rentang;
  - kecerahan rata-rata (abu-abu 0-255) _awal.png dan _akhir.png, ukuran dan warna PNG;
  - tulis keterangan.csv (satu baris) di folder rekaman.
Di folder susunan: posisi_ukur.csv (daftar benda dari catatan; HANYA dibuat bila belum ada, tidak pernah
ditimpa) dan ringkasan_<susunan>.csv. Di folder induk: ringkasan_L01-L12.csv disusun ulang dari semua
ringkasan_L*.csv. Tidak ada angka yang ditulis bila tidak terbaca dari file."""
import argparse, csv, datetime, glob, json, os, re, subprocess
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("--susunan", "--sesi", dest="susunan", required=True, help="mis. L02")
ap.add_argument("--xlsx", default="", help="Excel susunan dengan lembar 'Ukur posisi' (hasil ukur manual)")
ap.add_argument("--root", default=os.path.expanduser("~/ta/data_L01-L12"))
ap.add_argument("--status-ukur", default="tidak diukur (sesi latih)",
                help="status di posisi_ukur.csv bila file itu belum ada")
ap.add_argument("--usb", default="", help="kecepatan USB saat merekam; kosong = dibaca lsusb sekarang")
a = ap.parse_args()

LAMPU = {"terang": "semua lampu menyala", "redup": "1 lampu dimatikan (lampu yang sama dengan sesi S01)"}
dir_sus = os.path.join(a.root, a.susunan)
assert os.path.isdir(dir_sus), f"folder {dir_sus} tidak ada"


def usb_sekarang():
    try:
        out = subprocess.run(["lsusb", "-t"], capture_output=True, text=True).stdout
        sp = [l.split(",")[-1].strip() for l in out.splitlines() if "uvcvideo" in l]
        return (sp[0] if sp else "kamera tidak terdeteksi") + \
            f" (lsusb saat kemas {datetime.datetime.now():%Y-%m-%d %H:%M})"
    except Exception as e:
        return f"tidak terbaca ({e})"


def baca_svo(p):
    import pyzed.sl as sl
    i = sl.InitParameters(); i.set_from_svo_file(p)
    i.depth_mode = sl.DEPTH_MODE.NONE; i.svo_real_time_mode = False
    c = sl.Camera()
    if c.open(i) != sl.ERROR_CODE.SUCCESS: return None
    n_hdr = c.get_svo_number_of_frames(); n = 0; t0 = t1 = None
    while c.grab() == sl.ERROR_CODE.SUCCESS:          # berurutan dari frame 0
        t = c.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        if t0 is None: t0 = t
        t1 = t; n += 1
    c.close()
    return n_hdr, n, t0, t1


def info_png(p):
    if not os.path.exists(p): return dict(ada=False)
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    h, w = im.shape[:2]; ch = 1 if im.ndim == 2 else im.shape[2]
    berwarna = ch >= 3 and not (np.array_equal(im[..., 0], im[..., 1]) and np.array_equal(im[..., 1], im[..., 2]))
    g = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY) if ch >= 3 else im
    return dict(ada=True, ukuran=f"{w}x{h}", berwarna=berwarna, kecerahan=round(float(g.mean()), 2))


def benda_dari_catatan(cat):
    """'Kamar: pisau (lantai), buku (kasur). Dapur A: ...' -> [(zona, benda, tempat)]"""
    out = []
    for m in re.finditer(r"(Kamar|Dapur A|Ruang makan B):\s*([^.]*)\.", cat):
        for b in re.finditer(r"([^,(]+?)\s*\(([^)]*)\)", m.group(2)):
            out.append((m.group(1), b.group(1).strip(), b.group(2).strip()))
    return out


usb = a.usb or usb_sekarang()
baris = []; catatan_pertama = None
for meta_p in sorted(glob.glob(os.path.join(dir_sus, f"{a.susunan}_*", "*_meta.json"))):
    folder = os.path.dirname(meta_p); meta = json.load(open(meta_p)); sesi = meta["sesi"]
    kondisi = sesi.split("_", 1)[1] if "_" in sesi else ""
    svo = os.path.join(folder, meta.get("file", f"{sesi}.svo2"))
    r = baca_svo(svo) if os.path.exists(svo) else None
    awal, akhir = info_png(f"{folder}/{sesi}_awal.png"), info_png(f"{folder}/{sesi}_akhir.png")
    ek = meta.get("setelan_kamera_akhir", {})
    k = dict(susunan=a.susunan, sesi=sesi, kondisi_cahaya=kondisi, lampu=LAMPU.get(kondisi, ""),
             mulai_meta=meta.get("mulai", ""), durasi_total_dtk_meta=meta.get("durasi_total_dtk", ""),
             resolusi=meta.get("resolusi", ""), usb=usb,
             eksposur_terkunci=meta.get("eksposur_terkunci", ""), exposure=ek.get("exposure", ""),
             gain=ek.get("gain", ""), wb_kelvin=ek.get("wb_kelvin", ""), aec_agc=ek.get("aec_agc", ""),
             wb_auto=ek.get("wb_auto", ""), frame_meta=meta.get("frame", ""))
    if r:
        n_hdr, n, t0, t1 = r; dur = (t1 - t0) / 1e9
        k.update(frame_svo=n_hdr, frame_dibaca=n, jam_mulai_rekam=datetime.datetime.fromtimestamp(t0 / 1e9).strftime("%Y-%m-%d %H:%M:%S"),
                 jam_selesai_rekam=datetime.datetime.fromtimestamp(t1 / 1e9).strftime("%Y-%m-%d %H:%M:%S"),
                 rentang_frame_dtk=round(dur, 3), fps_nyata=round((n - 1) / dur, 2) if dur > 0 else "")
    else:
        k.update(frame_svo="", frame_dibaca="", jam_mulai_rekam="", jam_selesai_rekam="", rentang_frame_dtk="", fps_nyata="")
    k.update(ukuran_svo_byte=os.path.getsize(svo) if os.path.exists(svo) else "",
             kecerahan_awal=awal.get("kecerahan", ""), kecerahan_akhir=akhir.get("kecerahan", ""),
             png_awal=f"{awal.get('ukuran','tidak ada')} {'berwarna' if awal.get('berwarna') else 'TIDAK berwarna'}",
             png_akhir=f"{akhir.get('ukuran','tidak ada')} {'berwarna' if akhir.get('berwarna') else 'TIDAK berwarna'}",
             catatan=meta.get("catatan", ""))
    with open(os.path.join(folder, "keterangan.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(k)); w.writeheader(); w.writerow(k)
    baris.append(k)
    if catatan_pertama is None: catatan_pertama = meta.get("catatan", "")
    print(f"{sesi}: frame_svo={k['frame_svo']} fps={k['fps_nyata']} kecerahan={k['kecerahan_awal']} "
          f"exp={k['exposure']}/{k['gain']}/{k['wb_kelvin']} -> {folder}/keterangan.csv")
assert baris, f"tidak ada rekaman di {dir_sus}"

pu = os.path.join(dir_sus, "posisi_ukur.csv")


def angka(v):
    """angka dari sel Excel: 0.2, '0,2', '0,2 m' -> float; selain itu None"""
    if isinstance(v, (int, float)) and not isinstance(v, bool): return float(v)
    if isinstance(v, str):
        m = re.fullmatch(r"\s*(-?\d+(?:[.,]\d+)?)\s*(m)?\s*", v)
        if m: return float(m.group(1).replace(",", "."))
    return None


def zona_dari_xy(x, y):
    if x < 2.4: return "Kamar"
    return "Dapur (A)" if y < 1.8 else "Ruang makan (B)"


if a.xlsx and not os.path.exists(pu):
    import openpyxl
    ws = openpyxl.load_workbook(os.path.expanduser(a.xlsx), data_only=True)["Ukur posisi"]
    kol = ["susunan", "zona", "benda", "tempat", "garis_solatip_terdekat", "x_garis_m", "y_garis_m",
           "jarak_x_cm", "jarak_y_cm", "x_m", "y_m", "x_m_hitung_ulang", "y_m_hitung_ulang", "tinggi_alas_m",
           "status", "masalah"]
    rows = []; nama_x = os.path.basename(a.xlsx)
    for r in ws.iter_rows(min_row=3, values_only=True):
        if r[0] is None or str(r[0]).strip() != a.susunan: continue
        xg, yg, jx, jy, xm, ym, ta = (angka(r[i]) for i in (5, 6, 7, 8, 9, 10, 11))
        xh = round(xg + jx / 100, 3) if None not in (xg, jx) else None
        yh = round(yg + jy / 100, 3) if None not in (yg, jy) else None
        mas = []
        if xm is None or ym is None: mas.append(f"x_m/y_m kosong atau bukan angka ({r[9]!r}, {r[10]!r})")
        else:
            if not 0 <= xm <= 5.4: mas.append(f"x_m {xm:.2f} di luar 0-5,4")
            if not 0 <= ym <= 3.6: mas.append(f"y_m {ym:.2f} di luar 0-3,6")
            if zona_dari_xy(xm, ym) != str(r[1]).strip(): mas.append(f"zona dari x,y = {zona_dari_xy(xm, ym)}, Excel = {r[1]}")
            if xh is not None and abs(xh - xm) > 0.005: mas.append(f"x_m Excel {xm} != hitung ulang {xh}")
            if yh is not None and abs(yh - ym) > 0.005: mas.append(f"y_m Excel {ym} != hitung ulang {yh}")
        if ta is None: mas.append(f"tinggi alas bukan angka ({r[11]!r})")
        rows.append(dict(susunan=a.susunan, zona=r[1], benda=r[2], tempat=r[3], garis_solatip_terdekat=r[4],
                         x_garis_m=xg, y_garis_m=yg, jarak_x_cm=jx, jarak_y_cm=jy,
                         x_m=round(xm, 3) if xm is not None else "", y_m=round(ym, 3) if ym is not None else "",
                         x_m_hitung_ulang=xh if xh is not None else "", y_m_hitung_ulang=yh if yh is not None else "",
                         tinggi_alas_m=ta if ta is not None else "", status=f"diukur manual ({nama_x})",
                         masalah="; ".join(mas)))
    assert rows, f"tidak ada baris {a.susunan} di lembar 'Ukur posisi' {a.xlsx}"
    with open(pu, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=kol); w.writeheader(); w.writerows(rows)
    print(f"dibuat {pu} dari Excel: {len(rows)} benda")
    for d in rows:
        print(f"  {d['zona']:16} {d['benda']:13} {d['tempat']:11} x={d['x_m']} y={d['y_m']} tinggi={d['tinggi_alas_m']}"
              + (f"  <-- {d['masalah']}" if d["masalah"] else ""))
    print(f"benda bermasalah: {sum(1 for d in rows if d['masalah'])} dari {len(rows)}")
elif not os.path.exists(pu):
    with open(pu, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["susunan", "zona", "benda", "tempat", "x_m", "y_m", "status"])
        for z, b, t in benda_dari_catatan(catatan_pertama or ""):
            w.writerow([a.susunan, z, b, t, "", "", a.status_ukur])
    print(f"dibuat {pu}")
else:
    print(f"{pu} sudah ada, tidak ditimpa")

kolom = list(baris[0])
with open(os.path.join(dir_sus, f"ringkasan_{a.susunan}.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=kolom); w.writeheader(); w.writerows(baris)

semua = []
for p in sorted(glob.glob(os.path.join(a.root, "L*", "ringkasan_L*.csv"))):
    semua += list(csv.DictReader(open(p, encoding="utf-8-sig")))
with open(os.path.join(a.root, "ringkasan_L01-L12.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=kolom, extrasaction="ignore"); w.writeheader(); w.writerows(semua)
print(f"ringkasan_{a.susunan}.csv dan ringkasan_L01-L12.csv ({len(semua)} baris) diperbarui")
