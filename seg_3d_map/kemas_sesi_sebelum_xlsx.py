#!/usr/bin/env python3
"""Kemas keterangan satu susunan (L01-L12) di ~/ta/data_L01-L12/<susunan>/.
   python kemas_sesi.py --susunan L02
   python kemas_sesi.py --susunan L05 --usb 5000M      (USB yang dicek sebelum merekam)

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
ap.add_argument("--susunan", required=True, help="mis. L02")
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
if not os.path.exists(pu):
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
