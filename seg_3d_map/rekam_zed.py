#!/usr/bin/env python3
"""Rekam ZED 2 dengan PRATINJAU LIVE seperti kamera HP.
  python rekam_zed.py --sesi s02 --durasi 90 --catatan "perabot statis, tanpa orang"
Alur: jendela pratinjau terbuka -> atur kamera sampai semua titik terlihat ->
      klik tombol hijau (atau tekan SPASI) -> hitung mundur -> rekam -> selesai.
Tombol keyboard: SPASI/ENTER = mulai | G = garis bantu | Q/ESC = batal.
"""
import argparse, json, os, time, datetime
import cv2
import pyzed.sl as sl

ap = argparse.ArgumentParser()
ap.add_argument("--sesi", required=True)
ap.add_argument("--durasi", type=int, default=90, help="detik kegiatan inti")
ap.add_argument("--diam", type=int, default=5, help="detik diam awal dan akhir")
ap.add_argument("--hitung", type=int, default=5, help="hitung mundur sebelum rekam")
ap.add_argument("--out", default=os.path.expanduser("~/ta/scan_20261111"))
ap.add_argument("--res", default="HD1080", choices=["HD720", "HD1080"])
ap.add_argument("--catatan", default="")
ap.add_argument("--kunci", action="store_true",
                help="kunci eksposur, gain, white balance. Nilai disimpan/dibaca di <out>/eksposur.json; "
                     "bila belum ada, diambil dari nilai otomatis saat tombol MULAI ditekan")
a = ap.parse_args()

folder = os.path.join(a.out, a.sesi)
os.makedirs(folder, exist_ok=True)

init = sl.InitParameters()
init.camera_resolution = sl.RESOLUTION.HD1080 if a.res == "HD1080" else sl.RESOLUTION.HD720
init.camera_fps = 30
init.depth_mode = sl.DEPTH_MODE.NONE
cam = sl.Camera()
err = cam.open(init)
if err != sl.ERROR_CODE.SUCCESS:
    raise SystemExit(f"Gagal buka kamera: {err}")

VS = sl.VIDEO_SETTINGS
ATUR = [("exposure", VS.EXPOSURE), ("gain", VS.GAIN), ("wb_kelvin", VS.WHITEBALANCE_TEMPERATURE)]
FILE_KUNCI = os.path.join(a.out, "eksposur.json")

def baca_setelan():
    h = {}
    for nama, s in [("aec_agc", VS.AEC_AGC), ("wb_auto", VS.WHITEBALANCE_AUTO)] + ATUR:
        e, v = cam.get_camera_settings(s)
        h[nama] = v if e == sl.ERROR_CODE.SUCCESS else f"gagal: {e}"
    return h

def kunci(nilai):
    cam.set_camera_settings(VS.WHITEBALANCE_AUTO, 0)
    for nama, s in ATUR:
        e = cam.set_camera_settings(s, int(nilai[nama]))
        if e != sl.ERROR_CODE.SUCCESS:
            print(f"PERINGATAN: gagal mengatur {nama}={nilai[nama]}: {e}")

terkunci = False
if a.kunci and os.path.exists(FILE_KUNCI):
    kunci(json.load(open(FILE_KUNCI)))
    terkunci = True
    print(f"Eksposur dikunci dari {FILE_KUNCI}: {baca_setelan()}")

mat = sl.Mat()
WIN = f"ZED 2 - {a.sesi}"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, 1280, 720)
klik = {"mulai": False}
BTN = (20, 20, 330, 90)  # x1,y1,x2,y2 pada tampilan 1280x720

def on_mouse(ev, x, y, fl, pr):
    if ev == cv2.EVENT_LBUTTONDOWN and BTN[0] <= x <= BTN[2] and BTN[1] <= y <= BTN[3]:
        klik["mulai"] = True
cv2.setMouseCallback(WIN, on_mouse)

def ambil():
    if cam.grab() != sl.ERROR_CODE.SUCCESS:
        return None
    cam.retrieve_image(mat, sl.VIEW.LEFT)
    return cv2.cvtColor(mat.get_data(), cv2.COLOR_BGRA2BGR)

def tampil(frame, teks=None, warna=(0, 200, 0), tombol=False, grid=False):
    v = cv2.resize(frame, (1280, 720))
    if grid:
        for i in (1, 2):
            cv2.line(v, (1280*i//3, 0), (1280*i//3, 720), (255, 255, 255), 1)
            cv2.line(v, (0, 720*i//3), (1280, 720*i//3), (255, 255, 255), 1)
    if tombol:
        cv2.rectangle(v, BTN[:2], BTN[2:], (0, 160, 0), -1)
        cv2.putText(v, "AMAN - MULAI", (BTN[0]+25, BTN[1]+47), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(v, "(atau SPASI)  G=garis  Q=batal", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if teks:
        cv2.putText(v, teks, (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 1.0, warna, 3)
    cv2.imshow(WIN, v)
    return cv2.waitKey(1) & 0xFF

# ---- TAHAP 1: pratinjau sampai kamu klik AMAN ----
grid = False
last = None
while not klik["mulai"]:
    f = ambil()
    if f is None:
        continue
    last = f
    k = tampil(f, "Pastikan K1-K5 & V1-V2 terlihat, tanpa orang", (0, 255, 255), True, grid)
    if k in (32, 13):
        klik["mulai"] = True
    elif k in (ord("g"), ord("G")):
        grid = not grid
    elif k in (ord("q"), 27):
        cam.close(); cv2.destroyAllWindows(); raise SystemExit("Dibatalkan.")

if a.kunci and not terkunci:
    s0 = baca_setelan()
    nilai = {nama: s0[nama] for nama, _ in ATUR}
    if all(isinstance(v, int) for v in nilai.values()):
        kunci(nilai)
        nilai.update(diambil_dari_sesi=a.sesi, waktu=datetime.datetime.now().isoformat(timespec="seconds"))
        json.dump(nilai, open(FILE_KUNCI, "w"), indent=2)
        terkunci = True
        print(f"Eksposur otomatis saat MULAI dikunci dan disimpan ke {FILE_KUNCI}: {nilai}")
    else:
        print(f"PERINGATAN: setelan tidak terbaca, eksposur TIDAK dikunci: {s0}")

# ---- TAHAP 2: hitung mundur (kamera tetap menampilkan gambar) ----
t0 = time.time()
while time.time() - t0 < a.hitung:
    f = ambil()
    if f is None:
        continue
    sisa = a.hitung - int(time.time() - t0)
    tampil(f, f"MULAI {sisa} - jauhi kamera, jangan menyentuhnya", (0, 165, 255))
foto_awal = os.path.join(folder, f"{a.sesi}_awal.png")
f = ambil()
cv2.imwrite(foto_awal, f)

# ---- TAHAP 3: rekam ----
svo = os.path.join(folder, f"{a.sesi}.svo2")
err = cam.enable_recording(sl.RecordingParameters(svo, sl.SVO_COMPRESSION_MODE.H264))
if err != sl.ERROR_CODE.SUCCESS:
    cam.close(); cv2.destroyAllWindows(); raise SystemExit(f"Gagal mulai rekam: {err}")
total = a.diam + a.durasi + a.diam
mulai = datetime.datetime.now().isoformat(timespec="seconds")
t0 = time.time(); n = 0; batal = False
while time.time() - t0 < total:
    f = ambil()
    if f is None:
        continue
    n += 1
    s = time.time() - t0
    fase = "DIAM" if s < a.diam or s >= a.diam + a.durasi else "KEGIATAN"
    if n % 2 == 0:
        k = tampil(f, f"REC {int(s)}/{total} dtk  {fase}", (0, 0, 255))
        if k in (ord("q"), 27):
            batal = True; break
foto_akhir = os.path.join(folder, f"{a.sesi}_akhir.png")
f = ambil()
if f is not None:
    cv2.imwrite(foto_akhir, f)
setelan_akhir = baca_setelan()
cam.disable_recording(); cam.close(); cv2.destroyAllWindows()

meta = dict(sesi=a.sesi, mulai=mulai, durasi_total_dtk=total, frame=n,
            resolusi=a.res, fps=30, depth="NONE (dihitung saat playback)",
            catatan=a.catatan, dihentikan_manual=batal, file=os.path.basename(svo),
            eksposur_terkunci=terkunci, setelan_kamera_akhir=setelan_akhir)
json.dump(meta, open(os.path.join(folder, f"{a.sesi}_meta.json"), "w"), indent=2, ensure_ascii=False)
print(f"Selesai: {svo} ({os.path.getsize(svo)/1e6:.0f} MB), frame={n}" + ("  [DIHENTIKAN MANUAL]" if batal else ""))
