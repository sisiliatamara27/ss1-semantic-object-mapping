# Rekam ZED 2: .svo2 (data asli) + .mp4 (untuk ditunjukkan ke Pak)
# Pakai: python3 rekam_zed.py NAMA DETIK    contoh: python3 rekam_zed.py U1_terang 30
import sys, cv2, time
import pyzed.sl as sl
nama = sys.argv[1]; detik = int(sys.argv[2]) if len(sys.argv) > 2 else 30
zed = sl.Camera(); ip = sl.InitParameters()
ip.camera_resolution = sl.RESOLUTION.HD720
ip.camera_fps = 15
ip.depth_mode = sl.DEPTH_MODE.NONE
if zed.open(ip) != sl.ERROR_CODE.SUCCESS: sys.exit("Kamera gagal dibuka. Tutup program kamera lain dulu.")
rec = sl.RecordingParameters(nama + ".svo2", sl.SVO_COMPRESSION_MODE.H265)
if zed.enable_recording(rec) != sl.ERROR_CODE.SUCCESS: sys.exit("Gagal mulai merekam SVO.")
img = sl.Mat(); vw = None; t0 = time.time(); n = 0
while time.time() - t0 < detik:
    if zed.grab() == sl.ERROR_CODE.SUCCESS:
        zed.retrieve_image(img, sl.VIEW.LEFT)
        fr = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR)
        if vw is None: vw = cv2.VideoWriter(nama + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (fr.shape[1], fr.shape[0]))
        vw.write(fr); n += 1
vw.release(); zed.disable_recording(); zed.close()
print("selesai:", n, "frame ->", nama + ".svo2 dan", nama + ".mp4")
