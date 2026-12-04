import pyzed.sl as sl, cv2, time, os
zed = sl.Camera()
ip = sl.InitParameters()
ip.camera_resolution = sl.RESOLUTION.HD720
ip.camera_fps = 15
ip.depth_mode = sl.DEPTH_MODE.NONE
if zed.open(ip) != sl.ERROR_CODE.SUCCESS:
    raise SystemExit("Kamera gagal dibuka. Tutup program lain yang memakai kamera, lalu coba lagi.")
img = sl.Mat()
out = os.path.expanduser("~/ta/ukur_20261130/catatan")
print("Tekan s = simpan foto, q = keluar")
while True:
    if zed.grab() == sl.ERROR_CODE.SUCCESS:
        zed.retrieve_image(img, sl.VIEW.LEFT)
        f = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR)
        h, w = f.shape[:2]
        cv2.line(f, (w//2-40, h//2), (w//2+40, h//2), (0,0,255), 2)
        cv2.line(f, (w//2, h//2-40), (w//2, h//2+40), (0,0,255), 2)
        cv2.imshow("ZED kiri (silang merah = titik tengah)", f)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('s'):
            n = os.path.join(out, "titik_tengah_%d.png" % int(time.time()))
            cv2.imwrite(n, f); print("tersimpan:", n)
        if k == ord('q'):
            break
zed.close(); cv2.destroyAllWindows()
