# Ambil frame dari video T1/T2 untuk anotasi. Pakai: python3 ekstrak_frame.py [tiap_berapa_frame]
# Contoh: python3 ekstrak_frame.py 15   (video 15 fps -> 1 frame per detik)
import cv2, os, sys
tiap = int(sys.argv[1]) if len(sys.argv) > 1 else 15
os.makedirs("frames_T", exist_ok=True)
total = 0
for nama in ["T1_terang", "T1_redup", "T2_terang", "T2_redup"]:
    cap = cv2.VideoCapture(nama + ".mp4")
    if not cap.isOpened(): print("TIDAK ADA:", nama + ".mp4"); continue
    i = 0; k = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i >= 15 and i % tiap == 0:   # lewati 1 detik pertama
            cv2.imwrite(f"frames_T/{nama}_{k:03d}.jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 95]); k += 1
        i += 1
    print(nama, ":", k, "frame dari", i, "frame video"); total += k
print("total:", total, "gambar di folder frames_T")
