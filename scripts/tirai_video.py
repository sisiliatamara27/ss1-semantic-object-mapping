#!/usr/bin/env python3
"""Pasang tirai zona (hasil/tirai_zona/tirai_mask_kiri.png) pada panel kamera video komposit, lalu kecilkan untuk halaman web.
Tirai hanya menutup tampilan (overlay gelap 97%); data, deteksi, dan peta tidak diubah.
  python ~/ta/scripts/tirai_video.py"""
import subprocess, numpy as np, cv2
H = '/home/labros/ta'; TMP = '/tmp/claude-1000/-home-labros-ta/d1107e83-e952-4666-b50f-81a551da04a5/scratchpad'
mask = cv2.imread(f'{H}/hasil/tirai_zona/tirai_mask_kiri.png', 0)
JOBS = [  # (video asal, panel kamera x,y,w,h, keluaran, kecepatan (detik sumber -> detik keluaran) atau None)
    (f'{H}/rekam_peta_live/skenario_20261202_001353/video_komposit.mp4', (8, 62, 470, 264), f'{H}/static/videos/teaser.mp4', None, 10),
    (f'{H}/rekam_peta_live/skenario_20261201_231920/video_komposit.mp4', (12, 66, 615, 346), f'{H}/static/videos/peta_live.mp4', (625.375, 300.0), 8),
]
for src, (x, y, w, h), out, speed, fps in JOBS:
    png = np.zeros((768, 1366, 4), np.uint8)
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    png[y:y + h, x:x + w, :3] = (46, 40, 40); png[y:y + h, x:x + w, 3] = (m * 247).astype(np.uint8)
    p = f'{TMP}/tirai_{x}_{y}.png'; cv2.imwrite(p, png)
    vf = '[0:v][1:v]overlay=0:0[o];[o]' + ('setpts=PTS*%f/%f,' % (speed[1], speed[0]) if speed else '') + f'scale=1100:-2,fps={fps}[v]'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-i', p, '-filter_complex', vf, '-map', '[v]', '-c:v', 'libx264', '-crf', '32',
                    '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', out], check=True)
    print('ok', out)
