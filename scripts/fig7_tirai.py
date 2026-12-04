#!/usr/bin/env python3
"""Fig. 7 versi bertirai: frame t = 279,9 dtk dari video komposit run 332 dtk + tirai sisi kiri (sama dengan video halaman).
Hanya tampilan; gambar jurnal (static/images/fig7_live.png) tidak diubah. Pakai: python ~/ta/scripts/fig7_tirai.py"""
import subprocess, numpy as np, cv2
H = '/home/labros/ta'; TMP = '/tmp/claude-1000/-home-labros-ta/d1107e83-e952-4666-b50f-81a551da04a5/scratchpad/f7_279.png'
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '279.1', '-i', f'{H}/rekam_peta_live/skenario_20261202_001353/video_komposit.mp4', '-frames:v', '1', TMP], check=True)
fr = cv2.imread(TMP); x, y, w, h = 8, 62, 470, 264           # panel kamera peta_skenario_live.py (CAM_X, CAM_Y, CAM_W, CAM_H)
m = cv2.resize(cv2.imread(f'{H}/hasil/tirai_zona/tirai_mask_kiri.png', 0), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255 * (247 / 255)
roi = fr[y:y + h, x:x + w].astype(np.float32); fr[y:y + h, x:x + w] = (roi * (1 - m) + np.array([46, 40, 40], np.float32) * m).astype(np.uint8)
cv2.imwrite(f'{H}/static/images/fig7_live_tirai.png', fr); print(fr.shape)
