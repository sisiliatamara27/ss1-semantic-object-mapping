# A3: mask chair per frame (model B, parameter node) -> titik ruangan -> jejak; bandingkan dengan kotak JSON dan bagian gambar. Hanya baca; GPU venv_gpu.
import sys, json, numpy as np, cv2
sys.path.insert(0,'/home/labros/ta/scripts')
from pathlib import Path
import peta_v2_proses as vp
from ultralytics import YOLO
S='/tmp/claude-1000/-home-labros-ta/37a72eae-dd80-403d-859e-95fab550c0d8/scratchpad/kursi'; OUT=Path('/home/labros/ta/gambar_peta_rapi/peta_3d/diagnosa_kursi')
model=YOLO('/home/labros/ta/runs/T1T2_seg25_B/weights/best.pt'); P1=vp.P1; names=model.names; ci=[k for k,v in names.items() if v=='chair'][0]
rows=[]
for rek in ['U2_terang','U2_redup']:
    img=cv2.imread(f'{S}/{rek}_f300.png'); X=np.load(f'{S}/{rek}_f300_xyz.npy'); kal=json.load(open(f'/home/labros/ta/ukur_20261130/sesi/{rek}_kalibrasi.json')); R=np.array(kal['R']); t=np.array(kal['t'])
    r=model.predict(img,conf=P1['conf'],iou=P1['iou'],imgsz=P1['imgsz'],retina_masks=P1['retina_masks'],max_det=P1['max_det'],device=0,verbose=False)[0]
    ov=img.copy(); n=0
    for mk,c,cf in zip(r.masks.data.cpu().numpy()>0.5,r.boxes.cls.cpu().numpy().astype(int),r.boxes.conf.cpu().numpy()):
        if names[c]!='chair': continue
        me=cv2.erode(mk.astype(np.uint8),vp.KER).astype(bool); pts=X[me]; pts=pts[np.isfinite(pts).all(1)]
        if len(pts)<20: me=mk; pts=X[me]; pts=pts[np.isfinite(pts).all(1)]
        G=pts@R.T+t; ys,xs=np.nonzero(me); cx,cy=int(xs.mean()),int(ys.mean())
        col=[(0,0,255),(0,200,0),(255,0,0),(0,200,255)][n%4]; n+=1
        ov[me]=(0.5*ov[me]+0.5*np.array(col)).astype(np.uint8); cv2.putText(ov,f'm{n} {cf:.2f}',(cx-30,cy),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),3,cv2.LINE_AA); cv2.putText(ov,f'm{n} {cf:.2f}',(cx-30,cy),cv2.FONT_HERSHEY_SIMPLEX,0.7,col,1,cv2.LINE_AA)
        lo=np.percentile(G,5,0); hi=np.percentile(G,95,0); med=np.median(G,0); dep=np.linalg.norm(pts,axis=1); dm=np.median(dep)
        rows.append(dict(rekaman=rek,mask=f'm{n}',skor=round(float(cf),3),piksel=int(me.sum()),pusat_piksel=f'{cx},{cy}',median_x=round(med[0],2),median_y=round(med[1],2),median_z=round(med[2],2),
                         rentang_x_p5_p95=round(hi[0]-lo[0],2),rentang_y_p5_p95=round(hi[1]-lo[1],2),rentang_z_p5_p95=round(hi[2]-lo[2],2),
                         titik_dalam_0p15m_median_kedalaman=round(float(np.mean(np.abs(dep-dm)<0.15)),2),titik_lebih_jauh_0p3m=round(float(np.mean(dep>dm+0.3)),3),titik_lebih_dekat_0p3m=round(float(np.mean(dep<dm-0.3)),3),
                         jarak_median=round(float(dm),2),z_p5=round(lo[2],2),z_p95=round(hi[2],2)))
    cv2.imwrite(str(OUT/f'overlay_mask_chair_{rek}_f300.png'),ov)
import csv
with open(OUT/'A3_mask_chair_per_frame_f300.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for x in rows: print(x)
