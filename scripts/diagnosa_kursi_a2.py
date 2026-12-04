# A2/A3: proyeksi kotak chair U2 (JSON) ke gambar kamera frame 300 + titik deteksi pembentuknya. Hanya baca.
import sys, json, numpy as np, cv2
sys.path.insert(0,'/home/labros/ta/scripts')
from pathlib import Path
import peta_v2_analisis as va
S='/tmp/claude-1000/-home-labros-ta/37a72eae-dd80-403d-859e-95fab550c0d8/scratchpad/kursi'; OUT=Path('/home/labros/ta/gambar_peta_rapi/peta_3d/diagnosa_kursi')
COL=[(0,0,255),(0,200,0),(255,0,0),(0,200,255),(255,0,255),(255,255,0)]
for rek in ['U2_terang','U2_redup']:
    img=cv2.imread(f'{S}/{rek}_f300.png'); K=json.load(open(f'{S}/{rek}_intr.json')); kal=json.load(open(f'/home/labros/ta/ukur_20261130/sesi/{rek}_kalibrasi.json')); R=np.array(kal['R']); t=np.array(kal['t'])
    def proj(P):   # titik ruangan (n,3) -> piksel
        C=(np.asarray(P)-t)@R            # R^T (p - t)
        return np.stack([K['fx']*C[:,0]/C[:,2]+K['cx'],K['fy']*C[:,1]/C[:,2]+K['cy']],1)
    sd=Path(f'/home/labros/ta/hasil/peta_k25_{rek}'); m=json.load(open(sd/'unified_map_akhir.json')); det,titik,off,info=va.baca(sd); cl=va.klaster(det)
    ov=img.copy(); lab=[]
    for n,o in enumerate(sorted([o for o in m['objects'] if o['class']=='chair'],key=lambda o:o['id'])):
        col=COL[n%len(COL)]; s=np.array(o['kotak_sudut']); z0,z1=o['dasar_p5'],o['tinggi_p95']
        bot=np.c_[s,np.full(4,z0)]; top=np.c_[s,np.full(4,z1)]; pb=proj(bot).astype(int); pt=proj(top).astype(int)
        for a in range(4):
            b=(a+1)%4
            for p,q in ((pb[a],pb[b]),(pt[a],pt[b]),(pb[a],pt[a])): cv2.line(ov,tuple(p),tuple(q),col,2,cv2.LINE_AA)
        # titik deteksi pembentuk (sampel)
        c=cl[o['id']]; ids=[r['det_id'] for r in c['obs']][::20]; G=np.concatenate([titik[off[i]:off[i+1]] for i in ids]).astype(np.float64); uv=proj(G)
        for u,v in uv[::4]:
            if 0<=u<1280 and 0<=v<720: cv2.circle(ov,(int(u),int(v)),1,col,-1)
        ctr=proj(np.array([[o['position']['x'],o['position']['y'],(z0+z1)/2]]))[0].astype(int); cv2.putText(ov,f"id{o['id']}",tuple(ctr+[4,-6]),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),4,cv2.LINE_AA); cv2.putText(ov,f"id{o['id']}",tuple(ctr+[4,-6]),cv2.FONT_HERSHEY_SIMPLEX,0.8,col,2,cv2.LINE_AA)
        lab.append((o['id'],col,o['position'],o['dimensions']))
    cv2.imwrite(str(OUT/f'overlay_kotak_chair_{rek}_f300.png'),ov); print(rek,'overlay ok'); 
