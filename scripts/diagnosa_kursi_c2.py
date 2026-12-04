# C2: kotak kursi VERSI TERPISAH (ukuran dari meteran Sisilia). Peta/JSON asli tidak diubah. Posisi = posisi JSON; yaw dari jejak inti; tinggi 0..0,85 m.
import sys, json, csv, math
sys.path.insert(0,'/home/labros/ta/scripts')
from pathlib import Path
import numpy as np, cv2
import peta_v2_analisis as va
S='/tmp/claude-1000/-home-labros-ta/37a72eae-dd80-403d-859e-95fab550c0d8/scratchpad/kursi'; OUT=Path('/home/labros/ta/gambar_peta_rapi/peta_3d/diagnosa_kursi/koreksi_ukuran'); TOT,DUD,LEB_DUD,LEB_SAND,TELAPAK=0.85,0.37,0.40,0.32,0.42
LW=TELAPAK   # panjang x lebar jejak = 0,42 x 0,42 (hanya lebar telapak 0,42 yang diukur; kedalaman depan-belakang BELUM diukur, diasumsikan sama) 
allrows=[]
for rek in ['U2_terang','U2_redup']:
    sd=Path(f'/home/labros/ta/hasil/peta_k25_{rek}'); m=json.load(open(sd/'unified_map_akhir.json')); det,titik,off,info=va.baca(sd); cl=va.klaster(det)
    kal=json.load(open(f'/home/labros/ta/ukur_20261130/sesi/{rek}_kalibrasi.json')); R=np.array(kal['R']); t=np.array(kal['t']); K=json.load(open(f'{S}/{rek}_intr.json')); img=cv2.imread(f'{S}/{rek}_f300.png')
    def proj(P): C=(np.asarray(P)-t)@R; return np.stack([K['fx']*C[:,0]/C[:,2]+K['cx'],K['fy']*C[:,1]/C[:,2]+K['cy']],1).astype(int)
    def kotak(img,s,z0,z1,col,th):
        bot=proj(np.c_[s,np.full(4,z0)]); top=proj(np.c_[s,np.full(4,z1)])
        for a in range(4):
            b=(a+1)%4
            for p,q in ((bot[a],bot[b]),(top[a],top[b]),(bot[a],top[a])): cv2.line(img,tuple(p),tuple(q),col,th,cv2.LINE_AA)
    new=[]
    for o in sorted([o for o in m['objects'] if o['class']=='chair' and 0<=o['kotak_pusat'][0]<=5.4 and 0<=o['kotak_pusat'][1]<=3.6],key=lambda o:o['id']):
        c=cl[o['id']]; G=np.concatenate([titik[off[i]:off[i+1]] for i in [r['det_id'] for r in c['obs']]]).astype(np.float64)
        dxy=np.hypot(G[:,0]-t[0],G[:,1]-t[1]); d0=np.percentile(dxy,3); core=G[(dxy<=d0+0.5)&(G[:,2]>=-0.05)&(G[:,2]<=0.95)]; (rect,_)=va.jejak(core[:,:2]); ang=rect[2]
        cx,cy=o['position']['x'],o['position']['y']; th=math.radians(ang); u=np.array([math.cos(th),math.sin(th)]); v=np.array([-math.sin(th),math.cos(th)])
        s=np.array([np.array([cx,cy])+a*u*LW/2+b*v*LW/2 for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])
        o2=dict(id=o['id'],class_='chair',layer=o['layer'],x=cx,y=cy,l=LW,w=LW,h=TOT,dasar_p5=0.0,tinggi_p95=TOT,yaw_deg_dari_jejak_inti=round(ang,1),kotak_sudut=s.round(4).tolist(),
                ukuran_lama=dict(l=o['dimensions']['l'],w=o['dimensions']['w'],h=o['dimensions']['h'],dasar_p5=o['dasar_p5'],tinggi_p95=o['tinggi_p95']))
        new.append(o2); allrows.append([rek,o['id'],cx,cy,o['dimensions']['l'],o['dimensions']['w'],o['dimensions']['h'],LW,LW,TOT,round(ang,1)])
        s_old=np.array(o['kotak_sudut']); kotak(img,s_old,o['dasar_p5'],o['tinggi_p95'],(255,255,255),1); kotak(img,s,0.0,TOT,(0,255,0),2)
        ctr=proj(np.array([[cx,cy,TOT]]))[0]; cv2.putText(img,f"id{o['id']}",tuple(ctr+[6,-8]),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),4,cv2.LINE_AA); cv2.putText(img,f"id{o['id']}",tuple(ctr+[6,-8]),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2,cv2.LINE_AA)
    cv2.putText(img,'putih = kotak lama (JSON), hijau = versi meteran 0,42 x 0,42 x 0,85 m (kandidat)',(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,0),4,cv2.LINE_AA); cv2.putText(img,'putih = kotak lama (JSON), hijau = versi meteran 0,42 x 0,42 x 0,85 m (kandidat)',(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(OUT/f'overlay_lama_vs_meteran_{rek}.png'),img)
    json.dump(dict(rekaman=rek,catatan='KANDIDAT, belum dipakai di peta. Posisi = posisi JSON asli; jejak 0,42 x 0,42 m (hanya lebar telapak 0,42 yang diukur, depan-belakang diasumsikan sama); tinggi 0..0,85 m (meteran). Kotak lama ada di tiap objek (ukuran_lama).',objects=new),open(OUT/f'kursi_koreksi_{rek}.json','w'),indent=1)
with open(OUT/'kursi_koreksi_U2.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['rekaman','id','x','y','l_lama','w_lama','h_lama','l_baru','w_baru','h_baru','yaw_deg']); w.writerows(allrows)
print('selesai')
