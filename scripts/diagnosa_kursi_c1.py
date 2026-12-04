# C1: bandingkan ukuran kursi hasil meteran (Sisilia, 1 Des 2026) dengan titik deteksi pembentuk tiap kotak chair U2. Hanya baca.
import sys, json, csv, math
sys.path.insert(0,'/home/labros/ta/scripts')
from pathlib import Path
import numpy as np, cv2
import peta_v2_analisis as va
OUT=Path('/home/labros/ta/gambar_peta_rapi/peta_3d/diagnosa_kursi'); rows=[]
print('Meteran: tinggi total 0,85; dudukan 0,37; lebar dudukan 0,40; lebar sandaran 0,32; lebar telapak 0,42')
for rek in ['U2_terang','U2_redup']:
    sd=Path(f'/home/labros/ta/hasil/peta_k25_{rek}'); m=json.load(open(sd/'unified_map_akhir.json')); det,titik,off,info=va.baca(sd); cl=va.klaster(det)
    kal=json.load(open(f'/home/labros/ta/ukur_20261130/sesi/{rek}_kalibrasi.json')); cam=np.array(kal['t'])
    for o in sorted([o for o in m['objects'] if o['class']=='chair' and 0<=o['kotak_pusat'][0]<=5.4 and 0<=o['kotak_pusat'][1]<=3.6],key=lambda o:o['id']):
        c=cl[o['id']]; ids=[r['det_id'] for r in c['obs']]; G=np.concatenate([titik[off[i]:off[i+1]] for i in ids]).astype(np.float64)
        z=G[:,2]; zp=np.percentile(z,[1,5,50,95,99]); 
        # histogram z (bin 5 cm) -> puncak dudukan?
        h,e=np.histogram(z,bins=np.arange(-0.1,1.1,0.05)); top=[(round(float(e[i]),2),int(h[i])) for i in np.argsort(-h)[:4]]
        # inti: jarak horizontal ke kamera; ambil jendela 0,5 m dari sisi terdekat (persentil 3) -> buang titik terseret ke belakang
        dxy=np.hypot(G[:,0]-cam[0],G[:,1]-cam[1]); d0=np.percentile(dxy,3); core=G[(dxy<=d0+0.5)&(z>=-0.05)&(z<=0.95)]
        # kotak inti: PCA + persentil 5-95 + minAreaRect (aturan jejak peta)
        rect,box=va.jejak(core[:,:2]); (cx,cy),(w,hh),ang=rect
        print(f"{rek} id{o['id']}: z p1/p5/p50/p95/p99 = {np.round(zp,2).tolist()} maks {z.max():.2f} | bin z terpadat {top}")
        print(f"     kotak JSON {o['dimensions']['l']:.2f}x{o['dimensions']['w']:.2f} | inti (jendela 0,5 m dari sisi dekat, {len(core)}/{len(G)} titik): {max(w,hh):.2f}x{min(w,hh):.2f}, pusat ({cx:.2f};{cy:.2f}) vs JSON ({o['position']['x']:.2f};{o['position']['y']:.2f})")
        rows.append(dict(rekaman=rek,id=o['id'],z_p99=round(zp[4],3),z_maks=round(float(z.max()),3),z_p95=round(zp[3],3),z_p5=round(zp[1],3),inti_panjang=round(max(w,hh),3),inti_lebar=round(min(w,hh),3),inti_pusat_x=round(cx,3),inti_pusat_y=round(cy,3),
                         json_l=o['dimensions']['l'],json_w=o['dimensions']['w'],json_x=o['position']['x'],json_y=o['position']['y'],titik_inti=len(core),titik_total=len(G)))
with open(OUT/'C1_kursi_meteran_vs_titik.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
