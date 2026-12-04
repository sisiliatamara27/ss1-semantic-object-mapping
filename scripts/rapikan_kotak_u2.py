# Rapikan kotak objek U2 dari titik kedalaman: buang titik "terseret" (sel xy 3 cm yang jarang terisi dibanding sel inti), lalu jejak yang sama dengan peta (PCA, persentil 5-95, minAreaRect).
# Hanya dipakai bila kotak menyusut > 20% luasnya. Uji: kursi (meteran 0,42 m). Hanya baca; keluaran ke file baru.
import sys, json, csv, math
sys.path.insert(0,'/home/labros/ta/scripts')
from pathlib import Path
import numpy as np
import peta_v2_analisis as va
CELL=0.03; FRAC=0.20
def rapikan(G):
    xy=G[:,:2]; ix=np.floor((xy[:,0]-xy[:,0].min())/CELL).astype(int); iy=np.floor((xy[:,1]-xy[:,1].min())/CELL).astype(int)
    H=np.zeros((ix.max()+1,iy.max()+1),int); np.add.at(H,(ix,iy),1); thr=FRAC*np.median(H[H>0]); keep=H[ix,iy]>=thr
    return G[keep],keep
def main(out=None):
    rows=[]
    for rek in ['U2_terang','U2_redup']:
        sd=Path(f'/home/labros/ta/hasil/peta_k25_{rek}'); m=json.load(open(sd/'unified_map_akhir.json')); det,titik,off,info=va.baca(sd); cl=va.klaster(det)
        for o in sorted([o for o in m['objects'] if 0<=o['kotak_pusat'][0]<=5.4 and 0<=o['kotak_pusat'][1]<=3.6],key=lambda o:o['id']):
            c=cl[o['id']]; G=np.concatenate([titik[off[i]:off[i+1]] for i in [r['det_id'] for r in c['obs']]]).astype(np.float64)
            Gf,keep=rapikan(G); (rect,box)=va.jejak(Gf[:,:2]); (cx,cy),(w,h),ang=rect; lN,wN=max(w,h),min(w,h); a0=o['dimensions']['l']*o['dimensions']['w']; a1=lN*wN
            rows.append(dict(rekaman=rek,id=o['id'],kelas=o['class'],l_lama=o['dimensions']['l'],w_lama=o['dimensions']['w'],l_baru=round(lN,3),w_baru=round(wN,3),luas_lama=round(a0,3),luas_baru=round(a1,3),rasio_luas=round(a1/a0,2),
                             titik_dibuang_persen=round(100*(1-keep.mean()),1),pusat_lama=(round(o['kotak_pusat'][0],2),round(o['kotak_pusat'][1],2)),pusat_baru=(round(cx,2),round(cy,2)),sudut_baru=round(ang,1),kotak_sudut_baru=box.astype(float).round(4).tolist()))
    return rows
if __name__=='__main__':
    rows=main()
    print('rekaman  id kelas        lama(l x w)   baru(l x w)   rasio_luas  titik_dibuang%  pusat lama -> baru')
    for r in rows: print(f"{r['rekaman']:9}{r['id']:>3} {r['kelas']:12} {r['l_lama']:.2f}x{r['w_lama']:.2f}  {r['l_baru']:.2f}x{r['w_baru']:.2f}   {r['rasio_luas']:>5}   {r['titik_dibuang_persen']:>5}   {r['pusat_lama']} -> {r['pusat_baru']}")
