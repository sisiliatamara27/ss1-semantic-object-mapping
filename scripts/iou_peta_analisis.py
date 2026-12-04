import pickle, csv, numpy as np, collections as C
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
OUT='/home/labros/ta/hasil_iou_peta'
d=pickle.load(open(f'{OUT}/_hasil_mentah.pkl','rb')); F=d['frames']
KELAS="table bed chair dish_rack water_gallon bowl plate doll tupperware pot book laptop bag slippers knife spoon fork rice_ladle comb hair_clip hanger stick bottle shirt cup".split()
BIN=[('dekat (<2.0 m)',0,2.0),('sedang (2.0-3.5 m)',2.0,3.5),('jauh (>=3.5 m)',3.5,99)]
Z=lambda:np.zeros((108,72),bool)
def uni(dd): 
    u=Z()
    for v in dd.values(): u|=v
    return u
def iou(a,b):
    u=(a|b).sum(); return (a&b).sum()/u if u else np.nan
f3=lambda x:'' if x is None or (isinstance(x,float) and np.isnan(x)) else f'{x:.3f}'
pf=[];pk=[];pj=[]
for conf in (0.25,0.10):
    FF=[f for f in F if f['conf']==conf]
    for f in FF:
        g,p=uni(f['gt']),uni(f['pr']); pf.append([conf,f['gambar'],f['n_gt'],f['n_pr'],int(g.sum()),int(p.sum()),int((g&p).sum()),int((g|p).sum()),f3(iou(g,p))])
    a=[iou(uni(f['gt']),uni(f['pr'])) for f in FF]; a=[x for x in a if not np.isnan(x)]
    pk.append([conf,'SEMUA (terisi vs tidak)',len(a),sum(int(uni(f['gt']).sum()) for f in FF),sum(int(uni(f['pr']).sum()) for f in FF),f3(np.mean(a))])
    for c in KELAS:
        v=[];sg=0;sp=0;nf=0;nfl=0
        for f in FF:
            g=f['gt'].get(c,Z()); p=f['pr'].get(c,Z()); sp+=int(p.sum()); sg+=int(g.sum())
            if g.sum()>0: v.append(iou(g,p))
        nlab=len(d['cek'].get(c,{}).get('n',[]))
        if nlab==0: continue
        pk.append([conf,c,len(v),sg,sp,f3(np.mean(v)) if v else ''])
    for nm,lo,hi in BIN+[('semua',0,99)]:
        v=[];sg=0;sp=0
        for f in FF:
            D=f['D']; M=(D>=lo)&(D<hi)&~np.isnan(D); g=uni(f['gt'])&M; p=uni(f['pr'])&M
            if g.sum()>0: v.append(iou(g,p)); sg+=int(g.sum()); sp+=int(p.sum())
        pj.append([conf,nm,len(v),sg,sp,f3(np.mean(v)) if v else ''])
def w(fn,h,rows):
    with open(f'{OUT}/{fn}','w',newline='') as o: x=csv.writer(o); x.writerow(h); x.writerows(rows)
w('iou_peta_per_frame.csv',['conf','gambar','objek_acuan_dalam','objek_prediksi_dalam','sel_acuan','sel_prediksi','sel_irisan','sel_gabungan','iou_sel_terisi_semua_kelas'],pf)
w('iou_peta_per_kelas.csv',['conf','kelas','jumlah_frame_dihitung','jumlah_sel_acuan_total','jumlah_sel_prediksi_total','iou_rata2_per_frame'],pk)
w('iou_peta_per_jarak.csv',['conf','jarak','jumlah_frame_dihitung','jumlah_sel_acuan_total','jumlah_sel_prediksi_total','iou_rata2_per_frame'],pj)
# cek (ii) frame terang_000 & redup_000, conf 0.25 ; (iii)
rows=[]
for nm in ['T2_terang_000','T2_redup_000']:
    f=[x for x in F if x['conf']==0.25 and x['gambar']==nm][0]
    for c in KELAS: rows.append([nm,c,int(f['gt'].get(c,Z()).sum()),int(f['pr'].get(c,Z()).sum())])
w('cek_sel_per_kelas_frame000_conf025.csv',['gambar','kelas','sel_acuan','sel_prediksi'],rows)
rows=[]
for c in KELAS:
    i=d['cek'].get(c)
    if not i: continue
    sg=sum(int(f['gt'].get(c,Z()).sum()) for f in F if f['conf']==0.25)
    rows.append([c,len(i['n']),sg,f3(float(np.nanmedian(i['z95']))),sum(i['nG']),sum(i['nband'])])
w('cek_kelas_acuan_vs_sel.csv',['kelas','objek_acuan_dalam','sel_acuan_total_12frame','median_z_p95_titik_objek_m','titik_hunian_total','titik_dalam_pita_0.15-1.8m'],rows)
# gambar
cols=plt.cm.tab20(np.linspace(0,1,20)); cols2=plt.cm.tab20b(np.linspace(0,1,5)); allc=list(cols)+list(cols2)
CM={c:allc[i] for i,c in enumerate(KELAS)}
order=['table','bed','dish_rack','water_gallon','chair']+[c for c in KELAS if c not in('table','bed','dish_rack','water_gallon','chair')]
def img(dd):
    im=np.ones((72,108,3))
    for c in order:
        m=dd.get(c)
        if m is None: continue
        for ix,iy in zip(*np.nonzero(m)): im[iy,ix]=CM[c][:3]
    return im
for nm in ['T2_terang_000','T2_redup_000']:
    f=[x for x in F if x['conf']==0.25 and x['gambar']==nm][0]
    fig,ax=plt.subplots(1,2,figsize=(13,6.2)); 
    for a,t,dd in zip(ax,['Acuan (label tangan)','Prediksi model A (conf 0.25)'],[f['gt'],f['pr']]):
        a.imshow(img(dd),extent=[0,5.4,3.6,0],interpolation='nearest'); a.add_patch(Rectangle((0,0),5.4,3.6,fill=False,ec='k',lw=2))
        a.set_xlim(-0.1,5.5); a.set_ylim(3.7,-0.1); a.set_title(f'{t}\n{nm}: {int(uni(dd).sum())} sel terisi'); a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.set_aspect('equal')
    used=[c for c in order if any(c in x for x in (f['gt'],f['pr']))]
    fig.legend(handles=[Patch(color=CM[c],label=c) for c in used],loc='lower center',ncol=9,fontsize=8); fig.tight_layout(rect=(0,0.13,1,0.97))
    fig.savefig(f'{OUT}/peta_acuan_vs_prediksi_{nm}.png',dpi=110); plt.close(fig)
print(open(f'{OUT}/iou_peta_per_jarak.csv').read()); print(open(f'{OUT}/iou_peta_per_kelas.csv').read())
