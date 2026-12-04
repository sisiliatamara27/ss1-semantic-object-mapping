# A1: daftar semua objek chair U2 (JSON) + telusur deteksi/frame pembentuknya (klaster va.klaster, id = indeks klaster seperti peta_node). Hanya baca.
import sys, json, csv, math
sys.path.insert(0,'/home/labros/ta/scripts')
from pathlib import Path
import numpy as np
import peta_v2_analisis as va
OUT=Path('/home/labros/ta/gambar_peta_rapi/peta_3d/diagnosa_kursi'); rows=[]; extra=[]
for rek in ['U2_terang','U2_redup']:
    sd=Path(f'/home/labros/ta/hasil/peta_k25_{rek}'); m=json.load(open(sd/'unified_map_akhir.json')); det,titik,off,info=va.baca(sd); cl=va.klaster(det)
    nfr=m['n_frame']; ids={o['id'] for o in m['objects']}
    print(f'== {rek}: n_frame {nfr}, N_min {m["N_min_frame"]}, klaster total {len(cl)}, konflik {len(m["konflik"])}')
    for o in sorted([o for o in m['objects'] if o['class']=='chair'], key=lambda o:o['id']):
        c=cl[o['id']]; assert c['kelas']=='chair' and abs(c['sx']/c['n']-o['position']['x'])<0.5
        obs=c['obs']; fr=sorted({r['frame'] for r in obs}); ux=[float(r['ukuran_x']) for r in obs]; uy=[float(r['ukuran_y']) for r in obs]; uz=[float(r['ukuran_z']) for r in obs]
        pm=[int(r['titik_mask']) for r in obs]; cf=[r['confidence'] for r in obs]; dh=[r['d_hat_m'] for r in obs]
        dalam=0<=o['kotak_pusat'][0]<=5.4 and 0<=o['kotak_pusat'][1]<=3.6
        d=dict(rekaman=rek,id=o['id'],dalam_ruangan='ya' if dalam else 'tidak',skor=o['confidence'],x=o['position']['x'],y=o['position']['y'],z=o['position']['z'],
               panjang=o['dimensions']['l'],lebar=o['dimensions']['w'],tinggi=o['dimensions']['h'],dasar_p5=o['dasar_p5'],tinggi_p95=o['tinggi_p95'],yaw_rad=o['yaw'],yaw_deg=round(math.degrees(o['yaw']),1),
               layer=o['layer'],jumlah_deteksi=len(obs),jumlah_frame=len(fr),frame_pertama=fr[0],frame_terakhir=fr[-1],frame_dari_total=nfr,
               det_per_frame_maks=max(len([1 for r in obs if r['frame']==f]) for f in fr),
               ukuran_mask_x_median=round(float(np.median(ux)),3),ukuran_mask_y_median=round(float(np.median(uy)),3),ukuran_mask_x_p90=round(float(np.percentile(ux,90)),3),ukuran_mask_y_p90=round(float(np.percentile(uy,90)),3),ukuran_mask_z_median=round(float(np.median(uz)),3),
               skor_min=round(min(cf),3),skor_maks=round(max(cf),3),jarak_kamera_median=round(float(np.median(dh)),2),titik_mask_median=int(np.median(pm)),
               sebaran_pusat_x=round(float(np.std([r['x'] for r in obs])),3),sebaran_pusat_y=round(float(np.std([r['y'] for r in obs])),3))
        rows.append(d)
        print(f"  chair id {o['id']:>2} dalam={d['dalam_ruangan']:5} skor {d['skor']:.3f} pos ({d['x']:.2f};{d['y']:.2f};{d['z']:.2f}) l x w x h {d['panjang']:.2f} x {d['lebar']:.2f} x {d['tinggi']:.2f} yaw {d['yaw_deg']:>6}° | frame {d['jumlah_frame']}/{nfr} ({d['frame_pertama']}-{d['frame_terakhir']}), deteksi {d['jumlah_deteksi']}, maks/frame {d['det_per_frame_maks']} | mask p90 {d['ukuran_mask_x_p90']}x{d['ukuran_mask_y_p90']}")
    # klaster chair yang TIDAK menjadi objek di JSON
    for i,c in enumerate(cl):
        if c['kelas']=='chair' and i not in ids:
            fr=sorted({r['frame'] for r in c['obs']}); extra.append(dict(rekaman=rek,klaster=i,x=round(c['sx']/c['n'],2),y=round(c['sy']/c['n'],2),jumlah_frame=len(fr),jumlah_deteksi=len(c['obs']),skor_rata=round(float(np.mean([r['confidence'] for r in c['obs']])),3)))
    print('  klaster chair yang tidak jadi objek (kurang dari N_min frame atau dikeluarkan konflik):',[ (e['klaster'],e['x'],e['y'],e['jumlah_frame']) for e in extra if e['rekaman']==rek])
    print('  konflik terkait chair:',[k for k in m['konflik'] if 'chair' in (k['kelas_dipertahankan'],k['kelas_dikeluarkan'])])
with open(OUT/'A1_objek_chair_U2.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(OUT/'A1_klaster_chair_tidak_jadi_objek.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['rekaman','klaster','x','y','jumlah_frame','jumlah_deteksi','skor_rata']); w.writeheader(); w.writerows(extra)
