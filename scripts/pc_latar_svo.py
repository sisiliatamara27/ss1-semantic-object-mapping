# Titik latar/lantai dari SATU frame SVO (frame 300) -> bingkai ruangan (R,t dari <rek>_kalibrasi.json = hasil Kabsch node). Hanya baca SVO.
import sys, json, numpy as np, pyzed.sl as sl
SES='/home/labros/ta/ukur_20261130/sesi'; OUT=sys.argv[1]; FR=300
for rek in ['U1_terang','U2_terang','U1_redup','U2_redup']:
    k=json.load(open(f'{SES}/{rek}_kalibrasi.json')); R=np.array(k['R']); t=np.array(k['t'])
    z=sl.Camera(); ip=sl.InitParameters(); ip.set_from_svo_file(f'{SES}/{rek}.svo2'); ip.svo_real_time_mode=False; ip.coordinate_units=sl.UNIT.METER; ip.depth_mode=sl.DEPTH_MODE.NEURAL
    assert z.open(ip)==sl.ERROR_CODE.SUCCESS
    for _ in range(FR+1): z.grab(sl.RuntimeParameters())      # baca berurutan sampai frame FR
    xm=sl.Mat(); z.retrieve_measure(xm, sl.MEASURE.XYZ); X=xm.get_data()[:,:,:3].reshape(-1,3); X=X[np.isfinite(X).all(1)]
    G=X@R.T+t; n0=len(G); ok=(G[:,0]>=0)&(G[:,0]<=5.4)&(G[:,1]>=0)&(G[:,1]<=3.6)&(G[:,2]>=-0.3)&(G[:,2]<=3.0)
    np.save(f'{OUT}/bg_{rek}.npy', G[ok].astype(np.float32)); np.save(f'{OUT}/cam_{rek}.npy', np.concatenate([t,(R@[0,0,1.0])]))
    print(rek,'piksel valid',n0,'dalam ruangan (x,y dalam 5,4x3,6; -0,3<=z<=3,0)',int(ok.sum())); z.close()
