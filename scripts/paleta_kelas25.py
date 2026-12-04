# Palet tetap 25 kelas (aman buta warna sejauh bisa dihitung). Besar (5 furnitur) = Okabe-Ito tegas; 20 benda kecil dipilih greedy
# (maximin jarak OKLab di penglihatan normal + protan + deutan + tritan) dari kandidat L 0.45-0.85, dengan 5 warna furnitur sebagai titik awal.
import numpy as np, itertools, json
KELAS="table bed chair dish_rack water_gallon bowl plate doll tupperware pot book laptop bag slippers knife spoon fork rice_ladle comb hair_clip hanger stick bottle shirt cup".split()
BESAR=['table','bed','chair','dish_rack','water_gallon']
FURN={'table':'#0072B2','bed':'#D55E00','chair':'#009E73','dish_rack':'#E69F00','water_gallon':'#56B4E9'}
M={'normal':np.eye(3),
 'protan':np.array([[0.152286,1.052583,-0.204868],[0.114503,0.786281,0.099216],[-0.003882,-0.048116,1.051998]]),
 'deutan':np.array([[0.367322,0.860646,-0.227968],[0.280085,0.672501,0.047413],[-0.011820,0.042940,0.968881]]),
 'tritan':np.array([[1.255528,-0.076749,-0.178779],[-0.078411,0.930809,0.147602],[0.004733,0.691367,0.303900]])}
def hex2rgb(h): return np.array([int(h[i:i+2],16) for i in (1,3,5)])/255
def lin(c): return np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
def oklab(l):
    l=np.clip(l,0,1); m1=np.array([[0.4122214708,0.5363325363,0.0514459929],[0.2119034982,0.6806995451,0.1073969566],[0.0883024619,0.2817188376,0.6299787005]])
    lms=np.cbrt(l@m1.T); m2=np.array([[0.2104542553,0.7936177850,-0.0040720468],[1.9779984951,-2.4285922050,0.4505937099],[0.0259040371,0.7827717662,-0.8086757660]])
    return lms@m2.T
def lab_variants(rgb): 
    l=lin(rgb); return {k:oklab(l@m.T)*100 for k,m in M.items()}
def dE(h1,h2):
    a,b=lab_variants(hex2rgb(h1)),lab_variants(hex2rgb(h2)); return {k:float(np.linalg.norm(a[k]-b[k])) for k in M}
def mind(h1,h2): return min(dE(h1,h2).values())
def lch2hex(L,C,h):
    a=C*np.cos(np.radians(h)); b=C*np.sin(np.radians(h))
    l_=L+0.3963377774*a+0.2158037573*b; m_=L-0.1055613458*a-0.0638541728*b; s_=L-0.0894841775*a-1.2914855480*b
    l,m,s=l_**3,m_**3,s_**3
    rgb=np.array([4.0767416621*l-3.3077115913*m+0.2309699292*s,-1.2684380046*l+2.6097574011*m-0.3413193965*s,-0.0041960863*l-0.7034186147*m+1.7076147010*s])
    if (rgb<-1e-4).any() or (rgb>1+1e-4).any(): return None
    rgb=np.clip(rgb,0,1); s=np.where(rgb<=0.0031308,12.92*rgb,1.055*rgb**(1/2.4)-0.055)
    return '#%02X%02X%02X'%tuple(int(round(x*255)) for x in s)
def bangun():
    cand=sorted({h for L in np.arange(0.45,0.86,0.05) for C in (0.07,0.10,0.13,0.16,0.19) for hh in range(0,360,10) if (h:=lch2hex(L,C,hh))})
    V={h:lab_variants(hex2rgb(h)) for h in cand}; chosen=dict(FURN)
    CV={h:lab_variants(hex2rgb(h)) for h in FURN.values()}
    def d(a,b): return min(np.linalg.norm(a[k]-b[k]) for k in M)
    for k in [c for c in KELAS if c not in FURN]:
        best=max(cand,key=lambda h:min(d(V[h],CV[x]) for x in chosen.values()))
        chosen[k]=best; CV[best]=V[best]; cand.remove(best)
    return {k:chosen[k] for k in KELAS}
if __name__=='__main__':
    P=bangun(); json.dump(P,open('/home/labros/ta/gambar_peta_rapi/palet_kelas25.json','w'),indent=1)
    for k,v in P.items(): print(f'{k:13}{v}')
    pr=[(mind(P[a],P[b]),a,b) for a,b in itertools.combinations(KELAS,2)]; pr.sort()
    print('pasangan terdekat (min dari 4 jenis penglihatan, OKLab x100):',[(round(x,1),a,b) for x,a,b in pr[:6]])
    print('furnitur besar, pasangan terdekat:',sorted((round(mind(P[a],P[b]),1),a,b) for a,b in itertools.combinations(BESAR,2))[:3])
