#!/usr/bin/env python3
"""Peta v2, tahap 2: lapisan okupansi 3 keadaan, benda sebagai instance (kotak miring), konflik, gambar PNG, HTML interaktif,
JSON, PLY, dan ukur ulang (e_p, e_d, muncul, palsu) TERPISAH dari v1.

Aturan dari hasil/peta_semantik_v2_20261120/parameter_v2.json. Membaca keluaran peta_v2_proses.py dan (hanya baca) CSV v1.

  source ~/ta/venv_gpu/bin/activate && python scripts/peta_v2_analisis.py
"""
import base64
import csv
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peta_analisis as v1  # noqa: E402  (acuan(), NAMA, WARNA, ringkas(), tulis_ply(), hex_rgb())

TA = Path(__file__).resolve().parent.parent
OUT = TA / "hasil" / "peta_semantik_v2_20261120"
V1 = TA / "hasil" / "peta_semantik_20261120"
P2 = json.load(open(OUT / "parameter_v2.json"))
A = P2["A_okupansi"]
SEL = A["sel_m"]; NX, NY = A["grid"]; LX, LY = A["ruang_x"][1], A["ruang_y"][1]
STATIS = v1.STATIS
R_KLASTER = 0.30; R_KONFLIK = 0.30; GATE = 0.5; BATAS = 0.15
L_TERISI = 0.85
WARNA_OKU = A["warna"]
SESI = v1.SESI
KELOMPOK = v1.KELOMPOK
WARNA = v1.WARNA
EXT = (-1.05, 5.65, -0.35, 3.95)   # x0, x1, y0, y1 untuk tampilan (kamera di x ~ -0.78)


def f(x, n=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}".replace(".", ",")


# ---------------------------------------------------------------- A: okupansi
def keadaan(lo):
    """0 belum diketahui, 1 kosong, 2 terisi (indeks [ix, iy])."""
    s = np.zeros(lo.shape, np.int8)
    s[lo <= -L_TERISI] = 1
    s[lo >= L_TERISI] = 2
    return s


def gambar_dasar(st):
    """RGB (NY, NX, 3) uint8, baris = y."""
    lut = np.array([v1.hex_rgb(WARNA_OKU["belum_diketahui"]), v1.hex_rgb(WARNA_OKU["kosong"]), v1.hex_rgb(WARNA_OKU["terisi"])], np.uint8)
    return lut[st.T]


# ---------------------------------------------------------------- B: instance
def baca(sd):
    det = list(csv.DictReader(open(sd / "deteksi.csv")))
    for r in det:
        for k in ("x", "y", "z", "d_hat_m", "confidence"):
            r[k] = float(r[k])
        r["frame"] = int(r["frame"]); r["det_id"] = int(r["det_id"])
    z = np.load(sd / "titik_deteksi.npz")
    return det, z["titik"], z["offset"], json.load(open(sd / "info.json"))


def klaster(det):
    """Sama dengan v1.klaster: greedy per kelas urut (frame, -conf), gabung bila (x,y) <= 0,30 m dari rata-rata pusat klaster."""
    cl = []
    for r in sorted(det, key=lambda r: (r["frame"], -r["confidence"])):
        best, bd = None, R_KLASTER
        for c in cl:
            if c["kelas"] != r["kelas"]:
                continue
            dd = math.hypot(c["sx"] / c["n"] - r["x"], c["sy"] / c["n"] - r["y"])
            if dd <= bd:
                best, bd = c, dd
        if best is None:
            best = dict(kelas=r["kelas"], n=0, sx=0.0, sy=0.0, obs=[])
            cl.append(best)
        best["n"] += 1; best["sx"] += r["x"]; best["sy"] += r["y"]; best["obs"].append(r)
    return cl


def jejak(Gxy):
    """PCA (x,y), simpan titik di persentil 5-95 kedua sumbu, minAreaRect. Kembalikan (rect, 4 sudut)."""
    m = Gxy.mean(0)
    C = np.cov((Gxy - m).T)
    w, V = np.linalg.eigh(C)
    U = (Gxy - m) @ V
    lo, hi = np.percentile(U, [5, 95], 0)
    keep = ((U >= lo) & (U <= hi)).all(1)
    pts = Gxy[keep].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    return rect, cv2.boxPoints(rect)


def instance(cl, titik, offset, N):
    out = []
    for c in cl:
        o = c["obs"]
        frames = {r["frame"] for r in o}
        if len(frames) < N:
            continue
        ids = [r["det_id"] for r in o]
        G = np.concatenate([titik[offset[i]:offset[i + 1]] for i in ids]).astype(np.float64)
        rect, box = jejak(G[:, :2])
        (cx, cy), (w, h), ang = rect
        zp5, zp95 = np.percentile(G[:, 2], [5, 95])
        out.append(dict(kelas=c["kelas"], statis=c["kelas"] in STATIS,
                        x=float(np.median([r["x"] for r in o])), y=float(np.median([r["y"] for r in o])),
                        z=float(np.median([r["z"] for r in o])),
                        kotak_pusat=[float(cx), float(cy)], kotak_panjang=float(max(w, h)), kotak_lebar=float(min(w, h)),
                        kotak_sudut_deg=float(ang), kotak_sudut=box.astype(float).round(4).tolist(),
                        tinggi_p95=float(zp95), dasar_p5=float(zp5), conf_rata=float(np.mean([r["confidence"] for r in o])),
                        jumlah_pengamatan=len(frames), jumlah_deteksi=len(o), _G=G))
    return out


def selesaikan_konflik(ins):
    """Urut confidence menurun; instance dikeluarkan bila ada instance BEDA kelas yang sudah dipertahankan dalam < 0,30 m (3D)."""
    keep, konflik = [], []
    for o in sorted(ins, key=lambda o: -o["conf_rata"]):
        p = np.array([o["x"], o["y"], o["z"]])
        lawan = [(float(np.linalg.norm(p - np.array([k["x"], k["y"], k["z"]]))), k) for k in keep if k["kelas"] != o["kelas"]]
        lawan = [lk for lk in lawan if lk[0] < R_KONFLIK]
        if lawan:
            d, k = min(lawan, key=lambda lk: lk[0])
            konflik.append(dict(kelas_dipertahankan=k["kelas"], conf_dipertahankan=k["conf_rata"], kelas_dikeluarkan=o["kelas"],
                                conf_dikeluarkan=o["conf_rata"], jarak_pusat_3d_m=d, x=o["x"], y=o["y"],
                                pengamatan_dikeluarkan=o["jumlah_pengamatan"]))
        else:
            keep.append(o)
    return keep, konflik


# ---------------------------------------------------------------- C: gambar
def png_dasar_b64(st):
    rgb = gambar_dasar(st)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode()


def gambar_png(sesi, st, ins, info, pth, ac=None, cocok=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Polygon
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(12.5, 7.6), dpi=120)
    ax.set_facecolor("white")
    ax.imshow(gambar_dasar(st), extent=[0, LX, LY, 0], interpolation="nearest", zorder=1)
    ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], color="#1f4e9c", lw=1.2, zorder=2)
    ax.plot([2.4, 2.4], [0, LY], color="#1f4e9c", ls=":", lw=0.9, zorder=2)
    ax.plot([2.4, LX], [1.8, 1.8], color="#1f4e9c", ls=":", lw=0.9, zorder=2)
    for o in ins:
        col = WARNA.get(o["kelas"], "#000000")
        poly = Polygon(o["kotak_sudut"], closed=True, fc=col, alpha=0.30, ec="none", zorder=3)
        ax.add_patch(poly)
        ax.add_patch(Polygon(o["kotak_sudut"], closed=True, fill=False, ec=col, lw=2.0, ls="-" if o["statis"] else "--", zorder=4))
        ax.text(o["kotak_pusat"][0], o["kotak_pusat"][1], o["kelas"], fontsize=7.5, ha="center", va="center", zorder=6, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, lw=0.8, alpha=0.9))
    t, d = np.array(info["kamera_t"]), np.array(info["kamera_arah"])
    dxy = d[:2] / np.linalg.norm(d[:2])
    ax.plot(t[0], t[1], marker="^", color="#c00000", ms=10, zorder=7)
    ax.annotate("", xy=(t[0] + 0.6 * dxy[0], t[1] + 0.6 * dxy[1]), xytext=(t[0], t[1]),
                arrowprops=dict(arrowstyle="->", color="#c00000", lw=2), zorder=7)
    ax.text(t[0], t[1] + 0.22, f"kamera\nz={t[2]:.2f} m".replace(".", ","), fontsize=7, ha="center", va="top", color="#c00000")
    hand = [Patch(fc=WARNA_OKU["kosong"], ec="#999", label="kosong (dilewati sinar)"),
            Patch(fc=WARNA_OKU["terisi"], label=f"terisi ({A['h_min_m']}-{A['h_max_m']} m)".replace(".", ",")),
            Patch(fc=WARNA_OKU["belum_diketahui"], label="belum diketahui")]
    if ac is not None:
        for a in ac:
            ax.plot(a["x"], a["y"], "x", color="#ff00ff", ms=10, mew=2.5, zorder=8)
            ax.annotate(a["nama"], (a["x"], a["y"]), xytext=(5, -9), textcoords="offset points", fontsize=7, color="#b000b0", zorder=8,
                        annotation_clip=True)
            if cocok and a["nama"] in cocok:
                o = cocok[a["nama"]]
                ax.plot([a["x"], o["x"]], [a["y"], o["y"]], "-", color="#ff00ff", lw=1, zorder=8)
        hand.append(Line2D([], [], marker="x", color="#ff00ff", ls="", ms=9, mew=2.5, label="ukuran manual (acuan)"))
    for k in sorted({o["kelas"] for o in ins}):
        hand.append(Patch(fc=WARNA.get(k, "#000"), alpha=0.6, label=k))
    hand += [Line2D([], [], color="k", lw=2, label="statis (garis penuh)"), Line2D([], [], color="k", lw=2, ls="--", label="dinamis (putus-putus)"),
             Line2D([], [], marker="^", color="#c00000", ls="", label="kamera + arah pandang")]
    ax.plot([0.2, 1.2], [3.82, 3.82], "k-", lw=3); ax.text(0.7, 3.78, "1 m", ha="center", va="bottom", fontsize=8)
    ax.annotate("x", xy=(0.6, -0.2), xytext=(0, -0.2), arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=9, va="center")
    ax.annotate("y", xy=(-0.2, 0.6), xytext=(-0.2, 0), arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=9, ha="center")
    ax.text(0.02, -0.05, "O = K1", fontsize=7, va="bottom")
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[3], EXT[2]); ax.set_aspect("equal")
    ax.set_xlabel("x (m) dari O = K1"); ax.set_ylabel("y (m)")
    ax.set_title(f"Peta semantik v2 - {sesi} ({SESI[sesi]})" + (" + ukuran manual" if ac is not None else ""))
    ax.legend(handles=hand, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7.5)
    fig.savefig(pth, bbox_inches="tight"); plt.close(fig)


HTML = r"""<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Peta v2 __SESI__</title>
<style>
:root{--bg:#fafafa;--fg:#1a1a1a;--panel:#fff;--line:#d0d0d0;--muted:#666}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}
#wrap{display:flex;height:100%}#peta{flex:1;position:relative;overflow:hidden;cursor:grab;background:#fff}
#peta.drag{cursor:grabbing}svg{width:100%;height:100%;display:block;user-select:none}
#sisi{width:300px;border-left:1px solid var(--line);background:var(--panel);padding:12px 14px;overflow:auto}
h1{font-size:16px;margin:0 0 4px}h2{font-size:13px;margin:14px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.lg{display:flex;align-items:center;gap:8px;margin:3px 0;font-size:13px}.sw{width:18px;height:12px;border:1px solid #888;flex:none}
.ln{width:22px;height:0;border-top:2.5px solid #000;flex:none}.ln.d{border-top-style:dashed}
#info table{border-collapse:collapse;width:100%;font-size:13px}#info td{padding:2px 4px;border-bottom:1px solid #eee}#info td:first-child{color:var(--muted)}
.kot{cursor:pointer}.kot:hover polygon{stroke-width:4}.kot.pilih polygon{stroke:#000;stroke-width:4}
.tip{font-size:12px;color:var(--muted)}button{font:inherit;padding:3px 10px;margin-top:6px}
@media (max-width:700px){#wrap{flex-direction:column}#sisi{width:auto;height:42%;border-left:0;border-top:1px solid var(--line)}}
</style></head><body><div id="wrap">
<div id="peta"><svg id="svg" xmlns="http://www.w3.org/2000/svg"></svg></div>
<div id="sisi"><h1>Peta semantik v2 &middot; __SESI__</h1><div class="tip">__SUB__</div>
<div class="tip" style="margin-top:6px">Roda mouse = zoom &middot; seret = geser &middot; klik ganda = pas layar &middot; klik kotak = rincian</div>
<button id="pas">Pas layar</button> <label class="tip"><input type="checkbox" id="acu" checked> ukuran manual</label>
<h2>Rincian benda</h2><div id="info" class="tip">Klik salah satu kotak.</div>
<h2>Legenda</h2><div id="leg"></div></div></div>
<script>
const D=__DATA__;
const S=100; // 1 m = 100 satuan SVG
const svg=document.getElementById('svg'),NS='http://www.w3.org/2000/svg';
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||svg).appendChild(e);return e}
const g=el('g',{});
el('rect',{x:D.ext[0]*S,y:D.ext[2]*S,width:(D.ext[1]-D.ext[0])*S,height:(D.ext[3]-D.ext[2])*S,fill:'#fff'},g);
el('image',{href:'data:image/png;base64,'+D.dasar,x:0,y:0,width:D.ruang[0]*S,height:D.ruang[1]*S,preserveAspectRatio:'none',style:'image-rendering:pixelated'},g);
const ns={'vector-effect':'non-scaling-stroke'};
el('rect',Object.assign({x:0,y:0,width:D.ruang[0]*S,height:D.ruang[1]*S,fill:'none',stroke:'#1f4e9c','stroke-width':1.5},ns),g);
el('line',Object.assign({x1:240,y1:0,x2:240,y2:D.ruang[1]*S,stroke:'#1f4e9c','stroke-dasharray':'3 4','stroke-width':1},ns),g);
el('line',Object.assign({x1:240,y1:180,x2:D.ruang[0]*S,y2:180,stroke:'#1f4e9c','stroke-dasharray':'3 4','stroke-width':1},ns),g);
for(let i=0;i<=Math.floor(D.ruang[0]);i++){const t=el('text',{x:i*S,y:-8,'font-size':9,'text-anchor':'middle',fill:'#555'},g);t.textContent=i+' m'}
for(let i=1;i<=Math.floor(D.ruang[1]);i++){const t=el('text',{x:-8,y:i*S+3,'font-size':9,'text-anchor':'end',fill:'#555'},g);t.textContent=i+' m'}
el('text',{x:2,y:12,'font-size':8,fill:'#1f4e9c'},g).textContent='O = K1';
// skala
el('line',Object.assign({x1:20,y1:D.ext[3]*S-12,x2:120,y2:D.ext[3]*S-12,stroke:'#000','stroke-width':3},ns),g);
el('text',{x:70,y:D.ext[3]*S-17,'font-size':9,'text-anchor':'middle'},g).textContent='1 m';
// kamera
const c=D.kamera, a=D.arah;
el('line',Object.assign({x1:c[0]*S,y1:c[1]*S,x2:(c[0]+0.6*a[0])*S,y2:(c[1]+0.6*a[1])*S,stroke:'#c00000','stroke-width':2.5},ns),g);
el('circle',{cx:c[0]*S,cy:c[1]*S,r:6,fill:'#c00000'},g);
el('text',{x:c[0]*S,y:c[1]*S+18,'font-size':9,'text-anchor':'middle',fill:'#c00000'},g).textContent='kamera';
el('text',{x:c[0]*S,y:c[1]*S+29,'font-size':9,'text-anchor':'middle',fill:'#c00000'},g).textContent='z '+c[2].toFixed(2).replace('.',',')+' m';
// kotak benda
const pilih=(o,node)=>{document.querySelectorAll('.kot.pilih').forEach(n=>n.classList.remove('pilih'));node.classList.add('pilih');
 const r=[['Kelas',o.kelas+(o.statis?' (statis)':' (dinamis)')],['Posisi pusat (x; y)',o.x.toFixed(2)+' ; '+o.y.toFixed(2)+' m'],
 ['Ukuran jejak (p x l)',o.kotak_panjang.toFixed(2)+' x '+o.kotak_lebar.toFixed(2)+' m'],['Sudut kotak',o.kotak_sudut_deg.toFixed(1)+'&deg;'],
 ['Tinggi (p95 z)',o.tinggi_p95.toFixed(2)+' m'],['Dasar (p5 z)',o.dasar_p5.toFixed(2)+' m'],['Confidence rata-rata',o.conf_rata.toFixed(3)],
 ['Jumlah pengamatan',o.jumlah_pengamatan+' frame'],['Status',o.status||'-']];
 document.getElementById('info').innerHTML='<table>'+r.map(x=>'<tr><td>'+x[0]+'</td><td>'+x[1]+'</td></tr>').join('')+'</table>'};
for(const o of D.benda){const k=el('g',{class:'kot'},g);
 el('polygon',Object.assign({points:o.kotak_sudut.map(p=>p[0]*S+','+p[1]*S).join(' '),fill:o.warna,'fill-opacity':0.3,stroke:o.warna,'stroke-width':2.5,
  'stroke-dasharray':o.statis?'':'7 5'},ns),k);
 const t=el('text',{x:o.kotak_pusat[0]*S,y:o.kotak_pusat[1]*S+3,'font-size':9,'text-anchor':'middle','paint-order':'stroke',stroke:'#fff','stroke-width':3,fill:'#000'},k);
 t.textContent=o.kelas;k.addEventListener('click',e=>{e.stopPropagation();pilih(o,k)})}
const ga=el('g',{},g);
for(const q of D.acuan){el('path',Object.assign({d:`M${q.x*S-6},${q.y*S-6}L${q.x*S+6},${q.y*S+6}M${q.x*S-6},${q.y*S+6}L${q.x*S+6},${q.y*S-6}`,stroke:'#d000d0','stroke-width':2.5},ns),ga);
 el('text',{x:q.x*S+7,y:q.y*S+12,'font-size':8,fill:'#a000a0'},ga).textContent=q.nama}
document.getElementById('acu').onchange=e=>ga.style.display=e.target.checked?'':'none';
// legenda
const L=document.getElementById('leg');
const add=h=>L.insertAdjacentHTML('beforeend',h);
add(`<div class="lg"><span class="sw" style="background:${D.warna_oku.kosong}"></span>kosong (dilewati sinar)</div>`);
add(`<div class="lg"><span class="sw" style="background:${D.warna_oku.terisi}"></span>terisi (${D.hmin}-${D.hmax} m di atas lantai)</div>`);
add(`<div class="lg"><span class="sw" style="background:${D.warna_oku.belum_diketahui}"></span>belum diketahui</div>`);
add('<div class="lg"><span class="ln"></span>statis</div><div class="lg"><span class="ln d"></span>dinamis</div>');
add('<div class="lg"><span class="sw" style="background:#c00000;border-radius:50%"></span>kamera + arah pandang</div>');
add('<div class="lg"><span style="color:#d000d0;font-weight:700;width:18px;text-align:center">&times;</span>ukuran manual (acuan)</div>');
for(const k of D.kelas)add(`<div class="lg"><span class="sw" style="background:${D.warna[k]};opacity:.7"></span>${k}</div>`);
// zoom / geser
let vb=null;const box=document.getElementById('peta');
function set(){svg.setAttribute('viewBox',vb.join(' '))}
function pas(){const w=(D.ext[1]-D.ext[0])*S,h=(D.ext[3]-D.ext[2])*S,W=box.clientWidth,H=box.clientHeight,s=Math.max(w/W,h/H);
 vb=[D.ext[0]*S-(W*s-w)/2,D.ext[2]*S-(H*s-h)/2,W*s,H*s];set()}
pas();window.addEventListener('resize',pas);document.getElementById('pas').onclick=pas;box.addEventListener('dblclick',pas);
box.addEventListener('wheel',e=>{e.preventDefault();const r=box.getBoundingClientRect(),f=Math.exp(e.deltaY*0.0015);
 const mx=vb[0]+(e.clientX-r.left)/r.width*vb[2],my=vb[1]+(e.clientY-r.top)/r.height*vb[3];
 vb=[mx-(mx-vb[0])*f,my-(my-vb[1])*f,vb[2]*f,vb[3]*f];set()},{passive:false});
let drag=null;box.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,v:vb.slice()};box.classList.add('drag')});
window.addEventListener('pointermove',e=>{if(!drag)return;const r=box.getBoundingClientRect();
 vb[0]=drag.v[0]-(e.clientX-drag.x)/r.width*vb[2];vb[1]=drag.v[1]-(e.clientY-drag.y)/r.height*vb[3];set()});
window.addEventListener('pointerup',()=>{drag=null;box.classList.remove('drag')});
</script></body></html>
"""


def tulis_html(sesi, st, ins, info, ac, pth):
    t, d = info["kamera_t"], np.array(info["kamera_arah"])
    dxy = (d[:2] / np.linalg.norm(d[:2])).tolist()
    data = dict(ext=EXT, ruang=[LX, LY], dasar=png_dasar_b64(st), kamera=t, arah=dxy, hmin=A["h_min_m"], hmax=A["h_max_m"],
                warna_oku=WARNA_OKU, warna={k: WARNA.get(k, "#000") for k in sorted({o["kelas"] for o in ins})},
                kelas=sorted({o["kelas"] for o in ins}),
                benda=[dict(publik(o), warna=WARNA.get(o["kelas"], "#000")) for o in ins],
                acuan=[dict(nama=a["nama"], kelas=a["kelas"], x=a["x"], y=a["y"]) for a in ac])
    sub = (f"{SESI[sesi]} &middot; {info['n_frame_diproses']} frame &middot; okupansi dari {info['n_frame_okupansi']} frame &middot; "
           f"{len(ins)} benda &middot; model best.pt L01-L13 (hasil belum final)")
    pth.write_text(HTML.replace("__SESI__", sesi).replace("__SUB__", sub).replace("__DATA__", json.dumps(data)))


def publik(o):
    return {k: v for k, v in o.items() if not k.startswith("_")}


# ---------------------------------------------------------------- D: ukur ulang
def cocokkan(ac, ins):
    pas = sorted((math.hypot(o["x"] - a["x"], o["y"] - a["y"]), ia, io) for ia, a in enumerate(ac) for io, o in enumerate(ins)
                 if o["kelas"] == a["kelas"])
    ua, uo, m = set(), set(), {}
    for d, ia, io in pas:
        if d <= GATE and ia not in ua and io not in uo:
            ua.add(ia); uo.add(io); m[ia] = io
    return m


def main():
    global OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dasar", default="", help="folder keluaran lain (uji)")
    ap.add_argument("--sesi", nargs="*", default=list(SESI))
    a_ = ap.parse_args()
    if a_.dasar:
        OUT = Path(a_.dasar)
    T_KAM = v1.T_KAM
    per_acuan, per_kelas_sampel, palsu, konflik_all, ring = [], defaultdict(list), [], [], {}
    for sesi in a_.sesi:
        sd = OUT / sesi
        det, titik, offset, info = baca(sd)
        nf = info["n_frame_diproses"]
        N = math.ceil(0.10 * nf)
        lo = np.load(sd / "okupansi_logodds.npy")
        st = keadaan(lo)
        np.save(sd / "okupansi_keadaan.npy", st)
        cv2.imwrite(str(sd / "okupansi_dasar.png"), cv2.cvtColor(cv2.resize(gambar_dasar(st), (NX * 8, NY * 8),
                    interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
        ins_all = instance(klaster(det), titik, offset, N)
        ins, konf = selesaikan_konflik(ins_all)
        for k in konf:
            k["sesi"] = sesi; k["cahaya"] = SESI[sesi]
        konflik_all += konf
        ac, susunan = v1.acuan(sesi)
        m = cocokkan(ac, ins)
        cocok = {}
        for ia, a in enumerate(ac):
            o = ins[m[ia]] if ia in m else None
            row = dict(sesi=sesi, cahaya=SESI[sesi], benda=a["nama"], kelas=a["kelas"], x_acuan=a["x"], y_acuan=a["y"], z_alas=a["z"],
                       muncul=o is not None)
            if o is not None:
                ep = math.hypot(o["x"] - a["x"], o["y"] - a["y"])
                dh = float(np.linalg.norm(np.array([o["x"], o["y"], o["z"]]) - T_KAM))
                ed = abs(dh - float(np.linalg.norm(np.array([a["x"], a["y"], 0.0]) - T_KAM)))
                eda = abs(dh - float(np.linalg.norm(np.array([a["x"], a["y"], a["z"]]) - T_KAM)))
                row.update(x_inst=o["x"], y_inst=o["y"], z_inst=o["z"], e_p=ep, e_d=ed, e_d_alas_tambahan=eda,
                           pengamatan=o["jumlah_pengamatan"], conf_rata=o["conf_rata"])
                o["status"] = f"cocok acuan {a['nama']}"
                cocok[a["nama"]] = o
                per_kelas_sampel[(sesi, a["kelas"])].append((ep, ed))
            else:
                per_kelas_sampel.setdefault((sesi, a["kelas"]), [])
            per_acuan.append(row)
        for i, o in enumerate(ins):
            if "status" in o:
                continue
            dalam = 0 <= o["x"] <= LX and 0 <= o["y"] <= LY
            if o["statis"]:
                o["status"] = "statis (tidak dinilai: posisi perabot tidak diukur)"
                continue
            o["status"] = ("di luar ruang (tidak dinilai)" if not dalam else
                           "kelas ada di susunan, posisi tidak sah/tidak cocok" if o["kelas"] in susunan else "PALSU")
            palsu.append(dict(sesi=sesi, cahaya=SESI[sesi], kelas=o["kelas"], status=o["status"], x=o["x"], y=o["y"],
                              n=o["jumlah_pengamatan"], conf_rata=o["conf_rata"]))
        # simpan data sesi
        benda_json = dict(sesi=sesi, cahaya=SESI[sesi], n_frame=nf, N_ambang=N, kamera_t=info["kamera_t"], kamera_arah=info["kamera_arah"],
                          catatan="koordinat ruangan (m), O = K1; tinggi_p95/dasar_p5 = persentil z titik mask (data 3D)",
                          benda=[publik(o) for o in ins], konflik=konf)
        json.dump(benda_json, open(sd / "benda_v2.json", "w"), indent=1)
        gambar_png(sesi, st, ins, info, sd / "peta_v2_atas.png")
        gambar_png(sesi, st, ins, info, sd / "peta_v2_tinjauan.png", ac=ac, cocok=cocok)
        tulis_html(sesi, st, ins, info, ac, sd / f"peta_v2_{sesi}.html")
        # PLY: titik instance (warna kelas, maks 3000/benda) + voxel terisi abu (jumlah frame >= ceil(0,10 x frame okupansi))
        pts, cols = [], []
        for o in ins:
            G = o["_G"][np.linspace(0, len(o["_G"]) - 1, min(3000, len(o["_G"]))).astype(int)]
            pts.append(G); cols += [v1.hex_rgb(WARNA.get(o["kelas"], "#000000"))] * len(G)
        zo = np.load(sd / "okupansi_hitung.npz")
        nv = math.ceil(0.10 * int(zo["n_frame_okupansi"]))
        okv = zo["vox_jumlah"] >= nv
        V = (zo["vox_kunci"][okv] + 0.5) * SEL
        pts.append(V); cols += [(150, 150, 150)] * len(V)
        v1.tulis_ply(sd / "awan_titik_v2.ply", np.concatenate(pts), cols)
        ring[sesi] = dict(n_frame=nf, N=N, n_frame_okupansi=int(zo["n_frame_okupansi"]), sel_kosong=int((st == 1).sum()),
                          sel_terisi=int((st == 2).sum()), sel_belum=int((st == 0).sum()), instance_sebelum_konflik=len(ins_all),
                          instance=len(ins), statis=sum(o["statis"] for o in ins), dinamis=sum(not o["statis"] for o in ins),
                          konflik=len(konf), voxel_ply=int(okv.sum()), ambang_voxel=nv)
        print(sesi, ring[sesi])

    # per kelas / kelompok
    per_kelas = []
    for gname, ss in KELOMPOK.items():
        for k in sorted({k for (s, k) in per_kelas_sampel if s in ss}) + ["SEMUA"]:
            L = [x for (s, kk), v in per_kelas_sampel.items() if s in ss and (k == "SEMUA" or kk == k) for x in v]
            acu = [r for r in per_acuan if r["sesi"] in ss and (k == "SEMUA" or r["kelas"] == k)]
            r = v1.ringkas([x[0] for x in L], [x[1] for x in L])
            r.update(kelompok=gname, kelas=k, muncul=sum(a["muncul"] for a in acu), acuan=len(acu))
            per_kelas.append(r)
    def tulis(nm, rows, keys=None):
        with open(OUT / nm, "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=keys or list(rows[0].keys()), extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    tulis("v2_galat_per_acuan.csv", per_acuan, ["sesi", "cahaya", "benda", "kelas", "x_acuan", "y_acuan", "z_alas", "muncul", "x_inst",
                                              "y_inst", "z_inst", "e_p", "e_d", "e_d_alas_tambahan", "pengamatan", "conf_rata"])
    tulis("v2_galat_per_kelas.csv", per_kelas, ["kelompok", "kelas", "muncul", "acuan", "n", "mae_ep", "rmse_ep", "maks_ep", "pct_ep",
                                               "mae_ed", "rmse_ed", "maks_ed", "pct_ed"])
    tulis("v2_objek_tidak_cocok.csv", palsu or [dict(sesi="", cahaya="", kelas="", status="", x="", y="", n="", conf_rata="")])
    tulis("v2_konflik.csv", konflik_all or [dict(sesi="")], ["sesi", "cahaya", "kelas_dipertahankan", "conf_dipertahankan",
                                                            "kelas_dikeluarkan", "conf_dikeluarkan", "jarak_pusat_3d_m", "x", "y",
                                                            "pengamatan_dikeluarkan"])
    # pembanding v1 (hanya baca)
    v1k = list(csv.DictReader(open(V1 / "galat_per_kelas.csv")))
    v1q = list(csv.DictReader(open(V1 / "kualitas_acuan.csv")))
    v1p = list(csv.DictReader(open(V1 / "objek_tidak_cocok.csv")))
    band = []
    for gname, ss in KELOMPOK.items():
        a1 = [r for r in v1q if r["sesi"] in ss]
        s1 = next(r for r in v1k if r["kelompok"] == gname and r["kelas"] == "SEMUA")
        s2 = next(r for r in per_kelas if r["kelompok"] == gname and r["kelas"] == "SEMUA")
        band.append(dict(kelompok=gname, acuan=len(a1), muncul_v1=sum(r["muncul"] == "True" for r in a1), muncul_v2=s2["muncul"],
                         n_v1_sampel_frame=s1["n"], mae_ep_v1=s1["mae_ep"], pct_ep_v1=s1["pct_ep"], mae_ed_v1=s1["mae_ed"],
                         n_v2_instance=s2["n"], mae_ep_v2=s2.get("mae_ep"), pct_ep_v2=s2.get("pct_ep"), mae_ed_v2=s2.get("mae_ed"),
                         palsu_v1=sum(r["status"] == "PALSU" for r in v1p if r["sesi"] in ss),
                         palsu_v2=sum(r["status"] == "PALSU" for r in palsu if r["sesi"] in ss),
                         tak_cocok_v1=sum(r["status"] != "PALSU" for r in v1p if r["sesi"] in ss),
                         tak_cocok_v2=sum(r["status"].startswith("kelas ada") for r in palsu if r["sesi"] in ss),
                         konflik_v2=sum(1 for k in konflik_all if k["sesi"] in ss)))
    tulis("v1_v2_banding.csv", band)
    json.dump(dict(peta=ring, per_acuan=per_acuan, per_kelas=per_kelas, objek_tidak_cocok=palsu, konflik=konflik_all, banding=band),
              open(OUT / "ringkasan_v2.json", "w"), indent=1, default=float)
    for b in band:
        print(b)


if __name__ == "__main__":
    main()
