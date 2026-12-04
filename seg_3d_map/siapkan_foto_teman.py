"""Siapkan foto kontributor sebelum diimpor ke Label Studio.

Struktur masukan:   MASUKAN/malik/*.jpg, MASUKAN/negro/*.heic, ... (1 folder per orang)
Hasil:              KELUAR/s03/s03_malik_001.jpg ... (satu folder per sesi, sudah tegak, maks 1280 px)
                    KELUAR/_ditolak/  (buram / kembar, tidak dihapus, bisa dicek)
                    KELUAR/laporan.csv

Pakai: python siapkan_foto_teman.py MASUKAN KELUAR --kode malik=s03 negro=s04 thyo=s05 trya=s06 vicky=s07
       (opsi: --sisi 1280 --buram 60 --kembar 5)
Nama hasil: s03_malik_001.jpg (kode sesi di depan, wajib untuk siapkan_dataset.py)
Butuh: pip install pillow numpy pillow-heif   (pillow-heif hanya untuk file HEIC)
"""
import argparse, csv, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception:
    pass

EXT = {'.jpg', '.jpeg', '.png', '.heic', '.heif', '.webp'}

def dhash(img, n=8):
    g = np.asarray(img.convert('L').resize((n + 1, n), Image.LANCZOS), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()

def ketajaman(img):
    g = np.asarray(img.convert('L').resize((640, int(640 * img.height / img.width))), dtype=np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())

def main():
    a = argparse.ArgumentParser()
    a.add_argument('masukan'); a.add_argument('keluar')
    a.add_argument('--kode', nargs='*', default=[], help='nama_folder=kodesesi, mis. malik=s03')
    a.add_argument('--sisi', type=int, default=1280)
    a.add_argument('--buram', type=float, default=60, help='ambang ketajaman; di bawah ini dianggap buram')
    a.add_argument('--kembar', type=int, default=5, help='selisih bit hash maks (0-64) untuk dianggap kembar')
    p = a.parse_args()
    masuk, keluar = Path(p.masukan), Path(p.keluar)
    kode = dict(k.lower().split('=') for k in p.kode)
    tolak = keluar / '_ditolak'; tolak.mkdir(parents=True, exist_ok=True)
    baris = []
    for orang in sorted(d for d in masuk.iterdir() if d.is_dir()):
        nama = orang.name.lower().replace(' ', '_')
        if nama not in kode: raise SystemExit(f'Folder {nama} belum punya kode sesi: tambahkan --kode {nama}=sXX')
        awal = f'{kode[nama]}_{nama}'
        berkas = sorted(f for f in orang.rglob('*') if f.suffix.lower() in EXT)
        hashes, no = [], 0
        for f in berkas:
            try:
                img = ImageOps.exif_transpose(Image.open(f)).convert('RGB')   # putar sesuai EXIF
            except Exception as e:
                baris.append([nama, f.name, '', 'GAGAL BACA', str(e)]); continue
            asal = f'{img.width}x{img.height}'
            if max(img.size) > p.sisi:
                s = p.sisi / max(img.size); img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
            tajam, h = ketajaman(img), dhash(img)
            alasan = ''
            if tajam < p.buram: alasan = f'buram ({tajam:.0f})'
            else:
                for nm, hh in hashes:
                    if int((h != hh).sum()) <= p.kembar: alasan = f'kembar dgn {nm}'; break
            if alasan:
                img.save(tolak / f'{awal}_{f.stem}.jpg', quality=92)
                baris.append([nama, f.name, asal, 'DITOLAK', alasan]); continue
            no += 1; nm = f'{awal}_{no:03d}.jpg'
            (keluar / awal.split('_')[0]).mkdir(exist_ok=True); img.save(keluar / awal.split('_')[0] / nm, quality=92); hashes.append((nm, h))
            baris.append([nama, f.name, asal, 'OK', nm])
    with open(keluar / 'laporan.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['kontributor', 'berkas_asli', 'ukuran_asli', 'status', 'keterangan']); w.writerows(baris)
    for orang in sorted({b[0] for b in baris}):
        ok = sum(1 for b in baris if b[0] == orang and b[3] == 'OK')
        tl = sum(1 for b in baris if b[0] == orang and b[3] != 'OK')
        print(f'{orang:10s} dipakai {ok:3d} | ditolak/gagal {tl}')

if __name__ == '__main__':
    main()
