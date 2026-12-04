"""kelas_19.py -- Daftar kelas BARU 19 kelas (keputusan Sisilia, 19 Nov 2026).
= daftar lama kelas_aktif.py (20 kelas) dikurangi bolster, pillow, frying_pan, ditambah table dan chair.
kelas_aktif.py (20 kelas lama) TIDAK diubah dan tetap dipakai untuk membaca label lama.
Label lama (51 foto s01, foto teman, best.pt) dipetakan ke nomor baru LEWAT NAMA (lama_ke_baru).
URUTAN ID JANGAN DIUBAH; kelas baru hanya ditambahkan di akhir."""

# (kode_kelas, nama_indonesia, kategori)
KELAS = [
    ("bed", "Tempat tidur / kasur", "statis"),          # 0
    ("book", "Buku", "dinamis"),                        # 1
    ("bowl", "Mangkuk", "dinamis"),                     # 2
    ("comb", "Sisir", "dinamis"),                       # 3
    ("cup", "Gelas, cangkir", "dinamis"),               # 4
    ("dish_rack", "Rak piring", "statis"),              # 5
    ("doll", "Boneka", "dinamis"),                      # 6
    ("fork", "Garpu", "dinamis"),                       # 7
    ("hair_clip", "Jepit rambut", "dinamis"),           # 8
    ("hanger", "Hanger", "dinamis"),                    # 9
    ("knife", "Pisau", "dinamis"),                      # 10
    ("plate", "Piring", "dinamis"),                     # 11
    ("pot", "Panci", "dinamis"),                        # 12
    ("rice_ladle", "Senduk nasi", "dinamis"),           # 13
    ("spoon", "Senduk makan (sendok makan)", "dinamis"),  # 14
    ("tupperware", "Taperwer / kotak makan", "dinamis"),  # 15
    ("water_gallon", "Galon air", "statis"),            # 16
    ("table", "Meja", "statis"),                        # 17
    ("chair", "Kursi", "dinamis"),                      # 18
]
DILEWATI = {"bolster", "pillow", "frying_pan"}          # ada di label lama, tidak dipakai lagi

NAMES = [k[0] for k in KELAS]
NAMA_ID = {k[0]: k[1] for k in KELAS}
STATIC = {k[0] for k in KELAS if k[2] == "statis"}
ID_OF = {n: i for i, n in enumerate(NAMES)}
assert len(NAMES) == len(set(NAMES)) == 19


def lama_ke_baru(names_lama):
    """names_lama: list/dict nama kelas sumber (mis. kelas_aktif.NAMES atau model.names).
    Kembalikan dict {id_lama: id_baru}; kelas DILEWATI tidak ada di dict (labelnya dibuang).
    Gagal keras bila ada nama yang tidak dikenal."""
    if isinstance(names_lama, dict):
        names_lama = [names_lama[i] for i in sorted(names_lama)]
    peta, asing = {}, []
    for i, n in enumerate(names_lama):
        if n in ID_OF:
            peta[i] = ID_OF[n]
        elif n not in DILEWATI:
            asing.append(n)
    if asing:
        raise SystemExit(f"Nama kelas tidak dikenal (bukan 19 kelas baru, bukan DILEWATI): {asing}")
    return peta


def cek_names(names, sumber="data.yaml"):
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    if list(names) != NAMES:
        raise SystemExit(f"DAFTAR KELAS di {sumber} tidak sama dengan 19 kelas baru (kelas_19.py).")
    return True
