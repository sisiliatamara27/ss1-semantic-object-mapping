"""kelas_aktif.py -- Daftar kelas AKTIF penelitian (20 kelas; urutan = classes.txt hasil export Label Studio 27 Okt 2026, bukan urutan konfigurasi;
ditetapkan sesuai arahan dospem:
hanya objek yang ada di ruangan scan yang dilatih). URUTAN ID JANGAN DIUBAH setelah pelabelan dimulai;
kelas baru hanya boleh ditambahkan di AKHIR daftar.
Daftar 34 kelas sebelumnya diarsipkan di kelas34_lama_arsip.py."""

# (kode_kelas, nama_indonesia, kategori_awal)
KELAS = [
    ("bed", "Tempat tidur / kasur", "statis"),
    ("bolster", "Bantal guling", "dinamis"),
    ("book", "Buku", "dinamis"),
    ("bowl", "Mangkuk", "dinamis"),
    ("comb", "Sisir", "dinamis"),
    ("cup", "Gelas, cangkir", "dinamis"),
    ("dish_rack", "Rak piring", "statis"),
    ("doll", "Boneka", "dinamis"),
    ("fork", "Garpu", "dinamis"),
    ("frying_pan", "Penggorengan", "dinamis"),
    ("hair_clip", "Jepit rambut", "dinamis"),
    ("hanger", "Hanger", "dinamis"),
    ("knife", "Pisau", "dinamis"),
    ("pillow", "Bantal", "dinamis"),
    ("plate", "Piring", "dinamis"),
    ("pot", "Panci", "dinamis"),
    ("rice_ladle", "Senduk nasi", "dinamis"),
    ("spoon", "Senduk makan (sendok makan)", "dinamis"),
    ("tupperware", "Taperwer / kotak makan", "dinamis"),
    ("water_gallon", "Galon air", "statis"),
]

NAMES = [k[0] for k in KELAS]
NAMA_ID = {k[0]: k[1] for k in KELAS}
STATIC = {k[0] for k in KELAS if k[2] == "statis"}
ID_OF = {n: i for i, n in enumerate(NAMES)}
assert len(NAMES) == len(set(NAMES)) == 20


def cek_names(names, sumber="data.yaml"):
    """names: list atau dict {id: nama}. Gagal keras bila urutan/isi berbeda dari daftar kelas aktif."""
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    names = list(names)
    if names != NAMES:
        beda = [(i, a, b) for i, (a, b) in enumerate(zip(names, NAMES)) if a != b]
        raise SystemExit(f"DAFTAR KELAS di {sumber} tidak sama dengan {len(NAMES)} kelas aktif "
                         f"(jumlah {len(names)} vs {len(NAMES)}; beda pertama: {beda[:3]}). "
                         "Perbaiki dulu, jangan lanjut: ID yang bergeser merusak semua label.")
    return True
