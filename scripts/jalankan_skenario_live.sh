#!/bin/bash
# Skenario 4 kelas (3 table, 1 chair, 1 bed, 1 water gallon). Kamera baru menyala setelah ENTER di jendela READY.
# Hasil: ~/ta/rekam_peta_live/skenario_<tanggal_jam>/ . Opsi tambahan: --bag, --tanpa-ros, --tampil-semua.
source /opt/ros/humble/setup.bash
source "$HOME/ta/venv_gpu/bin/activate"
export DISPLAY="${DISPLAY:-:1}"
exec python "$HOME/ta/scripts/peta_skenario_live.py" --sumber kamera --tampil --tunggu-enter --rekam-svo --durasi 900 --baseline 8 "$@"
