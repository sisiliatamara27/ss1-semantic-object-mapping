#!/bin/bash
# Peta ZED live: kamera baru menyala setelah ENTER di jendela READY. Hasil di ~/ta/rekam_peta_live/skenario_<tanggal_jam>/.
# Opsi tambahan: --bag (rekam topik ROS ke rosbag2), --tanpa-ros.
source /opt/ros/humble/setup.bash
source "$HOME/ta/venv_gpu/bin/activate"
export DISPLAY="${DISPLAY:-:1}"
exec python "$HOME/ta/scripts/peta_zed_live.py" --sumber kamera --tampil --tunggu-enter --rekam-svo --durasi 900 --baseline 8 "$@"
