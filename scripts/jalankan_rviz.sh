#!/bin/bash
# Membuka RViz2 dengan konfigurasi peta_zed.rviz (butuh: sudo apt install ros-humble-rviz2). Jalankan SETELAH peta_zed_live.py aktif.
source /opt/ros/humble/setup.bash
exec rviz2 -d "$HOME/ta/scripts/peta_zed.rviz"
