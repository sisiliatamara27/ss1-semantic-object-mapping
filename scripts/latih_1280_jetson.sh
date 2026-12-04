#!/bin/bash
# nohup bash ~/ta/scripts/latih_1280_jetson.sh > ~/ta/runs/_dukung_yolov8s_seg_1280_20261127/latih.log 2>&1 &
# Coba batch 8; bila gagal (memori), turun ke 4 lalu 2. Run gagal dipindah ke _dukung.../gagal_batchN.
source ~/ta/venv_gpu/bin/activate
cd ~/ta/runs/_dukung_yolov8s_seg_1280_20261127
RUN=~/ta/runs/yolov8s_seg_1280_20261127
echo "mulai $(date '+%F %T')"
for B in 8 4 2; do
  echo "=== batch $B mulai $(date '+%F %T')"
  T0=$(date +%s)
  python ~/ta/scripts/latih_1280_jetson.py --batch $B
  RC=$?
  echo "=== batch $B selesai rc=$RC $(date '+%F %T') durasi_dtk=$(( $(date +%s)-T0 ))"
  if [ $RC -eq 0 ] && [ -f $RUN/weights/best.pt ]; then echo "SUKSES batch=$B"; echo $B > batch_dipakai.txt; exit 0; fi
  [ -d $RUN ] && mv $RUN gagal_batch$B
done
echo "GAGAL semua batch"; exit 1
