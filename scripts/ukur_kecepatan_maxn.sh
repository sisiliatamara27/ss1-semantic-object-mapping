#!/bin/bash
# Ukur ulang kecepatan di mode MAXN SUPER (Jetson kosong). Tidak mengubah mode daya sendiri.
# Prasyarat (dilakukan Tamara): teman berhenti memakai Jetson, lalu  sudo nvpmodel -m 2  (MAXN_SUPER).
#   bash ~/ta/scripts/ukur_kecepatan_maxn.sh
set -e
cd ~/ta
MODE=$(nvpmodel -q | head -1)
echo "Mode daya: $MODE"
if ! echo "$MODE" | grep -q "MAXN_SUPER"; then echo "BERHENTI: mode bukan MAXN_SUPER"; exit 1; fi
if pgrep -f langkah_tcn.py >/dev/null; then echo "BERHENTI: langkah_tcn.py (TA_SS2) masih berjalan"; exit 1; fi
source venv_gpu/bin/activate
J=runs/L01-L13_seg_20261120/jetson_20261120
python scripts/eval_jetson.py cepat --device 0 --label gpu_MAXN 2>&1 | grep -v -i warning | tail -3
python scripts/eval_jetson.py cepat --weights $J/trt/best.engine --device 0 --half --label trt_fp16_gpu_MAXN 2>&1 | grep -v -i warning | tail -3
/usr/src/tensorrt/bin/trtexec --loadEngine=$J/trt/best_tanpa_meta.engine --warmUp=2000 --iterations=200 --duration=0 --useSpinWait \
  > $J/trt/trtexec_best_fp16_MAXN.log 2>&1 && grep -E "Throughput|GPU Compute Time:" $J/trt/trtexec_best_fp16_MAXN.log
echo "$MODE" > $J/mode_daya_MAXN.txt
echo SELESAI
