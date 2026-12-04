#!/bin/bash
# Peta v2 tahap 1 untuk semua sesi (OFFLINE dari SVO).
cd ~/ta && source venv_gpu/bin/activate
python scripts/peta_v2_proses.py --sesi S04 --svo scan_20261117/S04/S04.svo2
python scripts/peta_v2_proses.py --sesi L11_terang --svo data_L01-L12/L11/L11_terang/L11_terang.svo2
python scripts/peta_v2_proses.py --sesi L12_terang --svo data_L01-L12/L12/L12_terang/L12_terang.svo2
python scripts/peta_v2_proses.py --sesi L11_redup --svo data_L01-L12/L11/L11_redup/L11_redup.svo2
python scripts/peta_v2_proses.py --sesi L12_redup --svo data_L01-L12/L12/L12_redup/L12_redup.svo2
echo SEMUA_SELESAI
