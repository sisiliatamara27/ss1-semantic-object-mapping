# Lingkungan Jetson (Langkah 0), dicek 20 Nov 2026

Semua angka dari perintah di bawah, dijalankan di Jetson ini. Tidak ada yang dipasang atau diubah.

| Komponen | Hasil | Sumber |
|---|---|---|
| L4T | R36, REVISION 5.2 (tanggal build 16 Jul 2026) | `/etc/nv_tegra_release` |
| JetPack | [isi] (paket `nvidia-jetpack` tidak terpasang, versi JetPack tidak tercatat di sistem; L4T R36.x = keluarga JetPack 6) | `dpkg -l` |
| CUDA | 12.6 (nvcc V12.6.68; `cuda-toolkit-12-6` 12.6.11-1) | `nvcc --version`, `dpkg -l` |
| cuDNN | 9.3.0.75 (`libcudnn9-cuda-12`) | `dpkg -l` |
| Python (venv_ta) | 3.10.12 | `~/ta/venv_ta` |
| torch | 2.11.0, `torch.version.cuda` 12.6, **`torch.cuda.is_available()` = True** | venv_ta |
| letak torch | `~/.local/lib/python3.10/site-packages/torch` (user site, bukan di dalam venv) | `torch.__file__` |
| torch Python sistem (`/usr/bin/python3`) | 2.11.0, cuda tersedia = True (berkas yang sama di `~/.local`) | |
| ultralytics | 8.4.110 | venv_ta |
| numpy | 1.26.4 | venv_ta |
| OpenCV | 5.0.0 | venv_ta |
| ZED SDK | 5.4.1 (header `sl/Camera.hpp`), pyzed 5.4.1 | `/usr/local/zed` |

Catatan:
- torch tidak dipasang ulang dan tidak ditimpa.
- `cuda.is_available() = True` belum membuktikan pelatihan/inferensi di GPU lancar
  (riwayat: cuBLAS ALLOC_FAILED). Uji GPU sungguhan belum dijalankan.
- Perintah:
  ```bash
  cat /etc/nv_tegra_release
  dpkg -l | grep -E "nvidia-jetpack |cuda-toolkit|cudnn"
  /usr/local/cuda/bin/nvcc --version
  grep -E "define ZED_SDK_(MAJOR|MINOR|PATCH)" /usr/local/zed/include/sl/Camera.hpp
  source ~/ta/venv_ta/bin/activate
  python -c "import torch,ultralytics,pyzed.sl as sl; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, sl.Camera.get_sdk_version())"
  ```
