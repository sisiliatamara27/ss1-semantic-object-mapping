# Object-level indoor semantic mapping with a fixed stereo camera: source code

Full source code of Subsystem 1 (object detection and 3D semantic map) of a final-year project on an indoor
object guidance system for blind users. A fixed ZED 2 camera and YOLOv8s-seg produce object positions in global
room coordinates, a 5 cm occupancy grid, a static/dynamic status per object and an object layer for a Unified Map
(ROS 2). Project page with the results and videos: https://sisiliatamara27.github.io/semantic-object-mapping/
(page repository: https://github.com/sisiliatamara27/semantic-object-mapping).

Bahasa Indonesia: [README.id.md](README.id.md).

## Layout

| Folder | Content |
|---|---|
| `seg_3d_map/` | recording (`rekam_zed.py`), calibration and validation (`kalibrasi_validasi.py`, `analisis_galat.py`), label tools, class lists, first 3D map scripts |
| `scripts/` | live map (`peta_zed_live.py`, `peta_skenario_live.py`), ROS 2 publisher process (`ros_pub_proc.py`), offline maps (`peta_v2_*.py`), training and evaluation, paper figures and tables (`paper_*.py`), video curtain (`tirai_*.py`), Colab notebooks (`latih_*.ipynb`) |
| `ukur_20261130/` | measuring objects from depth, calibration for the 30 Nov recordings, 25-class dataset configs |
| `gambar_peta_rapi/` | scripts for the paper figures and 3D map drawings |
| `ros2_unified_map/` | ROS 2 package that publishes `/unified_map`, `/occupancy_map`, `/occupancy_grid` |
| `docs/` | notes: environment, audits, map reports |
| `legacy/` | older versions kept for reference (not used by the current pipeline) |

## Not included

Trained weights, recordings (SVO), photos and labels, calibration/recording outputs and the thesis drafts are not in this
repository (size and privacy). The scripts read them from paths such as `~/ta/...` on the Jetson, so adapt the paths
(and the calibration file) to your own setup before running.

## Environment used

Jetson Orin Nano, Ubuntu 22.04, Python 3.10, ZED SDK 5.4, PyTorch 2.11 (Jetson wheel), Ultralytics 8.4.110 on the Jetson.
The Colab notebooks were run on a T4 GPU. `scripts/latih_25kelas_colab.ipynb` installs the latest Ultralytics at run time
(the saved run used 8.4.223).

## License

MIT, see [LICENSE](LICENSE).
