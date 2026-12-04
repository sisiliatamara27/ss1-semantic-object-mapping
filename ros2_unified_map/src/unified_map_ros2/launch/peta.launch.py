"""ros2 launch unified_map_ros2 peta.launch.py svo:=/home/labros/ta/scan_20261117/S04/S04.svo2
Kamera langsung (hanya bila kamera boleh dipakai): sumber:=kamera izinkan_kamera:=true"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

TA = os.path.expanduser("~/ta")
ARG = {
    "weights": f"{TA}/runs/L01-L13_seg_20261120/weights/best.pt",
    "kalibrasi": f"{TA}/seg_3d_map/kalibrasi_20261117.json",
    "scripts_dir": f"{TA}/scripts",
    "sumber": "svo",
    "svo": f"{TA}/scan_20261117/S04/S04.svo2",
    "izinkan_kamera": "false",
    "sesi": "ros",
    "instance_tiap": "10",
    "frame_id": "room",
    "simpan_dir": "",
    "maks_frame": "0",
    "ulang_detik": "1.0",
    "keluar_saat_selesai": "false",
}
TIPE = {"izinkan_kamera": bool, "keluar_saat_selesai": bool, "instance_tiap": int, "maks_frame": int, "ulang_detik": float}


def generate_launch_description():
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in ARG.items()]
    prm = {k: ParameterValue(LaunchConfiguration(k), value_type=TIPE.get(k, str)) for k in ARG}
    return LaunchDescription(args + [Node(package="unified_map_ros2", executable="peta_node", name="unified_map_ros2",
                                          output="screen", parameters=[prm])])
