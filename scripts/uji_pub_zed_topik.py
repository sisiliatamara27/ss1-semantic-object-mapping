#!/usr/bin/env python3
"""Penerbit UJI (tanpa kamera): memutar rekaman SVO dan menerbitkan /zed/left/image (bgr8), /zed/depth (32FC1, meter), /zed/camera_info dengan stempel waktu yang sama, laju 3 Hz.
Meniru antarmuka yang akan diterbitkan SS2. Dipakai untuk menguji `peta_skenario_live.py --sumber topik`. Pakai: python uji_pub_zed_topik.py <file.svo2> [durasi_dtk] [hz]"""
import sys, time
import numpy as np, rclpy, pyzed.sl as sl
from sensor_msgs.msg import Image, CameraInfo
svo = sys.argv[1]; dur = float(sys.argv[2]) if len(sys.argv) > 2 else 60; hz = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
z = sl.Camera(); ip = sl.InitParameters(); ip.set_from_svo_file(svo); ip.svo_real_time_mode = False; ip.depth_mode = sl.DEPTH_MODE.NEURAL; ip.coordinate_units = sl.UNIT.METER; assert z.open(ip) == sl.ERROR_CODE.SUCCESS
L = z.get_camera_information().camera_configuration.calibration_parameters.left_cam; W, H = 1280, 720
rclpy.init(); n = rclpy.create_node('uji_pub_zed'); pi = n.create_publisher(Image, '/zed/left/image', 5); pd = n.create_publisher(Image, '/zed/depth', 5); pc = n.create_publisher(CameraInfo, '/zed/camera_info', 5)
im, dm = sl.Mat(), sl.Mat(); t0 = time.time(); k = 0; print('penerbit uji siap', flush=True)
while time.time() - t0 < dur and z.grab() == sl.ERROR_CODE.SUCCESS:
    if k % 5: k += 1; continue      # SVO 15 fps -> ambil 1 dari 5 = 3 Hz
    z.retrieve_image(im, sl.VIEW.LEFT); z.retrieve_measure(dm, sl.MEASURE.DEPTH); st = n.get_clock().now().to_msg()
    a = np.ascontiguousarray(im.get_data()[:, :, :3]); d = np.ascontiguousarray(dm.get_data().astype(np.float32))
    mi = Image(); mi.header.stamp = st; mi.header.frame_id = 'zed_left'; mi.height, mi.width = a.shape[:2]; mi.encoding = 'bgr8'; mi.step = a.shape[1] * 3; mi.data = a.tobytes()
    md = Image(); md.header.stamp = st; md.header.frame_id = 'zed_left'; md.height, md.width = d.shape; md.encoding = '32FC1'; md.step = d.shape[1] * 4; md.data = d.tobytes()
    ci = CameraInfo(); ci.header.stamp = st; ci.header.frame_id = 'zed_left'; ci.width, ci.height = W, H; ci.k = [L.fx, 0.0, L.cx, 0.0, L.fy, L.cy, 0.0, 0.0, 1.0]; ci.distortion_model = 'plumb_bob'; ci.d = [0.0] * 5
    pi.publish(mi); pd.publish(md); pc.publish(ci); k += 1; time.sleep(max(0, 1.0 / hz - 0.0))
z.close(); n.destroy_node(); rclpy.shutdown(); print('selesai')
