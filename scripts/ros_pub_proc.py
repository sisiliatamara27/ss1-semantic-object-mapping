#!/usr/bin/env python3
"""Proses penerbit ROS 2 untuk peta_zed_live.py (dipisah supaya penyalinan data besar tidak menahan loop deteksi).
Membaca dari stdin: baris JSON konfigurasi (T, R), lalu berulang: [uint64 panjang_json][json meta][bytes point cloud][bytes gambar BGR].
Topik (bingkai tetap 'room'): /zed_live/points (PointCloud2 RGB), /zed_live/mask_image (Image bgr8), /zed_live/objects (MarkerArray), TF statis room -> zed2_left_camera."""
import sys, json, struct, math
import numpy as np
import rclpy
from sensor_msgs.msg import PointCloud2, PointField, Image
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import TransformStamped, Point
from tf2_ros import StaticTransformBroadcaster
from std_msgs.msg import String
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy


def mat2quat(Rm):
    t_ = np.trace(Rm)
    if t_ > 0: s_ = math.sqrt(t_ + 1.0) * 2; return ((Rm[2, 1] - Rm[1, 2]) / s_, (Rm[0, 2] - Rm[2, 0]) / s_, (Rm[1, 0] - Rm[0, 1]) / s_, 0.25 * s_)
    if Rm[0, 0] > Rm[1, 1] and Rm[0, 0] > Rm[2, 2]: s_ = math.sqrt(1.0 + Rm[0, 0] - Rm[1, 1] - Rm[2, 2]) * 2; return (0.25 * s_, (Rm[0, 1] + Rm[1, 0]) / s_, (Rm[0, 2] + Rm[2, 0]) / s_, (Rm[2, 1] - Rm[1, 2]) / s_)
    if Rm[1, 1] > Rm[2, 2]: s_ = math.sqrt(1.0 + Rm[1, 1] - Rm[0, 0] - Rm[2, 2]) * 2; return ((Rm[0, 1] + Rm[1, 0]) / s_, 0.25 * s_, (Rm[1, 2] + Rm[2, 1]) / s_, (Rm[0, 2] - Rm[2, 0]) / s_)
    s_ = math.sqrt(1.0 + Rm[2, 2] - Rm[0, 0] - Rm[1, 1]) * 2; return ((Rm[0, 2] + Rm[2, 0]) / s_, (Rm[1, 2] + Rm[2, 1]) / s_, 0.25 * s_, (Rm[1, 0] - Rm[0, 1]) / s_)


def rd(n):
    b = sys.stdin.buffer.read(n)
    return b if b is not None and len(b) == n else None


def main():
    cfg = json.loads(sys.stdin.buffer.readline()); T = cfg['T']; R = np.array(cfg['R'])
    rclpy.init(); node = rclpy.create_node('peta_zed_live')
    p_pc = node.create_publisher(PointCloud2, '/zed_live/points', 1); p_im = node.create_publisher(Image, '/zed_live/mask_image', 1); p_mk = node.create_publisher(MarkerArray, '/zed_live/objects', 1)
    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    p_um = node.create_publisher(String, '/unified_map', qos); p_oc = node.create_publisher(String, '/occupancy_map', qos); p_og = node.create_publisher(OccupancyGrid, '/occupancy_grid', qos); p_cl = node.create_publisher(String, '/unified_map/classes', qos)
    tf = TransformStamped(); tf.header.stamp = node.get_clock().now().to_msg(); tf.header.frame_id = 'room'; tf.child_frame_id = 'zed2_left_camera'
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = float(T[0]), float(T[1]), float(T[2])
    qx, qy, qz, qw = mat2quat(R); tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = float(qx), float(qy), float(qz), float(qw)
    tfb = StaticTransformBroadcaster(node); tfb.sendTransform(tf); print('ros_pub_proc siap', flush=True); cls_sent = False
    while True:
        h = rd(8)
        if h is None: break
        meta = json.loads(rd(struct.unpack('<Q', h)[0])); pc = rd(meta['n_pc']); im_b = rd(meta['n_im'])
        if pc is None or im_b is None: break
        now = node.get_clock().now().to_msg(); t = meta['t']
        if meta.get('um'):
            p_um.publish(String(data=json.dumps(meta['um'])))
            if not cls_sent: p_cl.publish(String(data=json.dumps({'frame_id': 'room', 'n_classes': len(meta['um']['classes']), 'classes': meta['um']['classes']}))); cls_sent = True
        if meta.get('occ'):
            oc = meta['occ']; p_oc.publish(String(data=json.dumps(dict(oc, timestamp=meta['um']['timestamp'], frame_id='room', frame_index=meta['um']['frame_index']))))
            g = OccupancyGrid(); g.header.frame_id = 'room'; g.header.stamp = now; g.info.resolution = 0.05; g.info.width, g.info.height = 108, 72; g.info.origin.orientation.w = 1.0
            st = np.frombuffer(oc['data'].encode(), np.uint8) - 48; g.data = np.array([-1, 0, 100], np.int8)[st].tolist(); p_og.publish(g)
        m = PointCloud2(); m.header.stamp = now; m.header.frame_id = 'room'; m.height = 1; m.width = meta['n_pc'] // 16; m.is_bigendian = False; m.point_step = 16; m.row_step = meta['n_pc']; m.is_dense = True
        m.fields = [PointField(name=n_, offset=o_, datatype=PointField.FLOAT32, count=1) for n_, o_ in (('x', 0), ('y', 4), ('z', 8), ('rgb', 12))]; m.data = pc; p_pc.publish(m)
        im = Image(); im.header.stamp = now; im.header.frame_id = 'zed2_left_camera'; im.height, im.width = 720, 1280; im.encoding = 'bgr8'; im.is_bigendian = 0; im.step = 1280 * 3; im.data = im_b; p_im.publish(im)
        ma = MarkerArray(); d0 = Marker(); d0.action = Marker.DELETEALL; ma.markers.append(d0); mid = 1

        def base(ns, typ):
            mk = Marker(); mk.header.frame_id = 'room'; mk.header.stamp = now; mk.ns = ns; mk.id = mid; mk.type = typ; mk.action = Marker.ADD; mk.pose.orientation.w = 1.0; return mk
        for b in meta['boxes']:
            P2 = b['poly']; z0, z1 = b['z0'], b['z1']; colb = b['col']; w_ = base('box', Marker.LINE_LIST); w_.scale.x = 0.025 if b['th'] > 1 else 0.015
            w_.color.r, w_.color.g, w_.color.b, w_.color.a = colb[2] / 255, colb[1] / 255, colb[0] / 255, 1.0; n_ = len(P2)
            for i in range(n_):
                a_, b_ = P2[i], P2[(i + 1) % n_]
                for (xa, ya, za, xb, yb, zb) in ((a_[0], a_[1], z0, b_[0], b_[1], z0), (a_[0], a_[1], z1, b_[0], b_[1], z1), (a_[0], a_[1], z0, a_[0], a_[1], z1)):
                    w_.points += [Point(x=float(xa), y=float(ya), z=float(za)), Point(x=float(xb), y=float(yb), z=float(zb))]
            ma.markers.append(w_); mid += 1
            tx_ = base('label', Marker.TEXT_VIEW_FACING); tx_.pose.position.x = float(np.mean([q[0] for q in P2])); tx_.pose.position.y = float(np.mean([q[1] for q in P2])); tx_.pose.position.z = float(z1) + 0.1
            tx_.scale.z = 0.14; tx_.color.r = tx_.color.g = tx_.color.b = tx_.color.a = 1.0; tx_.text = b['txt']; ma.markers.append(tx_); mid += 1
        for e in meta['events']:
            if e[1] == 'MOVED' and e[3] and e[4] and t - e[0] < 15:
                ar = base('move', Marker.ARROW); ar.scale.x, ar.scale.y, ar.scale.z = 0.03, 0.07, 0.07; ar.color.r, ar.color.g, ar.color.b, ar.color.a = 1.0, 0.55, 0.0, 1.0
                ar.points = [Point(x=float(e[3][0]), y=float(e[3][1]), z=0.05), Point(x=float(e[4][0]), y=float(e[4][1]), z=0.05)]; ma.markers.append(ar); mid += 1
        for o_ in meta['orang']:
            pm = base('person', Marker.CYLINDER); pm.pose.position.x, pm.pose.position.y, pm.pose.position.z = float(o_['x']), float(o_['y']), 0.85; pm.scale.x = pm.scale.y = 0.5; pm.scale.z = 1.7
            pm.color.r, pm.color.g, pm.color.b, pm.color.a = 1.0, 0.55, 0.0, 0.45; ma.markers.append(pm); mid += 1
        p_mk.publish(ma)
    node.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
