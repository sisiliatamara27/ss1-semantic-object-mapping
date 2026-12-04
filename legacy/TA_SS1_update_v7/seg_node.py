"""
seg_node.py  --  Node ROS 2: YOLO segmentation -> Unified Map.

Topic keluaran:
  /unified_map    (std_msgs/String, JSON)  objek + pose + status, sesuai skema Tabel 3.8  (~10 Hz)
  /occupancy_map  (std_msgs/String, JSON)  peta hunian 2D                                (~2 Hz)
Bukti per sesi otomatis disimpan di ~/ros2_ws/bukti/sesi_*/

Parameter (ros2 run ... --ros-args -p nama:=nilai):
  engine, conf, imgsz, person, publish_hz, save_every, show, bukti_root, note
"""
import json
import time
import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from unified_map_publisher import seg_pipeline as sp


class SegNode(Node):
    def __init__(self):
        super().__init__("seg_node")
        P = self.declare_parameter
        P("engine", "/home/labros/yolov8n-seg.engine")
        P("conf", 0.3)
        P("imgsz", [640])
        P("publish_hz", 10.0)
        P("save_every", 10)
        P("show", True)
        P("bukti_root", "~/ros2_ws/bukti")
        P("note", "node ROS segmentation")
        P("person", True)
        P("svo", "")              # kosong = kamera langsung; isi path .svo untuk putar ulang rekaman
        P("static_classes", "")   # kosong = bawaan; contoh: "bed,couch,tv"
        g = lambda k: self.get_parameter(k).value

        self.pub_map = self.create_publisher(String, "unified_map", 10)
        self.pub_occ = self.create_publisher(String, "occupancy_map", 10)

        eng = g("engine")
        self.get_logger().info(f"Membuka ZED dan memuat model: {eng}")
        sz = list(g("imgsz"))
        model = sp.YoloSegModel(eng, conf=g("conf"), allowed=set(sp.DEFAULT_ALLOWED) - (set() if g("person") else {"person"}),
                                imgsz=sz[0] if len(sz) == 1 else sz, class_conf=sp.DEFAULT_CLASS_CONF)   # model dulu, kamera belakangan
        sc = {s.strip() for s in g("static_classes").split(",") if s.strip()}
        self.pipe = sp.SegPipeline(sp.ZedSource(svo=g("svo") or None), model, static_classes=sc or None)
        self.rec = sp.Recorder(g("bukti_root"), every=g("save_every"), note=f'{g("note")} | engine={eng}')
        self.show, self.save_every = g("show"), g("save_every")
        self.pub_dt, self.occ_dt = 1.0 / g("publish_hz"), 0.5
        self.last_pub = self.last_occ = 0.0
        self.t_prev, self.fps = time.time(), 0.0
        self.timer = self.create_timer(0.001, self.tick)
        self.get_logger().info(f"Siap. Bukti disimpan di: {self.rec.dir}")

    def tick(self):
        res = self.pipe.step()
        if res is None:
            return
        now = time.time()
        inst = 1.0 / max(now - self.t_prev, 1e-6)
        self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self.t_prev = now

        if now - self.last_pub >= self.pub_dt:
            self.pub_map.publish(String(data=json.dumps(res["payload"])))
            self.last_pub = now
        if now - self.last_occ >= self.occ_dt:
            self.pub_occ.publish(String(data=json.dumps(self.pipe.grid.to_message())))
            self.last_occ = now

        idx = res["frame_index"]
        overlay = None
        if self.show or idx % self.save_every == 0:
            overlay = sp.draw_overlay(res["frame"], res["instances"])
        self.rec.record(res, self.fps, self.pipe.grid, overlay)
        if self.show and overlay is not None:
            cv2.putText(overlay, f"FPS {self.fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("YOLO-seg (q = berhenti)", overlay)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                rclpy.shutdown()
        if idx % 30 == 0:
            self.get_logger().info(f"frame {idx} | FPS {self.fps:.1f} | objek {len(res['tracks'])}")

    def shutdown(self):
        self.pipe.close()
        cv2.destroyAllWindows()
        self.rec.close()


def main(args=None):
    rclpy.init(args=args)
    node = SegNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
