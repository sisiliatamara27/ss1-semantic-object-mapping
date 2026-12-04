"""
seg_fps_test.py  --  TES PERTAMA di Jetson, TANPA ROS.
Menjalankan pipeline segmentation dengan kamera ZED 2 asli, menampilkan jendela live,
dan menyimpan bukti (FPS, latensi, gambar, JSON) ke ~/ros2_ws/bukti/sesi_*/

Contoh:
    python3 seg_fps_test.py --engine ~/yolov8n-seg.engine --seconds 60
Tekan 'q' pada jendela video untuk berhenti lebih awal.
"""
import argparse
import time
import cv2

try:
    from unified_map_publisher import seg_pipeline as sp
except ImportError:
    import seg_pipeline as sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/home/labros/yolov8n-seg.engine")
    ap.add_argument("--conf", type=float, default=0.3, help="ambang umum (benda kecil memakai ambang lebih rendah)")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640], help="640  atau  544 960 (tinggi lebar); harus sama dengan engine")
    ap.add_argument("--no-class-conf", action="store_true", help="matikan ambang khusus benda kecil")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--out", default="~/ros2_ws/bukti")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--static", default=None, help="kelas STATIS dipisah koma, mis. bed,couch,dining table,tv (selain itu dinamis)")
    ap.add_argument("--no-person", action="store_true", help="jangan deteksi orang")
    ap.add_argument("--svo", default=None, help="putar ulang file rekaman .svo (bukan kamera langsung)")
    ap.add_argument("--note", default="uji FPS YOLO segmentation")
    a = ap.parse_args()

    allowed = set(sp.DEFAULT_ALLOWED) - ({"person"} if a.no_person else set())
    print("Membuka kamera ZED dan memuat model ...")
    model = sp.YoloSegModel(a.engine, conf=a.conf, allowed=allowed,
                             imgsz=a.imgsz[0] if len(a.imgsz) == 1 else list(a.imgsz),
                             class_conf=None if a.no_class_conf else sp.DEFAULT_CLASS_CONF)   # model dulu, kamera belakangan
    static = {s.strip() for s in a.static.split(",") if s.strip()} if a.static is not None else None
    pipe = sp.SegPipeline(sp.ZedSource(svo=a.svo), model, static_classes=static)
    rec = sp.Recorder(a.out, every=a.save_every, note=a.note + f" | engine={a.engine} | imgsz={a.imgsz} | conf={a.conf}")
    t_start, t_prev, fps = time.time(), time.time(), 0.0
    try:
        while time.time() - t_start < a.seconds:
            res = pipe.step()
            if res is None:
                continue
            now = time.time()
            inst_fps = 1.0 / max(now - t_prev, 1e-6)
            fps = inst_fps if fps == 0 else 0.9 * fps + 0.1 * inst_fps
            t_prev = now
            idx = res["frame_index"]
            need = (not a.no_show) or idx % a.save_every == 0
            overlay = sp.draw_overlay(res["frame"], res["instances"]) if need else None
            rec.record(res, fps, pipe.grid, overlay)
            if overlay is not None and not a.no_show:
                cv2.putText(overlay, f"FPS {fps:.1f} | infer {res['t_infer_ms']:.0f} ms | 3D {res['t_3d_ms']:.0f} ms",
                            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("YOLO-seg + Unified Map (q = berhenti)", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if idx % 30 == 0:
                print(f"frame {idx:5d} | FPS {fps:5.1f} | objek {len(res['tracks'])} | peristiwa {len(res['events'])}")
    except KeyboardInterrupt:
        pass
    finally:
        pipe.close()
        cv2.destroyAllWindows()
        rec.close()


if __name__ == "__main__":
    main()
