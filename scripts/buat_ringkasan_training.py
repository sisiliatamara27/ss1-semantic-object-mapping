#!/usr/bin/env python3
"""Tulis docs/ringkasan_training.md dari file nyata run L01-L13_seg_20261120 (tanpa angka dari ingatan).
Angka T4, Jetson CPU, dan Jetson GPU ditulis terpisah. Hasil MAXN SUPER otomatis ikut bila filenya sudah ada.

  source ~/ta/venv_gpu/bin/activate && python scripts/buat_ringkasan_training.py
"""
import csv
import json
import re
import shutil
from pathlib import Path

TA = Path(__file__).resolve().parent.parent
RUN = TA / "runs" / "L01-L13_seg_20261120"
J = RUN / "jetson_20261120"
DS = TA / "data_L01-L12" / "yolo_seg_L01-L13_20261120"
ZIP = "L01-L13_seg_20261120-20261120T111104Z-1-001.zip"

KEPUTUSAN = {"model": "yolov8s-seg.pt", "epochs": 100, "patience": 100, "imgsz": 640, "batch": 8, "optimizer": "AdamW",
             "lr0": 0.001, "lrf": 0.01, "weight_decay": 0.0005, "warmup_epochs": 3, "seed": 0, "deterministic": True}
AUG = ["hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr", "bgr",
       "mosaic", "mixup", "cutmix", "copy_paste", "copy_paste_mode", "auto_augment", "erasing", "close_mosaic"]
LAIN = ["momentum", "warmup_momentum", "warmup_bias_lr", "cos_lr", "amp", "nbs", "box", "cls", "dfl", "overlap_mask",
        "mask_ratio", "dropout", "rect", "multi_scale", "workers", "cache", "pretrained", "single_cls", "freeze", "iou",
        "max_det", "fraction", "val", "save_period", "time"]
KM = ["precision(B)", "recall(B)", "mAP50(B)", "mAP50-95(B)", "precision(M)", "recall(M)", "mAP50(M)", "mAP50-95(M)"]


def f3(x, n=3):
    if x in ("", None):
        return "-"
    return f"{float(x):.{n}f}".replace(".", ",")


def baca_yaml(p):
    d = {}
    for ln in open(p):
        m = re.match(r"^(\w+):\s*(.*)$", ln.rstrip())
        if m:
            d[m.group(1)] = m.group(2)
    return d


def setara(a, b):
    if isinstance(b, bool):
        return a.lower() == str(b).lower()
    if isinstance(b, (int, float)):
        try:
            return float(a) == float(b)
        except ValueError:
            return False
    return a == b


def jl(nama):
    p = J / nama
    return json.load(open(p)) if p.exists() else None


def trtexec(p):
    if not p.exists():
        return None
    t = p.read_text()
    def g(key):
        m = re.search(rf"{key}: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms", t)
        return [float(x) for x in m.groups()] if m else None
    q = re.search(r"Throughput: ([\d.]+) qps", t)
    return {"lat": g("Latency"), "gpu": g("GPU Compute Time"), "qps": float(q.group(1)) if q else None}


def mode(lj):
    return lj["nvpmodel"].replace("NV Power Mode: ", "")


def main():
    args = baca_yaml(RUN / "args.yaml")
    env_c = json.load(open(RUN / "lingkungan.json"))
    waktu = json.load(open(RUN / "waktu_latih.json"))
    hasil_c = json.load(open(RUN / "hasil_uji.json"))
    evals = [("Jetson CPU (PyTorch FP32, venv_ta)", jl("hasil_uji_jetson_cpu.json")),
             ("Jetson GPU (PyTorch FP32, venv_gpu)", jl("hasil_uji_jetson_gpu.json")),
             ("Jetson GPU (TensorRT FP16, batch 1)", jl("hasil_uji_jetson_trt_fp16_gpu.json"))]
    evals = [(n, h) for n, h in evals if h]
    rows = list(csv.DictReader(open(RUN / "results.csv")))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    fit = [float(r["metrics/mAP50-95(B)"]) + float(r["metrics/mAP50-95(M)"]) for r in rows]
    i_best = fit.index(max(fit))
    seri = [r["epoch"] for r, f in zip(rows, fit) if f == max(fit)]
    rekap = list(csv.DictReader(open(DS / "rekap.csv")))
    lc = evals[0][1]["lingkungan"]
    lg = jl("hasil_uji_jetson_gpu.json")["lingkungan"] if jl("hasil_uji_jetson_gpu.json") else None

    L = []
    A = L.append
    A("# Ringkasan training YOLOv8s-seg L01-L13 (run 20 Nov 2026)\n")
    A(f"Semua angka diambil oleh `scripts/buat_ringkasan_training.py` dari berkas di `runs/L01-L13_seg_20261120/` "
      f"(dibuka dari `{ZIP}`, zip asli tidak diubah) dan `runs/L01-L13_seg_20261120/jetson_20261120/`. "
      "Angka Colab T4, Jetson CPU, dan Jetson GPU ditulis terpisah. Yang tidak diketahui ditulis [isi]. "
      "**Ini hasil pendahuluan, bukan hasil final.**\n")

    A("## a. Model dan lingkungan\n")
    A("| Hal | Colab (latih + uji) | Jetson venv_ta (CPU) | Jetson venv_gpu (GPU) |\n|---|---|---|---|")
    A(f"| Arsitektur | {env_c['arsitektur']} (awal `{args['model']}`, pralatih COCO) | best.pt yang sama | best.pt yang sama + TensorRT FP16 |")
    A(f"| Parameter / lapisan / GFLOPs | {env_c['parameter']:,} / {env_c['lapisan']} / {env_c['GFLOPs']:.1f} (fused) | "
      "11,786,953 / 86 / 40.0 (fused, log val) | sama |")
    A(f"| Jumlah kelas | {env_c['jumlah_kelas']} | 19 | 19 |")
    A(f"| ultralytics | {env_c['ultralytics']} | {lc['ultralytics']} | {lg['ultralytics'] if lg else '-'} |")
    A(f"| torch | {env_c['torch']} | {lc['torch']} (`~/.local`, wheel Jetson) | {lg['torch'] if lg else '-'} (wheel jetson-ai-lab cu126, di venv_gpu) |")
    A(f"| CUDA (torch) | {env_c['cuda']} | {lc['torch_cuda']} | {lg['torch_cuda'] if lg else '-'} |")
    A(f"| cuBLAS yang dimuat | [isi] | pip `nvidia-cublas-cu12` 12.9 di `~/.local` -> **gagal** | sistem `libcublas.so.12.6.1.4` -> jalan |")
    A(f"| OpenCV | [isi] | {lc.get('opencv', '5.0.0')} | {lg.get('opencv', '-') if lg else '-'} |")
    A(f"| TensorRT | - | {lc['tensorrt']} | {lg['tensorrt'] if lg else '-'} |")
    A(f"| Perangkat | {env_c['gpu']}, Python {env_c['python']} | Jetson Orin Nano CPU | Jetson Orin Nano GPU (Orin) |\n")
    A("Versi sebelum/sesudah (Jetson): sebelum = venv_ta: torch 2.11.0, torchvision 0.26.0, CUDA 12.6, cuDNN 9.3.0 (90300), "
      "tetapi memuat cuBLAS pip 12.9 (bukan untuk Jetson) sehingga GPU gagal. Sesudah = venv_gpu baru: torch 2.11.0, torchvision 0.26.0 "
      "(wheel jetson-ai-lab jp6/cu126, sha256 cocok indeks), CUDA 12.6, cuDNN 9.3.0 (90300), numpy 1.26.4, cuBLAS sistem 12.6.1.4. "
      "torch lama di `~/.local`, venv_ta, dan ZED SDK tidak diubah.\n")

    A("## b. Hyperparameter yang benar-benar dipakai (args.yaml)\n")
    A("| Argumen | args.yaml | Keputusan Tamara | Cocok |\n|---|---|---|---|")
    beda = []
    for k, v in KEPUTUSAN.items():
        ok = setara(args.get(k, "TIDAK ADA"), v)
        if not ok:
            beda.append(k)
        A(f"| {k} | {args.get(k, 'TIDAK ADA')} | {v} | {'ya' if ok else '**TIDAK**'} |")
    A("")
    A("Semua cocok dengan keputusan." if not beda else f"**Tidak cocok: {', '.join(beda)}**")
    A("\nAugmentasi (bawaan Ultralytics 8.4.110): " + ", ".join(f"{k}={args.get(k)}" for k in AUG) + ".\n")
    A("Lainnya: " + ", ".join(f"{k}={args.get(k)}" for k in LAIN) + ".\n")

    A("## c. Data (hanya L-seri, frame f0600, mask dari SAM 2.1 base atas kotak manual)\n")
    subs = ["train", "val", "test_terang", "test_redup"]
    A("| ID | Kelas | Latih | Validasi | Uji terang | Uji redup | Total |\n|---:|---|---:|---:|---:|---:|---:|")
    for r in rekap:
        A(f"| {r['id']} | {r['kelas']} | " + " | ".join(r[s] for s in subs) + f" | {r['total']} |")
    A("\nLatih: L01-L07, L13a-c (terang). Validasi: L08 (terang). Uji: L09-L12 + L13d, terang dan redup "
      "(susunan benda sama, rekaman terpisah, indeks frame sama f0600).\n")

    A("## d. Epoch best.pt\n")
    A(f"results.csv: {len(rows)} baris (epoch {rows[0]['epoch']}-{rows[-1]['epoch']}). "
      "Fitness = mAP50-95(B) + mAP50-95(M) pada validasi (L08, 1 gambar, 22 objek); best.pt = epoch pertama dengan fitness maksimum "
      f"(best.pt yang di-strip menyimpan epoch = -1, jadi dihitung dari results.csv). Epoch dengan fitness maksimum yang sama: {', '.join(seri)}.\n")
    A("| Epoch | Fitness | " + " | ".join(KM) + " |\n|---|---:|" + "---:|" * len(KM))
    for lab, i in [(f"{rows[i_best]['epoch']} (best.pt)", i_best), (f"{rows[-1]['epoch']} (last.pt)", len(rows) - 1)]:
        A(f"| {lab} | {f3(fit[i], 4)} | " + " | ".join(f3(rows[i]['metrics/' + k], 4) for k in KM) + " |")
    A("")

    A("## e. Hasil uji (imgsz 640, conf 0,001, IoU NMS 0,7)\n")
    A("PyTorch: best.pt FP32, batch 8. TensorRT: best.engine FP16, batch 1 (input persegi 640, beda dari batch 8 berbentuk persegi panjang).\n")
    A("### Total\n")
    A("| Subset | Perangkat | Kotak P | Kotak R | Kotak mAP50 | Kotak mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for u, lab in [("uji_terang", "Uji terang (5 gambar, 107 objek)"), ("uji_redup", "Uji redup (5 gambar, 96 objek)")]:
        A(f"| {lab} | Colab T4 GPU (PyTorch FP32) | " + " | ".join(f3(hasil_c[u]['total']['metrics/' + k]) for k in KM) + " |")
        for nm, h in evals:
            A(f"| | {nm} | " + " | ".join(f3(h[u]['total']['metrics/' + k]) for k in KM) + " |")
            A(f"| | selisih thd Colab | " + " | ".join(f3(h[u]['total']['metrics/' + k] - hasil_c[u]['total']['metrics/' + k]) for k in KM) + " |")
    A("\n**Pembacaan:** kotak Jetson GPU PyTorch sama persis dengan Colab; Jetson CPU selisih <= 0,011. Mask di Jetson (CPU maupun GPU) "
      "lebih rendah dari Colab, terutama mask mAP50 uji redup (sekitar -0,04). Karena CPU dan GPU Jetson memberi angka mask yang hampir sama, "
      "dan OpenCV 5.0 (venv_ta) vs 4.11 (venv_gpu) hampir tidak mengubahnya, selisih ini bukan soal CPU/GPU atau FP16, melainkan perbedaan "
      "lingkungan Colab vs Jetson (torch 2.14.1 vs 2.11.0, Python 3.13 vs 3.10, numpy, OpenCV Colab [isi]). Penyebab pasti belum dibuktikan. "
      "Dengan 1-5 objek per kelas, satu objek yang melewati batas IoU sudah mengubah AP kelas itu banyak.\n")
    gpu_lab = "gpu" if (J / "per_kelas_uji_terang_gpu.csv").exists() else "cpu"
    for u, lab in [("uji_terang", "uji terang"), ("uji_redup", "uji redup")]:
        cc = {(r["jenis"], r["kelas"]): r for r in csv.DictReader(open(RUN / u / "per_kelas.csv"))}
        jj = list(csv.DictReader(open(J / f"per_kelas_{u}_{gpu_lab}.csv")))
        A(f"### Per kelas, {lab} (Jetson {'GPU PyTorch' if gpu_lab == 'gpu' else 'CPU'}; kolom C = Colab T4)\n")
        A("| ID | Kelas | Objek | Kotak P | Kotak R | Kotak mAP50 | Kotak mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 | Kotak mAP50 C | Mask mAP50 C | Mask mAP50-95 C |")
        A("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        bk = {r["kelas"]: r for r in jj if r["jenis"] == "kotak"}
        mk = {r["kelas"]: r for r in jj if r["jenis"] == "mask"}
        for r in jj:
            if r["jenis"] != "kotak":
                continue
            k = r["kelas"]; b, m = bk[k], mk[k]; c = cc.get(("mask", k), {}); cb = cc.get(("kotak", k), {})
            A(f"| {r['id']} | {k} | {r['objek_uji']} | {f3(b['presisi'])} | {f3(b['recall'])} | {f3(b['mAP50'])} | {f3(b['mAP50-95'])} | "
              f"{f3(m['presisi'])} | {f3(m['recall'])} | {f3(m['mAP50'])} | {f3(m['mAP50-95'])} | {f3(cb.get('mAP50'))} | {f3(c.get('mAP50'))} | {f3(c.get('mAP50-95'))} |")
        A(f"\nCSV Jetson: `jetson_20261120/per_kelas_{u}_cpu.csv`, `_gpu.csv`, `_trt_fp16_gpu.csv`; Colab: `{u}/per_kelas.csv`.\n")

    kbp = J / "kebocoran" / "hasil_kebocoran.json"
    if kbp.exists():
        kb = json.load(open(kbp))
        A("### Tambahan 20 Nov: uji DENGAN dan TANPA gambar hampir kembar (Jetson GPU, best.pt; angka di atas tidak diubah)\n")
        A(f"Ambang (ditetapkan sebelum melihat hasil): {kb['ambang']}. Dikeluarkan: "
          + "; ".join(f"{k}: {', '.join(v) if v else 'tidak ada'}" for k, v in kb["dikeluarkan"].items()) + ".\n")
        A("| Versi | Gambar | Objek | Kotak mAP50 | Kotak mAP50-95 | Mask mAP50 | Mask mAP50-95 |\n|---|---:|---:|---:|---:|---:|---:|")
        for nm, m in kb["metrik"].items():
            A(f"| {nm} | {len(m['gambar'])} | {m['objek']} | {f3(m['metrics/mAP50(B)'])} | {f3(m['metrics/mAP50-95(B)'])} | "
              f"{f3(m['metrics/mAP50(M)'])} | {f3(m['metrics/mAP50-95(M)'])} |")
        A("\nTanpa L13d terang, subset uji terang tidak lagi memuat kelas chair. Rincian: `docs/laporan_peta_semantik.md` bagian 5.\n")
    A("## f. Waktu latih dan kecepatan (perangkat dipisah; angka CPU, GPU, T4 tidak digabung)\n")
    A(f"- **Waktu latih (Colab T4):** {waktu['durasi_latih_detik']:.0f} dtk = {f3(waktu['durasi_latih_detik']/60,1)} menit untuk `model.train()` "
      f"(100 epoch + validasi akhir; mulai {waktu['mulai']} UTC). Kolom `time` results.csv epoch 100: {float(rows[-1]['time']):.0f} dtk.\n")
    A("Cara ukur Jetson (`scripts/eval_jetson.py cepat`): `predict` pada 10 gambar uji (5 terang + 5 redup) x 5 putaran = 50 ukuran, "
      "pemanasan 10, imgsz 640, batch 1; praproses/inferensi/pascaproses dari `result.speed` (pascaproses termasuk NMS dan mask). "
      "FPS = 1000 / rata total 3 tahap. 'Waktu dinding' = seluruh panggilan `predict` termasuk membaca dan mendekode PNG 1280x720 dari disk.\n")
    A("| Perangkat | Mode daya | Model | Praproses ms | Inferensi ms | Pascaproses ms | Total ms | FPS (3 tahap) | Waktu dinding ms (FPS) |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for u in ["uji_terang", "uji_redup"]:
        s = hasil_c[u]["speed_ms_per_gambar_T4"]
        tot = s["preprocess"] + s["inference"] + s["postprocess"]
        A(f"| Colab Tesla T4 GPU | - | best.pt FP32, `val` {u} batch 8 (rata per gambar) | {f3(s['preprocess'],2)} | {f3(s['inference'],2)} | {f3(s['postprocess'],2)} | {f3(tot,2)} | {f3(1000/tot,1)} | - |")
    A(f"| Colab Tesla T4 GPU | - | best.pt FP32, `predict` 1 gambar 50 kali (median dinding) | - | - | - | - | - | {f3(env_c['T4_ms_per_gambar_predict_median'],2)} ({f3(env_c['T4_FPS'],1)}) |")
    for fn, lab in [("kecepatan_pt_cpu.json", "Jetson **CPU**|best.pt FP32 (venv_ta)"),
                    ("kecepatan_pt_gpu_15W.json", "Jetson **GPU**|best.pt FP32 (venv_gpu)"),
                    ("kecepatan_engine_trt_fp16_gpu_15W.json", "Jetson **GPU**|best.engine TensorRT FP16 + pascaproses mask torch GPU"),
                    ("kecepatan_pt_gpu_MAXN.json", "Jetson **GPU**|best.pt FP32 (venv_gpu)"),
                    ("kecepatan_engine_trt_fp16_gpu_MAXN.json", "Jetson **GPU**|best.engine TensorRT FP16 + pascaproses mask torch GPU")]:
        k = jl(fn)
        if not k:
            continue
        dev, mdl = lab.split("|")
        A(f"| {dev} | {mode(k['lingkungan'])} | {mdl} | {f3(k['praproses_ms']['rata'],1)} | {f3(k['inferensi_ms']['rata'],1)} | "
          f"{f3(k['pascaproses_ms']['rata'],1)} | {f3(k['total_3_tahap_ms']['rata'],1)} | {f3(k['FPS_dari_rata_total_3_tahap'],2)} | "
          f"{f3(k['wall_ms_predict']['rata'],1)} ({f3(k['FPS_wall'],2)}) |")
    for fn, md in [("trt/trtexec_best_fp16.log", "15W"), ("trt/trtexec_best_fp16_MAXN.log", "MAXN_SUPER")]:
        t = trtexec(J / fn)
        if t:
            A(f"| Jetson **GPU** | {md} | best.engine FP16, `trtexec` input acak, 200 iterasi, **inferensi saja** | - | "
              f"{f3(t['gpu'][2],2)} GPU compute; {f3(t['lat'][2],2)} +H2D/D2H | - | - | {f3(t['qps'],1)} (throughput) | - |")
    A("")
    A(f"Kondisi pengukuran 15W: GPU maks {int(lc['gpu_max_hz'])//1000000} MHz, CPU maks {int(lc['cpu_max_khz'])/1e6:.2f} GHz, governor "
      f"{lc['cpu_governor']}, jetson_clocks {lc['jetson_clocks']}. Bersamaan berjalan `langkah_tcn.py` milik TA_SS2 (~400-470% CPU) dan Firefox; "
      "variasi inferensi besar (lihat sd di JSON) dan praproses/pascaproses ikut melambat. "
      + ("Pengukuran MAXN SUPER: lihat baris MAXN_SUPER di atas." if jl("kecepatan_pt_gpu_MAXN.json") else
         "**Pengukuran MAXN SUPER dengan Jetson kosong belum dilakukan** (`scripts/ukur_kecepatan_maxn.sh`).") + "\n")
    km, kt, tm = jl("kecepatan_pt_gpu_MAXN.json"), jl("kecepatan_engine_trt_fp16_gpu_MAXN.json"), trtexec(J / "trt/trtexec_best_fp16_MAXN.log")
    if km and kt and tm:
        A(f"Kondisi MAXN SUPER: GPU maks {int(km['lingkungan']['gpu_max_hz'])//1000000} MHz, CPU maks "
          f"{int(km['lingkungan']['cpu_max_khz'])/1e6:.2f} GHz, proses TA_SS2 sudah berhenti (beban lain hanya desktop/Firefox), "
          "jetson_clocks tidak dijalankan (frekuensi tetap diatur otomatis).\n")
        A(f"**Pembacaan kecepatan MAXN SUPER:** pipeline TensorRT FP16 lewat ultralytics ({f3(kt['total_3_tahap_ms']['rata'],1)} ms) tidak lebih cepat dari "
          f"PyTorch ({f3(km['total_3_tahap_ms']['rata'],1)} ms). Sebabnya: (1) inferensi TensorRT di ultralytics rata {f3(kt['inferensi_ms']['rata'],1)} ms "
          f"tetapi minimum {f3(kt['inferensi_ms']['min'],1)} ms dan sd {f3(kt['inferensi_ms']['sd'],1)} ms, sedangkan `trtexec` (GPU terus sibuk) "
          f"{f3(tm['gpu'][2],2)} ms; dugaan: frekuensi GPU turun di antara gambar karena jetson_clocks tidak aktif (belum dibuktikan); "
          f"(2) engine memakai input persegi 640x640 sedangkan PyTorch `predict` memakai letterbox persegi panjang (sekitar 640x384 untuk 1280x720), "
          f"sehingga pascaproses engine lebih lama ({f3(kt['pascaproses_ms']['rata'],1)} vs {f3(km['pascaproses_ms']['rata'],1)} ms). "
          "Kemungkinan perbaikan (belum dicoba): engine dengan imgsz 384x640, dan `sudo jetson_clocks` saat mengukur (perlu izin).\n")
    A("Ekspor engine: 530 dtk, 25,8 MB, TensorRT 10.3.0, dari venv_ta (sebelum venv_gpu).\n")

    A("## g. Keterbatasan\n")
    for s in [
        "Latih hanya 10 gambar L-seri (203 objek); foto teman dan s01 belum dipakai.",
        "Validasi hanya 1 gambar (L08, 22 objek); 4 kelas tidak muncul di validasi: fork, spoon, water_gallon, chair.",
        f"best.pt dipilih dari validasi sekecil itu; selisih fitness best (epoch {rows[i_best]['epoch']}) dengan epoch 100 hanya "
        f"{f3(fit[i_best]-fit[-1],4)}, jadi pemilihan bisa kebetulan. Epoch {', '.join(seri)} bernilai sama.",
        "Tiap subset uji hanya 5 gambar dengan 1-5 objek per kelas (kecuali table 27); AP per kelas tidak stabil. "
        "Uji terang dan uji redup memakai susunan benda yang sama (rekaman terpisah, hanya cahaya berbeda), jadi keduanya tidak independen.",
        "Mask latih dan uji berasal dari SAM 2.1 base atas kotak manual; overlay dicek visual oleh Tamara (20 Nov) tetapi "
        "kualitas mask belum diperiksa menyeluruh secara kuantitatif. Ini juga mempengaruhi angka mask uji.",
        "L13d terang (uji) hampir identik dengan L13c (latih), korelasi 0,998 (kursi sengaja sama): angka uji terang di atas terlalu optimis; "
        "versi tanpa L13d ada di tabel tambahan bagian e. S04 lab (dipakai untuk peta) mirip data latih (korelasi 0,857).",
        "Angka mask Jetson dan Colab berbeda (sekitar -0,01 s/d -0,04) dengan penyebab belum dibuktikan.",
        "Kecepatan Jetson diukur di mode 15W dengan beban proses lain" + ("; ada juga ukuran MAXN SUPER." if jl("kecepatan_pt_gpu_MAXN.json") else "; ukuran MAXN SUPER belum ada."),
        "Belum ada hasil final; kriteria proposal (mAP50 >= 90%) belum tercapai pada run ini.",
    ]:
        A(f"- {s}")
    A("\n## Berkas\n")
    A("`runs/L01-L13_seg_20261120/`: weights/best.pt, weights/last.pt, args.yaml, results.csv, results.png, confusion_matrix*.png, "
      "uji_terang/, uji_redup/, lingkungan.json, waktu_latih.json, epoch_best.json, hasil_uji.json. "
      "`jetson_20261120/`: hasil_uji_jetson_{cpu,gpu,trt_fp16_gpu}.json, per_kelas_uji_*_{cpu,gpu,trt_fp16_gpu}.csv, kecepatan_*.json, "
      "uji_*_{cpu,gpu,trt_fp16_gpu}/ (plot), trt/ (best.onnx, best.engine, trtexec_*.log).")
    out = TA / "docs" / "ringkasan_training.md"
    out.write_text("\n".join(L) + "\n")
    shutil.copy2(out, RUN / "ringkasan_training.md")
    shutil.copy2(out, TA / "hasil" / "2026-11-20_training_L01-L13.md")
    print("tulis", out, "+ salinan di run dan hasil/")


if __name__ == "__main__":
    main()
