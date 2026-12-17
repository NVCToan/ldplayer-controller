"""
Pipeline huấn luyện YOLOv8n nhận diện cục đá Play Together VNG và xuất ra models/mining_rock.onnx
tương thích 100% với OpenCV cv2.dnn.readNetFromONNX (opset=12, simplify=False).
"""
from __future__ import annotations

import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, "mining_dataset", ".yolo_cfg"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "mining_dataset", ".mpl_cfg"))

import torch
from ultralytics import YOLO

DATA_YAML_V6 = os.path.join(ROOT, "mining_dataset", "yolo_split_v6", "data.yaml")
DATA_YAML_V5 = os.path.join(ROOT, "mining_dataset", "yolo_split_v5", "data.yaml")
DATA_YAML_V4 = os.path.join(ROOT, "mining_dataset", "yolo_split_v4", "data.yaml")
if os.path.isfile(DATA_YAML_V6):
    DATA_YAML = DATA_YAML_V6
elif os.path.isfile(DATA_YAML_V5):
    DATA_YAML = DATA_YAML_V5
elif os.path.isfile(DATA_YAML_V4):
    DATA_YAML = DATA_YAML_V4
else:
    DATA_YAML = os.path.join(ROOT, "mining_dataset", "yolo_split", "data.yaml")
OUT_ONNX = os.path.join(ROOT, "models", "mining_rock.onnx")


def _select_device() -> str | int:
    force_dev = os.environ.get("TRAIN_DEVICE", "").strip().lower()
    if force_dev == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            free_gb = free_bytes / (1024 ** 3)
            total_gb = total_bytes / (1024 ** 3)
            print(f"GPU: {torch.cuda.get_device_name(0)} (free VRAM {free_gb:.2f}/{total_gb:.2f} GB)", flush=True)
            # GPU 4GB (như GTX 1650) khi chia sẻ VRAM với Windows DWM/LDPlayer rất dễ tràn sang Shared RAM chậm hơn CPU 4-8x
            if free_gb >= 3.5:
                return 0
            print("GPU free VRAM < 3.5 GB — switching to multi-core CPU to avoid Shared RAM thrashing.", flush=True)
            return "cpu"
        except Exception:
            return 0
    return "cpu"


def main() -> None:
    device = _select_device()
    if device == "cpu":
        cores = os.cpu_count() or 6
        torch.set_num_threads(max(6, min(10, cores - 2)))
    print(f"=== Training YOLOv8n on device={device} (threads={torch.get_num_threads()}) ===", flush=True)

    os.makedirs(os.path.dirname(OUT_ONNX), exist_ok=True)
    # Warm-start từ backbone rock_v5 (hoặc v4/v3/v2/v1) đã học sẵn đặc trưng đá Play Together
    v5_best = os.path.join(ROOT, "mining_dataset", "runs", "rock_v5", "weights", "best.pt")
    v4_best = os.path.join(ROOT, "mining_dataset", "runs", "rock_v4", "weights", "best.pt")
    v3_best = os.path.join(ROOT, "mining_dataset", "runs", "rock_v3", "weights", "best.pt")
    v2_best = os.path.join(ROOT, "mining_dataset", "runs", "rock_v2", "weights", "best.pt")
    v1_best = os.path.join(ROOT, "mining_dataset", "runs", "rock_v1", "weights", "best.pt")
    if os.path.isfile(DATA_YAML_V6) and os.path.isfile(v5_best):
        base_weights = v5_best
        run_name = "rock_v6"
    elif os.path.isfile(v4_best):
        base_weights = v4_best
        run_name = "rock_v5"
    elif os.path.isfile(v3_best):
        base_weights = v3_best
        run_name = "rock_v5"
    elif os.path.isfile(v2_best):
        base_weights = v2_best
        run_name = "rock_v5"
    elif os.path.isfile(v1_best):
        base_weights = v1_best
        run_name = "rock_v5"
    else:
        base_weights = "yolov8n.pt"
        run_name = "rock_v5"
    print(f"Data YAML: {DATA_YAML}", flush=True)
    print(f"Base weights: {base_weights}", flush=True)
    # Xóa checkpoint cũ trong thư mục run để tránh exist_ok=True giữ lại file hỏng từ lần chạy trước
    run_weights_dir = os.path.join(ROOT, "mining_dataset", "runs", run_name, "weights")
    for stale_pt in ("best.pt", "last.pt"):
        stale_path = os.path.join(run_weights_dir, stale_pt)
        if os.path.isfile(stale_path):
            try:
                os.remove(stale_path)
            except OSError:
                pass

    model = YOLO(base_weights)
    epochs_val = int(os.environ.get("TRAIN_EPOCHS", "4" if run_name == "rock_v6" else "6"))
    results = model.train(
        data=DATA_YAML,
        epochs=epochs_val,
        imgsz=640,
        batch=16 if device == "cpu" else 8,
        freeze=10,
        optimizer="AdamW",
        warmup_epochs=0.5 if run_name == "rock_v6" else 1.0,
        cache="ram",
        amp=False,
        device=device,
        workers=0,
        patience=5,
        lr0=0.0004,
        lrf=0.05,
        plots=False,
        # Augmentation màu sắc/ánh sáng mạnh (xuyên ngày-đêm-mưa-tuyết-sau cổng hồng-Zombie + Pet)
        hsv_h=0.04,
        hsv_s=0.65,
        hsv_v=0.55,
        fliplr=0.5,
        flipud=0.0,
        scale=0.22,
        translate=0.06,
        mosaic=0.25,
        close_mosaic=1 if run_name == "rock_v6" else 2,
        project=os.path.join(ROOT, "mining_dataset", "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

    best_pt = os.path.join(ROOT, "mining_dataset", "runs", run_name, "weights", "best.pt")
    print(f"Best weights: {best_pt}", flush=True)
    best_model = YOLO(best_pt)
    metrics = best_model.val(data=DATA_YAML, imgsz=640, device=device, workers=0, plots=False)
    print(
        f"VAL METRICS ({run_name}): mAP50={metrics.box.map50:.4f}, mAP50-95={metrics.box.map:.4f}, "
        f"P={metrics.box.mp:.4f}, R={metrics.box.mr:.4f}",
        flush=True,
    )
    for i, name in metrics.names.items():
        p, r, ap50, ap = metrics.box.class_result(i)
        print(f"  class {i} ({name}): P={p:.4f}, R={r:.4f}, mAP50={ap50:.4f}, mAP50-95={ap:.4f}", flush=True)

    if metrics.box.map50 < 0.50:
        raise RuntimeError(f"Refusing to export degraded model (mAP50={metrics.box.map50:.4f} < 0.50)")

    # Backup bản model cũ vào runs/rock_v5/weights (hoặc rock_v4) trước khi ghi đè models/mining_rock.onnx
    prev_run = "rock_v5" if run_name == "rock_v6" else "rock_v4"
    prev_onnx_backup = os.path.join(ROOT, "mining_dataset", "runs", prev_run, "weights", f"mining_{prev_run}.onnx")
    if os.path.isfile(OUT_ONNX) and not os.path.isfile(prev_onnx_backup):
        os.makedirs(os.path.dirname(prev_onnx_backup), exist_ok=True)
        shutil.copy2(OUT_ONNX, prev_onnx_backup)

    # Xuất ONNX opset=12 (tương thích hoàn hảo với cv2.dnn.readNetFromONNX!)
    exported = best_model.export(format="onnx", imgsz=640, opset=12, dynamic=False, simplify=False)
    shutil.copy2(str(exported), OUT_ONNX)
    size_mb = os.path.getsize(OUT_ONNX) / (1024 * 1024)
    print(f"EXPORTED SUCCESSFULLY: {OUT_ONNX} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
