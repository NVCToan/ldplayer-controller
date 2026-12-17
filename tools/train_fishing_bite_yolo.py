"""
Pipeline huấn luyện YOLOv8n nhận diện dấu chấm than '!' cá cắn câu Play Together VNG
và xuất ra `models/fishing_bite.onnx` (opset=12, 640x640, tương thích 100% OpenCV cv2.dnn).
"""
from __future__ import annotations

import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, "fishing_dataset", ".yolo_cfg"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "fishing_dataset", ".mpl_cfg"))

import torch
from ultralytics import YOLO

DATA_YAML = os.path.join(ROOT, "fishing_dataset", "yolo_bite_v1", "data.yaml")
OUT_ONNX = os.path.join(ROOT, "models", "fishing_bite.onnx")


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
            if free_gb >= 3.2:
                return 0
            print("GPU free VRAM < 3.2 GB — switching to multi-core CPU.", flush=True)
            return "cpu"
        except Exception:
            return 0
    return "cpu"


def main() -> None:
    if not os.path.isfile(DATA_YAML):
        raise FileNotFoundError(f"Chưa có {DATA_YAML} — hãy chạy tools/prepare_fishing_bite_dataset.py trước.")

    device = _select_device()
    if device == "cpu":
        cores = os.cpu_count() or 6
        torch.set_num_threads(max(6, min(10, cores - 2)))
    print(f"=== Training YOLOv8n Fishing Bite ('!') on device={device} (threads={torch.get_num_threads()}) ===", flush=True)

    os.makedirs(os.path.dirname(OUT_ONNX), exist_ok=True)
    base_weights = os.path.join(ROOT, "yolov8n.pt")
    if not os.path.isfile(base_weights):
        base_weights = "yolov8n.pt"

    run_name = "bite_v1"
    run_weights_dir = os.path.join(ROOT, "fishing_dataset", "runs", run_name, "weights")
    for stale_pt in ("best.pt", "last.pt"):
        stale_path = os.path.join(run_weights_dir, stale_pt)
        if os.path.isfile(stale_path):
            try:
                os.remove(stale_path)
            except OSError:
                pass

    model = YOLO(base_weights)
    model.train(
        data=DATA_YAML,
        epochs=28,
        imgsz=640,
        batch=16 if device == "cpu" else 8,
        optimizer="AdamW",
        warmup_epochs=2.0,
        cache="ram",
        amp=False,
        device=device,
        workers=0,
        patience=10,
        lr0=0.0015,
        lrf=0.05,
        plots=False,
        # Tăng cường màu sắc/độ sáng mạnh để bắt dấu '!' xuyên mọi loại cần câu, skin, ngày/đêm, map
        hsv_h=0.12,
        hsv_s=0.70,
        hsv_v=0.55,
        fliplr=0.5,
        flipud=0.0,
        scale=0.35,
        translate=0.10,
        mosaic=0.45,
        close_mosaic=6,
        project=os.path.join(ROOT, "fishing_dataset", "runs"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

    best_pt = os.path.join(run_weights_dir, "best.pt")
    print(f"Best weights: {best_pt}", flush=True)
    best_model = YOLO(best_pt)
    metrics = best_model.val(data=DATA_YAML, imgsz=640, device=device, workers=0, plots=False)
    print(
        f"VAL METRICS ({run_name}): mAP50={metrics.box.map50:.4f}, mAP50-95={metrics.box.map:.4f}, "
        f"P={metrics.box.mp:.4f}, R={metrics.box.mr:.4f}",
        flush=True,
    )

    if metrics.box.map50 < 0.65:
        raise RuntimeError(f"Refusing to export low-quality model (mAP50={metrics.box.map50:.4f} < 0.65)")

    # Xuất ONNX opset=12 (tương thích 100% OpenCV cv2.dnn.readNetFromONNX!)
    exported = best_model.export(format="onnx", imgsz=640, opset=12, dynamic=False, simplify=False)
    shutil.copy2(str(exported), OUT_ONNX)
    size_mb = os.path.getsize(OUT_ONNX) / (1024 * 1024)
    print(f"EXPORTED SUCCESSFULLY: {OUT_ONNX} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
