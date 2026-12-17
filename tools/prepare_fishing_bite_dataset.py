"""
Chuẩn hóa & gộp các bộ dataset Roboflow YOLOv8 trong `fishing_dataset/*.zip` thành
một bộ dataset sạch duy nhất `fishing_dataset/yolo_bite_v1/` cho model AI bắt dấu chấm than '!'
(`models/fishing_bite.onnx`).

Đặc điểm:
- Tự đọc `data.yaml` trong từng file `.zip` để ánh xạ mọi tên lớp dấu '!'
  (`exclamation-mark`, `exclamation`, `chamthan`, `bite`, `bite_mark`) về chung class `0: exclamation_mark`.
- Tự loại bỏ ảnh trùng lặp (MD5 exact dedup) giữa các nguồn để chống rò rỉ dữ liệu train/val;
  nếu 2 bản trùng có 1 bản được gắn nhãn '!' thì ưu tiên giữ bản có nhãn.
- Giữ lại các ảnh không có dấu '!' làm mẫu âm (Hard Negatives: mặt nước trống, popup sửa cần,
  thẻ bắt cá...) giúp model chống giật nhầm gần như tuyệt đối.
- Chia Stratified 85% train / 15% val theo nguồn & trạng thái (positive/negative).
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT, "fishing_dataset")
OUT_DIR = os.path.join(DATASET_DIR, "yolo_bite_v1")

BITE_CLASS_KEYWORDS = (
    "exclamation",
    "chamthan",
    "cham_than",
    "bite",
)


@dataclass
class SampleRecord:
    md5: str
    source: str
    ext: str
    img_bytes: bytes
    boxes: List[Tuple[float, float, float, float]]


def _parse_names_from_yaml(yaml_text: str) -> List[str]:
    """Parse `names: [...]` hoặc dict `names:\n  0: ...` trong data.yaml mà không cần PyYAML."""
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", yaml_text, flags=re.DOTALL)
    if m:
        raw_items = m.group(1).split(",")
        return [it.strip().strip("'\"") for it in raw_items if it.strip()]
    # Fallback dạng YAML list/mapping nhiều dòng
    names: List[str] = []
    in_names = False
    for line in yaml_text.splitlines():
        if re.match(r"^\s*names\s*:\s*$", line):
            in_names = True
            continue
        if in_names:
            if not line.strip() or (not line.startswith(" ") and not line.startswith("\t") and not line.startswith("-")):
                break
            m_kv = re.match(r"^\s*(?:-\s*|\d+\s*:\s*)(.+?)\s*$", line)
            if m_kv:
                names.append(m_kv.group(1).strip().strip("'\""))
    return names


def _find_bite_class_ids(class_names: Sequence[str]) -> set[int]:
    ids: set[int] = set()
    for idx, name in enumerate(class_names):
        low = name.strip().lower().replace("-", "_")
        if any(kw in low for kw in BITE_CLASS_KEYWORDS):
            ids.add(idx)
    return ids


def _parse_yolo_boxes(label_text: str, target_ids: set[int]) -> List[Tuple[float, float, float, float]]:
    boxes: List[Tuple[float, float, float, float]] = []
    for raw_line in label_text.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
        except ValueError:
            continue
        if cid not in target_ids:
            continue
        if len(parts) == 5:
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        else:
            # Nếu lỡ là polygon (segmentation), quy về bounding box ngoài cùng
            coords = [float(v) for v in parts[1:]]
            xs = coords[0::2]
            ys = coords[1::2]
            if not xs or not ys:
                continue
            x1, x2 = max(0.0, min(1.0, min(xs))), max(0.0, min(1.0, max(xs)))
            y1, y2 = max(0.0, min(1.0, min(ys))), max(0.0, min(1.0, max(ys)))
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = x2 - x1, y2 - y1
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        bw = max(0.002, min(1.0, bw))
        bh = max(0.002, min(1.0, bh))
        boxes.append((cx, cy, bw, bh))
    return boxes


def _collect_zip_samples(zip_path: str) -> List[SampleRecord]:
    source_name = re.sub(r"[^a-zA-Z0-9]+", "_", os.path.basename(zip_path).split(".")[0]).strip("_").lower()
    records: List[SampleRecord] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()
        yaml_candidates = [n for n in all_names if os.path.basename(n) == "data.yaml"]
        if not yaml_candidates:
            print(f"[WARN] Bỏ qua {os.path.basename(zip_path)}: không có data.yaml")
            return []
        class_names = _parse_names_from_yaml(zf.read(yaml_candidates[0]).decode("utf-8", errors="ignore"))
        bite_ids = _find_bite_class_ids(class_names)
        if not bite_ids:
            print(f"[WARN] Bỏ qua {os.path.basename(zip_path)}: không tìm thấy lớp dấu '!' trong {class_names}")
            return []

        matched_names = [class_names[i] for i in sorted(bite_ids)]
        print(f"[+] Nguồn '{source_name}' ({os.path.basename(zip_path)}): map {matched_names} -> class 0 (exclamation_mark)")

        label_map: Dict[str, str] = {}
        for n in all_names:
            if n.lower().endswith(".txt") and "/labels/" in f"/{n.replace(chr(92), '/')}":
                stem = os.path.splitext(os.path.basename(n))[0]
                split_dir = os.path.dirname(os.path.dirname(n.replace("\\", "/")))
                label_map[f"{split_dir}/{stem}"] = n

        for n in all_names:
            norm = n.replace("\\", "/")
            if not norm.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            if "/images/" not in f"/{norm}":
                continue
            img_bytes = zf.read(n)
            if not img_bytes:
                continue
            stem = os.path.splitext(os.path.basename(norm))[0]
            split_dir = os.path.dirname(os.path.dirname(norm))
            lbl_entry = label_map.get(f"{split_dir}/{stem}")
            boxes: List[Tuple[float, float, float, float]] = []
            if lbl_entry is not None:
                lbl_txt = zf.read(lbl_entry).decode("utf-8", errors="ignore")
                boxes = _parse_yolo_boxes(lbl_txt, bite_ids)
            md5 = hashlib.md5(img_bytes).hexdigest()
            ext = os.path.splitext(norm)[1].lower()
            if ext == ".jpeg":
                ext = ".jpg"
            records.append(SampleRecord(md5=md5, source=source_name, ext=ext, img_bytes=img_bytes, boxes=boxes))
    return records


def main(val_ratio: float = 0.15, seed: int = 42) -> None:
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(f"Không tìm thấy thư mục {DATASET_DIR}")

    zip_files = sorted(
        os.path.join(DATASET_DIR, f)
        for f in os.listdir(DATASET_DIR)
        if f.lower().endswith(".zip")
    )
    if not zip_files:
        raise FileNotFoundError(f"Không có file .zip nào trong {DATASET_DIR}")

    dedup: Dict[str, SampleRecord] = {}
    total_raw = 0
    for zp in zip_files:
        recs = _collect_zip_samples(zp)
        total_raw += len(recs)
        for rec in recs:
            prev = dedup.get(rec.md5)
            if prev is None:
                dedup[rec.md5] = rec
            elif len(rec.boxes) > len(prev.boxes):
                # Ưu tiên giữ bản có nhãn đầy đủ hơn nếu trùng ảnh giữa 2 bộ
                dedup[rec.md5] = rec

    unique_recs = list(dedup.values())
    pos_total = sum(1 for r in unique_recs if r.boxes)
    neg_total = len(unique_recs) - pos_total
    print(
        f"[+] Tổng ảnh thô: {total_raw} -> Sau lọc trùng MD5: {len(unique_recs)} ảnh "
        f"({pos_total} positive có '!', {neg_total} negative chống giật nhầm)."
    )

    # Stratified split theo (source, is_positive)
    buckets: Dict[Tuple[str, bool], List[SampleRecord]] = {}
    for rec in unique_recs:
        buckets.setdefault((rec.source, bool(rec.boxes)), []).append(rec)

    rng = random.Random(seed)
    train_recs: List[SampleRecord] = []
    val_recs: List[SampleRecord] = []
    for key in sorted(buckets.keys()):
        items = buckets[key]
        items.sort(key=lambda r: r.md5)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) >= 4 else 0
        val_recs.extend(items[:n_val])
        train_recs.extend(items[n_val:])

    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for split_name, recs in (("train", train_recs), ("val", val_recs)):
        img_dir = os.path.join(OUT_DIR, split_name, "images")
        lbl_dir = os.path.join(OUT_DIR, split_name, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for idx, rec in enumerate(recs):
            stem = f"{rec.source}_{idx:04d}_{rec.md5[:8]}"
            with open(os.path.join(img_dir, f"{stem}{rec.ext}"), "wb") as fi:
                fi.write(rec.img_bytes)
            lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (cx, cy, bw, bh) in rec.boxes]
            with open(os.path.join(lbl_dir, f"{stem}.txt"), "w", encoding="utf-8", newline="\n") as fl:
                fl.write("\n".join(lines) + ("\n" if lines else ""))

    data_yaml = os.path.join(OUT_DIR, "data.yaml")
    yaml_content = (
        f"path: {OUT_DIR.replace(chr(92), '/')}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: exclamation_mark\n"
    )
    with open(data_yaml, "w", encoding="utf-8", newline="\n") as fy:
        fy.write(yaml_content)

    tr_pos = sum(1 for r in train_recs if r.boxes)
    va_pos = sum(1 for r in val_recs if r.boxes)
    print(f"[+] Train: {len(train_recs)} ảnh ({tr_pos} pos / {len(train_recs) - tr_pos} neg)")
    print(f"[+] Val  : {len(val_recs)} ảnh ({va_pos} pos / {len(val_recs) - va_pos} neg)")
    print(f"[+] Đã xuất dataset sạch tại: {data_yaml}")


if __name__ == "__main__":
    main()
