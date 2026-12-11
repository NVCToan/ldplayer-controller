"""
Bộ tự thu thập mẫu khó (Active Learning / Hard-Example Collector) cho Chức năng B — Đập đá.

Tư duy thiết kế chuẩn ML Flywheel:
- Không tự sửa trọng số ONNX trực tiếp lúc đang chạy (tránh model collapse / tự đầu độc nhãn).
- Thay vào đó, trong lúc đi đập đá thực tế, tự động lưu lại đúng 3 nhóm khung hình giá trị nhất
  vào `mining_dataset/hard_examples/` (kèm file nhãn gợi ý `.txt` định dạng YOLO để mở trực tiếp
  bằng `python tools/label_mining.py --dir hard_examples` duyệt nhanh và train tiếp rock_v4/v5):
  1. `low_conf_mined`: Đã đập vỡ & bấm 'Bảo quản' thành công (100% ĐÁ THẬT được game xác nhận!),
     nhưng lúc khóa/xác nhận ban đầu AI chỉ tự tin thấp (`conf < 0.72`) -> tự xuất sẵn bbox gợi ý!
  2. `pet_occluded`: Đá bị pet đi theo che khuất (chớp tắt mất dấu vùng nhân vật rồi tìm lại/đập vỡ,
     bị pet che mất dấu trước khi đập, hoặc tín hiệu AI yếu ở vùng thân nhân vật/pet).
  3. `zombie_fence` & `zombie_mined`: Đá tại khu Nhà ma Zombie Virus — bị hàng rào che khuất
     (lấp ló conf 0.22..0.45, kẹt hàng rào không tới được, mất dấu sau hàng rào) hoặc đập vỡ thành công
     tại khu Zombie (có sẵn box chuẩn 100%!).
  4. `fake_rock_fp`: Đập hụt liên tiếp bị skip đá giả -> xuất file nhãn rỗng (Hard Negative)
     để dạy model lần sau không nhận nhầm vật trang trí đó!
  5. `approach_lost`: Đang bám cục đá giữa đường thì bị mất dấu -> ghi lại góc camera/ánh sáng
     mà mắt AI còn yếu để bổ sung nhãn.

An toàn vận hành:
- Siêu nhẹ (~1-2ms/lần lưu, có cooldown theo từng category + chống lưu ảnh trùng lặp).
- Tự xoay vòng cân bằng theo category (fair pruning) giữ tối đa `max_samples` (mặc định 400 ảnh,
  ~16-20 MB) -> ảnh khu Obby KHÔNG BAO GIỜ xóa trôi ảnh hiếm của `pet_occluded` / `zombie_fence`!
- Mọi lỗi IO đều được bắt gọn, tuyệt đối không làm gián đoạn luồng Đập đá.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

MAX_HARD_EXAMPLES = 400
DEFAULT_COOLDOWN_SEC = 8.0


def _default_hard_dir() -> str:
    if getattr(sys, "frozen", False):
        root = os.path.dirname(os.path.abspath(sys.executable))
    else:
        root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, "mining_dataset", "hard_examples")


class HardExampleCollector:
    """Bộ gom mẫu khó tự động (thread-safe, tự xoay vòng, chống trùng lặp)."""

    def __init__(
        self,
        base_dir: Optional[str] = None,
        *,
        max_samples: int = MAX_HARD_EXAMPLES,
        cooldown_sec: float = DEFAULT_COOLDOWN_SEC,
        jpeg_quality: int = 88,
    ) -> None:
        self.base_dir = base_dir or _default_hard_dir()
        self.images_dir = os.path.join(self.base_dir, "images")
        self.labels_dir = os.path.join(self.base_dir, "labels")
        self.manifest_path = os.path.join(self.base_dir, "manifest.jsonl")
        self.max_samples = max(10, int(max_samples))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.jpeg_quality = max(60, min(95, int(jpeg_quality)))
        self._lock = threading.Lock()
        self._last_saved_ts: Dict[str, float] = {}
        self._last_thumb: Dict[str, np.ndarray] = {}
        self.saved_count: int = 0

    @staticmethod
    def _extract_category_from_filename(fname: str) -> str:
        """Tách tên category từ `he_<category>_YYYYMMDD_HHMMSS_mmm.jpg` để xoay vòng công bằng."""
        stem = os.path.splitext(fname)[0]
        if not stem.startswith("he_"):
            return "other"
        parts = stem[3:].split("_")
        # 3 phần cuối là YYYYMMDD, HHMMSS, mmm
        if len(parts) >= 4 and len(parts[-3]) == 8 and parts[-3].isdigit():
            return "_".join(parts[:-3])
        return parts[0] if parts else "other"

    def _prune_old_samples(self) -> None:
        if not os.path.isdir(self.images_dir):
            return
        files = sorted(
            f for f in os.listdir(self.images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        excess = len(files) - self.max_samples
        if excess <= 0:
            return

        # Cân bằng theo từng category: mỗi lần xóa ảnh cũ nhất thuộc category đang chiếm nhiều ảnh nhất
        # -> ảnh khu Obby đông hơn sẽ không bao giờ đẩy trôi ảnh hiếm của `pet_occluded` / `zombie_fence`!
        groups: Dict[str, List[str]] = {}
        for fname in files:
            cat = self._extract_category_from_filename(fname)
            groups.setdefault(cat, []).append(fname)

        to_remove: List[str] = []
        for _ in range(excess):
            largest_cat = max(groups.keys(), key=lambda k: len(groups[k]))
            if not groups[largest_cat]:
                break
            to_remove.append(groups[largest_cat].pop(0))

        for fname in to_remove:
            stem = os.path.splitext(fname)[0]
            try:
                os.remove(os.path.join(self.images_dir, fname))
            except OSError:
                pass
            try:
                lbl_p = os.path.join(self.labels_dir, f"{stem}.txt")
                if os.path.isfile(lbl_p):
                    os.remove(lbl_p)
            except OSError:
                pass

    def category_counts(self) -> Dict[str, int]:
        """Đếm số ảnh hiện có theo từng category trong hard_examples/images."""
        counts: Dict[str, int] = {}
        if not os.path.isdir(self.images_dir):
            return counts
        try:
            for fname in os.listdir(self.images_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    cat = self._extract_category_from_filename(fname)
                    counts[cat] = counts.get(cat, 0) + 1
        except OSError:
            pass
        return counts

    def record(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        category: str,
        serial: str = "",
        zone: str = "",
        boxes: Optional[List[Tuple[int, int, int, int, int]]] = None,
        score: float = 0.0,
        note: str = "",
        cooldown_override: Optional[float] = None,
    ) -> Optional[str]:
        """
        Lưu 1 mẫu khó kèm nhãn gợi ý YOLO.
        `boxes`: danh sách `(cls_id, cx, cy, bw, bh)` theo tọa độ pixel ảnh `frame_bgr`
                 (cls_id: 0=rock_far, 1=rock_hit). Truyền `None` hoặc `[]` để xuất file nhãn rỗng.
        Trả về tên file ảnh đã lưu hoặc None nếu bị bỏ qua do cooldown / trùng lặp / lỗi.
        """
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        if h < 120 or w < 200:
            return None

        cat = (category or "sample").strip().lower()
        now_mono = time.monotonic()
        eff_cd = self.cooldown_sec if cooldown_override is None else max(0.0, float(cooldown_override))
        thumb = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)

        with self._lock:
            last_ts = self._last_saved_ts.get(cat, 0.0)
            if eff_cd > 0 and last_ts > 0 and (now_mono - last_ts) < eff_cd:
                return None

            prev_thumb = self._last_thumb.get(cat)
            if prev_thumb is not None:
                diff = float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
                if diff < 3.5:
                    return None

            try:
                os.makedirs(self.images_dir, exist_ok=True)
                os.makedirs(self.labels_dir, exist_ok=True)
                ts_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                stem = f"he_{cat}_{ts_str}"
                img_name = f"{stem}.jpg"
                img_path = os.path.join(self.images_dir, img_name)
                lbl_path = os.path.join(self.labels_dir, f"{stem}.txt")

                out_img = frame_bgr
                if (w, h) != (960, 540):
                    out_img = cv2.resize(frame_bgr, (960, 540), interpolation=cv2.INTER_AREA)
                    sx = 960.0 / float(w)
                    sy = 540.0 / float(h)
                else:
                    sx = sy = 1.0

                ok = cv2.imwrite(img_path, out_img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if not ok:
                    return None

                with open(lbl_path, "w", encoding="utf-8") as f:
                    for b in (boxes or []):
                        cls_id, bx, by, bw, bh = b
                        cid = 1 if int(cls_id) == 1 else 0
                        ncx = max(0.0, min(1.0, (float(bx) * sx) / 960.0))
                        ncy = max(0.0, min(1.0, (float(by) * sy) / 540.0))
                        nbw = max(0.005, min(1.0, (float(bw) * sx) / 960.0))
                        nbh = max(0.005, min(1.0, (float(bh) * sy) / 540.0))
                        f.write(f"{cid} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}\n")

                entry = {
                    "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "image": img_name,
                    "category": cat,
                    "serial": serial,
                    "zone": zone,
                    "score": round(float(score), 3),
                    "boxes_count": len(boxes or []),
                    "note": note,
                }
                with open(self.manifest_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(entry, ensure_ascii=False) + "\n")

                self._last_saved_ts[cat] = now_mono
                self._last_thumb[cat] = thumb
                self.saved_count += 1
                self._prune_old_samples()
                return img_name
            except Exception:
                return None

    def count_saved(self) -> int:
        if not os.path.isdir(self.images_dir):
            return 0
        try:
            return sum(
                1 for f in os.listdir(self.images_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
        except OSError:
            return 0


_SHARED_COLLECTOR_LOCK = threading.Lock()
_SHARED_COLLECTOR: Optional[HardExampleCollector] = None


def get_shared_collector() -> HardExampleCollector:
    global _SHARED_COLLECTOR
    with _SHARED_COLLECTOR_LOCK:
        if _SHARED_COLLECTOR is None:
            _SHARED_COLLECTOR = HardExampleCollector()
        return _SHARED_COLLECTOR
