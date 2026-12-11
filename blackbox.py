"""
Hộp đen chẩn đoán lỗi (Blackbox Recorder) cho LDController.

Tính năng:
- Giữ ring-buffer tối đa N khung hình gần nhất trong RAM (mã hóa JPEG chất lượng 78, ~30-50KB/ảnh)
  với tốc độ lấy mẫu tối đa 1 ảnh / 0.8s để không tốn CPU hay RAM.
- Khi 1 tài khoản rơi vào trạng thái Lỗi / Cần xử lý thủ công / Treo game -> tự động lưu
  bộ ảnh cuối cùng + meta.json (đã lọc sạch mật khẩu) vào `data/debug_snapshots/<snapshot_id>/`.
- Tự động xoay vòng giữ tối đa `MAX_SNAPSHOTS` (40) thư mục mới nhất để không đầy ổ đĩa.
- Chống path traversal tuyệt đối khi phục vụ ảnh qua API web.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

MAX_SNAPSHOTS = 40
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SNAPSHOT_LOCK = threading.Lock()


def _safe_slug(raw: str, fallback: str = "item", max_len: int = 36) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (raw or "").strip()).strip("._-")
    if not cleaned:
        return fallback
    return cleaned[:max_len]


def _is_safe_id(name: str) -> bool:
    if not name or "/" in name or "\\" in name or ".." in name:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9._-]+", name))


class BlackboxRecorder:
    """Ring-buffer ảnh nén JPEG siêu nhẹ cho 1 luồng workflow."""

    def __init__(
        self,
        snapshots_dir: str,
        serial: str,
        max_frames: int = 4,
        min_interval_sec: float = 0.8,
        jpeg_quality: int = 78,
    ) -> None:
        self.snapshots_dir = snapshots_dir
        self.serial = serial
        self.max_frames = max(1, int(max_frames))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.jpeg_quality = max(40, min(95, int(jpeg_quality)))
        self._buf: Deque[Tuple[str, str, bytes]] = deque(maxlen=self.max_frames)
        self._last_record_ts: float = 0.0
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self._last_record_ts = 0.0

    def record(self, frame: Optional[np.ndarray], state: str = "", force: bool = False) -> bool:
        """Ghi nhận 1 khung hình BGR vào ring-buffer (tự throttle theo min_interval_sec)."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return False
        now = time.monotonic()
        with self._lock:
            if not force and self._last_record_ts > 0 and (now - self._last_record_ts) < self.min_interval_sec:
                return False
            self._last_record_ts = now
        try:
            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok:
                return False
            ts = datetime.now().strftime("%H%M%S_%f")[:-3]
            with self._lock:
                self._buf.append((ts, str(state or "UNKNOWN"), encoded.tobytes()))
            return True
        except Exception:
            return False

    def dump(
        self,
        username: str,
        state: str,
        reason: str,
        workflow: str = "A",
        secret: str = "",
        extra_frame: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """Xuất toàn bộ khung hình đang có trong ring-buffer ra đĩa kèm meta.json (ẩn mật khẩu tuyệt đối)."""
        if extra_frame is not None:
            self.record(extra_frame, state=state, force=True)

        with self._lock:
            frames = list(self._buf)

        if not frames:
            return None

        safe_reason = str(reason or "")
        if secret:
            safe_reason = safe_reason.replace(secret, "***")

        now_dt = datetime.now()
        snap_id = (
            f"{now_dt.strftime('%Y%m%d_%H%M%S')}_"
            f"{_safe_slug(self.serial, 'tab', 20)}_"
            f"{_safe_slug(username, 'acc', 24)}"
        )
        with _SNAPSHOT_LOCK:
            os.makedirs(self.snapshots_dir, exist_ok=True)
            snap_dir = os.path.join(self.snapshots_dir, snap_id)
            suffix = 1
            while os.path.exists(snap_dir):
                snap_dir = os.path.join(self.snapshots_dir, f"{snap_id}_{suffix}")
                suffix += 1
            os.makedirs(snap_dir, exist_ok=True)

            saved_files: List[Dict[str, str]] = []
            for idx, (ts_lbl, st_lbl, jpg_bytes) in enumerate(frames, start=1):
                fname = f"{idx:02d}_{_safe_slug(st_lbl, 'state', 24)}_{ts_lbl}.jpg"
                fpath = os.path.join(snap_dir, fname)
                with open(fpath, "wb") as f:
                    f.write(jpg_bytes)
                saved_files.append({"file": fname, "state": st_lbl, "ts": ts_lbl})

            meta = {
                "id": os.path.basename(snap_dir),
                "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "serial": self.serial,
                "workflow": workflow,
                "username": username or "(unknown)",
                "state": state or "UNKNOWN",
                "reason": safe_reason,
                "frames": saved_files,
            }
            with open(os.path.join(snap_dir, "meta.json"), "w", encoding="utf-8") as mf:
                json.dump(meta, mf, ensure_ascii=False, indent=2)

            _prune_old_snapshots_unlocked(self.snapshots_dir, max_keep=MAX_SNAPSHOTS)
            return meta["id"]


def _prune_old_snapshots_unlocked(snapshots_dir: str, max_keep: int = MAX_SNAPSHOTS) -> None:
    try:
        entries = []
        for name in os.listdir(snapshots_dir):
            full = os.path.join(snapshots_dir, name)
            if os.path.isdir(full):
                entries.append((os.path.getmtime(full), full))
        entries.sort(key=lambda item: item[0], reverse=True)
        for _, old_path in entries[max_keep:]:
            shutil.rmtree(old_path, ignore_errors=True)
    except Exception:
        pass


def list_snapshots(snapshots_dir: str, limit: int = 30) -> List[Dict]:
    """Liệt kê các snapshot hộp đen mới nhất (sắp giảm dần theo thời gian)."""
    if not snapshots_dir or not os.path.isdir(snapshots_dir):
        return []
    out: List[Tuple[float, Dict]] = []
    with _SNAPSHOT_LOCK:
        try:
            for name in os.listdir(snapshots_dir):
                full = os.path.join(snapshots_dir, name)
                meta_path = os.path.join(full, "meta.json")
                if not os.path.isdir(full) or not os.path.isfile(meta_path):
                    continue
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    if isinstance(meta, dict):
                        meta["id"] = name
                        out.append((os.path.getmtime(full), meta))
                except Exception:
                    continue
        except Exception:
            return []
    out.sort(key=lambda item: item[0], reverse=True)
    return [m for _, m in out[: max(1, int(limit))]]


def resolve_snapshot_image_path(snapshots_dir: str, snap_id: str, filename: str) -> Optional[str]:
    """Trả về đường dẫn ảnh an toàn (chống path traversal tuyệt đối)."""
    if not _is_safe_id(snap_id) or not _is_safe_id(filename):
        return None
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        return None
    base_abs = os.path.abspath(snapshots_dir)
    target_abs = os.path.abspath(os.path.join(base_abs, snap_id, filename))
    if not target_abs.startswith(base_abs + os.sep):
        return None
    if not os.path.isfile(target_abs):
        return None
    return target_abs


def clear_snapshots(snapshots_dir: str) -> int:
    """Xóa toàn bộ ảnh hộp đen lỗi để giải phóng dung lượng."""
    if not snapshots_dir or not os.path.isdir(snapshots_dir):
        return 0
    removed = 0
    with _SNAPSHOT_LOCK:
        for name in os.listdir(snapshots_dir):
            full = os.path.join(snapshots_dir, name)
            if os.path.isdir(full):
                shutil.rmtree(full, ignore_errors=True)
                removed += 1
    return removed
