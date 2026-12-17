"""
Bộ giám sát dung lượng ổ C & tự động dọn rác an toàn dùng chung cho toàn bộ ứng dụng
(áp dụng cho mọi chức năng: Điểm danh, A Thu hoạch, B Đập đá, C, D và luồng nền).

Nguyên nhân gốc rễ gây đầy ổ C khi chạy LDPlayer 14 + Python/OpenCV:
1. Khi bấm "Dọn cache / ổ đĩa" của LDPlayer 14 (`lddiskclear.exe`), nó nén `data.vdi`
   nhưng để lại file backup khổng lồ `data.original.bak` (~5-10 GB/tab) ngay trong `vms\leidian*\`.
2. Thùng rác Windows (`$Recycle.Bin`), cache gói cài NVIDIA OTA (`UpdateFramework\ota-artifacts`),
   DirectX shader cache (`NVIDIA\DXCache`), `pip\cache`, `%TEMP%` (`_MEI*`, `tmp*`, `leidian*`),
   và log LDPlayer tích tụ hàng chục GB theo thời gian.

Nguyên tắc an toàn tuyệt đối:
- KHÔNG BAO GIỜ xóa `*.vdi` / `*.vmdk`, tài khoản CSV, ảnh mẫu, config hay dữ liệu người dùng.
- Chỉ xóa `data.original.bak` khi có file `data.vdi` (> 100 MB) nằm cùng thư mục và `.bak`
  không bị ghi trong 30 giây gần nhất (tránh cắt ngang tiến trình nén đĩa đang chạy).
- Bỏ qua im lặng mọi file đang bị tiến trình khác khóa (PermissionError / OSError).
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional

_DISK_CLEAN_LOCK = threading.Lock()

# Windows Explorer tô đỏ thanh dung lượng ổ đĩa khi dung lượng trống < 10%
DEFAULT_RED_THRESHOLD_PERCENT = 10.0
DEFAULT_EMERGENCY_THRESHOLD_PERCENT = 5.0
DEFAULT_CLEAN_COOLDOWN_SEC = 1800.0  # 30 phút giữa các lần tự động dọn (tránh lặp vô ích nếu ổ đầy do file cá nhân)

_DEFAULT_LDPLAYER_ROOTS = (
    r"C:\LDPlayer\LDPlayer14",
    r"C:\LDPlayer\LDPlayer9",
    r"C:\LDPlayer\LDPlayer4.0",
    r"C:\XuanZhi\LDPlayer9",
    r"C:\XuanZhi\LDPlayer14",
)


def get_disk_usage(drive: str = "C:\\", red_threshold_percent: float = DEFAULT_RED_THRESHOLD_PERCENT) -> Dict:
    """Đọc dung lượng ổ đĩa (mặc định ổ C:) và xác định trạng thái 'đỏ' (< 10% trống)."""
    target = drive or "C:\\"
    try:
        usage = shutil.disk_usage(target)
        total = max(1, int(usage.total))
        used = max(0, int(usage.used))
        free = max(0, int(usage.free))
        free_pct = (free / total) * 100.0
        used_pct = (used / total) * 100.0
        thresh = max(1.0, float(red_threshold_percent or DEFAULT_RED_THRESHOLD_PERCENT))
        return {
            "ok": True,
            "drive": target,
            "total_bytes": total,
            "used_bytes": used,
            "free_bytes": free,
            "total_gb": round(total / (1024 ** 3), 2),
            "used_gb": round(used / (1024 ** 3), 2),
            "free_gb": round(free / (1024 ** 3), 2),
            "free_percent": round(free_pct, 1),
            "used_percent": round(used_pct, 1),
            "red_threshold_percent": round(thresh, 1),
            "is_red": free_pct < thresh,
        }
    except Exception as exc:
        return {
            "ok": False,
            "drive": target,
            "error": str(exc),
            "total_gb": 0.0,
            "used_gb": 0.0,
            "free_gb": 0.0,
            "free_percent": 100.0,
            "used_percent": 0.0,
            "red_threshold_percent": float(red_threshold_percent or DEFAULT_RED_THRESHOLD_PERCENT),
            "is_red": False,
        }


def _safe_file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += _safe_file_size(os.path.join(root, fname))
    return total


def _remove_file_safe(path: str, *, min_age_sec: float = 0.0, now: Optional[float] = None) -> int:
    """Xóa 1 file an toàn; trả về số byte giải phóng (0 nếu bị khóa / chưa đủ tuổi)."""
    try:
        st = os.stat(path)
        if min_age_sec > 0:
            cur = time.time() if now is None else now
            if (cur - st.st_mtime) < min_age_sec:
                return 0
        size = int(st.st_size)
        os.remove(path)
        return size
    except OSError:
        return 0


def _clean_directory_contents(
    directory: str,
    *,
    min_age_sec: float = 0.0,
    skip_paths: Optional[set] = None,
    only_prefixes: Optional[tuple] = None,
) -> Dict[str, int]:
    """
    Xóa nội dung bên trong thư mục `directory` (giữ nguyên thư mục cha),
    bỏ qua an toàn các file đang bị tiến trình khác khóa.
    """
    freed = 0
    deleted = 0
    if not directory or not os.path.isdir(directory):
        return {"freed_bytes": 0, "deleted_count": 0}

    now = time.time()
    skip_norm = {os.path.normcase(os.path.abspath(p)) for p in (skip_paths or set()) if p}

    try:
        entries = list(os.scandir(directory))
    except OSError:
        return {"freed_bytes": 0, "deleted_count": 0}

    for entry in entries:
        full = os.path.abspath(entry.path)
        if os.path.normcase(full) in skip_norm:
            continue
        if only_prefixes and not any(entry.name.startswith(px) for px in only_prefixes):
            continue
        try:
            if entry.is_symlink():
                continue
            if entry.is_file(follow_symlinks=False):
                sz = _remove_file_safe(full, min_age_sec=min_age_sec, now=now)
                if sz > 0:
                    freed += sz
                    deleted += 1
            elif entry.is_dir(follow_symlinks=False):
                if min_age_sec > 0:
                    try:
                        if (now - entry.stat(follow_symlinks=False).st_mtime) < min_age_sec:
                            continue
                    except OSError:
                        continue
                # Xóa từ dưới lên để lấy đúng số byte thực sự xóa được kể cả khi vài file bị khóa
                sub_freed = 0
                sub_del = 0
                for r, dirs, files in os.walk(full, topdown=False):
                    for fn in files:
                        fp = os.path.join(r, fn)
                        sz = _remove_file_safe(fp, min_age_sec=0.0, now=now)
                        if sz > 0:
                            sub_freed += sz
                            sub_del += 1
                    for dn in dirs:
                        try:
                            os.rmdir(os.path.join(r, dn))
                        except OSError:
                            pass
                try:
                    os.rmdir(full)
                    sub_del += 1
                except OSError:
                    pass
                freed += sub_freed
                deleted += sub_del
        except OSError:
            continue

    return {"freed_bytes": freed, "deleted_count": deleted}


def _clean_ldplayer_junk(ldplayer_roots: List[str], *, min_bak_age_sec: float = 30.0) -> Dict[str, int]:
    """
    Dọn rác an toàn của LDPlayer:
    - File `data.original.bak` (tạo ra khi chạy lddiskclear.exe) CHỈ KHI có `data.vdi` (> 100 MB) kế bên.
    - Thư mục `log/` của LDPlayer và `vms/leidian*/Logs/`.
    """
    freed = 0
    deleted = 0
    now = time.time()
    seen_roots = set()

    for root in ldplayer_roots:
        if not root or not os.path.isdir(root):
            continue
        norm = os.path.normcase(os.path.abspath(root))
        if norm in seen_roots:
            continue
        seen_roots.add(norm)

        # 1. Dọn log gốc của LDPlayer
        res_log = _clean_directory_contents(os.path.join(root, "log"), min_age_sec=60.0)
        freed += res_log["freed_bytes"]
        deleted += res_log["deleted_count"]

        # 2. Quét từng máy ảo trong vms/leidian*
        vms_dir = os.path.join(root, "vms")
        if not os.path.isdir(vms_dir):
            continue
        try:
            vm_entries = list(os.scandir(vms_dir))
        except OSError:
            continue

        for vm in vm_entries:
            if not vm.is_dir(follow_symlinks=False):
                continue
            vm_path = vm.path
            # Dọn VBox logs cũ trong vms/leidian*/Logs
            logs_res = _clean_directory_contents(os.path.join(vm_path, "Logs"), min_age_sec=60.0)
            freed += logs_res["freed_bytes"]
            deleted += logs_res["deleted_count"]

            # Kiểm tra file backup data.original.bak (hoặc *.original.bak)
            vdi_path = os.path.join(vm_path, "data.vdi")
            vdi_valid = os.path.isfile(vdi_path) and _safe_file_size(vdi_path) >= 100 * 1024 * 1024
            if not vdi_valid:
                continue
            try:
                for item in os.scandir(vm_path):
                    if item.is_file(follow_symlinks=False) and item.name.lower().endswith(".original.bak"):
                        sz = _remove_file_safe(item.path, min_age_sec=min_bak_age_sec, now=now)
                        if sz > 0:
                            freed += sz
                            deleted += 1
            except OSError:
                continue

    return {"freed_bytes": freed, "deleted_count": deleted}


def _empty_windows_recycle_bin(drive: str = "C:\\") -> bool:
    """Dọn Thùng rác Windows trên ổ `drive` không hiện popup xác nhận (dùng Shell32 API)."""
    if os.name != "nt":
        return False
    try:
        # SHERB_NOCONFIRMATION (0x1) | SHERB_NOPROGRESSUI (0x2) | SHERB_NOSOUND (0x4)
        flags = 0x00000001 | 0x00000002 | 0x00000004
        res = ctypes.windll.shell32.SHEmptyRecycleBinW(None, drive, flags)
        # S_OK (0) hoặc thùng rác đã rỗng (0x8000FFFF / -2147418113) đều coi là xong
        return res in (0, -2147418113, 0x8000FFFF)
    except Exception:
        return False


def discover_ldplayer_roots(adb_path: str = "") -> List[str]:
    """Tự động tìm các thư mục cài LDPlayer (từ đường dẫn adb.exe + các vị trí chuẩn trên ổ C)."""
    roots: List[str] = []
    if adb_path:
        parent = os.path.dirname(os.path.abspath(adb_path))
        if os.path.isdir(parent):
            roots.append(parent)
    for cand in _DEFAULT_LDPLAYER_ROOTS:
        if os.path.isdir(cand):
            roots.append(cand)
    # Quét thêm C:\LDPlayer\* nếu người dùng cài nhiều phiên bản
    base = r"C:\LDPlayer"
    if os.path.isdir(base):
        try:
            for entry in os.scandir(base):
                if entry.is_dir(follow_symlinks=False):
                    roots.append(entry.path)
        except OSError:
            pass
    # Lọc trùng giữ nguyên thứ tự
    out: List[str] = []
    seen = set()
    for r in roots:
        k = os.path.normcase(os.path.abspath(r))
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def clean_drive_c(
    *,
    drive: str = "C:\\",
    adb_path: str = "",
    app_root: str = "",
    ldplayer_roots: Optional[List[str]] = None,
    clean_ldplayer_junk: bool = True,
    clean_temp: bool = True,
    clean_pip_cache: bool = True,
    clean_nvidia: bool = True,
    clean_recycle_bin: bool = True,
    clean_old_snapshots: bool = False,
    temp_dir_override: Optional[str] = None,
    local_appdata_override: Optional[str] = None,
    programdata_override: Optional[str] = None,
    min_temp_age_sec: float = 120.0,
    red_threshold_percent: float = DEFAULT_RED_THRESHOLD_PERCENT,
) -> Dict:
    """
    Thực hiện dọn dẹp ổ C an toàn, có khóa chống chạy trùng giữa nhiều tab.
    Trả về báo cáo chi tiết số GB giải phóng trước/sau và từng hạng mục.
    """
    with _DISK_CLEAN_LOCK:
        before = get_disk_usage(drive=drive, red_threshold_percent=red_threshold_percent)
        details: Dict[str, Dict] = {}
        tracked_freed = 0

        local_app = (
            local_appdata_override
            if local_appdata_override is not None
            else os.environ.get("LOCALAPPDATA", "")
        )
        prog_data = (
            programdata_override
            if programdata_override is not None
            else os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        )
        tmp_dir = temp_dir_override if temp_dir_override is not None else tempfile.gettempdir()

        # 1. Rác LDPlayer (data.original.bak + log)
        if clean_ldplayer_junk:
            roots = ldplayer_roots if ldplayer_roots is not None else discover_ldplayer_roots(adb_path)
            r_ld = _clean_ldplayer_junk(roots)
            details["ldplayer_junk"] = {
                "label": "LDPlayer (.original.bak & log)",
                "freed_mb": round(r_ld["freed_bytes"] / (1024 ** 2), 1),
                "deleted_count": r_ld["deleted_count"],
            }
            tracked_freed += r_ld["freed_bytes"]

        # 2. %TEMP% (gồm _MEI* cũ, tmp*, leidian*...) & CrashDumps
        if clean_temp and tmp_dir:
            skip = set()
            if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", ""):
                skip.add(getattr(sys, "_MEIPASS"))
            r_tmp = _clean_directory_contents(tmp_dir, min_age_sec=min_temp_age_sec, skip_paths=skip)
            if local_app:
                r_crash = _clean_directory_contents(os.path.join(local_app, "CrashDumps"), min_age_sec=60.0)
                r_tmp["freed_bytes"] += r_crash["freed_bytes"]
                r_tmp["deleted_count"] += r_crash["deleted_count"]
            details["temp_files"] = {
                "label": "Temp & CrashDumps",
                "freed_mb": round(r_tmp["freed_bytes"] / (1024 ** 2), 1),
                "deleted_count": r_tmp["deleted_count"],
            }
            tracked_freed += r_tmp["freed_bytes"]

        # 3. Python pip cache
        if clean_pip_cache and local_app:
            r_pip = _clean_directory_contents(os.path.join(local_app, "pip", "cache"), min_age_sec=0.0)
            details["pip_cache"] = {
                "label": "Python pip cache",
                "freed_mb": round(r_pip["freed_bytes"] / (1024 ** 2), 1),
                "deleted_count": r_pip["deleted_count"],
            }
            tracked_freed += r_pip["freed_bytes"]

        # 4. NVIDIA OTA artifacts & DXCache/GLCache
        if clean_nvidia:
            nv_freed = 0
            nv_del = 0
            nv_targets = []
            if prog_data:
                nv_targets.append(
                    os.path.join(prog_data, "NVIDIA Corporation", "NVIDIA App", "UpdateFramework", "ota-artifacts")
                )
            if local_app:
                nv_targets.append(os.path.join(local_app, "NVIDIA", "DXCache"))
                nv_targets.append(os.path.join(local_app, "NVIDIA", "GLCache"))
            for tdir in nv_targets:
                r_nv = _clean_directory_contents(tdir, min_age_sec=60.0)
                nv_freed += r_nv["freed_bytes"]
                nv_del += r_nv["deleted_count"]
            details["nvidia_cache"] = {
                "label": "NVIDIA OTA & Shader Cache",
                "freed_mb": round(nv_freed / (1024 ** 2), 1),
                "deleted_count": nv_del,
            }
            tracked_freed += nv_freed

        # 5. Ảnh hộp đen quá cũ (> 3 ngày) trong chính app nếu bật
        if clean_old_snapshots and app_root:
            snap_dir = os.path.join(app_root, "data", "debug_snapshots")
            r_snap = _clean_directory_contents(snap_dir, min_age_sec=3 * 86400.0)
            details["app_snapshots"] = {
                "label": "Hộp đen lỗi (> 3 ngày)",
                "freed_mb": round(r_snap["freed_bytes"] / (1024 ** 2), 1),
                "deleted_count": r_snap["deleted_count"],
            }
            tracked_freed += r_snap["freed_bytes"]

        # 6. Thùng rác Windows (Recycle Bin)
        rb_ok = False
        if clean_recycle_bin:
            rb_ok = _empty_windows_recycle_bin(drive=drive)
            details["recycle_bin"] = {
                "label": "Thùng rác (Recycle Bin)",
                "emptied": rb_ok,
            }

        after = get_disk_usage(drive=drive, red_threshold_percent=red_threshold_percent)
        delta_bytes = max(0, after.get("free_bytes", 0) - before.get("free_bytes", 0))
        effective_freed_bytes = max(tracked_freed, delta_bytes)

        return {
            "ok": True,
            "drive": drive,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "before_free_gb": before.get("free_gb", 0.0),
            "before_free_percent": before.get("free_percent", 0.0),
            "after_free_gb": after.get("free_gb", 0.0),
            "after_free_percent": after.get("free_percent", 0.0),
            "total_gb": after.get("total_gb", 0.0),
            "is_red_after": after.get("is_red", False),
            "freed_bytes": effective_freed_bytes,
            "freed_gb": round(effective_freed_bytes / (1024 ** 3), 2),
            "details": details,
        }


class DiskAutoCleanGuard:
    """
    Bộ giám sát ổ C dùng chung toàn ứng dụng:
    - Tự động dọn khi ổ C báo đỏ (`free_percent < red_threshold_percent`, mặc định 10%).
    - Có cooldown (30 phút) để tránh quét liên tục nếu ổ đầy do dữ liệu cá nhân,
      nhưng vẫn cho phép kích hoạt khẩn cấp nếu ổ xuống dưới `emergency_threshold_percent` (5%).
    """

    def __init__(
        self,
        *,
        drive: str = "C:\\",
        red_threshold_percent: float = DEFAULT_RED_THRESHOLD_PERCENT,
        emergency_threshold_percent: float = DEFAULT_EMERGENCY_THRESHOLD_PERCENT,
        cooldown_sec: float = DEFAULT_CLEAN_COOLDOWN_SEC,
        enabled: bool = True,
        get_usage_fn: Optional[Callable[[], Dict]] = None,
        clean_fn: Optional[Callable[[], Dict]] = None,
        log_fn: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.drive = drive
        self.red_threshold_percent = max(1.0, float(red_threshold_percent))
        self.emergency_threshold_percent = max(0.5, float(emergency_threshold_percent))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.enabled = bool(enabled)
        self._get_usage_fn = get_usage_fn
        self._clean_fn = clean_fn
        self._log_fn = log_fn
        self._lock = threading.Lock()
        self.last_clean_mono: float = 0.0
        self.last_clean_at: str = ""
        self.last_freed_gb: float = 0.0
        self.total_auto_cleans: int = 0

    def _log(self, msg: str, level: str = "info") -> None:
        if self._log_fn is not None:
            try:
                self._log_fn(msg, level)
            except Exception:
                pass

    def get_usage(self) -> Dict:
        if self._get_usage_fn is not None:
            return self._get_usage_fn()
        return get_disk_usage(drive=self.drive, red_threshold_percent=self.red_threshold_percent)

    def run_clean_now(self, *, adb_path: str = "", app_root: str = "", reason: str = "thủ công") -> Dict:
        """Chạy dọn ổ C ngay lập tức (dùng cho nút bấm tay hoặc khi tự động kích hoạt)."""
        if self._clean_fn is not None:
            report = self._clean_fn()
        else:
            report = clean_drive_c(
                drive=self.drive,
                adb_path=adb_path,
                app_root=app_root,
                red_threshold_percent=self.red_threshold_percent,
            )
        with self._lock:
            self.last_clean_mono = time.monotonic()
            self.last_clean_at = report.get("timestamp") or datetime.now().strftime("%H:%M:%S")
            self.last_freed_gb = float(report.get("freed_gb", 0.0))
        freed_gb = report.get("freed_gb", 0.0)
        after_gb = report.get("after_free_gb", 0.0)
        after_pct = report.get("after_free_percent", 0.0)
        lvl = "ok" if not report.get("is_red_after") else "warn"
        self._log(
            f"Dọn ổ C ({reason}) hoàn tất: giải phóng ~{freed_gb:.2f} GB "
            f"(trống hiện tại: {after_gb:.2f} GB / {after_pct:.1f}%).",
            lvl,
        )
        return report

    def check_and_auto_clean(self, *, adb_path: str = "", app_root: str = "") -> Optional[Dict]:
        """Kiểm tra ổ C; nếu đang báo đỏ (< ngưỡng) và hết cooldown -> tự động dọn."""
        if not self.enabled:
            return None
        usage = self.get_usage()
        if not usage.get("ok") or not usage.get("is_red"):
            return None

        free_pct = float(usage.get("free_percent", 100.0))
        now = time.monotonic()
        with self._lock:
            elapsed = now - self.last_clean_mono if self.last_clean_mono > 0 else self.cooldown_sec + 1.0
            is_emergency = free_pct < self.emergency_threshold_percent and elapsed >= 300.0
            if self.last_clean_mono > 0 and elapsed < self.cooldown_sec and not is_emergency:
                return None
            # Đánh dấu trước để các thread khác không chạy song song
            self.last_clean_mono = now

        self._log(
            f"Phát hiện ổ C báo đỏ (còn trống {usage.get('free_gb', 0):.2f} GB / {free_pct:.1f}% "
            f"< {self.red_threshold_percent:.0f}%) -> tự động dọn rác ổ C...",
            "warn",
        )
        report = self.run_clean_now(
            adb_path=adb_path,
            app_root=app_root,
            reason=f"tự động - ổ C đỏ {free_pct:.1f}%",
        )
        with self._lock:
            self.total_auto_cleans += 1
        return report


_SHARED_DISK_GUARD: Optional[DiskAutoCleanGuard] = None


def get_shared_disk_guard() -> DiskAutoCleanGuard:
    """Trả về thực thể DiskAutoCleanGuard dùng chung toàn ứng dụng."""
    global _SHARED_DISK_GUARD
    if _SHARED_DISK_GUARD is None:
        _SHARED_DISK_GUARD = DiskAutoCleanGuard()
    return _SHARED_DISK_GUARD
