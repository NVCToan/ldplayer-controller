"""
Bộ bảo vệ RAM & Watchdog hồi phục dùng chung cho tất cả Workflow (Chức năng A, B, ...).

Nguyên nhân gốc rễ cần xử lý:
- `VirtualBox Headless Frontend` của LDPlayer 14 bị rò rỉ bộ nhớ tầng Host Windows khi
  chạy game 3D + `screencap` liên tục nhiều giờ (1 tab 4 GB có thể phình lên 15–18 GB),
  làm Windows cạn RAM và khiến OpenCV/Python nổ `OutOfMemoryError`.
- Tách thành module dùng chung giúp mọi workflow (Điểm danh/Thu hoạch, Đập đá, và các
  chức năng tương lai) hưởng chung 1 cơ chế chuẩn:
  1. Nhận diện chuẩn lỗi OOM & mất kết nối ADB (`is_oom_error`, `is_adb_disconnect_error`).
  2. Dọn RAM tiến trình Python/OpenCV định kỳ (`release_process_memory`).
  3. Phòng bệnh (`check_and_prevent_oom`): chủ động tắt hẳn & mở lại đúng 1 tab LDPlayer
     tại điểm dừng an toàn khi RAM Windows chạm ngưỡng hoặc chạy đủ chu kỳ.
  4. Chữa bệnh (`try_recover_from_error`): Watchdog tự xả cache / reconnect / reboot
     tab LDPlayer và mở lại game khi gặp OOM hoặc rớt ADB giữa chừng.
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Callable, Dict, Optional

import vision
from adb_client import get_windows_memory_percent
import disk_cleaner

_OOM_MARKERS = (
    "outofmemoryerror",
    "insufficient memory",
    "failed to allocate",
    "memoryerror",
)

_ADB_DISCONNECT_MARKERS = (
    "device offline",
    "not found",
    "không có dữ liệu",
    "cannot connect",
    "protocol fault",
    "adb server",
    "device closed",
)

# Hàng đợi xả RAM tuần tự giữa các tab (đa tab):
# Đảm bảo tại mỗi thời điểm chỉ có ĐÚNG 1 tab thực hiện reboot xả RAM VirtualBox.
# Sau khi Tab 1 xả xong, Tab 2 đang chờ sẽ đo lại % RAM Windows — nếu đã tụt dưới ngưỡng
# thì bỏ qua không cần reboot thừa; nếu vẫn cao mới tới lượt Tab 2 xả lần lượt!
_RAM_REBOOT_QUEUE_LOCK = threading.Lock()


def is_oom_error(text: str) -> bool:
    """Phát hiện lỗi tràn RAM / OpenCV Insufficient memory."""
    low = (text or "").lower()
    return any(m in low for m in _OOM_MARKERS)


def is_adb_disconnect_error(text: str) -> bool:
    """Phát hiện lỗi mất kết nối ADB / máy ảo LDPlayer sập ngầm hoặc cạn RAM."""
    low = (text or "").lower()
    if any(m in low for m in _ADB_DISCONNECT_MARKERS):
        return True
    return any(m in low for m in _OOM_MARKERS)


def release_process_memory(
    *,
    clear_templates: bool = False,
    clear_onnx: bool = False,
) -> Dict[str, int]:
    """Dọn cache OpenCV (tùy chọn) và ép Python thu gom rác giải phóng RAM."""
    info = vision.release_vision_memory(
        clear_templates=clear_templates,
        clear_onnx=clear_onnx,
    )
    gc.collect()
    return info


class RuntimeHealthGuard:
    """
    Lớp giám sát sức khỏe RAM & Watchdog hồi phục tab LDPlayer dùng chung cho mọi FSM.
    """

    def __init__(
        self,
        *,
        adb,
        serial: str,
        game_package: str = "com.vng.playtogether",
        stop_event: Optional[threading.Event] = None,
        log_fn: Optional[Callable[[str, str], None]] = None,
        wait_fn: Optional[Callable[[float], None]] = None,
        check_stop_fn: Optional[Callable[[], None]] = None,
        get_ram_percent_fn: Optional[Callable[[], Optional[float]]] = None,
        ram_threshold_percent: float = 75.0,
        reboot_every_units: int = 0,
        reboot_interval_sec: float = 0.0,
        unit_label: str = "lượt",
        auto_recover: bool = True,
        max_recoveries: int = 2,
        recovery_reset_sec: float = 0.0,
        wait_boot_sec: float = 110.0,
        relaunch_wait_sec: float = 7.0,
        min_reboot_cooldown_sec: float = 120.0,
        defer_first_ram_reboot: bool = False,
        emergency_ram_percent: float = 93.0,
        clear_onnx_on_cleanup: bool = False,
    ) -> None:
        self.adb = adb
        self.serial = serial
        self.game_package = game_package or "com.vng.playtogether"
        self.stop_event = stop_event
        self._log_fn = log_fn
        self._wait_fn = wait_fn
        self._check_stop_fn = check_stop_fn
        self._get_ram_percent = get_ram_percent_fn or get_windows_memory_percent

        self.ram_threshold_percent = max(0.0, float(ram_threshold_percent or 0.0))
        self.reboot_every_units = max(0, int(reboot_every_units or 0))
        self.reboot_interval_sec = max(0.0, float(reboot_interval_sec or 0.0))
        self.unit_label = unit_label or "lượt"
        self.auto_recover = bool(auto_recover)
        self.max_recoveries = max(0, int(max_recoveries or 0))
        self.recovery_reset_sec = max(0.0, float(recovery_reset_sec or 0.0))
        self.wait_boot_sec = max(15.0, float(wait_boot_sec or 95.0))
        self.relaunch_wait_sec = max(0.0, float(relaunch_wait_sec or 7.0))
        self.min_reboot_cooldown_sec = max(0.0, float(min_reboot_cooldown_sec or 0.0))
        self.defer_first_ram_reboot = bool(defer_first_ram_reboot)
        self.emergency_ram_percent = max(0.0, float(emergency_ram_percent or 0.0))
        self.clear_onnx_on_cleanup = bool(clear_onnx_on_cleanup)

        now = time.monotonic()
        self.units_since_reboot: int = 0
        self.units_since_gc: int = 0
        self.last_reboot_ts: float = now
        self.reboots_done: int = 0
        self.recoveries: int = 0
        self.last_recovery_ts: float = 0.0

    def _log(self, msg: str, level: str = "info") -> None:
        if self._log_fn is not None:
            self._log_fn(msg, level)

    def _wait(self, sec: float) -> None:
        if sec <= 0:
            return
        if self._wait_fn is not None:
            self._wait_fn(sec)
        else:
            time.sleep(sec)

    def _check_stop(self) -> None:
        if self._check_stop_fn is not None:
            self._check_stop_fn()

    def _relaunch_game(self) -> None:
        if hasattr(self.adb, "launch_app"):
            try:
                self.adb.launch_app(self.serial, self.game_package)
            except Exception:
                pass
        self._wait(self.relaunch_wait_sec)

    def _reset_reboot_counters(self) -> None:
        self.units_since_reboot = 0
        self.units_since_gc = 0
        self.last_reboot_ts = time.monotonic()

    def note_unit_completed(self, count: int = 1, *, gc_every: int = 1) -> None:
        """Ghi nhận vừa hoàn thành N đơn vị công việc (acc / viên đá) và dọn GC định kỳ."""
        inc = max(0, int(count))
        self.units_since_reboot += inc
        self.units_since_gc += inc
        if gc_every > 0 and self.units_since_gc >= gc_every:
            self.units_since_gc = 0
            release_process_memory(clear_templates=False, clear_onnx=False)

    def check_and_prevent_oom(self, *, count_unit: bool = False) -> bool:
        """
        Kiểm tra tại điểm dừng an toàn xem có cần xả RAM VirtualBox (reboot đúng 1 tab) không.
        Trả về True nếu đã reboot tab LDPlayer thành công và mở lại game.
        """
        if count_unit:
            self.units_since_reboot += 1

        # Kiểm tra ổ C báo đỏ tại mọi điểm dừng an toàn của các workflow (Điểm danh, A, B, ...)
        try:
            adb_path = getattr(self.adb, "adb_path", "") or ""
            disk_cleaner.get_shared_disk_guard().check_and_auto_clean(adb_path=adb_path)
        except Exception:
            pass

        if not hasattr(self.adb, "restart_ldplayer_instance"):
            return False

        now = time.monotonic()
        elapsed = max(0.0, now - self.last_reboot_ts)
        ram_pct = self._get_ram_percent() if self.ram_threshold_percent > 0 else None

        need_by_units = (
            self.reboot_every_units > 0
            and self.units_since_reboot >= self.reboot_every_units
        )
        need_by_interval = (
            self.reboot_interval_sec > 0
            and elapsed >= self.reboot_interval_sec
        )
        # Chỉ kích hoạt theo % RAM sau khi qua thời gian hồi để tránh vòng lặp reboot
        # khi máy đang mở nhiều app ngoài (Chrome/IDE...) làm RAM luôn cao sẵn.
        # Nếu bật defer_first_ram_reboot (VD: Chức năng B Đập đá chu kỳ 6h) -> không reboot sớm
        # trước khi đủ min_reboot_cooldown_sec, trừ khi RAM chạm ngưỡng khẩn cấp (emergency_ram_percent).
        if self.defer_first_ram_reboot:
            ram_cooldown_ok = elapsed >= self.min_reboot_cooldown_sec
        else:
            ram_cooldown_ok = (self.reboots_done == 0) or (elapsed >= self.min_reboot_cooldown_sec)
        need_emergency_ram = (
            self.defer_first_ram_reboot
            and self.emergency_ram_percent > 0
            and ram_pct is not None
            and ram_pct >= self.emergency_ram_percent
            and elapsed >= 300.0
        )
        need_by_ram = (
            self.ram_threshold_percent > 0
            and ram_pct is not None
            and ram_pct >= self.ram_threshold_percent
            and ram_cooldown_ok
        ) or need_emergency_ram

        if not (need_by_units or need_by_interval or need_by_ram):
            # Nếu đang hoãn reboot (defer_first_ram_reboot) nhưng RAM Windows đã chạm ngưỡng -> chỉ dọn GC nhẹ!
            if (
                self.defer_first_ram_reboot
                and self.ram_threshold_percent > 0
                and ram_pct is not None
                and ram_pct >= self.ram_threshold_percent
            ):
                release_process_memory(clear_templates=False, clear_onnx=False)
            return False

        # Bước 1: Luôn xả sạch RAM phía Python/OpenCV trước. Nếu chỉ kích hoạt do RAM
        # mà sau khi xả đã tụt dưới ngưỡng an toàn -> khỏi tốn công reboot máy ảo!
        release_process_memory(
            clear_templates=False,
            clear_onnx=self.clear_onnx_on_cleanup,
        )
        if need_by_ram and not need_by_units and not need_by_interval:
            ram_after_gc = self._get_ram_percent()
            if ram_after_gc is not None and ram_after_gc < self.ram_threshold_percent:
                self._log(
                    f"Đã xả cache Python/OpenCV (RAM giảm {ram_pct:.1f}% -> {ram_after_gc:.1f}%) -> "
                    "tiếp tục chạy không cần khởi động lại giả lập!",
                    level="info",
                )
                return False
            if ram_after_gc is not None:
                ram_pct = ram_after_gc

        # Bước 2: Xếp hàng TUẦN TỰ qua _RAM_REBOOT_QUEUE_LOCK để các tab xả RAM lần lượt,
        # tuyệt đối không reboot song song gây lỗi ổ ảo InvalidMedium / system loading!
        waited_queue = False
        acquired = _RAM_REBOOT_QUEUE_LOCK.acquire(blocking=False)
        if not acquired:
            waited_queue = True
            self._log(
                f"Tab khác đang xả RAM LDPlayer -> tab {self.serial} xếp hàng chờ tới lượt...",
                level="info",
            )
            while not acquired:
                self._check_stop()
                acquired = _RAM_REBOOT_QUEUE_LOCK.acquire(timeout=0.4)

        try:
            self._check_stop()
            # Nếu phải chờ tab khác xả xong & tab này chỉ kích hoạt vì % RAM Windows:
            # đo lại RAM ngay — nếu tab trước vừa giải phóng làm RAM tụt dưới ngưỡng thì khỏi reboot thừa!
            if waited_queue and need_by_ram and not need_by_units and not need_by_interval:
                ram_recheck = self._get_ram_percent()
                if ram_recheck is not None and ram_recheck < self.ram_threshold_percent:
                    self._log(
                        f"Tab trước vừa xả RAM xong (RAM Windows còn {ram_recheck:.1f}% < {self.ram_threshold_percent:.0f}%) -> "
                        f"tab {self.serial} chưa cần khởi động lại, chạy tiếp ngay!",
                        level="ok",
                    )
                    return False
                if ram_recheck is not None:
                    ram_pct = ram_recheck

            if need_by_ram and ram_pct is not None:
                reason = f"RAM Windows đạt {ram_pct:.1f}% (>= {self.ram_threshold_percent:.0f}%)"
            elif need_by_units:
                reason = f"đã chạy liên tục {self.units_since_reboot} {self.unit_label}"
            else:
                reason = f"đã chạy liên tục {int(elapsed // 60)} phút"

            self._log(
                f"Xả RAM chống tràn VirtualBox ({reason}) -> tắt hẳn & mở lại tab {self.serial}...",
                level="warn",
            )
            try:
                rb_ok = bool(
                    self.adb.restart_ldplayer_instance(
                        self.serial,
                        wait_boot_sec=self.wait_boot_sec,
                        stop_event=self.stop_event,
                    )
                )
            except Exception:
                rb_ok = False
            self._check_stop()

            if rb_ok:
                self.reboots_done += 1
                self._reset_reboot_counters()
                self._relaunch_game()
                ram_after = self._get_ram_percent()
                ram_after_txt = f" (RAM Windows hiện tại: {ram_after:.1f}%)" if ram_after is not None else ""
                self._log(
                    f"Đã khởi động lại tab {self.serial} sạch RAM{ram_after_txt} -> tiếp tục chạy!",
                    level="ok",
                )
                return True

            self._log(
                f"Không thể tự khởi động lại tab {self.serial} qua ldconsole -> tiếp tục chạy bình thường.",
                level="warn",
            )
            return False
        finally:
            _RAM_REBOOT_QUEUE_LOCK.release()

    def _restart_instance_serialized(self) -> bool:
        """Khởi động lại tab LDPlayer có khóa hàng đợi tuần tự tránh 2 tab reboot chồng chéo VirtualBox."""
        acquired = _RAM_REBOOT_QUEUE_LOCK.acquire(blocking=False)
        if not acquired:
            self._log(
                f"Tab khác đang khởi động lại LDPlayer -> tab {self.serial} chờ tới lượt hồi phục...",
                level="info",
            )
            while not acquired:
                self._check_stop()
                acquired = _RAM_REBOOT_QUEUE_LOCK.acquire(timeout=0.4)
        try:
            self._check_stop()
            return bool(
                self.adb.restart_ldplayer_instance(
                    self.serial,
                    wait_boot_sec=self.wait_boot_sec,
                    stop_event=self.stop_event,
                )
            )
        except Exception:
            return False
        finally:
            _RAM_REBOOT_QUEUE_LOCK.release()

    def try_recover_from_error(self, error_text: str) -> bool:
        """
        Watchdog chữa bệnh khi gặp lỗi mất kết nối ADB hoặc OpenCV OutOfMemoryError.
        Trả về True nếu đã hồi phục thành công (caller có thể tiếp tục vòng lặp).
        """
        if not self.auto_recover or self.max_recoveries <= 0:
            return False

        now = time.monotonic()
        if (
            self.recovery_reset_sec > 0
            and self.last_recovery_ts > 0
            and (now - self.last_recovery_ts) >= self.recovery_reset_sec
        ):
            self.recoveries = 0

        if self.recoveries >= self.max_recoveries:
            return False

        oom = is_oom_error(error_text)
        can_restart = hasattr(self.adb, "restart_ldplayer_instance")
        if not oom and not can_restart and not hasattr(self.adb, "reconnect_device"):
            return False

        self.recoveries += 1
        self.last_recovery_ts = now

        if oom:
            self._log(
                f"Watchdog phát hiện tràn RAM (OutOfMemoryError) -> xả sạch cache OpenCV/Python "
                f"& khởi động lại tab {self.serial} (lần {self.recoveries}/{self.max_recoveries})...",
                level="warn",
            )
            release_process_memory(clear_templates=True, clear_onnx=True)
            recovered = False
            if can_restart:
                recovered = self._restart_instance_serialized()
            else:
                # Không có ldconsole (ví dụ thiết bị thật / test tối giản): vẫn hồi phục bằng xả cache + GC
                recovered = True
            self._check_stop()
            if recovered:
                if can_restart:
                    self.reboots_done += 1
                    self._reset_reboot_counters()
                    self._relaunch_game()
                ram_after = self._get_ram_percent()
                ram_txt = f" (RAM Windows: {ram_after:.1f}%)" if ram_after is not None else ""
                self._log(
                    f"Watchdog đã xả RAM & hồi phục tab {self.serial} thành công{ram_txt} -> tiếp tục chạy!",
                    level="ok",
                )
            return recovered

        # Lỗi mất kết nối ADB (device offline / not found / protocol fault...)
        self._log(
            f"Watchdog phát hiện mất kết nối ADB -> thử tự hồi phục tab {self.serial} "
            f"(lần {self.recoveries}/{self.max_recoveries})...",
            level="warn",
        )
        recovered = False
        if hasattr(self.adb, "reconnect_device"):
            try:
                if self.adb.reconnect_device(self.serial) and hasattr(self.adb, "is_device_boot_completed"):
                    recovered = bool(self.adb.is_device_boot_completed(self.serial))
            except Exception:
                recovered = False
        if not recovered and can_restart:
            recovered = self._restart_instance_serialized()
        self._check_stop()
        if recovered:
            self.reboots_done += 1
            self._reset_reboot_counters()
            self._relaunch_game()
            self._log(
                f"Watchdog đã hồi phục tab {self.serial} thành công -> tiếp tục chạy!",
                level="ok",
            )
        return recovered
