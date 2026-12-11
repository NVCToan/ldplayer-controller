"""
Chức năng B — Máy trạng thái hữu hạn (FSM) Tự động Tìm & Đập đá (tự sửa chữa, tự đổi khu)
cho Play Together VNG trên LDPlayer 14 (960x540 DPI 160).

Quy trình chuẩn (theo Mining-playtogether.docx & Dapda-play.mp4):
  1. TELEPORT_ZONE: Mở Điện thoại -> 'Chơi game' -> chọn 'Obby Race' hoặc 'Zombie Virus' -> rút búa.
  2. SEARCH_ROCK: Xoay ngang camera 360 độ + di chuyển tuần tra tìm cục đá (ngày / đêm / Zombie).
     Nếu quá `zone_switch_sec` không tìm/đập được đá -> tự chuyển đổi Obby Race <-> Zombie Virus.
  3. APPROACH_AND_MINE:
     - Điều khiển Joystick tiến sát cục đá mục tiêu.
     - Nhấn nút đập búa/cuốc chim và theo dõi phản hồi khép kín:
       * Gặp popup 'Thông tin sửa chữa' -> tick 'Không hỏi lại' + bấm sửa chữa (không quan tâm giá).
       * Gặp popup 'Bảo quản' -> bấm 'Bảo quản' -> +1 viên đá -> quay lại tìm cục tiếp theo.
       * Gặp bong bóng đập hụt ('Phải nhắm đánh cho tốt!', 'Không trúng/dính gì cả huhu') ->
         dừng đập, nhích lại gần; nếu hụt liên tiếp (đá giả / kẹt góc) -> bỏ qua và đổi hướng tìm đá khác!
       * Không có chữ đập hụt -> spam liên tục nút đập tới khi vỡ đá.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from adb_client import ADBClient
from blackbox import BlackboxRecorder
from mining_collector import HardExampleCollector, get_shared_collector
from mining_planner import RobotCoveragePlanner, get_shared_planner
import vision
from .harvest_flow import (
    _GameCrashed,
    _StoppedByUser,
    dismiss_notification_permission,
    get_app_root,
    sanitize_secret,
)
from .runtime_guard import RuntimeHealthGuard, is_adb_disconnect_error


class _DailyLimitReached(Exception):
    """Dừng tự động khi đã chạm giới hạn thu thập đá trong ngày ('Hôm nay không thể thu thập thêm gì ở đây nữa!')."""


class MiningState(str, Enum):
    IDLE = "IDLE"
    TELEPORT_ZONE = "TELEPORT_ZONE"
    SEARCH_ROCK = "SEARCH_ROCK"
    APPROACH_AND_MINE = "APPROACH_AND_MINE"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"


ZONE_OBBY = "OBBY_RACE"
ZONE_ZOMBIE = "ZOMBIE_VIRUS"
ZONE_LABELS = {
    ZONE_OBBY: "Obby Race",
    ZONE_ZOMBIE: "Zombie Virus",
}

# Hệ tọa độ GPS chuẩn 960x540 (Gốc (0, 0) = 'Trường học'; +X=Đông, +Y=Nam)
# Lộ trình Obby tối ưu (Đã thu hẹp đồng bộ với bản đồ AI Robot: giữ giữa hành lang cỏ wx=-105
# tránh cọ vách núi Tây -160 / tường Trường học -50, và dừng phía Nam ở wy=50 — KHÔNG tụt xuống Khinh khí cầu!):
OBBY_GPS_WAYPOINTS: List[Tuple[str, int, int]] = [
    ("Khu 5 (sau trường học 1)", -105, -40),
    ("Khu 6 (sau trường học 2 / Khinh khí cầu)", -105, 50),
    ("Khu 4 (sau cổng & khán đài)", -105, -200),
]
ZOMBIE_GPS_WAYPOINTS: List[Tuple[str, int, int]] = [
    ("Zombie 1 (cánh trái trước cổng Nhà Ma)", 105, 260),
    ("Zombie 2 (cánh phải trước cổng Nhà Ma)", 200, 260),
]


# Hằng số xoay camera đo thực tế từ log GPS Play Together 960x540 (468px = 179°, 378px = 156° -> chuẩn 455px / 180°!)
CAMERA_PX_PER_180_DEG: float = 455.0


def _wrap_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class MiningConfig:
    screen_width: int = 960
    screen_height: int = 540
    game_package: str = "com.vng.playtogether"
    max_crash_restarts: int = 3
    poll_interval_sec: float = 0.45
    match_threshold: float = 0.80

    # Chế độ điều hướng chuyển khu:
    # - "robot": AI Robot Hút Bụi (Lưới 55x55 + A* + tự học vật cản/heatmap đá + quét 100% map từ mọi vị trí)
    # - "fixed": Lộ trình cố định Kiểu 1 (Khu 1 -> mẹo tele+đè trái 8s sang Khu 5 -> Khu 6 -> Khu 4 -> Zombie Virus)
    nav_mode: str = "robot"
    # Khu vực bắt đầu: OBBY_RACE hoặc ZOMBIE_VIRUS
    start_zone: str = ZONE_OBBY
    # Mục tiêu số viên đá cần đập (0 = chạy vô hạn tới khi người dùng bấm Dừng)
    max_rocks: int = 0
    # Thời gian tìm/không đập được đá trước khi tự chuyển Obby Race <-> Zombie Virus (giây)
    zone_switch_sec: float = 45.0
    # Thời gian tối đa đập 1 cục đá (giây)
    max_mine_sec: float = 28.0
    # Số lần đập hụt tối đa trên 1 cục đá trước khi coi là đá giả / kẹt góc và bỏ qua
    max_miss_retries: int = 3
    # Số lần chạm giới hạn ngày ('Hôm nay không thể thu thập thêm gì ở đây nữa!' / đập vỡ không ra Bảo quản) trước khi tự dừng
    max_daily_limit_hits: int = 3

    # Tọa độ điều khiển chuẩn 960x540 (tự co giãn theo screen_width/height nếu cần)
    joystick_x: int = 149
    joystick_y: int = 403
    hit_x: int = 763
    hit_y: int = 336
    # Ô hotbar yêu thích chứa búa/cuốc (1-8, mặc định ô #1; 0 = chỉ tự bật ô #1 khi game văng vào lại!)
    hammer_slot: int = 1

    # Bộ bảo vệ RAM & Watchdog dùng chung (riêng tab Đập đá mặc định ~6 giờ mới clean/reboot xả RAM 1 lần)
    auto_reboot_ram_percent: float = 75.0    # Ngưỡng RAM Windows kiểm tra sau khi đủ chu kỳ (0 = tắt)
    auto_reboot_interval_min: float = 360.0  # Tự clean/reboot xả RAM tab Đập đá mỗi 360 phút = 6 giờ (0 = tắt)
    auto_recover_disconnect: bool = True     # Watchdog tự hồi phục khi gặp OOM / rớt ADB

    templates_dir: str = ""

    def resolved_templates_dir(self) -> str:
        return self.templates_dir or os.path.join(get_app_root(), "templates")


@dataclass
class MiningSummary:
    status: str = "Sẵn sàng"  # Sẵn sàng | Đang chạy | Tạm dừng | Xong | Đã dừng | Lỗi
    zone: str = ZONE_OBBY
    rocks_mined: int = 0
    repairs_done: int = 0
    zone_switches: int = 0
    fake_rocks_skipped: int = 0
    daily_limit_hits: int = 0
    last_state: str = MiningState.IDLE.value
    note: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "zone": self.zone,
            "zone_label": ZONE_LABELS.get(self.zone, self.zone),
            "rocks_mined": self.rocks_mined,
            "repairs_done": self.repairs_done,
            "zone_switches": self.zone_switches,
            "fake_rocks_skipped": self.fake_rocks_skipped,
            "daily_limit_hits": self.daily_limit_hits,
            "last_state": self.last_state,
            "note": self.note,
            "updated_at": self.updated_at,
        }


class MiningWorkflow:
    """Máy trạng thái hữu hạn (FSM) Chức năng B — Tự động Tìm & Đập đá."""

    def __init__(
        self,
        adb: ADBClient,
        serial: str,
        config: MiningConfig,
        stop_event: threading.Event,
        log_cb: Optional[Callable[[str, str, str], None]] = None,
        progress_cb: Optional[Callable[[Dict], None]] = None,
        pause_event: Optional[threading.Event] = None,
    ) -> None:
        self.adb = adb
        self.serial = serial
        self.config = config
        self.stop_event = stop_event
        self.pause_event = pause_event
        self._log_cb = log_cb
        self._progress_cb = progress_cb

        self.templates_dir = config.resolved_templates_dir()
        self.state: MiningState = MiningState.IDLE
        start_z = config.start_zone if config.start_zone in (ZONE_OBBY, ZONE_ZOMBIE) else ZONE_OBBY
        self.current_zone: str = start_z
        self.summary = MiningSummary(zone=start_z)
        self._last_fg_check_ts: float = 0.0
        self._paused_accum_sec: float = 0.0
        self._in_popup_guard: bool = False
        self._last_rock_ts: float = time.monotonic()
        self._patrol_idx: int = 0
        self._obby_stage: int = 0  # 0=sang Khu 5 (mẹo tele+trái 8s), 1=sang Khu 6, 2=sang Khu 4 -> sang Zombie
        self._zombie_stage: int = 0  # 0..1 tương ứng 2 điểm GPS tại sân Nhà Ma Zombie Virus
        self._zombie_sweep_done: bool = False
        self._gps_interrupts: int = 0  # Đếm số lần bị đá cắt ngang lúc chuyển khu để ưu tiên thoát vùng cổng hồng
        self._spot_fake_skips: int = 0  # Đếm số lần bỏ qua đá giả/đá trang trí tại cùng 1 chỗ -> >=2 thì sang khu tiếp!
        self._consecutive_aborts: int = 0  # Đếm số lần hủy đập / mất dấu liên tiếp -> >=3 thì quay lưng rời chỗ tránh kẹt 1 tảng đá trang trí!
        self._daily_limit_hits: int = 0  # Đếm số lần liên tiếp chạm giới hạn thu thập đá trong ngày -> >= max_daily_limit_hits thì tự dừng!
        self._cam_heading_rad: float = -math.pi / 2.0  # Góc hướng nhìn camera ước lượng trên bản đồ (0=Đông, +pi/2=Nam, -pi/2=Bắc)
        self._last_gps: Optional[Tuple[int, int]] = None
        self._last_hammer_check_ts: float = 0.0
        self._planner: RobotCoveragePlanner = get_shared_planner()
        self._collector: HardExampleCollector = get_shared_collector()
        self._pending_mine_snapshot: Optional[Tuple[np.ndarray, vision.MatchResult]] = None
        # Ảnh chụp khoảnh khắc đá đang bám bị pet/hàng rào che khuất tạm thời -> chỉ ghi đĩa khi xác nhận hoặc mất dấu
        self._occluded_approach_snapshot: Optional[Tuple[np.ndarray, vision.MatchResult, str]] = None
        self._hit_pos: Tuple[int, int] = (int(config.hit_x), int(config.hit_y))
        self._debug_log_path: str = os.path.join(get_app_root(), "data", "mining_debug.log")
        snap_dir = os.path.join(get_app_root(), "data", "debug_snapshots")
        self._blackbox = BlackboxRecorder(snapshots_dir=snap_dir, serial=self.serial, max_frames=4, min_interval_sec=1.0)

    # ------------------------------------------------------------------
    # Tiện ích nền: log, dừng/tạm dừng, chụp ảnh + lá chắn popup, OpenCV
    # ------------------------------------------------------------------
    def _write_debug_log(self, message: str, level: str = "info") -> None:
        """Ghi nhật ký chi tiết ra data/mining_debug.log (tự xoay vòng khi > 2MB) để soi lỗi chính xác."""
        try:
            os.makedirs(os.path.dirname(self._debug_log_path), exist_ok=True)
            if os.path.isfile(self._debug_log_path) and os.path.getsize(self._debug_log_path) > 2 * 1024 * 1024:
                with open(self._debug_log_path, "r", encoding="utf-8", errors="ignore") as rf:
                    tail = rf.readlines()[-1200:]
                with open(self._debug_log_path, "w", encoding="utf-8") as wf:
                    wf.writelines(tail)
            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            safe = sanitize_secret(message, "")
            with open(self._debug_log_path, "a", encoding="utf-8") as af:
                af.write(f"[{ts}] [{self.serial}] [{self.state.value}] [{level.upper()}] {safe}\n")
        except Exception:
            pass

    def _log(self, message: str, level: str = "info") -> None:
        safe = sanitize_secret(message, "")
        self._write_debug_log(safe, level=level)
        if self._log_cb:
            self._log_cb(safe, self.serial, level)

    def _consume_paused_sec(self) -> float:
        sec = self._paused_accum_sec
        self._paused_accum_sec = 0.0
        return sec

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise _StoppedByUser()
        if self.pause_event is not None and self.pause_event.is_set():
            t0 = time.monotonic()
            self._log(
                f"Đập đá đang TẠM DỪNG ({self.state.value} • {ZONE_LABELS.get(self.current_zone, self.current_zone)}) — "
                "bấm 'Tiếp tục' để chạy tiếp!",
                level="warn",
            )
            while self.pause_event.is_set():
                if self.stop_event.wait(0.15):
                    raise _StoppedByUser()
            dur = time.monotonic() - t0
            self._paused_accum_sec += dur
            self._last_rock_ts += dur
            self._last_fg_check_ts = time.monotonic()
            self._log(f"Tiếp tục Đập đá sau {dur:.1f}s tạm dừng!", level="ok")

    def _wait(self, seconds: float) -> None:
        self._check_stop()
        if seconds <= 0:
            return
        remaining = float(seconds)
        while remaining > 0:
            self._check_stop()
            step = min(0.15, remaining)
            if self.stop_event.wait(step):
                raise _StoppedByUser()
            remaining -= step
        self._check_stop()

    def _set_state(self, new_state: MiningState) -> None:
        self.state = new_state
        self.summary.zone = self.current_zone
        self.summary.last_state = new_state.value
        self.summary.updated_at = datetime.now().strftime("%H:%M:%S")
        self._emit_progress()

    def _emit_progress(self) -> None:
        if not self._progress_cb:
            return
        self.summary.zone = self.current_zone
        self.summary.updated_at = datetime.now().strftime("%H:%M:%S")
        self._progress_cb(self.summary.to_dict())

    def _tpl_path(self, key: str) -> str:
        return os.path.join(self.templates_dir, f"{key}.png")

    def _has_tpl(self, key: str) -> bool:
        return os.path.isfile(self._tpl_path(key))

    def _is_on_launcher(self) -> bool:
        if not hasattr(self.adb, "get_foreground_package"):
            return False
        pkg = (self.adb.get_foreground_package(self.serial) or "").lower()
        return bool(pkg and "launcher" in pkg)

    def _ensure_game_foreground(self, force_check: bool = False) -> bool:
        now = time.monotonic()
        if not force_check and (now - self._last_fg_check_ts) < 10.0:
            return False
        self._last_fg_check_ts = now
        if self._is_on_launcher() and hasattr(self.adb, "launch_app"):
            pkg = self.config.game_package or "com.vng.playtogether"
            self._log(f"Đập đá: phát hiện văng ra màn hình chính -> mở lại {pkg}!", level="warn")
            self.adb.launch_app(self.serial, pkg)
            self._wait(6.0)
            self._last_fg_check_ts = time.monotonic() + 5.0
            return True
        return False

    def _dismiss_unexpected_popup_if_any(self, frame: np.ndarray) -> bool:
        if self._in_popup_guard:
            return False
        if dismiss_notification_permission(self, frame):
            return True
        if vision.has_npc_dialogue_box(frame):
            self._in_popup_guard = True
            try:
                h, w = frame.shape[:2]
                tx, ty = int(w * 0.55), int(h * 0.85)
                self._log(
                    f"Đập đá [{self.state.value}]: phát hiện khung thoại NPC giới thiệu content mới -> bấm ({tx}, {ty}) đi tiếp!",
                    level="info",
                )
                self._tap(tx, ty)
                self._wait(0.45)
                return True
            finally:
                self._in_popup_guard = False
        m_exit = vision.find_exit_game_dialog(frame)
        if m_exit is not None:
            self._in_popup_guard = True
            try:
                self._log(
                    "Đập đá: phát hiện hộp thoại 'Bạn có chắc muốn thoát trò chơi không?' -> bấm ESC/Back (và nút ở lại) đóng ngay!",
                    level="warn",
                )
                self._back()
                self._wait(0.45)
                return True
            finally:
                self._in_popup_guard = False
        tpl = self._tpl_path("btn_popup_close_white_x")
        if os.path.isfile(tpl):
            m_pop = vision.find_unexpected_popup_close_x(frame, tpl)
            if m_pop is not None:
                self._in_popup_guard = True
                try:
                    self._log(
                        f"Đập đá: phát hiện popup ưu đãi bất ngờ -> bấm X trắng ({m_pop.x}, {m_pop.y}) đóng lại!",
                        level="warn",
                    )
                    self._tap(m_pop.x, m_pop.y)
                    self._wait(0.6)
                    return True
                finally:
                    self._in_popup_guard = False
        return False

    def _capture_bgr_fast(self) -> np.ndarray:
        """
        Chụp khung hình tốc độ cực cao (12-20 FPS qua RAW RGBA, bỏ qua dumpsys & Sobel popup)
        dành riêng cho vòng lặp Real-Time Visual Servoing bám cục đá không bị chạy trớ!
        """
        self._check_stop()
        if hasattr(self.adb, "screencap_bgr_fast"):
            frame = self.adb.screencap_bgr_fast(self.serial)
        else:
            frame = vision.decode_png(self.adb.screencap_png(self.serial))
        h, w = frame.shape[:2]
        self.config.screen_width = int(w)
        self.config.screen_height = int(h)
        return frame

    def _capture_bgr(self, check_crash: bool = True) -> np.ndarray:
        self._check_stop()
        if check_crash:
            now = time.monotonic()
            if (now - self._last_fg_check_ts) >= 10.0:
                self._last_fg_check_ts = now
                if self._is_on_launcher():
                    raise _GameCrashed("Game bị văng ra màn hình chính LDPlayer")
        use_fast = bool(getattr(self.adb, "prefer_fast_capture", False) and hasattr(self.adb, "screencap_bgr_fast"))
        for _ in range(12):
            if use_fast:
                frame = self.adb.screencap_bgr_fast(self.serial)
            else:
                png = self.adb.screencap_png(self.serial)
                frame = vision.decode_png(png)
            h, w = frame.shape[:2]
            self.config.screen_width = int(w)
            self.config.screen_height = int(h)
            self._blackbox.record(frame, state=self.state.value)
            if not self._dismiss_unexpected_popup_if_any(frame):
                return frame
        return frame

    def _find(
        self,
        frame: np.ndarray,
        key: str,
        threshold: Optional[float] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[vision.MatchResult]:
        thr = self.config.match_threshold if threshold is None else threshold
        return vision.find_template(frame, self._tpl_path(key), threshold=thr, roi=roi)

    def _template_brightness_ratio(self, frame: np.ndarray, match: vision.MatchResult, key: str) -> float:
        tpl = vision.load_template(self._tpl_path(key))
        if tpl is None:
            return 1.0
        tpl_mean = float(np.mean(tpl))
        if tpl_mean < 10.0:
            return 1.0
        h, w = frame.shape[:2]
        x1 = max(0, match.x - match.w // 2)
        y1 = max(0, match.y - match.h // 2)
        x2 = min(w, x1 + match.w)
        y2 = min(h, y1 + match.h)
        if x2 <= x1 or y2 <= y1:
            return 1.0
        return float(np.mean(frame[y1:y2, x1:x2])) / tpl_mean

    def _find_clear_phone(self, frame: np.ndarray) -> Tuple[Optional[vision.MatchResult], bool]:
        m = self._find(frame, "icon_phone")
        if m is None:
            return None, False
        return m, (self._template_brightness_ratio(frame, m, "icon_phone") < 0.75)

    def _tap(self, x: int, y: int) -> None:
        self._check_stop()
        self.adb.tap(self.serial, int(x), int(y))

    def _back(self) -> None:
        self._check_stop()
        self.adb.keyevent(self.serial, "KEYCODE_BACK")

    def _swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        self._check_stop()
        self.adb.swipe(self.serial, int(x1), int(y1), int(x2), int(y2), duration_ms=int(duration_ms))

    def _move_joystick(self, dx: int, dy: int, duration_ms: int = 550) -> None:
        """
        Di chuyển nhân vật bằng Joystick theo vector hướng tương đối (dx, dy):
        - dy < 0: kéo LÊN (tiến về phía hướng camera đang nhìn)
        - dx < 0 / dx > 0: nghiêng sang TRÁI / PHẢI
        Dùng touch_down -> touch_move -> wait -> touch_up để đẩy kịch tốc độ ngay lập tức
        (fallback hold_joystick với offset tương đối (off_x, off_y) nếu ADB không có motionevent).
        """
        self._check_stop()
        jx = int(self.config.joystick_x)
        jy = int(self.config.joystick_y)
        mag = math.hypot(dx, dy)
        if mag < 1.0:
            return
        radius = 85.0
        off_x = int(round((dx / mag) * radius))
        off_y = int(round((dy / mag) * radius))
        tx = max(12, min(self.config.screen_width - 12, jx + off_x))
        ty = max(12, min(self.config.screen_height - 12, jy + off_y))
        if hasattr(self.adb, "touch_down") and hasattr(self.adb, "touch_move") and hasattr(self.adb, "touch_up"):
            self.adb.touch_down(self.serial, jx, jy)
            try:
                self.adb.touch_move(self.serial, tx, ty)
                self._wait(max(0.08, float(duration_ms) / 1000.0))
            finally:
                try:
                    self.adb.touch_up(self.serial, tx, ty)
                except Exception:
                    pass
        elif hasattr(self.adb, "hold_joystick"):
            # LƯU Ý: hold_joystick nhận OFFSET tương đối (off_x, off_y), KHÔNG phải tọa độ tuyệt đối!
            self.adb.hold_joystick(self.serial, jx, jy, tx - jx, ty - jy, duration_ms=int(duration_ms))
        else:
            self.adb.swipe(self.serial, jx, jy, tx, ty, duration_ms=int(duration_ms))

    def _rotate_camera(self, delta_x: int = 260, duration_ms: int = 260, y_ratio: float = 0.20) -> None:
        """
        Kéo ngang trên VÙNG TRỜI TRỐNG phía trên đầu nhân vật (y = 20%h, x trong [24%..68%w])
        để KHÔNG BAO GIỜ chạm trúng đầu nhân vật hay cụm icon sự kiện bên phải!
        Quy luật vật lý chứng minh 100% từ log Play Together (Bản đồ +X=Đông, +Y=Nam, góc + = CW):
        - delta_x > 0 (vuốt TRÁI -> PHẢI, x2 > x1): đưa vật thể bên PHẢI vào giữa -> camera quay PHẢI (+CW, góc TĂNG).
        - delta_x < 0 (vuốt PHẢI -> TRÁI, x2 < x1): đưa vật thể bên TRÁI vào giữa -> camera quay TRÁI (-CCW, góc GIẢM).
        """
        w, h = self.config.screen_width, self.config.screen_height
        cy = int(h * y_ratio)
        cx = int(w * 0.46)
        x1 = max(int(w * 0.24), min(int(w * 0.68), cx - delta_x // 2))
        x2 = max(int(w * 0.24), min(int(w * 0.68), cx + delta_x // 2))
        self._swipe(x1, cy, x2, cy, duration_ms=duration_ms)
        # Vuốt trái->phải (x2 > x1) => góc hướng nhìn TĂNG (+CW); 455px = 180°
        self._cam_heading_rad = _wrap_pi(self._cam_heading_rad + (float(x2 - x1) / CAMERA_PX_PER_180_DEG) * math.pi)

    def _rotate_camera_by_rad(self, delta_rad: float) -> None:
        """Xoay camera chính xác theo góc radian mong muốn (+CW -> vuốt TRÁI->PHẢI / -CCW -> vuốt PHẢI->TRÁI)."""
        d = _wrap_pi(delta_rad)
        if abs(d) < math.radians(10.0):
            return
        total_dx = int(round((d / math.pi) * CAMERA_PX_PER_180_DEG))
        rem = total_dx
        while abs(rem) >= 18:
            step = max(-220, min(220, rem))
            self._rotate_camera(delta_x=step, duration_ms=260)
            rem -= step
            self._wait(0.16)

    def _center_rock_on_screen(
        self,
        rock: vision.MatchResult,
        w: int,
        h: int,
        max_steps: int = 3,
    ) -> Optional[vision.MatchResult]:
        """
        Thuật toán 'Đưa cục đá vào thẳng hàng trước mặt nhân vật -> Chạy thẳng 1 đường tới chạm đá':
        - Đo trực tiếp từ log thực chiến Play Together 960x540 (8 mẫu sạch):
          1px vuốt ngang dịch vật thể ~2.55px trên màn hình theo chiều NGƯỢC chiều vuốt!
          * Đá bên PHẢI (err_x > 0) -> vuốt TRÁI->PHẢI (swipe_dx > 0) để đưa đá trôi sang TRÁI vào tâm x=480!
          * Đá bên TRÁI (err_x < 0) -> vuốt PHẢI->TRÁI (swipe_dx < 0) để đưa đá trôi sang PHẢI vào tâm x=480!
        - Chống lỗi ĐẦU NHÂN VẬT CHE ĐÁ ở trung tâm (x trong [425..535]):
          1. Khi |err_x| <= 66px (đã nằm gọn trong hành lang chạy thẳng ±72px) -> DỪNG CĂN GIỮA và chạy thẳng luôn,
             KHÔNG cố đẩy cục đá chui tọt vào sau đầu nhân vật!
          2. Nếu vừa vuốt xong mà đá biến mất đúng lúc vị trí dự kiến rơi vào vùng bóng đầu nhân vật [410..550] ->
             xác nhận đá ĐÃ VÀO THẲNG SAU ĐẦU NHÂN VẬT và trả về vị trí dự kiến để chạy thẳng tới trước cho đá lộ ra!
        """
        char_x = w * 0.50
        cur = rock
        swipe_y_ratio = 0.20
        for step in range(1, max_steps + 1):
            err_x = float(cur.x) - char_x
            if abs(err_x) <= 66.0:
                return cur
            # Đá bên phải (err_x > 0) => vuốt TRÁI->PHẢI (swipe_dx > 0)
            swipe_dx = int(round(err_x * 0.30))
            if abs(swipe_dx) < 12:
                swipe_dx = 12 if err_x > 0 else -12
            swipe_dx = max(-125, min(125, swipe_dx))
            prev_x = cur.x
            pred_x = float(cur.x) - float(swipe_dx) * 2.55
            self._log(
                f"Căn giữa cục đá (nhịp {step}/{max_steps}): x={cur.x} (lệch {err_x:+.0f}px) -> vuốt ngang {swipe_dx:+d}px",
                level="info",
            )
            self._rotate_camera(delta_x=swipe_dx, duration_ms=220, y_ratio=swipe_y_ratio)
            self._wait(0.16)
            fr = self._capture_bgr_fast()
            if self._handle_mining_popups(fr):
                return None
            rocks = self._filter_mineable_rocks(vision.find_mining_rocks(fr, conf_threshold=0.25), w, h)
            if not rocks:
                self._wait(0.14)
                fr = self._capture_bgr_fast()
                if self._handle_mining_popups(fr):
                    return None
                rocks = self._filter_mineable_rocks(vision.find_mining_rocks(fr, conf_threshold=0.25), w, h)
                if not rocks:
                    # Kiểm tra có phải đá vừa trôi vào đúng sau đầu nhân vật ở giữa màn hình không!
                    if (w * 0.41) <= pred_x <= (w * 0.59) and cur.y <= int(h * 0.68):
                        occluded = vision.MatchResult(
                            x=int(round(max(w * 0.44, min(w * 0.56, pred_x)))),
                            y=cur.y,
                            w=cur.w,
                            h=cur.h,
                            score=cur.score,
                            label=cur.label,
                        )
                        self._log(
                            f"Đá vừa trôi vào sau đầu nhân vật ở giữa (dự kiến x={occluded.x}) -> chạy thẳng tới để đá lộ ra!",
                            level="info",
                        )
                        return occluded
                    return None
            cur = min(rocks, key=lambda r: abs(r.x - char_x) + abs(r.y - cur.y) * 0.35)
            # Nếu Unity bỏ qua 1 nhịp swipe (đá đứng im) -> đổi nhẹ cao độ vùng vuốt ở nhịp kế để ăn chắc 100%!
            if abs(cur.x - prev_x) <= 4:
                swipe_y_ratio = 0.27 if swipe_y_ratio < 0.24 else 0.18
            if self._is_close_enough_to_mine(cur, w, h):
                return cur
        return cur

    def _tilt_camera(self, delta_y: int = -24, duration_ms: int = 180) -> None:
        """
        Nghiêng nhẹ góc nhìn dọc của camera trong Play Together:
        - delta_y < 0 (vuốt TỪ DƯỚI LÊN, y1 > y2): nâng camera nhẹ lên góc nhìn từ trên cao chiếu xuống thoáng đẹp.
        - delta_y > 0 (vuốt TỪ TRÊN XUỐNG, y1 < y2): hạ thấp camera.
        """
        w, h = self.config.screen_width, self.config.screen_height
        cx = int(w * 0.50)
        cy = int(h * 0.44)
        y1 = max(int(h * 0.16), min(int(h * 0.78), cy - delta_y // 2))
        y2 = max(int(h * 0.16), min(int(h * 0.78), cy + delta_y // 2))
        self._swipe(cx, y1, cx, y2, duration_ms=duration_ms)

    def _handle_mining_popups(self, frame: np.ndarray) -> str:
        """
        Kiểm tra và xử lý tức thì 2 popup đặc thù khi đập đá:
        - 'repair': Popup 'Thông tin sửa chữa' -> tick 'Không hỏi lại' (nếu chưa tick) + bấm sửa chữa.
        - 'store': Popup kết quả đập đá -> bấm nút 'Bảo quản' (+1 viên đá).
        - '': Không có popup nào.
        """
        m_exit = vision.find_exit_game_dialog(frame)
        if m_exit is not None:
            self._log(
                "Phát hiện hộp thoại 'Thoát trò chơi?' -> bấm ESC/Back đóng lại ngay để tiếp tục!",
                level="warn",
            )
            self._back()
            self._wait(0.45)
            return "exit_dismissed"

        rep = vision.find_mining_repair_dialog(frame)
        if rep is not None:
            if not rep.get("checked", False):
                cx, cy = rep["checkbox"]
                self._tap(cx, cy)
                self._log(f"Popup Sửa chữa: tick 'Không hỏi lại' ({cx}, {cy})", level="ok")
                self._wait(0.35)
            bx, by = rep["button"]
            self._tap(bx, by)
            self.summary.repairs_done += 1
            self._emit_progress()
            self._log(
                f"Popup Sửa chữa: bấm Sửa chữa tự động ({bx}, {by}) [Tổng sửa: {self.summary.repairs_done}]",
                level="ok",
            )
            self._wait(0.85)
            return "repair"

        m_store = vision.find_mining_store_button(frame)
        if m_store is not None:
            self._tap(m_store.x, m_store.y)
            self.summary.rocks_mined += 1
            self._daily_limit_hits = 0
            self.summary.daily_limit_hits = 0
            self._last_rock_ts = time.monotonic()
            self._spot_fake_skips = 0
            self._consecutive_aborts = 0
            if self._last_gps is not None:
                self._planner.record_rock_mined(self.current_zone, self._last_gps[0], self._last_gps[1])
            # Active Learning: đá đã được game xác nhận 100% là ĐÁ THẬT (hiện Bảo quản)!
            # 1) Nếu trong lúc áp sát cục đá này từng bị pet / hàng rào che khuất 1 nhịp rồi tìm lại đập được ->
            #    lưu ngay khoảnh khắc bị che đó (ảnh vàng để dạy model bắt đá khi dẫn pet / sau hàng rào Zombie!).
            if self._occluded_approach_snapshot is not None:
                occ_fr, occ_rk, occ_cat = self._occluded_approach_snapshot
                self._occluded_approach_snapshot = None
                occ_cls = 1 if occ_rk.label == "yolo_rock_hit" else 0
                saved_occ = self._collector.record(
                    occ_fr,
                    category=occ_cat,
                    serial=self.serial,
                    zone=self.current_zone,
                    boxes=[(occ_cls, occ_rk.x, occ_rk.y, occ_rk.w, occ_rk.h)],
                    score=occ_rk.score,
                    note=f"Đá thật bị che khuất lúc áp sát ({occ_cat}, {occ_rk.label} {occ_rk.score:.2f})",
                )
                if saved_occ:
                    self._log(f"Active Learning: đã lưu ảnh đá bị che ({occ_cat}) -> {saved_occ}", level="info")

            # 2) Lưu khung hình xác nhận trước khi đập:
            #    - Tại khu Nhà ma Zombie: gom toàn bộ đá thật (conf < 0.90) để bổ sung dữ liệu góc hàng rào/sân Zombie.
            #    - Vùng trung tâm gần nhân vật/pet mà conf < 0.78 -> gắn tag `pet_occluded`.
            #    - Còn lại nếu conf < 0.72 -> gắn tag `low_conf_mined`.
            if self._pending_mine_snapshot is not None:
                snap_fr, snap_rk = self._pending_mine_snapshot
                self._pending_mine_snapshot = None
                if snap_rk.label in ("yolo_rock_far", "yolo_rock_hit"):
                    cls_id = 1 if snap_rk.label == "yolo_rock_hit" else 0
                    sh, sw = snap_fr.shape[:2]
                    in_pet_zone = (
                        int(sw * 0.28) <= snap_rk.x <= int(sw * 0.72)
                        and (snap_rk.y + snap_rk.h // 2) >= int(sh * 0.56)
                    )
                    he_cat: Optional[str] = None
                    if self.current_zone == ZONE_ZOMBIE and snap_rk.score < 0.90:
                        he_cat = "zombie_mined"
                    elif in_pet_zone and snap_rk.score < 0.78:
                        he_cat = "pet_occluded"
                    elif snap_rk.score < 0.72:
                        he_cat = "low_conf_mined"
                    if he_cat is not None:
                        saved_he = self._collector.record(
                            snap_fr,
                            category=he_cat,
                            serial=self.serial,
                            zone=self.current_zone,
                            boxes=[(cls_id, snap_rk.x, snap_rk.y, snap_rk.w, snap_rk.h)],
                            score=snap_rk.score,
                            note=f"Đá thật đập vỡ ({he_cat}, AI conf={snap_rk.score:.2f}, {snap_rk.label})",
                        )
                        if saved_he:
                            self._log(
                                f"Active Learning: đã lưu mẫu đá ({he_cat}, conf={snap_rk.score:.2f}) -> {saved_he}",
                                level="info",
                            )
            self._emit_progress()
            self._log(
                f"Đập xong cục đá! Bấm 'Bảo quản' ({m_store.x}, {m_store.y}) -> Tổng: {self.summary.rocks_mined} viên",
                level="ok",
            )
            self._wait(0.65)
            return "store"

        return ""

    def _has_hammer_icon(self, frame: np.ndarray) -> bool:
        """
        Kiểm tra nhân vật đang cầm búa trên tay (chống mù trên nền tuyết trắng chói ban ngày):
        - Khớp biểu tượng khai thác cuốc chim `btn_mine_hit` (threshold 0.62)
        - HOẶC khớp nút tròn 'X' cất công cụ `btn_mine_unequip_x` ngay dưới-trái nút khai thác (threshold 0.46)
          — nút 'X' luôn xuất hiện khi đang cầm búa (kể cả trên tuyết trắng + cầu thang!) và biến mất khi không cầm búa!
        """
        h, w = frame.shape[:2]
        hit_roi = (int(w * 0.68), int(h * 0.48), int(w * 0.90), int(h * 0.78))
        if self._has_tpl("btn_mine_hit"):
            m_hit = self._find(frame, "btn_mine_hit", threshold=0.62, roi=hit_roi)
            if m_hit is not None:
                self._hit_pos = (m_hit.x, m_hit.y)
                return True
        if self._has_tpl("btn_mine_unequip_x"):
            x_roi = (int(w * 0.72), int(h * 0.69), int(w * 0.80), int(h * 0.83))
            m_x = self._find(frame, "btn_mine_unequip_x", threshold=0.46, roi=x_roi)
            if m_x is not None:
                return True
        return False

    def _ensure_hammer_equipped(
        self,
        frame: Optional[np.ndarray] = None,
        *,
        force_slot_fallback: bool = False,
    ) -> bool:
        """
        Đảm bảo nhân vật luôn cầm búa/cuốc trên tay (đặc biệt sau khi game văng vào lại hoặc mất búa):
        1. Nếu đã thấy biểu tượng khai thác (`btn_mine_hit`) hoặc nút 'X' cất công cụ (`btn_mine_unequip_x`) -> đang cầm búa rồi!
        2. Nếu chưa thấy búa:
           - Chỉ thao tác hàng chờ yêu thích khi đang đứng ở Sảnh/Plaza sạch (có `icon_phone` sáng, không phải đang mở Bản đồ/loading).
           - Kiểm tra nút Ngôi sao yêu thích (709, 510):
             * Nếu TỐI MÀU (hàng chờ yêu thích chưa bật) -> bấm Ngôi sao mở hàng chờ trước, đợi 0.5s rồi bấm ô búa `#slot` (304, 510).
             * Nếu ĐANG SÁNG (hàng chờ yêu thích đã bật sẵn) -> bấm THẲNG vào ô búa `#slot`!
        """
        if not self._has_tpl("btn_mine_hit") and not self._has_tpl("btn_mine_unequip_x"):
            return True
        cur = frame if frame is not None else self._capture_bgr()
        self._last_hammer_check_ts = time.monotonic()
        if self._has_hammer_icon(cur):
            return True

        # Nếu đang có popup Bảo quản / Sửa chữa / Thoát game che mất nút khai thác -> xử lý popup trước rồi kiểm tra lại
        if self._handle_mining_popups(cur):
            cur = self._capture_bgr()
            if self._has_hammer_icon(cur):
                return True

        slot = int(self.config.hammer_slot or 0)
        if not (1 <= slot <= 8):
            if force_slot_fallback:
                slot = 1
            else:
                return False

        # Bảo vệ an toàn: chỉ bấm hàng chờ yêu thích khi đang ở Sảnh/Plaza sạch (icon Điện thoại sáng rõ!)
        if self._has_tpl("icon_phone"):
            m_phone, dimmed = self._find_clear_phone(cur)
            if m_phone is None or dimmed:
                return False

        h, w = cur.shape[:2]
        # Đo chính xác trên 960x540: ô yêu thích #1 tâm tại (304, 510), mỗi ô cách ~5.0%w; nút Ngôi sao tại (709, 510)
        sx = int(w * (0.317 + (slot - 1) * 0.050))
        sy = int(h * 0.945)
        star_x, star_y = int(w * 0.739), int(h * 0.945)

        for attempt in range(2):
            star_bright = vision.is_hotbar_star_bright(cur)
            if not star_bright:
                self._log(
                    f"Chưa cầm búa & hàng chờ yêu thích đang TẮT -> bấm Ngôi sao ({star_x}, {star_y}) mở hàng chờ rồi chọn búa ô #{slot}!",
                    level="warn",
                )
                self._tap(star_x, star_y)
                self._wait(0.50)
            else:
                self._log(
                    f"Chưa cầm búa (hàng chờ yêu thích đang BẬT) -> chọn thẳng ô búa #{slot} ({sx}, {sy})!",
                    level="warn",
                )

            self._tap(sx, sy)
            self._wait(0.65)
            cur = self._capture_bgr()
            if self._has_hammer_icon(cur):
                self._log(f"Đã cầm lại búa thành công (ô #{slot})!", level="ok")
                return True
            if attempt == 0:
                self._wait(0.35)
        return False

    def _wait_lobby_ready_after_relaunch(self, timeout_sec: float = 80.0) -> bool:
        """
        Đợi game Play Together tải xong hoàn toàn sau khi văng mở lại:
        - Tự chạm giữa màn hình chào / đóng các popup sự kiện/thông báo bằng nút X hoặc Back an toàn
          cho tới khi thấy icon Điện thoại sáng rõ 2 nhịp liên tiếp.
        - Khi đã vào Sảnh -> kiểm tra & tự cầm búa từ hàng chờ yêu thích ngay!
        """
        deadline = time.monotonic() + float(timeout_sec)
        clear_hits = 0
        self._log("Đang chờ game tải lại vào Sảnh sau khi văng (tự đóng popup & cầm lại búa)...", level="info")
        while time.monotonic() < deadline:
            self._check_stop()
            fr = self._capture_bgr()
            if self._handle_mining_popups(fr):
                clear_hits = 0
                continue
            m_phone, dimmed = self._find_clear_phone(fr)
            if m_phone is not None and not dimmed:
                clear_hits += 1
                if clear_hits >= 2:
                    self._log("Game đã vào lại Sảnh ổn định -> kiểm tra cầm búa!", level="ok")
                    self._ensure_hammer_equipped(fr, force_slot_fallback=True)
                    return True
                self._wait(0.6)
                continue
            clear_hits = 0
            # Thử đóng popup ưu đãi/thông báo đầu game nếu có, hoặc tap giữa màn chào
            if self._dismiss_unexpected_popup_if_any(fr):
                self._wait(0.8)
                continue
            h, w = fr.shape[:2]
            # Chạm nhẹ vùng an toàn phía dưới-giữa (bỏ qua màn hình "Chạm để bắt đầu")
            self._tap(int(w * 0.50), int(h * 0.82))
            self._wait(2.2)
        return False

    # ------------------------------------------------------------------
    # State 1: TELEPORT_ZONE (Điện thoại -> Chơi game -> Obby Race / Zombie Virus)
    # ------------------------------------------------------------------
    def _state_teleport_zone(self, target_zone: str, *, skip_post_move: bool = False) -> bool:
        self.current_zone = target_zone
        self._set_state(MiningState.TELEPORT_ZONE)
        zone_name = ZONE_LABELS.get(target_zone, target_zone)
        self._log(f"Chuyển khu vực Đập đá sang '{zone_name}'...", level="info")

        # 1. Mở Điện thoại (hoặc thoát popup nếu đang bị che)
        opened_phone = False
        for _ in range(10):
            frame = self._capture_bgr()
            if self._handle_mining_popups(frame):
                continue

            # Kiểm tra định kỳ mỗi 18s xem nhân vật còn cầm búa không -> nếu mất búa tự mở hàng chờ yêu thích cầm lại!
            if (time.monotonic() - self._last_hammer_check_ts) >= 18.0:
                if not self._has_hammer_icon(frame):
                    self._ensure_hammer_equipped(frame, force_slot_fallback=True)
                    frame = self._capture_bgr()
                else:
                    self._last_hammer_check_ts = time.monotonic()
            if self._has_tpl("btn_phone_games") and self._find(frame, "btn_phone_games", threshold=0.72):
                opened_phone = True
                break
            m_phone, dimmed = self._find_clear_phone(frame)
            if m_phone and not dimmed:
                self._tap(m_phone.x, m_phone.y)
                self._wait(0.95)
                opened_phone = True
                break
            self._back()
            self._wait(0.8)

        if not opened_phone:
            self._log("Không mở được Điện thoại để chuyển khu vực -> thử tiếp ở vị trí hiện tại", level="warn")
            return False

        # 2. Bấm icon 'Chơi game' trong Điện thoại
        w, h = self.config.screen_width, self.config.screen_height
        entered_games = False
        for attempt in range(4):
            frame = self._capture_bgr()
            if self._has_tpl("game_obby_race") and self._find(frame, "game_obby_race", threshold=0.72):
                entered_games = True
                break
            if self._has_tpl("game_zombie_virus") and self._find(frame, "game_zombie_virus", threshold=0.72):
                entered_games = True
                break
            m_games = self._find(frame, "btn_phone_games", threshold=0.72) if self._has_tpl("btn_phone_games") else None
            if m_games:
                self._tap(m_games.x, m_games.y)
                self._log(f"Mở mục 'Chơi game' ({m_games.x}, {m_games.y})", level="info")
                self._wait(1.2)
                entered_games = True
                break
            if attempt == 2:
                # Fallback tọa độ icon 'Chơi game' (góc trên trái bảng Điện thoại)
                self._tap(int(w * 0.717), int(h * 0.180))
                self._wait(1.2)
                entered_games = True
                break
            self._wait(0.5)

        if not entered_games:
            return False

        # 3. Tìm & bấm thẻ Obby Race hoặc Zombie Virus
        tpl_key = "game_obby_race" if target_zone == ZONE_OBBY else "game_zombie_virus"
        card_match = None
        for scroll_step in range(6):
            frame = self._capture_bgr()
            card_match = self._find(frame, tpl_key, threshold=0.72) if self._has_tpl(tpl_key) else None
            if card_match is not None:
                break
            if target_zone == ZONE_ZOMBIE:
                # Kéo sang phải (vuốt từ phải sang trái) để lộ Zombie Virus
                self._swipe(int(w * 0.84), int(h * 0.52), int(w * 0.22), int(h * 0.52), duration_ms=420)
            else:
                # Kéo về đầu danh sách (vuốt từ trái sang phải) để thấy Obby Race
                self._swipe(int(w * 0.22), int(h * 0.52), int(w * 0.84), int(h * 0.52), duration_ms=420)
            self._wait(0.65)

        if card_match is None:
            self._log(f"Không tìm thấy thẻ '{zone_name}' trong màn Chọn game -> quay lại Sảnh", level="warn")
            self._back()
            self._wait(0.8)
            return False

        self._tap(card_match.x, card_match.y)
        self._log(f"Chọn '{zone_name}' ({card_match.x}, {card_match.y}) -> đợi dịch chuyển tới khu vực...", level="ok")
        self._wait(2.2)

        # Kiểm tra chắc chắn thẻ Chọn game đã đóng (tránh bấm trượt khiến đứng nguyên ở map cũ!)
        if self._has_tpl(tpl_key):
            chk_fr = self._capture_bgr()
            still_card = self._find(chk_fr, tpl_key, threshold=0.72)
            if still_card is not None:
                self._log(f"Thẻ '{zone_name}' vẫn còn trên màn hình -> bấm lại ({still_card.x}, {still_card.y})!", level="warn")
                self._tap(still_card.x, still_card.y)
                self._wait(2.2)

        # 4. Đợi dịch chuyển xong (thấy icon Điện thoại sáng rõ ổn định 2 nhịp liên tiếp để không thoát sớm khi game mới bắt đầu load!)
        deadline = time.monotonic() + 25.0
        clear_hits = 0
        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            m_phone, dimmed = self._find_clear_phone(frame)
            if m_phone and not dimmed:
                clear_hits += 1
                if clear_hits >= 2:
                    break
                self._wait(0.40)
                continue
            clear_hits = 0
            self._wait(0.50)

        self._wait(0.6)
        if target_zone == ZONE_OBBY:
            # KHÔNG tự vuốt dọc chỉnh góc camera (tránh bị lệch góc nhìn mỗi khi Stop/Start lại!)
            if not skip_post_move:
                self._log("Obby Race: giữ nguyên góc camera & lùi 2.0s thoát cổng hồng -> vào Khu 1...", level="info")
                self._move_joystick(0, 85, duration_ms=2000)
                self._wait(0.25)
                self._obby_stage = 0
            self._gps_interrupts = 0
            self._spot_fake_skips = 0
            self._consecutive_aborts = 0
            # Khi tele Obby, camera nhìn về hướng Bắc (vào cổng hồng = -90° = -pi/2)
            self._cam_heading_rad = -math.pi / 2.0
            self._last_gps = (-55, -275)
        else:
            # Tele tới khu Zombie Virus -> giữ nguyên góc camera, chỉ lùi ra 1.0s khỏi cửa Nhà Ma!
            self._log("Zombie Virus: giữ nguyên góc camera & lùi ra 1.0s khỏi cửa Nhà Ma...", level="info")
            self._move_joystick(0, 85, duration_ms=1000)
            self._wait(0.25)
            self._zombie_stage = 0
            self._zombie_sweep_done = False
            self._spot_fake_skips = 0
            self._consecutive_aborts = 0
            self._cam_heading_rad = -math.pi / 2.0
            self._last_gps = (152, 310)

        self._ensure_hammer_equipped(force_slot_fallback=True)
        self._last_rock_ts = time.monotonic()
        self._patrol_idx = 0
        self._log(f"Đã tới khu vực '{zone_name}' — sẵn sàng tìm & đập đá!", level="ok")
        return True

    # ------------------------------------------------------------------
    # State 2: SEARCH_ROCK (Lộ trình 6 khu Obby Race -> Zombie Virus + Quét AI real-time + Né cổng hồng!)
    # ------------------------------------------------------------------
    def _avoid_pink_portal_if_ahead(self, frame: np.ndarray) -> bool:
        """
        Thoát dứt khoát khu vực kẹt 'Cổng màu hồng' ở Obby Race:
        nếu cổng tím-hồng chiếm >= 20% phía trước -> lùi mạnh 1.3s rút khỏi rào cam + xoay 150° quay lưng lại cổng
        + bước ra khoảng trống 0.9s để KHÔNG BAO GIỜ bị kẹt luẩn quẩn trước cổng hồng!
        """
        if self.current_zone != ZONE_OBBY:
            return False
        haz = vision.detect_pink_portal_hazard(frame)
        if haz is None:
            return False
        side = str(haz.get("side", "center"))
        ratio = float(haz.get("ratio", 0.0))
        # CHỈ né khi Cổng Hồng thật sự dí sát chắn CHÍNH DIỆN (center >= 34%) ->
        # thu hẹp phạm vi né để KHÔNG bỏ lỡ các cục đá đứng ngay phía trước cổng hồng!
        if side == "center" and ratio >= 0.34:
            self._log(
                f"Phát hiện Cổng màu hồng dí sát chính diện ({ratio:.0%}) -> lùi 0.9s + xoay 150° quay lưng thoát cổng!",
                level="warn",
            )
            self._move_joystick(0, 85, duration_ms=900)
            self._wait(0.15)
            self._rotate_camera(delta_x=195, duration_ms=240)
            self._wait(0.14)
            self._rotate_camera(delta_x=195, duration_ms=240)
            self._wait(0.15)
            self._move_joystick(0, -85, duration_ms=800)
            self._wait(0.18)
            return True
        return False

    def _move_scanning_for_rocks(
        self,
        dx: int,
        dy: int,
        duration_sec: float,
        *,
        label: str = "di chuyển",
        avoid_portal: bool = True,
        only_hit_rocks: bool = False,
        scan_delay_sec: float = 0.0,
    ) -> Optional[vision.MatchResult]:
        """
        Vừa chạy theo lộ trình (giữ Joystick liên tục) VỪA quét AI real-time (~12 FPS):
        - Hễ thoáng thấy cục đá trên đường -> PHANH NGAY (touch_up) và trả về cục đá để đập luôn!
        - Nếu gặp Cổng màu hồng phía trước -> tự bẻ lái né ra.
        - Nếu phát hiện kẹt tường/vật cản (frame_diff < 2.5 suốt 1.4s) -> lách sang bên rồi chạy tiếp!
        """
        self._check_stop()
        jx, jy = int(self.config.joystick_x), int(self.config.joystick_y)
        mag = math.hypot(dx, dy)
        if mag < 1.0 or duration_sec <= 0.05:
            return None
        radius = 85.0
        tx = max(12, min(self.config.screen_width - 12, jx + int(round((dx / mag) * radius))))
        ty = max(12, min(self.config.screen_height - 12, jy + int(round((dy / mag) * radius))))

        use_rt = (
            hasattr(self.adb, "touch_down")
            and hasattr(self.adb, "touch_move")
            and hasattr(self.adb, "touch_up")
        )
        if not use_rt:
            # Fallback cho ADB không hỗ trợ motionevent: chia chặng nhỏ 1.2s để vẫn quét được đá giữa đường
            rem = float(duration_sec)
            while rem > 0.05:
                step_s = min(1.2, rem)
                self._move_joystick(dx, dy, duration_ms=int(step_s * 1000))
                rem -= step_s
                fr = self._capture_bgr_fast()
                if self._handle_mining_popups(fr):
                    continue
                rocks = self._filter_mineable_rocks(
                    vision.find_mining_rocks(fr, conf_threshold=0.45), fr.shape[1], fr.shape[0], frame=fr
                )
                if only_hit_rocks:
                    rocks = [r for r in rocks if r.label == "yolo_rock_hit"]
                if rocks:
                    return rocks[0]
                if avoid_portal and self._avoid_pink_portal_if_ahead(fr):
                    return None
            return None

        t_start = time.monotonic()
        t_end = t_start + float(duration_sec)
        last_diff_ts = t_start
        ref_frame = None
        holding = False
        try:
            self.adb.touch_down(self.serial, jx, jy)
            holding = True
            self.adb.touch_move(self.serial, tx, ty)
            while time.monotonic() < t_end:
                self._check_stop()
                paused_extra = self._consume_paused_sec()
                if paused_extra > 0:
                    t_end += paused_extra
                    t_start += paused_extra
                    self.adb.touch_down(self.serial, jx, jy)
                    holding = True
                    self.adb.touch_move(self.serial, tx, ty)

                fr = self._capture_bgr_fast()
                if vision.find_mining_repair_dialog(fr) is not None or vision.find_mining_store_button(fr) is not None:
                    self.adb.touch_up(self.serial, tx, ty)
                    holding = False
                    self._handle_mining_popups(fr)
                    return None

                if (time.monotonic() - t_start) >= float(scan_delay_sec):
                    rocks = self._filter_mineable_rocks(
                        vision.find_mining_rocks(fr, conf_threshold=0.45), fr.shape[1], fr.shape[0], frame=fr
                    )
                    if only_hit_rocks:
                        rocks = [r for r in rocks if r.label == "yolo_rock_hit"]
                else:
                    rocks = []
                if rocks:
                    # Nếu đang nhìn thẳng Cổng màu hồng mà cục đá chỉ là đá xa nằm vùng trên -> bỏ qua không lao vào cổng!
                    r0 = rocks[0]
                    haz_now = vision.detect_pink_portal_hazard(fr) if (avoid_portal and self.current_zone == ZONE_OBBY) else None
                    if not (
                        haz_now is not None
                        and float(haz_now["ratio"]) >= 0.36
                        and r0.label != "yolo_rock_hit"
                        and r0.y < int(fr.shape[0] * 0.56)
                    ):
                        self.adb.touch_up(self.serial, tx, ty)
                        holding = False
                        self._log(
                            f"Đang {label} -> AI bắt gặp cục đá ({r0.x}, {r0.y}) [{r0.label} {r0.score:.2f}] -> phanh đập ngay!",
                            level="ok",
                        )
                        return r0

                if avoid_portal and self.current_zone == ZONE_OBBY:
                    haz = vision.detect_pink_portal_hazard(fr)
                    if haz is not None and haz["side"] == "center" and float(haz["ratio"]) >= 0.34:
                        self.adb.touch_up(self.serial, tx, ty)
                        holding = False
                        self._avoid_pink_portal_if_ahead(fr)
                        return None

                # Kiểm tra kẹt vật cản mỗi 1.4s trong lúc chạy đường dài
                now = time.monotonic()
                if ref_frame is None:
                    ref_frame = fr
                    last_diff_ts = now
                elif (now - last_diff_ts) >= 1.4:
                    diff = vision.compute_frame_diff(ref_frame, fr)
                    ref_frame = fr
                    last_diff_ts = now
                    if diff < 2.5:
                        self.adb.touch_up(self.serial, tx, ty)
                        holding = False
                        self._log(f"Vướng vật cản khi {label} -> xoay lách sang bên rồi đi tiếp!", level="warn")
                        self._rotate_camera(delta_x=-210 if (self._patrol_idx % 2 == 0) else 210, duration_ms=230)
                        self._wait(0.15)
                        self.adb.touch_down(self.serial, jx, jy)
                        holding = True
                        self.adb.touch_move(self.serial, tx, ty)
        finally:
            if holding:
                try:
                    self.adb.touch_up(self.serial, tx, ty)
                except Exception:
                    pass
        self._wait(0.18)
        return None

    def _find_map_icon(self, frame: np.ndarray) -> Optional[vision.MatchResult]:
        """
        Tìm icon 'Bản đồ' ở góc trên phải BẤT CHẤP NỀN SÁNG HAY BAN ĐÊM TỐI ĐEN:
        Gọt viền nền ngoài (4px trên/dưới, 5px trái/phải) của `icon_map.png` trong RAM để loại bỏ nền hồng/sáng
        dính ở 4 góc ảnh mẫu -> tăng độ khớp ban đêm từ 0.65 lên >0.90!
        """
        if not self._has_tpl("icon_map"):
            return None
        h, w = frame.shape[:2]
        map_roi = (int(w * 0.84), int(h * 0.16), w, int(h * 0.48))
        tpl = vision.load_template(self._tpl_path("icon_map"))
        if tpl is not None:
            th, tw = tpl.shape[:2]
            if th > 16 and tw > 16:
                core = tpl[4 : th - 4, 5 : tw - 5]
                matches = vision.find_all_templates_from_array(
                    frame,
                    core,
                    threshold=0.70,
                    roi=map_roi,
                    label="icon_map",
                )
                if matches:
                    return matches[0]
        return self._find(frame, "icon_map", threshold=0.62, roi=map_roi)

    def _find_map_tap_pos(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Xác định vị trí bấm mở 'Bản đồ' an toàn:
        1. Tìm trực tiếp bằng `_find_map_icon` (gọt viền chống mù ban đêm).
        2. Nếu chưa thấy: kiểm tra xem `icon_shop` (Cửa hàng) có đang mở ở góc trên phải không:
           - Nếu ĐÃ thấy `icon_shop` -> thanh icon đang MỞ sẵn (TUYỆT ĐỐI KHÔNG bấm nút '>' thu gọn!),
             lấy vị trí ngay dưới `icon_shop` (x = shop.x, y = shop.y + 13.2%h).
           - Nếu CHƯA thấy `icon_shop` -> thanh icon thật sự đang thu gọn -> bấm nút mở rộng góc trên phải rồi tìm lại!
        """
        m_map = self._find_map_icon(frame)
        if m_map is not None:
            return (m_map.x, m_map.y)

        h, w = frame.shape[:2]
        shop_roi = (int(w * 0.84), int(h * 0.08), w, int(h * 0.30))
        if self._has_tpl("icon_shop"):
            m_shop = self._find(frame, "icon_shop", threshold=0.70, roi=shop_roi)
            if m_shop is not None:
                return (m_shop.x, min(h - 20, m_shop.y + int(h * 0.132)))

        # Thanh icon đang thu gọn -> bấm nút mở rộng góc trên phải rồi tìm lại
        self._tap(int(w * 0.963), int(h * 0.048))
        self._wait(0.40)
        frame2 = self._capture_bgr()
        m_map2 = self._find_map_icon(frame2)
        if m_map2 is not None:
            return (m_map2.x, m_map2.y)
        if self._has_tpl("icon_shop"):
            m_shop2 = self._find(frame2, "icon_shop", threshold=0.70, roi=shop_roi)
            if m_shop2 is not None:
                return (m_shop2.x, min(h - 20, m_shop2.y + int(h * 0.132)))
        return None

    def _read_map_gps(self) -> Optional[Dict[str, object]]:
        """
        Mở Bản đồ Plaza (~0.5s), đọc tọa độ GPS thế giới (wx, wy) + góc la bàn giọt nước bằng cách khớp
        các icon địa danh cố định (`map_poi_*.png`), rồi đóng Bản đồ ngay lập tức!
        Trả về dict GPS hoặc None nếu không mở/đọc được Bản đồ.
        """
        if not self._has_tpl("icon_map"):
            return None
        frame = self._capture_bgr()
        h, w = frame.shape[:2]
        pos = self._find_map_tap_pos(frame)
        if pos is None:
            self._log("GPS Bản đồ: không tìm thấy nút 'Bản đồ' trên HUD -> bỏ qua đọc GPS lượt này!", level="warn")
            return None

        self._tap(pos[0], pos[1])
        self._wait(0.55)
        map_frame = self._capture_bgr()
        gps = vision.localize_on_plaza_map(map_frame, self.templates_dir)
        if gps is None:
            # Nếu mạng/máy vừa lag 0.2s chưa kịp render bản đồ -> chờ thêm 0.45s đọc lại 1 lần
            self._wait(0.45)
            map_frame = self._capture_bgr()
            gps = vision.localize_on_plaza_map(map_frame, self.templates_dir)
        zone_info = vision.check_mining_zone_on_map(map_frame, zone=self.current_zone)

        # Đóng Bản đồ ngay (nút X góc trên phải + kiểm tra HUD để TUYỆT ĐỐI không gửi Back thừa bật hộp thoại Thoát game!)
        self._tap(int(w * 0.958), int(h * 0.072))
        self._wait(0.32)
        after_close = self._capture_bgr()
        m_phone_after, _ = self._find_clear_phone(after_close)
        map_still_open = (
            m_phone_after is None
            and not self._has_hammer_icon(after_close)
            and vision.localize_on_plaza_map(after_close, self.templates_dir) is not None
        )
        if map_still_open:
            self._back()
            self._wait(0.40)

        if gps is not None:
            if zone_info is not None:
                gps["color_in_zone"] = bool(zone_info.get("in_zone", True))
                gps["green"] = zone_info.get("green", 0.0)
            return gps
        self._log("GPS Bản đồ: đã bấm mở nhưng không đọc được mốc POI trên bản đồ!", level="warn")
        return None

    @staticmethod
    def _is_out_of_obby_red_walls(wx: int, wy: int) -> bool:
        """
        Kiểm tra tọa độ (wx, wy) đã vọt ra ngoài bản đồ 4 Khu Vàng Obby Race chưa:
        - Biên Bắc: wy < -458 (bao trọn Khu 1 & Khu 2, chặn vọt ra ngoài rìa trên).
        - Biên Đông (rìa phía trước Khu 1): wx > 48 (chặn vọt sang đường nhựa ngoài sân Obby).
        - Biên Tây (rãnh núi phía sau): wx < -130 (chặn chui sâu vào vách núi Tây).
        - Hành lang bên hông / phía Nam Trường học (không có đá): wx > -55 và wy > 75.
        - Biên Nam (vượt quá vùng an toàn Khinh khí cầu): wy > 165.
        """
        west_limit = -140 if (-210 <= wy <= -30) else -130
        in_school_side_corridor = (wx > -55 and wy > 75)
        return wx > 48 or wy < -458 or wy > 165 or wx < west_limit or in_school_side_corridor

    @staticmethod
    def _is_out_of_zombie_red_walls(wx: int, wy: int) -> bool:
        """
        Kiểm tra tọa độ (wx, wy) tại Zombie Virus đã trôi ra ngoài Sân trước cổng Nhà Ma
        (Khu Vàng wx 85..223, wy 224..303) hoặc chui sâu vào Khối Đỏ Ngôi nhà ma (wy > 328) chưa.
        """
        return wx < 45 or wx > 265 or wy < 185 or wy > 328

    def _navigate_to_gps_waypoint(
        self,
        dest_name: str,
        target_wx: int,
        target_wy: int,
        *,
        max_hops: int = 3,
        only_hit_rocks: bool = False,
        initial_gps: Optional[Dict] = None,
        arrive_dist: float = 62.0,
        apply_legacy_detour: bool = True,
    ) -> Tuple[str, Optional[vision.MatchResult]]:
        """
        Dẫn đường khép kín (Closed-Loop GPS + La bàn) tới tọa độ đích (target_wx, target_wy):
        1. Đọc GPS thực tế (wx, wy) trên Bản đồ Plaza (hoặc tái sử dụng initial_gps để không mở map 2 lần!).
        2. Xoay camera thẳng về hướng vector đích -> chạy tiến vừa đi vừa quét AI real-time.
        3. Sau khi đi xong 1 chặng -> đọc lại GPS mới: tự hiệu chuẩn góc camera thật từ độ dịch chuyển
           vật lý atan2(dy, dx); nếu kẹt vật cản -> báo cho RobotCoveragePlanner tự học ô tường!
        """
        if initial_gps is not None:
            gps = initial_gps
        else:
            # Trước khi mở Bản đồ: nếu không bị Cổng hồng chặn trước mặt -> bước nhích 280ms thẳng
            # để hướng thân nhân vật (mũi giọt nước trên Bản đồ) đồng bộ 100% với hướng camera hiện tại!
            pre_fr = self._capture_bgr_fast()
            pre_haz = vision.detect_pink_portal_hazard(pre_fr) if self.current_zone == ZONE_OBBY else None
            if pre_haz is not None and float(pre_haz["ratio"]) >= 0.22:
                self._avoid_pink_portal_if_ahead(pre_fr)
            elif hasattr(self.adb, "touch_down"):
                # Bước nhích tiến 280ms (đủ để nhân vật quay đầu 180° nếu trước đó vừa đi lùi) giúp mũi ghim trùng 100% hướng camera!
                self._move_joystick(0, -85, duration_ms=280)
                self._wait(0.16)

            gps = self._read_map_gps()
            if gps is None:
                return ("unavailable", None)

        wx, wy = int(gps["wx"]), int(gps["wy"])
        self._last_gps = (wx, wy)
        if gps.get("heading_deg") is not None and hasattr(self.adb, "touch_down"):
            # Đồng bộ góc la bàn camera tức thì từ mũi giọt nước vừa căn thẳng thân!
            self._cam_heading_rad = math.radians(float(gps["heading_deg"]))

        self._log(
            f"GPS Bản đồ: đang ở ({wx}, {wy}) [hướng ghim={gps.get('heading_deg')}°, khớp {gps['matched_pois']} mốc] "
            f"-> đích {dest_name} ({target_wx}, {target_wy})",
            level="info",
        )

        # Kiểm tra lạc ra ngoài đường tường đỏ của khu Obby Race:
        if self.current_zone == ZONE_OBBY and self._is_out_of_obby_red_walls(wx, wy):
            self._log(
                f"GPS phát hiện đã trôi ra ngoài tường đỏ Obby (wx={wx}, wy={wy}) -> tự tele trở lại Obby Race!",
                level="warn",
            )
            return ("out_of_zone", None)

        for hop in range(1, max_hops + 1):
            dx = float(target_wx - wx)
            dy = float(target_wy - wy)
            dist = math.hypot(dx, dy)
            if dist <= arrive_dist:
                self._log(
                    f"GPS: đã tới đúng {dest_name} tại ({wx}, {wy}) [cách tâm {dist:.0f}px] -> quét tìm đá!",
                    level="ok",
                )
                return ("arrived", None)

            eff_tx, eff_ty = float(target_wx), float(target_wy)
            # Chỉ áp dụng đường vòng thủ công cho chế độ fixed; chế độ robot đã có A* lưới mịn 20px tự né 5 khối Đỏ!
            if apply_legacy_detour:
                if self.current_zone == ZONE_OBBY and wx > -35 and wy < -240 and target_wy > -120:
                    eff_tx = min(eff_tx, -118.0)
                elif self.current_zone == ZONE_OBBY and wx > -95 and wy > 20 and target_wy < -120:
                    eff_tx = min(eff_tx, -130.0)
                    eff_ty = max(eff_ty, -35.0)

            desired_rad = math.atan2(eff_ty - wy, eff_tx - wx)
            turn_rad = _wrap_pi(desired_rad - self._cam_heading_rad)
            if abs(turn_rad) >= math.radians(12.0):
                self._rotate_camera_by_rad(turn_rad)
                self._wait(0.12)

            walk_s = max(1.0, min(5.5, math.hypot(eff_tx - wx, eff_ty - wy) / 28.0))
            self._log(
                f"GPS chặng {hop}/{max_hops} -> {dest_name}: cách {dist:.0f}px, góc {math.degrees(desired_rad):.0f}°, "
                f"chạy {walk_s:.1f}s vừa đi vừa quét đá...",
                level="info",
            )
            rock = self._move_scanning_for_rocks(
                0,
                -90,
                walk_s,
                label=f"GPS tới {dest_name}",
                avoid_portal=(self.current_zone == ZONE_OBBY),
                only_hit_rocks=only_hit_rocks,
            )
            if rock is not None:
                return ("rock", rock)

            gps2 = self._read_map_gps()
            if gps2 is None:
                return ("arrived", None)
            nwx, nwy = int(gps2["wx"]), int(gps2["wy"])
            self._last_gps = (nwx, nwy)
            mdx, mdy = float(nwx - wx), float(nwy - wy)
            moved = math.hypot(mdx, mdy)
            if moved >= 16.0:
                measured_rad = math.atan2(mdy, mdx)
                self._cam_heading_rad = measured_rad
                self._planner.mark_segment_visited(self.current_zone, wx, wy, nwx, nwy)
                self._planner.mark_visited(self.current_zone, nwx, nwy)
                self._log(
                    f"GPS hiệu chuẩn: ({wx},{wy}) -> ({nwx},{nwy}) [dịch {moved:.0f}px, hướng thật={math.degrees(measured_rad):.0f}°]",
                    level="info",
                )
            else:
                # Cảm biến Bumper: không dịch chuyển -> báo AI Robot Hút Bụi học vật cản ô ngay phía trước (~28px)!
                blk_wx = wx + 28.0 * math.cos(desired_rad)
                blk_wy = wy + 28.0 * math.sin(desired_rad)
                bcell, bscore = self._planner.record_obstacle(self.current_zone, blk_wx, blk_wy)
                if bcell is not None:
                    self._log(
                        f"Bumper tự học: vướng vật cản hướng ô {bcell} [điểm kẹt={bscore}/3]!",
                        level="warn",
                    )
                if hop < max_hops:
                    self._log(f"GPS phát hiện vướng vật cản tại ({nwx},{nwy}) -> lùi & lách rộng sang bên rồi đi tiếp!", level="warn")
                    self._move_joystick(0, 85, duration_ms=550)
                    self._move_joystick(80 if (hop % 2 == 1) else -80, -35, duration_ms=950)
                    self._wait(0.12)
            wx, wy = nwx, nwy

            if self.current_zone == ZONE_OBBY and self._is_out_of_obby_red_walls(wx, wy):
                return ("out_of_zone", None)
            if self.current_zone == ZONE_ZOMBIE and self._is_out_of_zombie_red_walls(wx, wy):
                return ("out_of_zone", None)
            if math.hypot(target_wx - wx, target_wy - wy) <= arrive_dist:
                self._log(f"GPS: đã tới đúng {dest_name} tại ({wx}, {wy})!", level="ok")
                return ("arrived", None)

        return ("arrived", None)

    def _advance_robot_vacuum_step(
        self,
        force_priority: bool = False,
        *,
        from_empty_sweep: bool = False,
    ) -> Tuple[bool, Optional[vision.MatchResult]]:
        """
        Chế độ AI Robot Hút Bụi 2 tầng (Zone Round-Robin Scheduler + A* Lưới mịn 20x20px):
        1. Đồng bộ thân <-> camera rồi đọc GPS (wx, wy, heading_deg).
        2. Đánh dấu ô + vùng quét xung quanh là ĐÃ QUÉT; nếu vừa quét 360° trống -> ghi nhận empty_sweep
           để chốt DONE khu nhỏ hiện tại và xoay đều sang khu nhỏ kế tiếp!
        3. Xin ô mục tiêu tiếp theo từ RobotCoveragePlanner (né 5 khối Đỏ Obby / Nhà Ma Zombie).
        4. Khi đã đảo đủ 1 lượt hết các Khu Vàng -> tự đảo chiều xoay vòng cho lượt sau & tele sang map còn lại!
        """
        pre_fr = self._capture_bgr_fast()
        pre_haz = vision.detect_pink_portal_hazard(pre_fr) if self.current_zone == ZONE_OBBY else None
        if pre_haz is not None and float(pre_haz["ratio"]) >= 0.22:
            self._avoid_pink_portal_if_ahead(pre_fr)
        elif hasattr(self.adb, "touch_down"):
            self._move_joystick(0, -85, duration_ms=280)
            self._wait(0.16)

        gps = self._read_map_gps()
        if gps is None:
            if hasattr(self.adb, "touch_down"):
                self._log("AI Robot Hút Bụi: không đọc được GPS Bản đồ -> tự tele reset khu an toàn!", level="warn")
                self._state_teleport_zone(self.current_zone)
                self._set_state(MiningState.SEARCH_ROCK)
                return (True, None)
            return (False, None)

        wx, wy = int(gps["wx"]), int(gps["wy"])
        self._last_gps = (wx, wy)
        hdg = gps.get("heading_deg")
        if hdg is not None and hasattr(self.adb, "touch_down"):
            self._cam_heading_rad = math.radians(float(hdg))

        # Bảo vệ ranh giới tường đỏ khu Obby Race & khối Nhà Ma khu Zombie Virus
        if self.current_zone == ZONE_OBBY and self._is_out_of_obby_red_walls(wx, wy):
            self._log(
                f"AI Robot Hút Bụi: phát hiện trôi ra ngoài 4 khu vàng Obby (wx={wx}, wy={wy}) -> tự tele về Obby Race!",
                level="warn",
            )
            self._state_teleport_zone(ZONE_OBBY)
            self._set_state(MiningState.SEARCH_ROCK)
            return (True, None)
        if self.current_zone == ZONE_ZOMBIE and self._is_out_of_zombie_red_walls(wx, wy):
            self._log(
                f"AI Robot Hút Bụi: phát hiện trôi ra ngoài sân trước Nhà Ma (wx={wx}, wy={wy}) -> tự tele về Zombie Virus!",
                level="warn",
            )
            self._state_teleport_zone(ZONE_ZOMBIE)
            self._set_state(MiningState.SEARCH_ROCK)
            return (True, None)

        self._planner.mark_visited(self.current_zone, wx, wy)
        if from_empty_sweep:
            esid, ecnt, ecompleted = self._planner.record_empty_sweep(self.current_zone, wx, wy)
            if ecompleted and esid is not None:
                self._log(
                    f"AI Robot Hút Bụi: Khu vàng {esid} quét trống {ecnt} lượt không thấy đá -> "
                    f"chốt xong khu, xoay đều sang khu kế tiếp!",
                    level="info",
                )

        plan = self._planner.choose_next_target(self.current_zone, wx, wy, respawn_sec=420.0)

        if plan is None:
            next_zone = ZONE_ZOMBIE if self.current_zone == ZONE_OBBY else ZONE_OBBY
            self._planner.clear_session_visits(self.current_zone, rotate_order=True)
            self._planner.update_live_pose(self.serial, self.current_zone, wx, wy, hdg, None, [], 100.0)
            self.summary.zone_switches += 1
            self._last_rock_ts = time.monotonic()
            self._log(
                f"AI Robot Hút Bụi: đã đảo hết 1 lượt tất cả khu vàng của {ZONE_LABELS.get(self.current_zone)} -> "
                f"chuyển sang {ZONE_LABELS.get(next_zone)}!",
                level="ok",
            )
            self._state_teleport_zone(next_zone)
            self._set_state(MiningState.SEARCH_ROCK)
            return (True, None)

        nwx, nwy = plan["next_waypoint"]
        tcell = plan["target_cell"]
        cov = plan["coverage_pct"]
        rem = plan["remaining"]
        self._planner.update_live_pose(
            self.serial,
            self.current_zone,
            wx,
            wy,
            hdg,
            tcell,
            plan["path"],
            cov,
        )
        priority_transit = force_priority or (self._gps_interrupts >= 2)
        sec_lbl = str(plan.get("sector_label") or "").strip()
        sub_cov = float(plan.get("subzone_coverage_pct", 0.0))
        sec_tag = f" [{sec_lbl} {sub_cov:.0f}%]" if sec_lbl else ""
        dest_label = f"Ô Robot {tcell}{sec_tag} (toàn map {cov:.0f}%, còn {rem} ô)"
        self._log(
            f"AI Robot Hút Bụi: ({wx},{wy}) -> {dest_label}, điểm dẫn ({nwx},{nwy})",
            level="info",
        )
        status, rock = self._navigate_to_gps_waypoint(
            dest_label,
            nwx,
            nwy,
            max_hops=2,
            only_hit_rocks=priority_transit,
            initial_gps=gps,
            arrive_dist=26.0,
            apply_legacy_detour=False,
        )
        if status == "rock" and rock is not None:
            self._gps_interrupts += 1
            return (True, rock)
        self._gps_interrupts = 0
        if status == "out_of_zone":
            self._state_teleport_zone(self.current_zone)
            self._set_state(MiningState.SEARCH_ROCK)
            return (True, None)
        if self._last_gps is not None:
            self._planner.mark_visited(self.current_zone, self._last_gps[0], self._last_gps[1])
            if math.hypot(nwx - self._last_gps[0], nwy - self._last_gps[1]) <= 36.0:
                self._planner.mark_visited(self.current_zone, nwx, nwy)
            self._planner.update_live_pose(
                self.serial,
                self.current_zone,
                self._last_gps[0],
                self._last_gps[1],
                math.degrees(self._cam_heading_rad),
                tcell,
                plan["path"],
                cov,
            )
        return (True, None)

    def _advance_mining_circuit(
        self,
        force_priority: bool = False,
        *,
        from_empty_sweep: bool = False,
    ) -> Optional[vision.MatchResult]:
        """
        Bộ điều phối chuyển khu hỗ trợ 2 chế độ:
        - `robot`: AI Robot Hút Bụi 2 tầng (Zone Round-Robin 4 khu Vàng Obby + Sân trước Nhà Ma + A* lưới 20px).
        - `fixed`: Lộ trình cố định Kiểu 1 (Khu 1 -> mẹo tele+đè trái 8s sang Khu 5 -> Khu 6 -> Khu 4 -> Zombie Virus).
        """
        self._patrol_idx += 1
        self._spot_fake_skips = 0
        self._consecutive_aborts = 0

        if str(getattr(self.config, "nav_mode", "robot") or "robot") == "robot":
            handled, rock_rb = self._advance_robot_vacuum_step(
                force_priority=force_priority,
                from_empty_sweep=from_empty_sweep,
            )
            if handled:
                return rock_rb

        if self.current_zone == ZONE_OBBY:
            fallback_legs = [
                ("Khu 5 (sau trường học 1)", -225, 0, -90, 6.5),
                ("Khu 6 (sau trường học 2 / Khinh khí cầu)", 0, 0, -90, 5.5),
                ("Khu 4 (sau cổng & khán đài)", -455, 0, -90, 6.5),
            ]
            if self._obby_stage < len(OBBY_GPS_WAYPOINTS):
                dest_name, tx, ty = OBBY_GPS_WAYPOINTS[self._obby_stage]
                stage_idx = self._obby_stage
                priority_transit = force_priority or (self._gps_interrupts >= 2)

                # Mẹo chuyển khu siêu tốc từ Khu 1 -> Khu 5:
                # Tele lại Obby Race (reset chuẩn vị trí + hướng camera gốc, không kéo lại góc camera!)
                # rồi đè thẳng nút sang TRÁI (-90, 0) trong 8.0s là tới thẳng gần Khu 5 (không dính cổng hồng hay lạc rào Đông)!
                if stage_idx == 0:
                    self._log(
                        f"Lộ trình Obby (1/{len(OBBY_GPS_WAYPOINTS)}): tele lại Obby Race -> đè nút sang thẳng bên TRÁI 8.0s tới {dest_name}...",
                        level="info",
                    )
                    if self._state_teleport_zone(ZONE_OBBY, skip_post_move=True):
                        self._set_state(MiningState.SEARCH_ROCK)
                        t_run0 = time.monotonic()
                        rock_k5 = self._move_scanning_for_rocks(
                            -90,
                            0,
                            8.0,
                            label=f"đè trái sang {dest_name}",
                            avoid_portal=False,
                            only_hit_rocks=priority_transit,
                            scan_delay_sec=1.6,
                        )
                        ran_sec = time.monotonic() - t_run0
                        if rock_k5 is not None:
                            if ran_sec >= 4.2 or not hasattr(self.adb, "touch_down"):
                                self._obby_stage = 1
                                self._gps_interrupts = 0
                            else:
                                self._gps_interrupts += 1
                            return rock_k5
                        self._obby_stage = 1
                        self._gps_interrupts = 0
                        return None

                self._log(
                    f"Lộ trình Obby ({stage_idx + 1}/{len(OBBY_GPS_WAYPOINTS)}): đổi nhanh sang {dest_name}"
                    f"{' [ưu tiên sang khu]' if priority_transit else ''}...",
                    level="info",
                )
                status, rock = self._navigate_to_gps_waypoint(
                    dest_name,
                    tx,
                    ty,
                    max_hops=4 if stage_idx >= 2 else 3,
                    only_hit_rocks=priority_transit,
                )
                if status == "rock" and rock is not None:
                    self._gps_interrupts += 1
                    return rock
                self._gps_interrupts = 0
                next_stage = stage_idx + 1
                self._obby_stage = next_stage
                if status == "out_of_zone":
                    if next_stage >= len(OBBY_GPS_WAYPOINTS):
                        # Đã xong chặng cuối của Obby -> chuyển thẳng sang Zombie Virus (không reset về Obby 1/3!)
                        self.summary.zone_switches += 1
                        self._log(
                            "Chặng cuối Obby chạm biên tường đỏ -> chuyển thẳng sang khu Zombie Virus!",
                            level="ok",
                        )
                        self._state_teleport_zone(ZONE_ZOMBIE)
                    else:
                        self._state_teleport_zone(ZONE_OBBY)
                        # Giữ nguyên tiến độ lộ trình đã đi, không để _state_teleport_zone reset về 0 lặp vô tận!
                        self._obby_stage = next_stage
                    self._set_state(MiningState.SEARCH_ROCK)
                    return None
                if status == "unavailable":
                    if hasattr(self.adb, "touch_down"):
                        # Khi chạy thật: TUYỆT ĐỐI không chạy mù 6.5s khi không đọc được GPS (rất dễ lao ra phố Plaza!)
                        self._log(
                            f"Không đọc được GPS để sang {dest_name} -> không chạy mù, tự tele reset khu vực an toàn!",
                            level="warn",
                        )
                        if next_stage >= len(OBBY_GPS_WAYPOINTS):
                            self.summary.zone_switches += 1
                            self._state_teleport_zone(ZONE_ZOMBIE)
                        else:
                            self._state_teleport_zone(ZONE_OBBY)
                            self._obby_stage = next_stage
                        self._set_state(MiningState.SEARCH_ROCK)
                        return None
                    _, cam_dx, mv_dx, mv_dy, dur_s = fallback_legs[stage_idx]
                    if cam_dx != 0:
                        self._rotate_camera(delta_x=cam_dx, duration_ms=200)
                        self._wait(0.16)
                    rock_fb = self._move_scanning_for_rocks(mv_dx, mv_dy, dur_s, label=f"tới {dest_name}", avoid_portal=True)
                    if rock_fb is not None:
                        return rock_fb
                return None

            # Đã quét xong Khu 1 -> Khu 5 -> Khu 6 tại Obby Race -> chuyển ngay sang Zombie Virus!
            self.summary.zone_switches += 1
            self._log(
                "Đã quét xong lộ trình Obby (Khu 1 -> Khu 5 -> Khu 6) -> chuyển nhanh sang khu Zombie Virus!",
                level="ok",
            )
            self._state_teleport_zone(ZONE_ZOMBIE)
            self._set_state(MiningState.SEARCH_ROCK)
            return None

        # Khu vực Zombie Virus: dẫn đường GPS qua 2 điểm sân Nhà Ma rồi tele quay lại Obby Race bắt đầu vòng mới!
        if self._zombie_stage < len(ZOMBIE_GPS_WAYPOINTS):
            z_name, zx, zy = ZOMBIE_GPS_WAYPOINTS[self._zombie_stage]
            self._zombie_stage += 1
            if self._zombie_stage >= len(ZOMBIE_GPS_WAYPOINTS):
                self._zombie_sweep_done = True
            status, rock = self._navigate_to_gps_waypoint(z_name, zx, zy, max_hops=2)
            if status == "rock" and rock is not None:
                return rock
            if status == "unavailable":
                self._zombie_stage = len(ZOMBIE_GPS_WAYPOINTS)
                self._zombie_sweep_done = True
                self._log("Zombie Virus: chạy bước rộng (3.6s) quét sân trước mặt nhà ma...", level="info")
                r_z = self._move_scanning_for_rocks(0, -90, 3.6, label="quét sân Zombie", avoid_portal=False)
                if r_z is not None:
                    return r_z
            return None

        self.summary.zone_switches += 1
        self._log("Đã quét xong khu Zombie Virus -> dịch chuyển quay lại Obby Race bắt đầu vòng mới!", level="ok")
        self._state_teleport_zone(ZONE_OBBY)
        self._set_state(MiningState.SEARCH_ROCK)
        return None

    def _patrol_wide_step(self) -> None:
        """Giữ tương thích: chạy tuần tra bước rộng (3.5s) kết hợp xoay camera khi cần tìm vùng đá mới."""
        self._advance_mining_circuit()

    def _check_map_geofence(self) -> bool:
        """
        Mở Bản đồ Plaza để kiểm tra vị trí ghim nhân vật:
        - Nếu vẫn đang trong khu vực có đá (dải cỏ xanh Obby/Trường học/Khủng long hoặc ven Nhà Ma) -> đóng Bản đồ, trả về True.
        - Nếu lỡ chạy lạc ra khu phố Plaza (không có đá) -> đóng Bản đồ, trả về False để tự tele trở lại!
        """
        if not self._has_tpl("icon_map"):
            return True
        frame = self._capture_bgr()
        h, w = frame.shape[:2]
        pos = self._find_map_tap_pos(frame)
        if pos is None:
            return True

        self._tap(pos[0], pos[1])
        self._wait(0.75)
        map_frame = self._capture_bgr()
        info = vision.check_mining_zone_on_map(map_frame, zone=self.current_zone)

        # Đóng Bản đồ ngay (nút X góc trên phải + kiểm tra HUD tránh bấm Back thừa bật hộp thoại Thoát game!)
        self._tap(int(w * 0.958), int(h * 0.072))
        self._wait(0.45)
        after_close = self._capture_bgr()
        m_phone_after, _ = self._find_clear_phone(after_close)
        map_still_open = (
            m_phone_after is None
            and not self._has_hammer_icon(after_close)
            and vision.localize_on_plaza_map(after_close, self.templates_dir) is not None
        )
        if map_still_open:
            self._back()
            self._wait(0.45)

        if info is None:
            return True
        if info["in_zone"]:
            self._log(
                f"Bản đồ: vẫn đang trong khu vực có đá (pin={info['pin']}, cỏ={info['green']:.0%})",
                level="info",
            )
            return True
        self._log(
            f"Bản đồ: phát hiện đã chạy ra NGOÀI khu đá (pin={info['pin']}, cỏ={info['green']:.0%}, phố={max(info['orange'], info['gray']):.0%}) "
            f"-> tự động tele trở lại {ZONE_LABELS.get(self.current_zone)}!",
            level="warn",
        )
        return False

    def _state_search_rock(self) -> Optional[vision.MatchResult]:
        self._set_state(MiningState.SEARCH_ROCK)
        rot_steps = 0
        zone_switch_sec = max(15.0, float(self.config.zone_switch_sec or 45.0))

        while True:
            self._check_stop()
            if self.config.max_rocks > 0 and self.summary.rocks_mined >= self.config.max_rocks:
                return None

            # Ở chế độ AI Robot Hút Bụi, Zone Round-Robin Scheduler sẽ tự đổi map ngay khi đảo đủ 1 lượt các khu vàng.
            # Vì vậy nâng ngưỡng watchdog ở Obby lên gấp 3 (tối thiểu 150s) để KHÔNG cắt ngang giữa đường khi robot đang xoay đều qua 4 khu!
            is_robot_mode = str(getattr(self.config, "nav_mode", "robot") or "robot") == "robot"
            effective_switch_sec = (
                max(zone_switch_sec * 3.0, 150.0)
                if (is_robot_mode and self.current_zone == ZONE_OBBY)
                else (max(zone_switch_sec, 60.0) if is_robot_mode else zone_switch_sec)
            )
            if (time.monotonic() - self._last_rock_ts) >= effective_switch_sec:
                next_zone = ZONE_ZOMBIE if self.current_zone == ZONE_OBBY else ZONE_OBBY
                if is_robot_mode:
                    self._planner.clear_session_visits(self.current_zone, rotate_order=True)
                self.summary.zone_switches += 1
                self._log(
                    f"Quá {int(effective_switch_sec)}s ở {ZONE_LABELS.get(self.current_zone)} không đập được đá -> "
                    f"chuyển sang {ZONE_LABELS.get(next_zone)}!",
                    level="warn",
                )
                self._state_teleport_zone(next_zone)
                self._set_state(MiningState.SEARCH_ROCK)
                rot_steps = 0
                continue

            # Nếu tại khu hiện tại đã đụng đá trang trí (đá giả không đập được) >= 2 lần liên tiếp -> rời ngay sang khu GPS kế tiếp!
            if self._spot_fake_skips >= 2:
                self._log(
                    "Gặp đá giả/đá trang trí liên tiếp tại khu hiện tại -> ưu tiên dẫn đường GPS sang khu tiếp theo!",
                    level="warn",
                )
                rot_steps = 0
                found_on_way = self._advance_mining_circuit(force_priority=True)
                if found_on_way is not None:
                    return found_on_way
                continue

            frame = self._capture_bgr()
            if self._handle_mining_popups(frame):
                continue

            # Kiểm tra định kỳ mỗi 18s xem nhân vật còn cầm búa không -> nếu mất búa tự mở hàng chờ yêu thích cầm lại!
            if (time.monotonic() - self._last_hammer_check_ts) >= 18.0:
                if not self._has_hammer_icon(frame):
                    self._ensure_hammer_equipped(frame, force_slot_fallback=True)
                    frame = self._capture_bgr()
                else:
                    self._last_hammer_check_ts = time.monotonic()

            raw_rocks = self._filter_mineable_rocks(
                vision.find_mining_rocks(frame, conf_threshold=0.22),
                frame.shape[1],
                frame.shape[0],
                frame=frame,
            )
            rocks = [
                r for r in raw_rocks
                if r.score >= 0.45 or r.label not in ("yolo_rock_far", "yolo_rock_hit")
            ]
            if rocks:
                best = rocks[0]
                self._log(
                    f"Phát hiện cục đá ({best.x}, {best.y}) [{best.w}x{best.h}, foot_y={best.y + best.h // 2}, "
                    f"{best.label} {best.score:.2f}] -> khóa mục tiêu!",
                    level="info",
                )
                return best

            # Active Learning (0ms extra inference): nếu AI thấy ứng viên đá yếu (0.22..0.45)
            # ở khu Nhà ma Zombie (lấp ló sau hàng rào) hoặc vùng nhân vật/pet -> tự gom ảnh kèm box gợi ý!
            weak_ai = [
                r for r in raw_rocks
                if r.label in ("yolo_rock_far", "yolo_rock_hit") and 0.22 <= r.score < 0.45
            ]
            if weak_ai:
                fh, fw = frame.shape[:2]
                if self.current_zone == ZONE_ZOMBIE:
                    weak_boxes = [
                        (1 if r.label == "yolo_rock_hit" else 0, r.x, r.y, r.w, r.h)
                        for r in weak_ai[:3]
                    ]
                    self._collector.record(
                        frame,
                        category="zombie_fence",
                        serial=self.serial,
                        zone=self.current_zone,
                        boxes=weak_boxes,
                        score=weak_ai[0].score,
                        note=f"Quét khu Zombie thấy đá yếu sau hàng rào ({weak_ai[0].label} {weak_ai[0].score:.2f})",
                        cooldown_override=12.0,
                    )
                else:
                    pet_weak = [
                        r for r in weak_ai
                        if r.score >= 0.24
                        and int(fw * 0.30) <= r.x <= int(fw * 0.70)
                        and (r.y + r.h // 2) >= int(fh * 0.46)
                    ]
                    if pet_weak:
                        pw = pet_weak[0]
                        self._collector.record(
                            frame,
                            category="pet_occluded",
                            serial=self.serial,
                            zone=self.current_zone,
                            boxes=[(1 if pw.label == "yolo_rock_hit" else 0, pw.x, pw.y, pw.w, pw.h)],
                            score=pw.score,
                            note=f"Quét thấy đá yếu vùng nhân vật/pet ({pw.label} {pw.score:.2f})",
                            cooldown_override=12.0,
                        )

            # Quét nhanh tròn đúng 360° trong ~2 giây (4 nhịp 90° = 4 × 228px -> về đúng hướng ban đầu!):
            # Nếu không thấy đá ở khu hiện tại -> ĐỔI KHU NGAY không chần chừ!
            sweep_plan = [228, 228, 228, 228]
            if rot_steps < len(sweep_plan):
                self._rotate_camera(delta_x=sweep_plan[rot_steps], duration_ms=170)
                rot_steps += 1
                self._wait(0.16)
            else:
                rot_steps = 0
                found_on_way = self._advance_mining_circuit(from_empty_sweep=True)
                if found_on_way is not None:
                    return found_on_way

    # ------------------------------------------------------------------
    # State 3: APPROACH_AND_MINE (AI 2-Class 3D + Chống đập vu vơ đa lớp!)
    # ------------------------------------------------------------------
    @staticmethod
    def _is_valid_mineable_rock(rock: vision.MatchResult, w: int, h: int) -> bool:
        """
        Lọc box hợp lệ (hỗ trợ cả đá thường LẪN Tảng đá khổng lồ / Mega Rock đập được!):
        - Với YOLO AI (conf >= 0.55): cho phép tảng đá khổng lồ tới 360x420px (VD: đá trụ cao 110x151 -> 310x370
          ở cự ly siêu sát chân!).
        - Với HSV fallback hoặc AI conf thấp (< 0.55): giữ ngưỡng chặt 180x148 để tránh tường xám.
        - Loại box nhiễu tí hon ở tít chân trời (w < 22 hoặc h < 18, hoặc foot_y < 24%h).
        """
        is_confident_ai = rock.label in ("yolo_rock_far", "yolo_rock_hit") and rock.score >= 0.55
        if is_confident_ai:
            max_w = max(360, int(w * 0.38))
            max_h = max(440, int(h * 0.82))
        else:
            max_w = max(180, int(w * 0.19))
            max_h = max(148, int(h * 0.275))
        if rock.w > max_w or rock.h > max_h:
            return False
        if rock.w < 22 or rock.h < 18:
            return False
        # Lớp 4 (Lọc hình học bất thường): loại các box kéo dọc vống lên dính cột/tường/thân Pet (VD: 185x333 conf 0.62)
        if rock.h >= 150 and rock.score < 0.80 and (rock.h / float(max(1, rock.w))) > 1.55:
            return False
        foot_y = rock.y + rock.h // 2
        if foot_y < int(h * 0.24):
            return False
        return True

    def _filter_mineable_rocks(
        self,
        rocks: List[vision.MatchResult],
        w: int,
        h: int,
        frame: Optional[np.ndarray] = None,
    ) -> List[vision.MatchResult]:
        """
        Lọc và xếp hạng ứng viên cục đá theo bộ lọc Pet bất biến ngoại hình:
        - Lớp 2 (Smart Nametag Pill Guard): bỏ qua tên cố định của chính nhân vật, lọc box nằm ngay dưới biển tên Pet
          khi conf < 0.78 (giữ an toàn tuyệt đối cho đá thật conf >= 0.78 ngay cả khi Pet đứng sát bên!).
        - Lớp 4 (Multi-Box Ranking): ưu tiên box không dưới biển tên Pet -> yolo_rock_hit -> conf cao -> gần trục nhân vật.
        """
        valid = [r for r in rocks if self._is_valid_mineable_rock(r, w, h)]
        if not valid:
            return []
        if frame is None:
            return valid

        pet_pills = vision.find_pet_nametag_pills(frame)
        if pet_pills:
            filtered: List[vision.MatchResult] = []
            for r in valid:
                under_pet = vision.is_box_under_pet_nametag(r, pet_pills, h)
                if under_pet and r.score < 0.78:
                    continue
                filtered.append(r)
            valid = filtered
            if not valid:
                return []

        if len(valid) > 1:
            char_x, char_fy = w * 0.50, h * 0.73
            valid.sort(
                key=lambda r: (
                    1 if (pet_pills and vision.is_box_under_pet_nametag(r, pet_pills, h)) else 0,
                    0 if r.label == "yolo_rock_hit" else 1,
                    -round(float(r.score), 2),
                    math.hypot(r.x - char_x, (r.y + r.h // 2) - char_fy),
                )
            )
        return valid

    def _record_daily_limit_hit(self, reason: str) -> None:
        """
        Ghi nhận 1 lần dính giới hạn đập đá trong ngày ('Hôm nay không thể thu thập thêm gì ở đây nữa!'
        hoặc đập vỡ đá mà không thu được / không hiện 'Bảo quản').
        Đủ `max_daily_limit_hits` (mặc định 3) lần liên tiếp -> phát `_DailyLimitReached` dừng sạch!
        """
        limit = max(1, int(getattr(self.config, "max_daily_limit_hits", 3) or 3))
        self._daily_limit_hits += 1
        self.summary.daily_limit_hits = self._daily_limit_hits
        self._emit_progress()
        self._log(
            f"Cảnh báo giới hạn đập đá trong ngày ({self._daily_limit_hits}/{limit}): {reason}",
            level="warn",
        )
        if self._daily_limit_hits >= limit:
            raise _DailyLimitReached(
                f"Đã chạm giới hạn thu thập đá trong ngày {self._daily_limit_hits}/{limit} lần ({reason})"
            )

    def _is_close_enough_to_mine(self, rock: vision.MatchResult, w: int, h: int) -> bool:
        """
        Xác nhận nhân vật đã đứng ĐỦ GẦN TRONG KHÔNG GIAN 3D mới cho phép phanh & kiểm tra trước khi đập:
        1. Hỗ trợ cả đá thường lẫn Tảng đá khổng lồ (Mega Rock, h >= 145px cho phép lệch ngang rộng hơn
           tới 16%w và foot_y tới 94%h).
        2. Ưu tiên cao nhất — Model AI báo `yolo_rock_hit` với conf >= 0.55, kích thước đá gần thật
           (w >= 48, h >= 46), nằm sát trục nhân vật và chân đá ở đúng tầm chân.
        3. Nếu AI báo `yolo_rock_far` (hoặc HSV fallback): chỉ chấp nhận khi đá đủ to và chân đá sát tầm chân.
        """
        if not self._is_valid_mineable_rock(rock, w, h):
            return False

        char_x = w * 0.50
        foot_y = rock.y + rock.h // 2
        dx = abs(rock.x - char_x)
        is_mega = rock.w >= 130 or rock.h >= 145

        if rock.label == "yolo_rock_hit":
            if rock.w < 48 or rock.h < 46:
                return False
            max_dx = max(180, int(w * 0.19)) if is_mega else max(105, int(w * 0.12))
            max_fy = int(h * 0.96) if is_mega else int(h * 0.89)
            return (
                rock.score >= 0.55
                and dx <= max_dx
                and int(h * 0.64) <= foot_y <= max_fy
            )

        # Chặn tuyệt đối đá xa tí hon bị kích hoạt nhầm theo chiều Y!
        if rock.w < 54 or rock.h < 52:
            return False
        # Tảng đá khổng lồ (Mega Rock) ở sát chân dù AI gán yolo_rock_far -> vẫn cho phép phanh đập!
        if is_mega and rock.score >= 0.55 and dx <= max(180, int(w * 0.19)) and int(h * 0.64) <= foot_y <= int(h * 0.96):
            return True
        # Đá siêu sát bên cạnh nhân vật (w >= 65, h >= 60, foot_y sát chân): cho phép lệch ngang tới 105px để quay mặt đập!
        if rock.w >= 65 and rock.h >= 60 and dx <= max(105, int(w * 0.11)) and int(h * 0.68) <= foot_y <= int(h * 0.90):
            return True
        if dx > max(64, int(w * 0.072)):
            return False
        if int(h * 0.72) <= foot_y <= int(h * 0.86):
            return True
        if rock.h >= int(h * 0.22) and int(h * 0.66) <= foot_y <= int(h * 0.86):
            return True
        return False

    def _face_rock_360(self, rock: vision.MatchResult, w: int, h: int, duration_ms: int = 95) -> None:
        """
        Xoay mặt nhân vật 360° HƯỚNG THẲNG VÀO CỤC ĐÁ trước khi vung búa!
        Tính vector thực từ chân nhân vật (50%w, 73%h) tới đáy cục đá (rock.x, foot_y):
        - Đá trước mặt -> nhích LÊN (dy < 0)
        - Đá bên trái/phải -> nhích TRÁI/PHẢI (dx < 0 / > 0)
        - Đá hơi lệch sau lưng (foot_y > 73%h) -> nhích XUỐNG-TRÁI/PHẢI (dy > 0) để nhân vật quay mặt lại đúng hướng đá!
        Dùng bước nhích ngắn (95ms mặc định) để quay mặt chính xác mà không chạy trớ qua đá.
        """
        char_x = w * 0.50
        char_foot_y = h * 0.73
        foot_y = float(rock.y + rock.h // 2)
        vx = float(rock.x) - char_x
        vy = foot_y - char_foot_y
        if math.hypot(vx, vy) < 8.0:
            vx, vy = 0.0, -40.0
        self._move_joystick(int(round(vx * 2.0)), int(round(vy * 2.0)), duration_ms=duration_ms)

    def _verify_and_face_rock_before_swing(
        self,
        last_rock: vision.MatchResult,
        w: int,
        h: int,
    ) -> Optional[vision.MatchResult]:
        """
        KIỂM TRA KỸ LẠI LẦN CUỐI SAU KHI PHANH (Brake -> Settle -> Verify -> Face-Lock -> Re-Confirm):
        - Đợi 0.16s cho nhân vật dừng hẳn quán tính, chụp khung hình tươi kiểm tra lại vị trí thật của cục đá!
        - Nếu đá vẫn còn hơi xa hoặc lệch trục -> nhích áp sát có điều khiển tối đa 2 nhịp.
        - Sau khi xác nhận đứng SÁT ĐÁ -> quay mặt nhẹ (75-105ms) rồi CHỤP XÁC NHẬN LẠI 1 LẦN NỮA
          đảm bảo cục đá VẪN ĐANG SÁT TRƯỚC MẶT mới cho phép vung búa -> loại bỏ đập vu vơ!
        """
        char_x, char_foot_y = w * 0.50, h * 0.73
        if not hasattr(self.adb, "touch_down"):
            return last_rock if self._is_valid_mineable_rock(last_rock, w, h) else None

        prev_nudge_dist: Optional[float] = None
        for step in range(3):
            self._wait(0.16)
            fr = self._capture_bgr_fast()
            if self._handle_mining_popups(fr):
                return None
            rocks = self._filter_mineable_rocks(vision.find_mining_rocks(fr, conf_threshold=0.28), w, h, frame=fr)
            if not rocks:
                # Chỉ né Cổng màu hồng nếu không còn thấy cục đá hợp lệ nào và cổng hồng dí sát >= 42% chính diện
                if self.current_zone == ZONE_OBBY:
                    haz = vision.detect_pink_portal_hazard(fr)
                    if haz is not None and float(haz["ratio"]) >= 0.42 and haz["side"] == "center":
                        self._avoid_pink_portal_if_ahead(fr)
                        return None
                # Nếu vừa đứng sát cạnh cục đá mà frame đầu bị thân nhân vật che khuất/quay lưng -> thử quay mặt vào last_rock 1 nhịp rồi kiểm tra lại!
                last_fy = last_rock.y + last_rock.h // 2
                if step == 0 and (last_fy >= int(h * 0.55) or last_rock.w >= 55):
                    self._log(
                        f"Đứng sát cạnh đá ({last_rock.x}, foot_y={last_fy}) nhưng tạm bị khuất -> quay mặt hướng về cục đá kiểm tra lại!",
                        level="info",
                    )
                    self._face_rock_360(last_rock, w, h, duration_ms=130)
                    continue
                self._log("Kiểm tra lại trước khi đập: không còn thấy cục đá hợp lệ nào -> hủy đập!", level="info")
                return None

            best = rocks[0]
            fy = best.y + best.h // 2
            dx = abs(best.x - char_x)
            dist = math.hypot(best.x - char_x, fy - char_foot_y)

            # Lớp 3 (Tethered-Pet Check): nếu đã nhích áp sát mà box conf < 0.76 vẫn bám đúng cự ly cũ không rút ngắn -> Pet bám đuôi!
            if (
                prev_nudge_dist is not None
                and best.score < 0.76
                and dist >= prev_nudge_dist - 8.0
                and dist <= prev_nudge_dist + 22.0
            ):
                self._log(
                    f"Lọc Pet bám đuôi: sau khi nhích áp sát box ({best.x}, foot_y={fy}, conf={best.score:.2f}) "
                    f"vẫn giữ nguyên cự ly ({prev_nudge_dist:.0f}px -> {dist:.0f}px) -> hủy đập!",
                    level="warn",
                )
                return None

            if self._is_close_enough_to_mine(best, w, h):
                # Nếu cục đá đã nằm ngay thẳng trước mặt (nhờ chạy thẳng 1 đường) -> KHÔNG cần nhích thêm tránh trượt lố!
                moved_for_face = False
                if dx > 48 or fy > char_foot_y + 28:
                    face_ms = 75 if (dx <= 75 and fy <= char_foot_y + 40) else 100
                    self._face_rock_360(best, w, h, duration_ms=face_ms)
                    self._wait(0.14)
                    moved_for_face = True

                # XÁC NHẬN LẠI 1 FRAME SAU KHI DỪNG/QUAY MẶT: đá phải vẫn ở ngay gần nhân vật mới vung búa!
                still_ref = self._capture_bgr_fast() if moved_for_face else fr
                if best.score < 0.80:
                    # Lớp 1 (Static-Rock Gate): giữ yên 0.22s đo độ tĩnh bên trong box (bắt Pet/vật sống kể cả mất bảng tên!)
                    self._wait(0.22)
                fr_confirm = self._capture_bgr_fast()
                if self._handle_mining_popups(fr_confirm):
                    return None
                confirm_rocks = self._filter_mineable_rocks(
                    vision.find_mining_rocks(fr_confirm, conf_threshold=0.35),
                    w,
                    h,
                    frame=fr_confirm,
                )
                near_confirm = [
                    r for r in confirm_rocks
                    if self._is_close_enough_to_mine(r, w, h)
                    or (
                        r.w >= 46
                        and r.h >= 44
                        and abs(r.x - char_x) <= max(115, int(w * 0.13))
                        and int(h * 0.64) <= (r.y + r.h // 2) <= int(h * 0.90)
                    )
                ]
                if not near_confirm:
                    # Active Learning: đá vừa sát trước mặt nhưng quay mặt xong bị mất dấu ->
                    # chỉ ghi pet_occluded khi conf ban đầu đủ tin cậy (>= 0.62) để tránh nhiễm ảnh Pet giả!
                    if best.label in ("yolo_rock_far", "yolo_rock_hit") and (
                        self.current_zone == ZONE_ZOMBIE or best.score >= 0.62
                    ):
                        occ_cat = "zombie_fence" if self.current_zone == ZONE_ZOMBIE else "pet_occluded"
                        cls_b = 1 if best.label == "yolo_rock_hit" else 0
                        self._collector.record(
                            fr_confirm,
                            category=occ_cat,
                            serial=self.serial,
                            zone=self.current_zone,
                            boxes=[(cls_b, best.x, best.y, best.w, best.h)],
                            score=best.score,
                            note=f"Mất dấu xác nhận sát chân ({occ_cat}, trước đó foot_y={fy}, {best.label} {best.score:.2f})",
                        )
                    self._log(
                        f"Hủy đập vu vơ: sau khi quay mặt không còn thấy cục đá sát trước mặt (trước đó: {best.x}, foot_y={fy})!",
                        level="warn",
                    )
                    return None

                final_rock = near_confirm[0]
                # Kiểm tra Lớp 1 (Static-Rock Gate) cho nhóm box nghi ngờ (conf < 0.80):
                # Đá thật đứng yên tuyệt đối (mov_pct ~ 0%), còn mọi loài Pet đều có animation thở/nhún/trượt quán tính (>= 12%)!
                if final_rock.score < 0.80:
                    motion = vision.measure_box_motion(still_ref, fr_confirm, final_rock)
                    if motion["bg_med"] <= 2.5 and motion["mov_pct"] >= 12.0 and motion["roi_mean"] >= 5.5:
                        self._log(
                            f"Lọc Pet/vật sống (Static-Rock Gate): nền tĩnh (bg={motion['bg_med']:.1f}) nhưng box "
                            f"({final_rock.x}, {final_rock.y}, conf={final_rock.score:.2f}) biến động {motion['mov_pct']:.0f}% -> hủy đập!",
                            level="warn",
                        )
                        return None

                final_fy = final_rock.y + final_rock.h // 2
                self._pending_mine_snapshot = (fr_confirm.copy(), final_rock)
                self._log(
                    f"Xác nhận 2 lớp trước khi đập OK: ({final_rock.x}, foot_y={final_fy}, {final_rock.w}x{final_rock.h}, "
                    f"{final_rock.label} {final_rock.score:.2f}) -> đập ngay!",
                    level="ok",
                )
                return final_rock

            if step < 2 and dist <= 200.0:
                prev_nudge_dist = dist
                nudge_ms = 180 if dist < 105.0 else 300
                self._log(
                    f"Kiểm tra lại trước khi đập (nhịp {step + 1}/2): đá còn cách {dist:.0f}px "
                    f"({best.x}, foot_y={fy}, {best.w}x{best.h}, {best.label}) -> nhích áp sát thêm {nudge_ms}ms!",
                    level="info",
                )
                self._face_rock_360(best, w, h, duration_ms=nudge_ms)
                continue

            self._log(
                f"Kiểm tra lại trước khi đập KHÔNG ĐẠT: đá gần nhất ở ({best.x}, foot_y={fy}, {best.w}x{best.h}, "
                f"{best.label} {best.score:.2f}) chưa đủ gần -> hủy đập!",
                level="warn",
            )
            return None
        return None

    @staticmethod
    def _forward_steer_vector(rock_x: int, w: int) -> Tuple[int, int]:
        """
        Tính vector Joystick LUÔN TIẾN VỀ PHÍA TRƯỚC (joy_dy < 0) kết hợp bẻ lái TRÁI / PHẢI linh hoạt
        theo góc nhìn hiện tại — KHÔNG BAO GIỜ kéo lùi xuống dưới!
        - Cục đá ngay trước mặt (|err_x| <= 55): đi thẳng LÊN (0, -90).
        - Cục đá lệch trái/phải: đi chếch TRÁI-LÊN hoặc PHẢI-LÊN tỷ lệ theo độ lệch ngang.
        """
        err_x = rock_x - (w * 0.50)
        if abs(err_x) <= 55:
            return (0, -90)
        if abs(err_x) <= 150:
            steer_x = int(max(-60, min(60, err_x * 0.42)))
            return (steer_x, -80)
        steer_x = int(max(-85, min(85, err_x * 0.48)))
        return (steer_x, -55)

    @staticmethod
    def _realtime_steer_target(
        rock: vision.MatchResult,
        w: int,
        h: int,
        jx: int,
        jy: int,
        radius: float = 82.0,
    ) -> Tuple[int, int]:
        """
        Bộ điều khiển lái tỷ lệ (Proportional Steering Controller) theo vị trí cục đá tức thời:
        - Luôn hướng TIẾN VỀ PHÍA TRƯỚC (ty < jy) và bẻ góc Trái/Phải liên tục mượt mà theo độ lệch ngang.
        - Khi cục đá đã rất gần (foot_y > 42%h): giảm nhẹ biên độ kéo (radius nhỏ hơn) để giảm tốc
          tránh chạy trớ (overshoot) qua khỏi cục đá!
        """
        err_x = float(rock.x) - (w * 0.50)
        foot_y = float(rock.y + rock.h // 2)
        forward_gap = max(55.0, (h * 0.72) - foot_y)

        # Giảm tốc chủ động khi cục đá tụt gần vùng chân thật (foot_y >= 56%h) để phanh chuẩn không overshoot
        if foot_y >= h * 0.56:
            eff_radius = radius * 0.60
        elif foot_y >= h * 0.44:
            eff_radius = radius * 0.82
        else:
            eff_radius = radius
        # Khóa lái THẲNG TẮP (angle = 0 -> Joystick kéo thẳng đứng 100%) khi cục đá đã nằm trong hành lang giữa (|err_x| <= 72px)!
        if abs(err_x) <= 72.0:
            angle = 0.0
        else:
            # Nếu đá hơi trôi lệch > 72px thì bẻ lái rất mượt (0.75x, tối đa ±35°) tránh bẻ chéo nút Joystick!
            angle = math.atan2(err_x * 0.75, forward_gap)
            max_ang = math.radians(35.0)
            angle = max(-max_ang, min(max_ang, angle))

        tx = max(12, min(w - 12, int(round(jx + eff_radius * math.sin(angle)))))
        ty = max(12, min(h - 12, int(round(jy - eff_radius * math.cos(angle)))))
        return tx, ty

    def _state_approach_and_mine(self, initial_rock: vision.MatchResult) -> None:
        self._set_state(MiningState.APPROACH_AND_MINE)
        self._occluded_approach_snapshot = None
        w, h = self.config.screen_width, self.config.screen_height
        char_x, char_foot_y = w * 0.50, h * 0.72
        jx, jy = int(self.config.joystick_x), int(self.config.joystick_y)

        # Pha 1A: Đưa cục đá vào chính giữa màn hình (Camera - Nhân vật - Cục đá nằm trên 1 đường thẳng!)
        rock = initial_rock
        reached_close = self._is_close_enough_to_mine(rock, w, h)
        use_realtime_touch = (
            hasattr(self.adb, "touch_down")
            and hasattr(self.adb, "touch_move")
            and hasattr(self.adb, "touch_up")
        )

        if not reached_close and use_realtime_touch and abs(rock.x - char_x) > 66:
            centered = self._center_rock_on_screen(rock, w, h, max_steps=3)
            if centered is None:
                self._consecutive_aborts += 1
                self._log("Mất dấu cục đá khi căn giữa -> trả về quét lại thay vì quay bỏ chạy!", level="info")
                return
            rock = centered
            reached_close = self._is_close_enough_to_mine(rock, w, h)

        # Pha 1B: Chạy THẲNG 1 đường tới chạm đá (Real-Time Visual Servoing + Contact Stop Detector)
        if not reached_close:
            best_dist = 9999.0
            last_improve_ts = time.monotonic()
            approach_deadline = time.monotonic() + 8.5
            lost_frames = 0
            contact_stall_frames = 0
            prev_rock_pt: Optional[Tuple[int, int]] = None
            holding = False
            last_tx, last_ty = jx, jy - 82

            try:
                if use_realtime_touch:
                    last_tx, last_ty = self._realtime_steer_target(rock, w, h, jx, jy)
                    self.adb.touch_down(self.serial, jx, jy)
                    holding = True
                    self.adb.touch_move(self.serial, last_tx, last_ty)

                while time.monotonic() < approach_deadline:
                    self._check_stop()
                    frame = self._capture_bgr_fast()

                    # Kiểm tra nhanh nếu đột ngột nổ popup Bảo quản / Sửa chữa trong lúc chạy
                    if vision.find_mining_repair_dialog(frame) is not None or vision.find_mining_store_button(frame) is not None:
                        if holding:
                            self.adb.touch_up(self.serial, last_tx, last_ty)
                            holding = False
                        self._handle_mining_popups(frame)
                        return

                    # Hạ nhẹ ngưỡng bám conf=0.25 trong lúc đã khóa mục tiêu nhưng vẫn lọc bỏ đá trang trí khổng lồ & Pet!
                    rocks = self._filter_mineable_rocks(vision.find_mining_rocks(frame, conf_threshold=0.25), w, h, frame=frame)
                    if not rocks:
                        lost_frames += 1
                        # Nếu đá đang nằm ngay sau đầu nhân vật ở trục giữa (415..545px) -> cho phép chạy thẳng thêm 8 frame (~0.8s)
                        # để nhân vật bước qua góc che và cục đá trồi ra to rõ trước mặt!
                        in_head_shadow = (w * 0.42) <= rock.x <= (w * 0.58) and rock.y <= int(h * 0.65)
                        in_pet_corridor = (w * 0.28) <= rock.x <= (w * 0.72) and rock.y <= int(h * 0.86)
                        if (
                            lost_frames == 1
                            and self._occluded_approach_snapshot is None
                            and rock.label in ("yolo_rock_far", "yolo_rock_hit")
                            and (self.current_zone == ZONE_ZOMBIE or in_pet_corridor)
                        ):
                            occ_cat = "zombie_fence" if self.current_zone == ZONE_ZOMBIE else "pet_occluded"
                            self._occluded_approach_snapshot = (frame.copy(), rock, occ_cat)
                        max_lost = 9 if in_head_shadow else 3
                        if lost_frames >= max_lost:
                            last_fy = rock.y + rock.h // 2
                            # CHẶN LỖI OVERSHOOT (foot_y=505 trôi ra sau lưng!): chỉ coi là sát chân nếu foot_y <= 84%h (454px)!
                            was_right_at_feet = (
                                (rock.label == "yolo_rock_hit" and last_fy <= int(h * 0.86))
                                or (int(h * 0.62) <= last_fy <= int(h * 0.84) and abs(rock.x - char_x) <= 78)
                            )
                            if was_right_at_feet:
                                reached_close = True
                            else:
                                # Active Learning: phân loại rõ mất dấu do hàng rào khu Zombie / pet che vùng nhân vật / mất dấu thường
                                is_ai_rock = rock.label in ("yolo_rock_far", "yolo_rock_hit")
                                cls_r = 1 if rock.label == "yolo_rock_hit" else 0
                                if self.current_zone == ZONE_ZOMBIE:
                                    lost_cat = "zombie_fence"
                                    lost_boxes = [(cls_r, rock.x, rock.y, rock.w, rock.h)] if is_ai_rock else []
                                    lost_note = f"Mất dấu sau hàng rào/vật cản khu Zombie (last foot_y={last_fy}, {rock.label})"
                                elif in_pet_corridor and is_ai_rock:
                                    lost_cat = "pet_occluded"
                                    lost_boxes = [(cls_r, rock.x, rock.y, rock.w, rock.h)]
                                    lost_note = f"Mất dấu vùng nhân vật/pet khi bám đá (last foot_y={last_fy}, {rock.label})"
                                else:
                                    lost_cat = "approach_lost"
                                    lost_boxes = []
                                    lost_note = f"Mất dấu khi bám đá (last foot_y={last_fy}, {rock.label})"
                                self._collector.record(
                                    frame,
                                    category=lost_cat,
                                    serial=self.serial,
                                    zone=self.current_zone,
                                    boxes=lost_boxes,
                                    score=rock.score,
                                    note=lost_note,
                                )
                                self._log(
                                    f"Mất dấu / chạy trớ cục đá (cuối cùng foot_y={last_fy}, {rock.label}) -> phanh bỏ qua!",
                                    level="info",
                                )
                            break
                        continue
                    lost_frames = 0

                    # 1. Nếu có cục đá ĐÃ Ở ĐÚNG TẦM ĐẬP 3D (yolo_rock_hit hoặc sát chân) -> PHANH NGAY!
                    close_now = [r for r in rocks if self._is_close_enough_to_mine(r, w, h)]
                    if close_now:
                        rock = close_now[0]
                        reached_close = True
                        break

                    # Né Cổng màu hồng (thu hẹp chặt: chỉ né khi cổng dí sát >= 36% chính diện VÀ đá đang bám còn xa phía trên!)
                    if self.current_zone == ZONE_OBBY:
                        cur_fy = rock.y + rock.h // 2
                        if rock.label != "yolo_rock_hit" and cur_fy < int(h * 0.58):
                            haz = vision.detect_pink_portal_hazard(frame)
                            if haz is not None and haz["side"] == "center" and float(haz["ratio"]) >= 0.36:
                                self._log(
                                    f"Đang bám đá xa nhưng Cổng màu hồng dí sát trước mặt ({float(haz['ratio']):.0%}) -> phanh né kẹt!",
                                    level="warn",
                                )
                                break

                    # 2. Khóa bám mục tiêu (Nearest-Neighbor Lock)
                    tracked = min(rocks, key=lambda r: math.hypot(r.x - rock.x, r.y - rock.y))
                    if math.hypot(tracked.x - rock.x, tracked.y - rock.y) <= 175.0:
                        rock = tracked
                    else:
                        rock = rocks[0]

                    foot_y = rock.y + rock.h // 2
                    dist = math.hypot(rock.x - char_x, max(0.0, char_foot_y - foot_y))

                    # Contact Stop Detector: đang chạy thẳng vào đá ở ngay giữa màn hình -> đá đứng yên vì nhân vật đã CHẠM CỨNG vào đá!
                    is_mega_track = rock.w >= 130 or rock.h >= 145
                    if (
                        abs(rock.x - char_x) <= (140 if is_mega_track else 78)
                        and rock.w >= 48
                        and rock.h >= 46
                        and int(h * 0.62) <= foot_y <= int(h * 0.96 if is_mega_track else h * 0.89)
                        and prev_rock_pt is not None
                        and math.hypot(rock.x - prev_rock_pt[0], rock.y - prev_rock_pt[1]) <= 8.0
                    ):
                        contact_stall_frames += 1
                        if contact_stall_frames >= 3:
                            self._log(
                                f"Chạy thẳng chạm cứng cục đá giữa màn hình ({rock.x}, foot_y={foot_y}, {rock.w}x{rock.h}) -> phanh đập ngay!",
                                level="ok",
                            )
                            reached_close = True
                            break
                    else:
                        contact_stall_frames = 0
                    prev_rock_pt = (rock.x, rock.y)

                    if dist < best_dist - 6.0:
                        best_dist = dist
                        last_improve_ts = time.monotonic()
                    elif (time.monotonic() - last_improve_ts) >= 2.4:
                        if self.current_zone == ZONE_ZOMBIE and rock.label in ("yolo_rock_far", "yolo_rock_hit"):
                            cls_r = 1 if rock.label == "yolo_rock_hit" else 0
                            self._collector.record(
                                frame,
                                category="zombie_fence",
                                serial=self.serial,
                                zone=self.current_zone,
                                boxes=[(cls_r, rock.x, rock.y, rock.w, rock.h)],
                                score=rock.score,
                                note=f"Kẹt hàng rào 2.4s tại khu Zombie (foot_y={foot_y}, {rock.label} {rock.score:.2f})",
                            )
                        self._log(
                            f"Bám đá real-time 2.4s không tiến gần thêm (foot_y={foot_y}, {rock.label}) -> phanh bỏ qua!",
                            level="warn",
                        )
                        break

                    if use_realtime_touch:
                        ntx, nty = self._realtime_steer_target(rock, w, h, jx, jy)
                        if math.hypot(ntx - last_tx, nty - last_ty) >= 6.0:
                            last_tx, last_ty = ntx, nty
                            self.adb.touch_move(self.serial, last_tx, last_ty)
                    else:
                        sx, sy = self._forward_steer_vector(rock.x, w)
                        self._move_joystick(sx, sy, duration_ms=220)
            finally:
                if holding:
                    try:
                        self.adb.touch_up(self.serial, last_tx, last_ty)
                    except Exception:
                        pass

            if not reached_close:
                self._consecutive_aborts += 1
                if self._consecutive_aborts >= 3:
                    self._consecutive_aborts = 0
                    self._spot_fake_skips += 1
                    self._log(
                        f"Bị mất dấu / hủy bám đá 3 lần liên tiếp tại chỗ cũ (lần #{self._spot_fake_skips}) -> quay lưng 170° rời khỏi vật thể giả!",
                        level="warn",
                    )
                    self._rotate_camera(delta_x=-215, duration_ms=220)
                    self._wait(0.10)
                    self._rotate_camera(delta_x=-215, duration_ms=220)
                    self._move_joystick(0, -85, duration_ms=1600)
                    self._wait(0.25)
                else:
                    self._rotate_camera(delta_x=-210, duration_ms=230)
                return

        # Kiểm tra kỹ lại lần cuối sau khi dừng hẳn quán tính & xoay mặt 360° hướng thẳng vào cục đá!
        verified = self._verify_and_face_rock_before_swing(rock, w, h)
        if verified is None:
            self._consecutive_aborts += 1
            if self._consecutive_aborts >= 4:
                self._consecutive_aborts = 0
                self._spot_fake_skips += 1
                if self._last_gps is not None:
                    self._planner.record_fake_rock(self.current_zone, self._last_gps[0], self._last_gps[1])
                self._log(
                    f"Hủy đập 4 lần liên tiếp (khả năng kẹt tảng đá trang trí/bục xám #{self._spot_fake_skips}) -> quay lưng 170° bước đi sang chỗ khác!",
                    level="warn",
                )
                self._rotate_camera(delta_x=215, duration_ms=220)
                self._wait(0.10)
                self._rotate_camera(delta_x=215, duration_ms=220)
                self._move_joystick(0, -85, duration_ms=1600)
                self._wait(0.25)
            else:
                # Chỉ quay nhẹ kiểm tra lại xung quanh (không quay phắt 73° làm mất dấu cục đá đang đứng ngay cạnh!)
                self._rotate_camera(delta_x=95, duration_ms=160)
            return
        rock = verified

        # Pha 2: Đập liên tục + kiểm tra vòng phản hồi (Bảo quản / Sửa chữa / Đập hụt / Mất đá -> DỪNG NGAY!)
        mine_deadline = time.monotonic() + max(10.0, float(self.config.max_mine_sec or 28.0))
        max_misses = max(1, int(self.config.max_miss_retries or 2))
        consecutive_misses = 0
        no_rock_checks = 0
        seen_rock_while_swinging = False
        hits = 0
        # Chống đếm nhầm bong bóng đập hụt CŨ còn lưu ngắn trên đầu sau khi đã căn lại hướng
        miss_cooldown_until = 0.0

        while time.monotonic() < mine_deadline:
            self._check_stop()
            paused_extra = self._consume_paused_sec()
            if paused_extra > 0:
                mine_deadline += paused_extra
                if miss_cooldown_until > 0:
                    miss_cooldown_until += paused_extra

            hx, hy = self._hit_pos
            self._tap(hx, hy)
            hits += 1
            self._wait(0.36)

            if hits <= 4 or (hits % 2 == 0):
                frame = self._capture_bgr()
                pop = self._handle_mining_popups(frame)
                if pop == "store":
                    return
                if pop == "repair":
                    consecutive_misses = 0
                    no_rock_checks = 0
                    miss_cooldown_until = 0.0
                    mine_deadline = max(mine_deadline, time.monotonic() + 18.0)
                    continue
                if pop == "exit_dismissed":
                    continue

                # Kiểm tra TRƯỚC bong bóng đập hụt: thông báo 3 dòng chạm giới hạn thu thập đá trong ngày!
                # ('Hôm nay không thể / thu thập thêm gì ở / đây nữa!')
                if vision.has_mining_daily_limit_bubble(frame):
                    self._record_daily_limit_hit("Xuất hiện thông báo 'Hôm nay không thể thu thập thêm gì ở đây nữa!'")
                    return

                if time.monotonic() >= miss_cooldown_until and vision.has_mining_miss_bubble(frame):
                    # Đừng vội quay lưng bỏ chạy ngay vì có thể nhận nhầm thông báo / tia lóe lúc vỡ đá /
                    # bong bóng cũ chưa tắt. Đứng chờ ~1.6s cho bảng thông báo tắt hẳn rồi mới kiểm tra lại đá!
                    self._log(
                        f"Phát hiện thông báo nghi đập hụt ({consecutive_misses + 1}/{max_misses}) -> "
                        "đứng đợi 1.6s cho thông báo tắt rồi kiểm tra lại đá...",
                        level="warn",
                    )
                    mine_deadline += 1.6
                    recheck_frame = frame
                    for _ in range(2):
                        self._wait(0.8)
                        recheck_frame = self._capture_bgr()
                        pop_recheck = self._handle_mining_popups(recheck_frame)
                        if pop_recheck == "store":
                            return
                        if pop_recheck == "repair":
                            consecutive_misses = 0
                            no_rock_checks = 0
                            miss_cooldown_until = 0.0
                            mine_deadline = max(mine_deadline, time.monotonic() + 18.0)
                            recheck_frame = None
                            break
                        if pop_recheck == "exit_dismissed":
                            recheck_frame = self._capture_bgr()
                    if recheck_frame is None:
                        continue

                    if self._avoid_pink_portal_if_ahead(recheck_frame):
                        return

                    # Sau khi thông báo đã tắt -> chụp & kiểm tra lại xem cục đá có thực sự còn ở trước mặt không
                    rocks = self._filter_mineable_rocks(
                        vision.find_mining_rocks(recheck_frame, conf_threshold=0.30), w, h, frame=recheck_frame
                    )
                    near_rocks = [
                        r for r in rocks
                        if abs(r.x - char_x) <= (max(190, int(w * 0.20)) if (r.w >= 130 or r.h >= 145) else max(145, int(w * 0.16)))
                        and int(h * 0.58) <= (r.y + r.h // 2) <= int(h * 0.96 if (r.w >= 130 or r.h >= 145) else h * 0.92)
                    ]

                    if not near_rocks and hasattr(self.adb, "touch_down"):
                        self._log(
                            "Sau khi chờ thông báo tắt không còn thấy cục đá gần chân nhân vật -> "
                            "dừng đập tại chỗ (không chạy đi xa) để quét lại!",
                            level="warn",
                        )
                        return

                    consecutive_misses += 1
                    if consecutive_misses >= max_misses:
                        self.summary.fake_rocks_skipped += 1
                        self._spot_fake_skips += 1
                        if self._last_gps is not None:
                            self._planner.record_fake_rock(self.current_zone, self._last_gps[0], self._last_gps[1])
                        # Active Learning: ghi nhận Hard Negative (vật thể bị nhận nhầm thành đá gây đập hụt liên tiếp)
                        fp_frame = self._pending_mine_snapshot[0] if self._pending_mine_snapshot is not None else recheck_frame
                        fp_score = self._pending_mine_snapshot[1].score if self._pending_mine_snapshot is not None else rock.score
                        self._pending_mine_snapshot = None
                        self._collector.record(
                            fp_frame,
                            category="fake_rock_fp",
                            serial=self.serial,
                            zone=self.current_zone,
                            boxes=[],
                            score=fp_score,
                            note=f"Đập hụt liên tiếp {consecutive_misses}/{max_misses} (Hard Negative)",
                        )
                        self._emit_progress()
                        self._log(
                            f"Xác nhận đập hụt liên tiếp ({consecutive_misses}/{max_misses}, đá giả/đá trang trí lần #{self._spot_fake_skips}) -> "
                            "quay lưng 170° bỏ qua!",
                            level="warn",
                        )
                        self._rotate_camera(delta_x=-215, duration_ms=220)
                        self._wait(0.10)
                        self._rotate_camera(delta_x=-215, duration_ms=220)
                        self._move_joystick(0, -85, duration_ms=2000)
                        self._wait(0.3)
                        return

                    if near_rocks:
                        target_r = near_rocks[0]
                        # Lớp 3 (Smart Strafe khi hụt lần 1 với box nghi ngờ < 0.80):
                        # Lách ngang 1 bước ngắn 200ms để tách Pet chắn mặt / bóc trần Pet bám đuôi thay vì đập lại y chỗ cũ!
                        if consecutive_misses == 1 and target_r.score < 0.80 and hasattr(self.adb, "touch_down"):
                            strafe_dir = 85 if target_r.x <= char_x else -85
                            prev_rx = target_r.x
                            self._log(
                                f"Đập hụt lần 1 trên box nghi ngờ ({target_r.x}, {target_r.y}, conf={target_r.score:.2f}) -> "
                                "lách ngang 200ms kiểm tra Pet chắn mặt!",
                                level="info",
                            )
                            self._move_joystick(strafe_dir, -15, duration_ms=200)
                            self._wait(0.18)
                            fr_strafe = self._capture_bgr_fast()
                            if self._handle_mining_popups(fr_strafe) == "store":
                                return
                            after_strafe = self._filter_mineable_rocks(
                                vision.find_mining_rocks(fr_strafe, conf_threshold=0.35), w, h, frame=fr_strafe
                            )
                            after_near = [
                                r for r in after_strafe
                                if abs(r.x - char_x) <= max(165, int(w * 0.18))
                                and int(h * 0.58) <= (r.y + r.h // 2) <= int(h * 0.93)
                            ]
                            if not after_near:
                                self._log("Sau khi lách ngang không còn thấy đá thật -> bỏ qua (khả năng là Pet)!", level="warn")
                                return
                            # Nếu đi sang phải (+85) mà box cũng dịch sang phải theo mình (hoặc ngược lại) và conf thấp -> Pet bám đuôi!
                            moved_with_player = (strafe_dir > 0 and after_near[0].x > prev_rx + 18) or (
                                strafe_dir < 0 and after_near[0].x < prev_rx - 18
                            )
                            if moved_with_player and after_near[0].score < 0.78:
                                self._log(
                                    f"Lọc Pet bám đuôi sau lách ngang: box dịch theo hướng nhân vật ({prev_rx} -> {after_near[0].x}) -> bỏ qua!",
                                    level="warn",
                                )
                                return
                            target_r = after_near[0]

                        self._log(
                            f"Sau khi chờ thông báo tắt vẫn thấy cục đá tại ({target_r.x}, {target_r.y}) -> "
                            "căn lại hướng và đập tiếp!",
                            level="info",
                        )
                        self._face_rock_360(target_r, w, h, duration_ms=190)
                        self._wait(0.20)
                    else:
                        self._move_joystick(0, -85, duration_ms=320)
                        self._wait(0.20)

                    if hasattr(self.adb, "touch_down"):
                        miss_cooldown_until = time.monotonic() + 2.5
                elif time.monotonic() >= miss_cooldown_until:
                    consecutive_misses = 0

                # GIÁM SÁT HIỆN DIỆN ĐÁ KHI ĐANG ĐẬP (Active Rock Presence Guard + Nhận diện vỡ đá không rơi thưởng):
                # Nếu cục đá biến mất (bị người khác đập trước / vừa vỡ / chạm giới hạn ngày không hiện 'Bảo quản') ->
                # 3 nhịp trống liên tiếp thì chờ nhẹ 0.45s kiểm tra nốt popup 'Bảo quản' rồi DỪNG NGAY!
                if hasattr(self.adb, "touch_down") and hits >= 2:
                    live_rocks = self._filter_mineable_rocks(
                        vision.find_mining_rocks(frame, conf_threshold=0.28), w, h, frame=frame
                    )
                    still_near = any(
                        abs(r.x - char_x) <= (max(195, int(w * 0.21)) if (r.w >= 130 or r.h >= 145) else max(155, int(w * 0.17)))
                        and int(h * 0.56) <= (r.y + r.h // 2) <= int(h * 0.96 if (r.w >= 130 or r.h >= 145) else h * 0.93)
                        for r in live_rocks
                    )
                    if still_near:
                        seen_rock_while_swinging = True
                        no_rock_checks = 0
                    else:
                        no_rock_checks += 1
                        if no_rock_checks >= 3:
                            self._wait(0.45)
                            fr_end = self._capture_bgr()
                            if self._handle_mining_popups(fr_end) == "store":
                                return
                            if vision.has_mining_daily_limit_bubble(fr_end):
                                self._record_daily_limit_hit("Xuất hiện thông báo 'Hôm nay không thể thu thập thêm gì ở đây nữa!'")
                                return
                            if hits >= 4 and consecutive_misses == 0 and seen_rock_while_swinging:
                                self._record_daily_limit_hit(
                                    f"Đập vỡ đá ({hits} nhát) nhưng không thu được đá / không hiện 'Bảo quản'"
                                )
                                return
                            self._log(
                                "Không còn thấy cục đá trước mặt sau 3 nhịp kiểm tra -> DỪNG ĐẬP ngay (chống đập vu vơ vào không khí)!",
                                level="warn",
                            )
                            return

        self._log("Quá thời gian đập 1 cục đá mà chưa vỡ -> di chuyển sang tìm cục đá khác!", level="info")
        self._patrol_wide_step()

    # ------------------------------------------------------------------
    # Điểm chạy chính của Chức năng B — Đập đá
    # ------------------------------------------------------------------
    def run(self) -> MiningSummary:
        self.summary = MiningSummary(
            status="Đang chạy",
            zone=self.current_zone,
            updated_at=datetime.now().strftime("%H:%M:%S"),
        )
        self._last_rock_ts = time.monotonic()
        self._emit_progress()

        goal_txt = f"{self.config.max_rocks} viên" if self.config.max_rocks > 0 else "liên tục tới khi Dừng"
        mode_txt = "AI Robot Hút Bụi (Tự học)" if self.config.nav_mode == "robot" else "Lộ trình cố định (Khu 5→6→4)"
        self._log(
            f"Chức năng B (Đập đá) bắt đầu tại {ZONE_LABELS.get(self.current_zone)} • Chế độ: {mode_txt} • "
            f"Mục tiêu: {goal_txt} • Đổi khu sau {int(self.config.zone_switch_sec)}s không có đá.",
            level="ok",
        )

        try:
            max_restarts = max(0, int(self.config.max_crash_restarts))
            crash_count = 0
            need_teleport = True
            prev_rocks_mined = 0
            reboot_interval_sec = max(0.0, float(getattr(self.config, "auto_reboot_interval_min", 360.0) or 0.0)) * 60.0
            health_guard = RuntimeHealthGuard(
                adb=self.adb,
                serial=self.serial,
                game_package=self.config.game_package or "com.vng.playtogether",
                stop_event=self.stop_event,
                log_fn=self._log,
                wait_fn=lambda s: self._wait(s),
                check_stop_fn=self._check_stop,
                ram_threshold_percent=float(getattr(self.config, "auto_reboot_ram_percent", 75.0) or 0.0),
                reboot_interval_sec=reboot_interval_sec,
                min_reboot_cooldown_sec=max(120.0, reboot_interval_sec),
                defer_first_ram_reboot=(reboot_interval_sec > 0.0),
                emergency_ram_percent=93.0,
                unit_label="viên",
                auto_recover=bool(getattr(self.config, "auto_recover_disconnect", True)),
                max_recoveries=4,
                recovery_reset_sec=600.0,
                wait_boot_sec=110.0,
                relaunch_wait_sec=7.0,
                clear_onnx_on_cleanup=True,
            )

            while True:
                self._check_stop()
                if self.config.max_rocks > 0 and self.summary.rocks_mined >= self.config.max_rocks:
                    self.summary.status = "Xong"
                    self.summary.note = (
                        f"Đập xong {self.summary.rocks_mined} viên (Sửa: {self.summary.repairs_done}, "
                        f"Đổi khu: {self.summary.zone_switches})"
                    )
                    self._set_state(MiningState.COMPLETED)
                    self._log(f"Chức năng B hoàn tất mục tiêu: {self.summary.note}", level="ok")
                    break

                # Điểm dừng an toàn (giữa 2 lượt quét / sau khi đập xong viên đá):
                # 1) Dọn GC định kỳ mỗi 5 viên
                # 2) Nếu RAM Windows >= ngưỡng hoặc chạy đủ chu kỳ -> tự reboot đúng tab này xả sạch RAM VirtualBox!
                if self.summary.rocks_mined > prev_rocks_mined:
                    health_guard.note_unit_completed(
                        self.summary.rocks_mined - prev_rocks_mined,
                        gc_every=5,
                    )
                    prev_rocks_mined = self.summary.rocks_mined

                if health_guard.check_and_prevent_oom():
                    self._wait_lobby_ready_after_relaunch(timeout_sec=80.0)
                    self._last_fg_check_ts = time.monotonic() + 5.0
                    self._last_rock_ts = time.monotonic()
                    need_teleport = True
                    crash_count = 0
                    continue

                try:
                    self._ensure_game_foreground(force_check=(crash_count > 0))
                    if need_teleport:
                        self._state_teleport_zone(self.current_zone)
                        need_teleport = False

                    rock = self._state_search_rock()
                    if rock is None:
                        continue
                    self._state_approach_and_mine(rock)
                except (_StoppedByUser, _DailyLimitReached):
                    raise
                except _GameCrashed:
                    crash_count += 1
                    if crash_count > max_restarts:
                        raise RuntimeError(f"Game bị văng quá {max_restarts + 1} lần liên tiếp khi Đập đá.")
                    pkg = self.config.game_package or "com.vng.playtogether"
                    self._log(
                        f"Đập đá: game bị văng (lần {crash_count}/{max_restarts}) -> mở lại {pkg}!",
                        level="warn",
                    )
                    if hasattr(self.adb, "launch_app"):
                        self.adb.launch_app(self.serial, pkg)
                    self._wait(8.0)
                    self._wait_lobby_ready_after_relaunch(timeout_sec=80.0)
                    self._last_fg_check_ts = time.monotonic() + 5.0
                    need_teleport = True
                except Exception as exc:
                    err_txt = str(exc)
                    if is_adb_disconnect_error(err_txt) and health_guard.try_recover_from_error(err_txt):
                        self._wait_lobby_ready_after_relaunch(timeout_sec=80.0)
                        self._last_fg_check_ts = time.monotonic() + 5.0
                        self._last_rock_ts = time.monotonic()
                        need_teleport = True
                        crash_count = 0
                        continue
                    raise

        except _DailyLimitReached as exc:
            self.summary.status = "Xong"
            self.summary.note = (
                f"Đã dừng tự động: chạm giới hạn thu thập đá trong ngày ({self._daily_limit_hits} lần) • "
                f"Tổng đập được {self.summary.rocks_mined} viên"
            )
            self._set_state(MiningState.COMPLETED)
            self._emit_progress()
            self._log(
                f"Chức năng B (Đập đá) tự động dừng sạch do hết lượt thu thập trong ngày: {exc} ({self.summary.note})",
                level="warn",
            )
        except _StoppedByUser:
            self.summary.status = "Đã dừng"
            self.summary.note = f"Đã đập {self.summary.rocks_mined} viên (dừng thủ công)"
            self._set_state(MiningState.STOPPED)
            self._log(f"Chức năng B (Đập đá) đã dừng tức thì ({self.summary.note}).", level="warn")
        except Exception as exc:
            failed_state = self.state.value
            safe_err = sanitize_secret(str(exc), "")
            self.summary.status = "Lỗi"
            self.summary.note = safe_err
            self._set_state(MiningState.COMPLETED)
            self._log(f"Chức năng B lỗi tại {failed_state}: {safe_err}", level="error")
        finally:
            self._planner.clear_live_pose(self.serial)

        return self.summary
