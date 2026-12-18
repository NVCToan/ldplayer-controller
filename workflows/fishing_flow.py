"""
Chức năng C — Máy trạng thái hữu hạn (FSM) Tự động Câu cá + AI Lọc bóng 5 Map (YOLO26 ONNX 320x320)
cho Play Together VNG trên LDPlayer 14 (960x540 DPI 160).

Quy trình chuẩn khép kín 24/7 (tương đương LTFishinVIP):
  1. PREPARE_ROD: Kiểm tra lá chắn popup/vòng quay 7h/mất mạng -> nếu đang ở trạng thái RẢNH (IDLE),
     đảm bảo nhân vật đang cầm cần câu (tự mở hàng chờ Ngôi sao & rút cần ở ô `rod_slot` #1..8 nếu chưa cầm).
  2. CAST_AND_WATCH:
     - Nếu đang RẢNH -> bấm nút Quăng cần (`cast_x, cast_y`, mặc định 763, 336) và xác nhận phao đã vào trạng thái câu.
     - Nếu bấm quăng chưa ăn (vẫn đang RẢNH) -> tự quăng lại ngay lập tức (KHÔNG chờ timeout thừa!).
     - Chạy vòng quét tốc độ cao (`screencap_bgr_fast` ~12-18 FPS, KHÔNG timeout 35s thừa):
       * Dấu chấm than `!` trên mặt nước / đầu bóng cá -> báo "Cá xuất hiện" & ưu tiên lọc bóng (KHÔNG giật sớm!).
       * Dấu chấm than `!` TRÊN ĐẦU NHÂN VẬT -> bấm nút KÉO CẦN (`reel_x, reel_y`, mặc định 845, 424) NGAY LẬP TỨC!
       * Nếu bật AI Lọc bóng (`enable_shadow_filter=True`): nếu bóng cá nằm ngoài `allowed_shadows`
         (xác nhận 2 nhịp liên tiếp) -> bấm nút KÉO CẦN (`reel_x, reel_y`) thu phao bỏ bóng & quăng lại ngay!
       * Nếu phát hiện màn hình quay về RẢNH (IDLE) -> quăng cần lại ngay lập tức!
  3. REEL_AND_COLLECT (Hỗ trợ cá dằn co nhiều đợt — cá có thanh máu!):
     - Quét tốc độ cao sau cú kéo đầu tiên:
       * Nếu dấu `!` trên đầu nhân vật tiếp tục xuất hiện (cá có thanh máu / dằn co nhiều đợt) ->
         tiếp tục bấm KÉO CẦN (`reel_x, reel_y`) đợt 2, 3, 4... cho đến khi kéo được cá lên mới thôi!
       * Gặp thẻ kết quả bắt cá -> bấm 'Bảo quản' (hoặc 'Bán ngay' Play Plus) -> +1 con cá -> quăng tiếp ngay!
       * Gặp `Thông tin sửa chữa` -> tick 'Không hỏi lại' + tự sửa cần.
       * Màn hình quay về RẢNH (cá tuột / chạy mất) -> thoát ngay để quăng cần lại tức thì!
  4. Tích hợp đầy đủ Lá chắn 24/7:
     - Vòng quay đầu ngày (`btn_wheel_go`), tắt mọi popup (X trắng, X chuẩn, NPC, ESC/Back).
     - Hộp thoại 'Mạng không ổn định ##4005' -> tự bấm OK chờ vào lại Sảnh & rút cần câu tiếp.
     - Watchdog xả RAM 6h / chống OOM / tự mở lại game khi văng hoặc treo (`RuntimeHealthGuard`).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from adb_client import ADBClient
import fishing_memory
import vision
from .harvest_flow import (
    _GameCrashed,
    _GameFrozen,
    _StoppedByUser,
    dismiss_notification_permission,
    get_app_root,
    sanitize_secret,
)
from .runtime_guard import RuntimeHealthGuard, is_adb_disconnect_error


class _NetworkReloadNeeded(Exception):
    """Game vừa hiện hộp thoại mất mạng (1 nút OK) -> đã bấm OK, cần chờ tải lại vào Sảnh & rút cần câu tiếp."""


class FishingState(str, Enum):
    IDLE = "IDLE"
    PREPARE_ROD = "PREPARE_ROD"
    CAST_AND_WATCH = "CAST_AND_WATCH"
    REEL_AND_COLLECT = "REEL_AND_COLLECT"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"


DEFAULT_ALLOWED_SHADOWS: Tuple[str, ...] = tuple(vision.FISHING_SHADOW_CLASSES)


@dataclass
class FishingConfig:
    screen_width: int = 960
    screen_height: int = 540
    game_package: str = "com.vng.playtogether"
    max_crash_restarts: int = 3
    lobby_timeout_sec: float = 180.0
    poll_interval_sec: float = 0.40
    match_threshold: float = 0.80

    # Ô hotbar yêu thích chứa cần câu (1..8, mặc định ô #2; 0 = chỉ tự bật khi bị mất cần sau relaunch)
    rod_slot: int = 2
    # Model AI lọc bóng cá trong models/fishing/<model_name>.onnx: all | camping | mall | moon-village | sewer
    model_name: str = "all"
    # Bật/tắt lọc bóng cá AI
    enable_shadow_filter: bool = True
    # Ngưỡng tự tin AI lọc bóng (0.20..0.90)
    shadow_conf: float = 0.45
    # Danh sách tên lớp bóng cá ĐƯỢC PHÉP CÂU (nếu bóng hiện lên KHÔNG nằm trong danh sách này -> giật bỏ qua!)
    allowed_shadows: List[str] = field(default_factory=lambda: list(DEFAULT_ALLOWED_SHADOWS))
    # Hành động khi kéo được cá: "store" (Bảo quản) | "sell_now" (ưu tiên Bán ngay Play Plus, fallback Bảo quản)
    catch_action: str = "store"
    # Tùy chọn Bán ngay thông minh (chỉ áp dụng khi catch_action == "sell_now"):
    # - `sell_rarities`: danh sách màu ĐƯỢC PHÉP BÁN NGAY (màu KHÔNG nằm trong danh sách sẽ tự động bấm Bảo quản để GIỮ LẠI!)
    # - `keep_crown`: True = luôn GIỮ cá Vương miện (bấm Bảo quản)
    # - `keep_new`: True = luôn GIỮ cá NEW (lần đầu câu được)
    # - `keep_new_record`: True = luôn GIỮ cá Kỷ lục mới (cá to nhất từng câu)
    sell_rarities: List[str] = field(default_factory=lambda: list(vision.FISH_RARITY_KEYS))
    keep_crown: bool = False
    keep_new: bool = False
    keep_new_record: bool = False
    # Mục tiêu số cá cần câu (0 = câu vô hạn tới khi bấm Dừng)
    max_fish: int = 0
    # Giữ field cũ để tương thích ngược config.json (0 = không timeout thu cần vì thả xuống nước luôn có cá)
    cast_timeout_sec: float = 0.0
    # Khoảng nghỉ giữa 2 lần chạy model AI lọc bóng trong lúc chờ cá cắn (giây)
    shadow_scan_interval_sec: float = 0.45
    # Số nhịp liên tiếp xác nhận bóng bị loại trước khi giật hủy (chống giật nhầm 1 frame)
    skip_confirm_hits: int = 2
    # Tọa độ nút Quăng cần (lúc rảnh, nút phao nhỏ trên 960x540)
    cast_x: int = 763
    cast_y: int = 336
    # Tọa độ nút Kéo cần / Thu cần (lúc đang thả phao, nút hình con cá to góc phải dưới trên 960x540)
    reel_x: int = 845
    reel_y: int = 424
    # Cảm biến đọc RAM Read-Only (mặc định BẬT -> không cần đọc dấu '!', miễn nhiễm che khuất & kéo Cá khổng lồ/Cá choáng cực chuẩn!)
    # Tự động fallback về chế độ Vision nếu không gắn/hiệu chuẩn được RAM.
    use_memory_sensor: bool = True
    # Độ trễ chủ động trước khi giật cần (ms, 0..1000, mặc định 0 = giật tức thì)
    pull_delay_ms: int = 0
    # Lọc bóng nhanh (Early-Exit): nếu bóng bị loại có conf >= 0.72 -> thu cần ngay nhịp đầu tiên (không chờ nhịp 2!)
    fast_shadow_filter: bool = True
    # Luôn giữ Cá Siêu to khổng lồ (nhận diện 100% chuẩn từ RAM state 15/16/17/20/24 hoặc thanh máu đỏ)
    keep_giant_fish: bool = True
    # Tự động lưu ảnh thẻ kỷ niệm vào data/captures/ khi câu trúng Cá Tím / VVIP / Cá Khổng lồ
    auto_capture_rare: bool = True
    # Đường dẫn file cấu hình offset đọc RAM (mặc định data/fishing_offsets.json)
    offsets_path: str = ""

    # Bộ bảo vệ RAM & Watchdog 24/7
    auto_reboot_ram_percent: float = 75.0
    auto_reboot_interval_min: float = 360.0
    auto_recover_disconnect: bool = True

    templates_dir: str = ""
    models_dir: str = ""

    def resolved_templates_dir(self) -> str:
        return self.templates_dir or os.path.join(get_app_root(), "templates")

    def resolved_models_dir(self) -> str:
        return self.models_dir or os.path.join(get_app_root(), "models", "fishing")

    def resolved_offsets_path(self) -> str:
        return self.offsets_path or os.path.join(get_app_root(), "data", "fishing_offsets.json")


@dataclass
class FishingSummary:
    status: str = "Sẵn sàng"  # Sẵn sàng | Đang chạy | Tạm dừng | Xong | Đã dừng | Lỗi
    model_name: str = "all"
    fish_caught: int = 0
    fish_sold: int = 0
    crown_caught: int = 0
    giant_caught: int = 0
    cards_opened: int = 0
    rarity_counts: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in vision.FISH_RARITY_KEYS})
    shadows_skipped: int = 0
    fish_missed: int = 0
    fish_appeared: int = 0
    repairs_done: int = 0
    casts_done: int = 0
    started_at: float = 0.0
    elapsed_sec: int = 0
    last_shadow: str = ""
    last_state: str = FishingState.IDLE.value
    sensor_mode: str = "vision"  # "memory" (Đọc RAM) | "vision" (Fallback OpenCV)
    phase: str = ""
    note: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict:
        elapsed = self.elapsed_sec
        if self.status == "Đang chạy" and self.started_at > 0:
            elapsed = max(elapsed, int(max(0.0, time.time() - self.started_at)))
        return {
            "status": self.status,
            "model_name": self.model_name,
            "model_label": vision.FISHING_MODEL_LABELS.get(self.model_name, self.model_name),
            "fish_caught": self.fish_caught,
            "fish_sold": self.fish_sold,
            "crown_caught": self.crown_caught,
            "giant_caught": self.giant_caught,
            "cards_opened": self.cards_opened,
            "rarity_counts": dict(self.rarity_counts),
            "shadows_skipped": self.shadows_skipped,
            "fish_missed": self.fish_missed,
            "fish_appeared": self.fish_appeared,
            "repairs_done": self.repairs_done,
            "casts_done": self.casts_done,
            "started_at": self.started_at,
            "elapsed_sec": int(elapsed),
            "last_shadow": self.last_shadow,
            "last_state": self.last_state,
            "sensor_mode": self.sensor_mode,
            "phase": self.phase,
            "note": self.note,
            "updated_at": self.updated_at,
        }


class FishingWorkflow:
    """Máy trạng thái hữu hạn (FSM) Chức năng C — Tự động Câu cá & AI Lọc bóng 5 Map."""

    def __init__(
        self,
        adb: ADBClient,
        serial: str,
        config: FishingConfig,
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
        self.models_dir = config.resolved_models_dir()
        self.state: FishingState = FishingState.IDLE
        self.summary = FishingSummary(model_name=str(config.model_name or "all"))
        self._last_fg_check_ts: float = 0.0
        self._paused_accum_sec: float = 0.0
        self._in_popup_guard: bool = False
        self._in_relaunch_wait: bool = False
        self._wheel_spun_done: bool = False
        self._wheel_close_fails: int = 0
        self._wheel_game_day: str = ""
        self._cast_pos: Tuple[int, int] = (int(config.cast_x or 763), int(config.cast_y or 336))
        self._reel_pos: Tuple[int, int] = (int(config.reel_x or 845), int(config.reel_y or 424))
        self._mem_sensor: Optional[fishing_memory.FishingMemorySensor] = None
        self._mem_disabled_until: float = 0.0
        self._current_catch_is_giant: bool = False

    # ------------------------------------------------------------------
    # Tiện ích nền: log, dừng/tạm dừng, chụp ảnh, OpenCV & lá chắn popup 24/7
    # ------------------------------------------------------------------
    def _log(self, message: str, level: str = "info") -> None:
        safe = sanitize_secret(message, "")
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
                f"Câu cá đang TẠM DỪNG ({self.state.value} • Map {self.config.model_name}) — bấm 'Tiếp tục' để chạy tiếp!",
                level="warn",
            )
            while self.pause_event.is_set():
                if self.stop_event.wait(0.15):
                    raise _StoppedByUser()
            dur = time.monotonic() - t0
            self._paused_accum_sec += dur
            self._last_fg_check_ts = time.monotonic()
            self._log(f"Tiếp tục Câu cá sau {dur:.1f}s tạm dừng!", level="ok")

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

    def _set_state(self, new_state: FishingState) -> None:
        self.state = new_state
        self.summary.model_name = str(self.config.model_name or "all")
        self.summary.last_state = new_state.value
        self.summary.updated_at = datetime.now().strftime("%H:%M:%S")
        self._emit_progress()

    def _emit_progress(self) -> None:
        if not self._progress_cb:
            return
        self.summary.model_name = str(self.config.model_name or "all")
        self.summary.updated_at = datetime.now().strftime("%H:%M:%S")
        self._progress_cb(self.summary.to_dict())

    def _tpl_path(self, key: str) -> str:
        return os.path.join(self.templates_dir, f"{key}.png")

    def _has_tpl(self, key: str) -> bool:
        return os.path.isfile(self._tpl_path(key))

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
        m = self._find(frame, "icon_phone") if self._has_tpl("icon_phone") else None
        if m is None:
            return None, False
        return m, (self._template_brightness_ratio(frame, m, "icon_phone") < 0.75)

    def _tap(self, x: int, y: int) -> None:
        self._check_stop()
        self.adb.tap(self.serial, int(x), int(y))

    def _back(self) -> None:
        self._check_stop()
        self.adb.keyevent(self.serial, "KEYCODE_BACK")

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
            self._log(f"Câu cá: phát hiện văng ra màn hình chính -> mở lại {pkg}!", level="warn")
            self.adb.launch_app(self.serial, pkg)
            self._wait(6.0)
            self._last_fg_check_ts = time.monotonic() + 5.0
            return True
        return False

    @staticmethod
    def _current_game_day_key() -> str:
        return (datetime.now() - timedelta(hours=7)).strftime("%Y-%m-%d")

    def _sync_daily_wheel_day(self) -> None:
        day_key = self._current_game_day_key()
        if self._wheel_game_day != day_key:
            self._wheel_game_day = day_key
            self._wheel_spun_done = False
            self._wheel_close_fails = 0

    def _handle_daily_wheel_once(self, go_match: vision.MatchResult) -> None:
        wheel_thr = max(0.72, self.config.match_threshold - 0.06)
        self._wait(0.8)
        spun_confirmed = False
        got_ok_reward = False
        target = go_match

        for tap_try in range(1, 4):
            before = self._capture_bgr(check_crash=False)
            fresh_go = self._find(before, "btn_wheel_go", threshold=wheel_thr)
            if fresh_go is not None:
                target = fresh_go
            elif self._has_tpl("btn_ok_blue") and self._find(before, "btn_ok_blue", threshold=wheel_thr) is not None:
                got_ok_reward = True
                spun_confirmed = True
                break

            h, w = before.shape[:2]
            wheel_roi_before = before[int(h * 0.22) : int(h * 0.88), int(w * 0.25) : int(w * 0.75)]
            self._tap(target.x, target.y)
            self._log(
                f"Câu cá (vòng quay đầu ngày): bấm 'GO!' ({target.x}, {target.y})"
                + (f" [thử lần {tap_try}]" if tap_try > 1 else ""),
                level="ok",
            )
            verify_deadline = time.monotonic() + 1.8
            while time.monotonic() < verify_deadline:
                self._wait(0.45)
                curr = self._capture_bgr(check_crash=False)
                if self._has_tpl("btn_ok_blue") and self._find(curr, "btn_ok_blue", threshold=wheel_thr) is not None:
                    spun_confirmed = True
                    break
                if self._find(curr, "btn_wheel_go", threshold=wheel_thr) is None:
                    spun_confirmed = True
                    break
                wheel_roi_curr = curr[int(h * 0.22) : int(h * 0.88), int(w * 0.25) : int(w * 0.75)]
                if vision.compute_frame_diff(wheel_roi_before, wheel_roi_curr) >= 3.5:
                    spun_confirmed = True
                    break
            if spun_confirmed:
                break

        if spun_confirmed:
            spin_deadline = time.monotonic() + 8.0
            while time.monotonic() < spin_deadline:
                frame = self._capture_bgr(check_crash=False)
                m_ok = self._find(frame, "btn_ok_blue", threshold=wheel_thr) if self._has_tpl("btn_ok_blue") else None
                if m_ok is not None:
                    self._tap(m_ok.x, m_ok.y)
                    got_ok_reward = True
                    self._log(f"Câu cá: nhận thưởng vòng quay -> bấm OK ({m_ok.x}, {m_ok.y})", level="ok")
                    self._wait(1.2)
                    break
                self._wait(self.config.poll_interval_sec)

        if spun_confirmed or got_ok_reward:
            self._wheel_spun_done = True
            self._wheel_close_fails = 0
            self._back()
            self._wait(1.1)

    def _handle_daily_wheel_if_present(self, frame: np.ndarray) -> bool:
        if not self._has_tpl("btn_wheel_go"):
            return False
        self._sync_daily_wheel_day()
        wheel_thr = max(0.72, self.config.match_threshold - 0.06)
        m_wheel = self._find(frame, "btn_wheel_go", threshold=wheel_thr)
        if m_wheel is None:
            return False
        if not self._wheel_spun_done:
            self._handle_daily_wheel_once(m_wheel)
        else:
            self._wheel_close_fails += 1
            if self._wheel_close_fails >= 3:
                self._wheel_spun_done = False
                self._wheel_close_fails = 0
                self._handle_daily_wheel_once(m_wheel)
            else:
                self._back()
                self._wait(1.1)
        return True

    def _is_intentional_fishing_ui(self, frame: np.ndarray) -> bool:
        return (
            vision.find_mining_repair_dialog(frame) is not None
            or vision.find_fishing_confirm_sell_dialog(frame) is not None
            or vision.find_fishing_catch_buttons(frame) is not None
            or vision.find_fishing_card_pack_open_button(frame) is not None
            or vision.find_fishing_card_open_all_button(frame) is not None
            or vision.find_fishing_card_result_ok_button(frame) is not None
        )

    def _dismiss_unexpected_popup_if_any(self, frame: np.ndarray) -> bool:
        if self._in_popup_guard:
            return False
        if dismiss_notification_permission(self, frame):
            return True
        if vision.has_npc_dialogue_box(frame):
            self._in_popup_guard = True
            try:
                h, w = frame.shape[:2]
                self._tap(int(w * 0.55), int(h * 0.85))
                self._wait(0.45)
                return True
            finally:
                self._in_popup_guard = False
        if vision.find_exit_game_dialog(frame) is not None:
            self._in_popup_guard = True
            try:
                self._log("Câu cá: đóng hộp thoại 'Thoát trò chơi?' bằng ESC/Back!", level="warn")
                self._back()
                self._wait(0.45)
                return True
            finally:
                self._in_popup_guard = False
        m_net_ok = vision.find_single_ok_alert_dialog(frame)
        if m_net_ok is not None:
            self._in_popup_guard = True
            try:
                self._log(
                    f"Câu cá: phát hiện hộp thoại 1 nút OK (Mạng không ổn định / mất kết nối) -> bấm OK ({m_net_ok.x}, {m_net_ok.y})!",
                    level="warn",
                )
                self._tap(m_net_ok.x, m_net_ok.y)
                if self._in_relaunch_wait:
                    self._wait(1.8)
                    return True
                self._wait(2.2)
            finally:
                self._in_popup_guard = False
            raise _NetworkReloadNeeded("Mạng không ổn định / mất kết nối -> đã bấm OK chờ vào lại Sảnh")

        if self._has_tpl("btn_wheel_go"):
            wheel_thr = max(0.72, self.config.match_threshold - 0.06)
            if self._find(frame, "btn_wheel_go", threshold=wheel_thr) is not None:
                self._in_popup_guard = True
                try:
                    if self._handle_daily_wheel_if_present(frame):
                        return True
                finally:
                    self._in_popup_guard = False

        tpl_white_x = self._tpl_path("btn_popup_close_white_x")
        if os.path.isfile(tpl_white_x):
            m_pop = vision.find_unexpected_popup_close_x(frame, tpl_white_x)
            if m_pop is not None:
                self._in_popup_guard = True
                try:
                    self._log(f"Câu cá: đóng popup ưu đãi bằng X trắng ({m_pop.x}, {m_pop.y})", level="warn")
                    self._tap(m_pop.x, m_pop.y)
                    self._wait(0.6)
                    return True
                finally:
                    self._in_popup_guard = False

        if not self._is_intentional_fishing_ui(frame):
            if self._has_tpl("btn_close_x"):
                m_x = self._find(frame, "btn_close_x", threshold=0.80)
                if m_x is not None:
                    self._in_popup_guard = True
                    try:
                        self._log(f"Câu cá: đóng popup nút X ({m_x.x}, {m_x.y})", level="warn")
                        self._tap(m_x.x, m_x.y)
                        self._wait(0.6)
                        return True
                    finally:
                        self._in_popup_guard = False
            if self.state in (FishingState.PREPARE_ROD, FishingState.CAST_AND_WATCH) and self._has_tpl("icon_phone"):
                m_phone, dimmed = self._find_clear_phone(frame)
                if m_phone is not None and dimmed:
                    self._in_popup_guard = True
                    try:
                        self._log("Câu cá: popup che mờ Sảnh (không thấy X) -> gửi phím ESC/Back!", level="warn")
                        self._back()
                        self._wait(0.6)
                        return True
                    finally:
                        self._in_popup_guard = False
        return False

    def _capture_bgr_fast(self) -> np.ndarray:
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
        for _ in range(10):
            if use_fast:
                frame = self.adb.screencap_bgr_fast(self.serial)
            else:
                frame = vision.decode_png(self.adb.screencap_png(self.serial))
            h, w = frame.shape[:2]
            self.config.screen_width = int(w)
            self.config.screen_height = int(h)
            if not self._dismiss_unexpected_popup_if_any(frame):
                return frame
        return frame

    def _format_rarity_summary(self) -> str:
        rc = self.summary.rarity_counts
        return (
            f"Trắng:{rc.get('white', 0)} • "
            f"Xanh lá:{rc.get('green', 0)} • "
            f"Xanh dương:{rc.get('blue', 0)} • "
            f"Tím:{rc.get('purple', 0)} • "
            f"VVIP:{rc.get('vvip', 0)} • "
            f"Vương miện:{self.summary.crown_caught}"
        )

    def _confirm_sell_if_asked(
        self,
        sell_btn: Optional[vision.MatchResult] = None,
        expect_confirm: bool = False,
    ) -> bool:
        """
        Xác thực bán bước 2 siêu nhanh cho cá vương miện / cá level cao:
        - Ngay sau khi bấm 'Bán ngay', chờ ngắn 0.18s rồi quét nhanh mỗi 0.10s:
          * Thấy hộp thoại 'Xác nhận bán' -> bấm 'Xác nhận' NGAY và kiểm chứng đã đóng
            (tự bấm lại tối đa 2 lần nếu tap chưa ăn).
          * Thấy đã về RẢNH (IDLE) hoặc thẻ cá đã tắt sạch & nền không tối mờ:
            - Cá thường (`not expect_confirm`): thoát ngay sau 2 nhịp (~0.28s) để quăng cần tức thì!
            - Cá vương miện / cá hiếm (`expect_confirm`): chờ tối đa ~1.1s cho hộp thoại kịp bật.
          * Nếu thẻ bắt cá vẫn còn sáng sau ~0.5s (tap 'Bán ngay' đầu tiên chưa ăn) -> bấm lại 1 lần.
        """
        retapped_sell = False
        clear_streak = 0
        max_attempts = 10 if expect_confirm else 6
        self._wait(0.18)
        for attempt in range(max_attempts):
            fr = self._capture_bgr_fast()
            dlg = vision.find_fishing_confirm_sell_dialog(fr)
            if dlg is not None:
                c = dlg["confirm"]
                for confirm_try in range(1, 4):
                    self._tap(c.x, c.y)
                    self._log(
                        f"Cá vương miện/level cao: xác thực bán bước 2 -> bấm 'Xác nhận' ({c.x}, {c.y})"
                        + (f" [thử lần {confirm_try}]" if confirm_try > 1 else ""),
                        level="ok",
                    )
                    self._wait(0.20)
                    fr_after = self._capture_bgr_fast()
                    dlg_after = vision.find_fishing_confirm_sell_dialog(fr_after)
                    if dlg_after is None:
                        return True
                    c = dlg_after["confirm"]
                return True

            if self._is_idle_screen(fr):
                clear_streak += 1
                if (not expect_confirm) or clear_streak >= 2:
                    return False
                self._wait(0.10)
                continue

            btns_still = vision.find_fishing_catch_buttons(fr)
            if btns_still is None:
                # Kiểm tra mép trái không bị phủ tối mờ (không đang chờ hộp modal bật)
                h, w = fr.shape[:2]
                left_v = float(np.mean(fr[int(h * 0.25) : int(h * 0.75), : max(8, int(w * 0.14))]))
                if left_v >= 120.0:
                    clear_streak += 1
                    if clear_streak >= (3 if expect_confirm else 2):
                        return False
                else:
                    clear_streak = 0
            else:
                clear_streak = 0
                if attempt == 3 and not retapped_sell and sell_btn is not None and btns_still.get("sell_now") is not None:
                    sb = btns_still["sell_now"]
                    self._tap(sb.x, sb.y)
                    retapped_sell = True
                    self._log(
                        f"Bán ngay chưa ăn ở lần bấm đầu -> bấm lại 'Bán ngay' ({sb.x}, {sb.y})",
                        level="warn",
                    )
            self._wait(0.10)
        return False

    def _should_sell_caught_fish(
        self,
        rarity: Optional[str],
        is_crown: bool,
        is_new: bool,
        is_record: bool,
        is_giant: bool = False,
    ) -> Tuple[bool, str]:
        """
        Quyết định BÁN NGAY hay GIỮ LẠI (Bảo quản) theo bộ lọc tùy chọn giống app VIP.
        Trả về `(should_sell, keep_reason)`.
        """
        if str(self.config.catch_action or "store") != "sell_now":
            return False, ""
        if bool(getattr(self.config, "keep_giant_fish", True)) and is_giant:
            return False, "Giữ Cá khổng lồ"
        if bool(getattr(self.config, "keep_crown", False)) and is_crown:
            return False, "Giữ cá Vương miện"
        if bool(getattr(self.config, "keep_new", False)) and is_new:
            return False, "Giữ cá NEW"
        if bool(getattr(self.config, "keep_new_record", False)) and is_record:
            return False, "Giữ cá Kỷ lục mới"

        raw_sell = getattr(self.config, "sell_rarities", None)
        sell_set = (
            {str(k).strip().lower() for k in raw_sell if str(k).strip().lower() in vision.FISH_RARITY_KEYS}
            if raw_sell is not None
            else set(vision.FISH_RARITY_KEYS)
        )
        if not sell_set:
            return False, "Không chọn màu nào để bán"
        if rarity is None:
            # Nếu người dùng đang chọn giữ ít nhất 1 màu hiếm -> an toàn GIỮ khi không đọc chắc màu!
            if len(sell_set) < len(vision.FISH_RARITY_KEYS):
                return False, "Không rõ màu (an toàn giữ)"
            return True, ""
        if rarity not in sell_set:
            lbl = vision.FISH_RARITY_LABELS.get(rarity, rarity)
            return False, f"Giữ cá {lbl}"
        return True, ""

    def _save_rare_catch_snapshot(
        self,
        frame: np.ndarray,
        rarity: Optional[str],
        is_crown: bool,
        is_giant: bool,
    ) -> Optional[str]:
        """Tự động lưu ảnh thẻ kỷ niệm Cá Tím / VVIP / Cá Khổng lồ vào `data/captures/` (hỗ trợ Unicode)."""
        if not bool(getattr(self.config, "auto_capture_rare", True)):
            return None
        if not (is_giant or rarity in ("purple", "vvip")):
            return None
        try:
            import cv2
            cap_dir = os.path.join(get_app_root(), "data", "captures")
            os.makedirs(cap_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            parts = [ts, str(rarity or "unknown")]
            if is_giant:
                parts.append("giant")
            if is_crown:
                parts.append("crown")
            fname = f"fish_{'_'.join(parts)}.png"
            out_path = os.path.join(cap_dir, fname)
            ok, buf = cv2.imencode(".png", frame)
            if ok:
                with open(out_path, "wb") as f:
                    f.write(buf.tobytes())
                return fname
        except Exception:
            pass
        return None

    def _handle_fishing_popups(self, frame: np.ndarray) -> str:
        """
        Xử lý tức thì các popup đặc thù khi câu cá:
        - 'wheel': Vòng quay đầu ngày -> quay 1 lần + OK + ESC.
        - 'exit_dismissed': Hộp thoại thoát game -> ESC.
        - 'repair': Hỏng cần câu -> tick 'Không hỏi lại' + Sửa tự động.
        - 'confirm_sell': Hộp thoại 'Xác nhận bán' cá vương miện/level cao xuất hiện muộn -> bấm 'Xác nhận' (hoặc 'Không').
        - 'catch': Thẻ kết quả câu cá -> phân loại độ hiếm 5 màu + bấm 'Bảo quản' hoặc 'Bán ngay' (Play Plus).
        - '': Không có popup nào.
        """
        if self._handle_daily_wheel_if_present(frame):
            return "wheel"

        if vision.find_exit_game_dialog(frame) is not None:
            self._log("Câu cá: đóng hộp thoại 'Thoát trò chơi?' bằng ESC/Back!", level="warn")
            self._back()
            self._wait(0.45)
            return "exit_dismissed"

        m_net_ok = vision.find_single_ok_alert_dialog(frame)
        if m_net_ok is not None:
            self._log(
                f"Câu cá: gặp 'Mạng không ổn định / mất kết nối' -> bấm OK ({m_net_ok.x}, {m_net_ok.y})!",
                level="warn",
            )
            self._tap(m_net_ok.x, m_net_ok.y)
            if self._in_relaunch_wait:
                self._wait(1.8)
                return "network_ok"
            self._wait(2.2)
            raise _NetworkReloadNeeded("Mạng không ổn định / mất kết nối -> đã bấm OK chờ vào lại Sảnh")

        rep = vision.find_mining_repair_dialog(frame)
        if rep is not None:
            if not rep.get("checked", False):
                cx, cy = rep["checkbox"]
                self._tap(cx, cy)
                self._log(f"Sửa cần câu: tick 'Không hỏi lại' ({cx}, {cy})", level="ok")
                self._wait(0.35)
            bx, by = rep["button"]
            self._tap(bx, by)
            self.summary.repairs_done += 1
            self._emit_progress()
            self._log(
                f"Sửa cần câu: bấm Sửa chữa tự động ({bx}, {by}) [Tổng sửa: {self.summary.repairs_done}]",
                level="ok",
            )
            self._wait(0.85)
            return "repair"

        confirm_dlg = vision.find_fishing_confirm_sell_dialog(frame)
        if confirm_dlg is not None:
            if str(self.config.catch_action or "store") == "sell_now":
                c = confirm_dlg["confirm"]
                self._tap(c.x, c.y)
                self._log(
                    f"Phát hiện hộp 'Xác nhận bán' cá vương miện/level cao -> bấm 'Xác nhận' ({c.x}, {c.y})",
                    level="ok",
                )
            else:
                c = confirm_dlg["cancel"]
                self._tap(c.x, c.y)
                self._log(
                    f"Đang chế độ Bảo quản nhưng thấy hộp 'Xác nhận bán' -> bấm 'Không' ({c.x}, {c.y})",
                    level="warn",
                )
            self._wait(0.55)
            return "confirm_sell"

        # Ưu tiên kiểm tra Thẻ cá TRƯỚC Gói thẻ để không bao giờ nhận nhầm nút Bảo quản xanh dương!
        btns = vision.find_fishing_catch_buttons(frame)
        if btns is not None:
            rarity = vision.classify_fish_rarity(frame)
            is_crown = vision.has_fish_crown(frame)
            is_new = vision.has_fish_new_badge(frame)
            is_record = vision.has_fish_new_record(frame)
            is_giant = bool(self._current_catch_is_giant)
            self._current_catch_is_giant = False
            rarity_txt = vision.FISH_RARITY_LABELS.get(rarity, "Không rõ") if rarity else "Không rõ"
            if rarity:
                self.summary.rarity_counts[rarity] = self.summary.rarity_counts.get(rarity, 0) + 1
            if is_giant:
                self.summary.giant_caught += 1
            saved_img = self._save_rare_catch_snapshot(frame, rarity, is_crown, is_giant)
            should_sell, keep_reason = self._should_sell_caught_fish(
                rarity, is_crown, is_new, is_record, is_giant=is_giant
            )
            use_sell = should_sell and btns.get("sell_now") is not None
            tags = [rarity_txt]
            if is_giant:
                tags.append("Khổng lồ")
            if is_crown:
                tags.append("Vương miện")
            if is_new:
                tags.append("NEW")
            if is_record:
                tags.append("Kỷ lục mới")
            if saved_img:
                tags.append(f"Lưu:{saved_img}")
            tag_str = " • ".join(tags)
            if use_sell:
                target = btns["sell_now"]
                self._tap(target.x, target.y)
                expect_confirm = is_crown or (rarity in ("blue", "purple", "vvip"))
                confirmed_2nd = self._confirm_sell_if_asked(sell_btn=target, expect_confirm=expect_confirm)
                if is_crown:
                    self.summary.crown_caught += 1
                self.summary.fish_caught += 1
                self.summary.fish_sold += 1
                self._emit_progress()
                extra_2nd = " + xác nhận bán lần 2" if confirmed_2nd else ""
                self._log(
                    f"Câu trúng cá [{tag_str}]! Bấm 'Bán ngay' ({target.x}, {target.y}){extra_2nd} "
                    f"-> Tổng: {self.summary.fish_caught} (Bán: {self.summary.fish_sold} | {self._format_rarity_summary()})",
                    level="ok",
                )
            else:
                target = btns["store"]
                self._tap(target.x, target.y)
                if is_crown:
                    self.summary.crown_caught += 1
                self.summary.fish_caught += 1
                self._emit_progress()
                reason_txt = f" [{keep_reason}]" if keep_reason else ""
                self._log(
                    f"Câu trúng cá [{tag_str}]! Bấm 'Bảo quản'{reason_txt} ({target.x}, {target.y}) "
                    f"-> Tổng: {self.summary.fish_caught} ({self._format_rarity_summary()})",
                    level="ok",
                )
            # Đợi animation đóng thẻ cá hoàn tất để tuyệt đối không nhận đúp/đếm đúp 1 con cá 2 lần!
            self._wait(0.35)
            close_deadline = time.monotonic() + 0.85
            while time.monotonic() < close_deadline:
                self._check_stop()
                fr_after = self._capture_bgr_fast()
                if vision.find_fishing_catch_buttons(fr_after) is None:
                    break
                self._wait(0.12)
            return "catch"

        # Gói thẻ câu được (3 bước tự động: MỞ -> Mở tất cả -> KẾT QUẢ / OK) hoặc thẻ 1 nút (Rác/Vật phẩm)
        m_card_open = vision.find_fishing_card_pack_open_button(frame)
        if m_card_open is not None:
            self._handle_card_pack_flow(open_btn=m_card_open)
            return "card_pack"

        m_card_all = vision.find_fishing_card_open_all_button(frame)
        if m_card_all is not None:
            self._handle_card_pack_flow(open_all_btn=m_card_all)
            return "card_pack"

        m_card_ok = vision.find_fishing_card_result_ok_button(frame)
        if m_card_ok is not None:
            self._tap(m_card_ok.x, m_card_ok.y)
            self._log(f"Gói thẻ: bấm 'OK' đóng màn hình KẾT QUẢ ({m_card_ok.x}, {m_card_ok.y})", level="ok")
            self._wait(0.55)
            return "card_pack"

        return ""

    def _handle_card_pack_flow(
        self,
        *,
        open_btn: Optional[vision.MatchResult] = None,
        open_all_btn: Optional[vision.MatchResult] = None,
    ) -> None:
        """
        Tự động mở trọn gói thẻ câu được trong 3 bước (kế thừa LTFishingVIP + xác thực Vision):
          1. Thẻ trắng 'Gói thẻ cao cấp' -> bấm nút xanh dương 'MỞ'.
          2. Màn hình bóc thẻ -> bấm 'Mở tất cả' góc dưới-trái (hoặc chạm màn hình nếu chỉ 1 thẻ).
          3. Màn hình 'KẾT QUẢ' -> bấm 'OK' giữa dưới để quay lại câu tiếp ngay!
        """
        self._set_phase("Đang mở gói thẻ")
        counted = False
        if open_btn is not None:
            self._tap(open_btn.x, open_btn.y)
            self._log(
                f"Thẻ 1 nút (Gói thẻ / Vật phẩm): bấm nút xanh dương ({open_btn.x}, {open_btn.y})...",
                level="ok",
            )
            self._wait(0.55)
        elif open_all_btn is not None:
            self._tap(open_all_btn.x, open_all_btn.y)
            self.summary.cards_opened += 1
            counted = True
            self._emit_progress()
            self._log(f"Gói thẻ: bấm 'Mở tất cả' ({open_all_btn.x}, {open_all_btn.y})", level="ok")
            self._wait(0.55)

        deadline = time.monotonic() + 12.0
        last_tap_ts = time.monotonic()
        clicked_ok = False
        while time.monotonic() < deadline:
            self._check_stop()
            fr = self._capture_bgr_fast()

            m_ok = vision.find_fishing_card_result_ok_button(fr)
            if m_ok is not None:
                if not counted:
                    self.summary.cards_opened += 1
                    counted = True
                    self._emit_progress()
                self._tap(m_ok.x, m_ok.y)
                clicked_ok = True
                self._log(
                    f"Gói thẻ: bấm 'OK' hoàn tất KẾT QUẢ ({m_ok.x}, {m_ok.y}) [Tổng gói thẻ: {self.summary.cards_opened}]",
                    level="ok",
                )
                self._wait(0.50)
                continue

            m_all = vision.find_fishing_card_open_all_button(fr)
            if m_all is not None:
                if not counted:
                    self.summary.cards_opened += 1
                    counted = True
                    self._emit_progress()
                self._tap(m_all.x, m_all.y)
                last_tap_ts = time.monotonic()
                self._log(
                    f"Gói thẻ: bấm 'Mở tất cả' ({m_all.x}, {m_all.y}) [Tổng gói thẻ: {self.summary.cards_opened}]",
                    level="ok",
                )
                self._wait(0.55)
                continue

            m_open = vision.find_fishing_card_pack_open_button(fr)
            if m_open is not None:
                self._tap(m_open.x, m_open.y)
                last_tap_ts = time.monotonic()
                self._log(f"Gói thẻ: bấm lại 'MỞ' ({m_open.x}, {m_open.y})", level="warn")
                self._wait(0.55)
                continue

            if self._is_idle_screen(fr):
                if not counted:
                    self._log("Đã cất vật phẩm/rác (1 nút) -> quay lại câu tiếp!", level="info")
                return
            if clicked_ok:
                self._wait(0.20)
                return
            if (time.monotonic() - last_tap_ts) >= 2.0:
                h, w = fr.shape[:2]
                self._tap(int(w * 0.50), int(h * 0.55))
                last_tap_ts = time.monotonic()
            self._wait(0.22)

    # ------------------------------------------------------------------
    # Rút cần câu & Chờ vào lại Sảnh sau khi văng / mất mạng / reboot
    # ------------------------------------------------------------------
    def _has_rod_equipped(self, frame: np.ndarray) -> bool:
        """
        Kiểm tra nhân vật đang cầm cần câu trên tay:
        - Khớp nút 'X' cất công cụ (`btn_mine_unequip_x` dùng chung cho mọi công cụ trong Play Together!)
        - HOẶC khớp mẫu tùy chọn `btn_fish_cast.png` nếu người dùng có cắt riêng.
        """
        h, w = frame.shape[:2]
        if self._has_tpl("btn_fish_cast"):
            cast_roi = (int(w * 0.68), int(h * 0.48), int(w * 0.92), int(h * 0.80))
            m_cast = self._find(frame, "btn_fish_cast", threshold=0.65, roi=cast_roi)
            if m_cast is not None:
                self._cast_pos = (m_cast.x, m_cast.y)
                return True
        if self._has_tpl("btn_mine_unequip_x"):
            x_roi = (int(w * 0.72), int(h * 0.69), int(w * 0.80), int(h * 0.83))
            if self._find(frame, "btn_mine_unequip_x", threshold=0.46, roi=x_roi) is not None:
                return True
            return False
        return True

    def _ensure_rod_equipped(self, frame: Optional[np.ndarray] = None, *, force_slot_fallback: bool = False) -> bool:
        cur = frame if frame is not None else self._capture_bgr()
        if self._has_rod_equipped(cur):
            return True
        if self._handle_fishing_popups(cur):
            cur = self._capture_bgr()
            if self._has_rod_equipped(cur):
                return True

        slot = int(self.config.rod_slot or 0)
        if not (1 <= slot <= 8):
            if force_slot_fallback:
                slot = 2
            else:
                return False

        if self._has_tpl("icon_phone"):
            m_phone, dimmed = self._find_clear_phone(cur)
            if m_phone is None or dimmed:
                return False

        h, w = cur.shape[:2]
        sx = int(w * (0.317 + (slot - 1) * 0.050))
        sy = int(h * 0.945)
        star_x, star_y = int(w * 0.739), int(h * 0.945)

        for attempt in range(2):
            if not vision.is_hotbar_star_bright(cur):
                self._log(
                    f"Chưa cầm cần câu & hàng chờ đang TẮT -> bấm Ngôi sao ({star_x}, {star_y}) rồi chọn cần ô #{slot}!",
                    level="warn",
                )
                self._tap(star_x, star_y)
                self._wait(0.50)
            else:
                self._log(f"Chưa cầm cần câu -> chọn thẳng ô cần #{slot} ({sx}, {sy})!", level="warn")
            self._tap(sx, sy)
            self._wait(0.65)
            cur = self._capture_bgr()
            if self._has_rod_equipped(cur):
                self._log(f"Đã rút cần câu thành công (ô #{slot})!", level="ok")
                return True
            if attempt == 0:
                self._wait(0.35)
        return False

    def _wait_lobby_ready_after_relaunch(
        self,
        timeout_sec: Optional[float] = None,
        max_frozen_restarts: Optional[int] = None,
    ) -> bool:
        wait_limit = max(1.0, float(self.config.lobby_timeout_sec if timeout_sec is None else timeout_sec))
        max_restarts = (
            max(0, int(self.config.max_crash_restarts))
            if max_frozen_restarts is None
            else max(0, int(max_frozen_restarts))
        )
        pkg = self.config.game_package or "com.vng.playtogether"
        prev_flag = self._in_relaunch_wait
        self._in_relaunch_wait = True
        try:
            for frozen_attempt in range(max_restarts + 1):
                attempt_start = time.monotonic()
                deadline = attempt_start + wait_limit
                clear_hits = 0
                relaunch_retries = 0
                last_launcher_check = 0.0
                stuck_on_launcher = False
                prev_frame: Optional[np.ndarray] = None
                static_popup_since: Optional[float] = None
                last_esc_ts = 0.0
                tapped_static_once = False

                self._log(
                    f"Câu cá: đang chờ game tải vào Sảnh (tối đa {int(wait_limit)}s, lượt {frozen_attempt + 1}/{max_restarts + 1})...",
                    level="info",
                )
                while time.monotonic() < deadline:
                    self._check_stop()
                    now = time.monotonic()
                    if (now - last_launcher_check) >= 8.0:
                        last_launcher_check = now
                        if self._is_on_launcher():
                            clear_hits = 0
                            prev_frame = None
                            static_popup_since = None
                            tapped_static_once = False
                            if relaunch_retries >= 2 or not hasattr(self.adb, "launch_app"):
                                stuck_on_launcher = True
                                break
                            relaunch_retries += 1
                            self._log(f"Câu cá: phát hiện ở màn hình chính LDPlayer -> mở lại {pkg}!", level="warn")
                            try:
                                self.adb.launch_app(self.serial, pkg)
                            except Exception:
                                pass
                            self._wait(7.0)
                            last_launcher_check = time.monotonic()
                            continue

                    fr = self._capture_bgr(check_crash=False)
                    frame_diff = vision.compute_frame_diff(prev_frame, fr) if prev_frame is not None else 99.0
                    prev_frame = fr
                    if self._handle_fishing_popups(fr):
                        clear_hits = 0
                        static_popup_since = None
                        tapped_static_once = False
                        continue
                    m_phone, dimmed = self._find_clear_phone(fr)
                    if m_phone is not None and not dimmed:
                        static_popup_since = None
                        tapped_static_once = False
                        clear_hits += 1
                        if clear_hits >= 2:
                            self._wait(1.5)
                            fr_late = self._capture_bgr(check_crash=False)
                            if self._handle_fishing_popups(fr_late) or self._dismiss_unexpected_popup_if_any(fr_late):
                                clear_hits = 0
                                continue
                            m_ph2, dim2 = self._find_clear_phone(fr_late)
                            if m_ph2 is None or dim2:
                                clear_hits = 0
                                continue
                            self._log("Câu cá: đã vào lại Sảnh ổn định -> kiểm tra cầm cần!", level="ok")
                            self._ensure_rod_equipped(fr_late, force_slot_fallback=True)
                            self._last_fg_check_ts = time.monotonic()
                            return True
                        self._wait(0.8)
                        continue
                    clear_hits = 0
                    if self._dismiss_unexpected_popup_if_any(fr):
                        static_popup_since = None
                        tapped_static_once = False
                        self._wait(0.8)
                        continue
                    if m_phone is not None and dimmed:
                        static_popup_since = None
                        tapped_static_once = False
                        if self._handle_daily_wheel_if_present(fr):
                            continue
                        m_x = self._find(fr, "btn_close_x", threshold=0.80) if self._has_tpl("btn_close_x") else None
                        if m_x is not None:
                            self._tap(m_x.x, m_x.y)
                        else:
                            self._back()
                        self._wait(0.9)
                        continue
                    m_x = self._find(fr, "btn_close_x", threshold=0.80) if self._has_tpl("btn_close_x") else None
                    if m_x is not None:
                        static_popup_since = None
                        tapped_static_once = False
                        self._tap(m_x.x, m_x.y)
                        self._wait(0.9)
                        continue
                    m_ok = self._find(fr, "btn_ok_blue", threshold=0.82) if self._has_tpl("btn_ok_blue") else None
                    if m_ok is not None:
                        static_popup_since = None
                        tapped_static_once = False
                        self._tap(m_ok.x, m_ok.y)
                        self._wait(1.0)
                        continue
                    is_static_non_black = (
                        frame_diff < 1.5
                        and float(np.mean(fr)) >= 12.0
                        and not vision.is_download_screen(fr)
                    )
                    if is_static_non_black:
                        if static_popup_since is None:
                            static_popup_since = now
                        elif (now - static_popup_since) >= 3.5 and (now - last_esc_ts) >= 2.5 and tapped_static_once:
                            self._log("Câu cá: popup tĩnh toàn màn hình -> gửi phím ESC/Back!", level="warn")
                            self._back()
                            last_esc_ts = time.monotonic()
                            static_popup_since = None
                            tapped_static_once = False
                            self._wait(1.1)
                            continue
                    else:
                        static_popup_since = None
                        tapped_static_once = False
                    h, w = fr.shape[:2]
                    self._tap(int(w * 0.50), int(h * 0.82))
                    tapped_static_once = True
                    self._wait(2.2)

                elapsed = int(max(1.0, time.monotonic() - attempt_start))
                reason = (
                    f"Không khởi động lên được {pkg}"
                    if stuck_on_launcher
                    else f"Chờ quá {elapsed}s chưa vào được Sảnh"
                )
                if frozen_attempt >= max_restarts:
                    raise _GameFrozen(f"{reason} sau {max_restarts + 1} lượt.")
                self._log(f"Câu cá: {reason} -> tắt hẳn app (force-stop) và mở lại!", level="warn")
                if hasattr(self.adb, "force_stop_app"):
                    try:
                        self.adb.force_stop_app(self.serial, pkg)
                    except Exception:
                        pass
                self._wait(2.5)
                if hasattr(self.adb, "launch_app"):
                    try:
                        self.adb.launch_app(self.serial, pkg)
                    except Exception:
                        pass
                self._wait(8.0)
            return False
        finally:
            self._in_relaunch_wait = prev_flag

    # ------------------------------------------------------------------
    # Bộ lọc bóng cá AI, nhận diện Rảnh/Đang câu & FSM 3 trạng thái cốt lõi
    # ------------------------------------------------------------------
    def _set_phase(self, phase: str) -> None:
        if self.summary.phase != phase:
            self.summary.phase = phase
            self._emit_progress()

    def _scaled_pos(self, base_x: int, base_y: int) -> Tuple[int, int]:
        w = int(self.config.screen_width or 960)
        h = int(self.config.screen_height or 540)
        if w == 960 and h == 540:
            return int(base_x), int(base_y)
        return int(round(base_x * w / 960.0)), int(round(base_y * h / 540.0))

    def _get_cast_pos(self) -> Tuple[int, int]:
        return self._scaled_pos(self._cast_pos[0], self._cast_pos[1])

    def _get_reel_pos(self) -> Tuple[int, int]:
        return self._scaled_pos(self._reel_pos[0], self._reel_pos[1])

    def _is_idle_screen(self, frame: np.ndarray) -> bool:
        """
        Nhận diện nhân vật đang ở trạng thái RẢNH (chưa thả phao / vừa thu cần / cá vừa chạy mất):
        - Khi RẢNH (cả trên cạn lẫn ngồi thuyền): HUD Sảnh hiện sáng (`icon_phone` không bị mờ, hoặc
          `btn_mine_unequip_x` cất cần hiện sáng cùng `icon_map`).
        - Khi ĐANG THẢ PHAO / ĐANG DẰN CO KÉO CÁ: toàn bộ HUD trên-phải biến mất, chỉ còn nút Kéo cá to góc phải dưới.
        - Nếu đang hiện thẻ kết quả câu cá hoặc hộp thoại sửa cần -> KHÔNG phải RẢNH.
        """
        if self._is_intentional_fishing_ui(frame):
            return False
        if self._has_tpl("icon_phone"):
            m_phone, dimmed = self._find_clear_phone(frame)
            if m_phone is not None and not dimmed:
                return True
            if m_phone is not None and dimmed:
                return False
        if self._has_tpl("icon_map"):
            m_map = self._find(frame, "icon_map", threshold=0.75)
            if m_map is not None and self._template_brightness_ratio(frame, m_map, "icon_map") >= 0.75:
                return True
        if not self._has_tpl("icon_phone") and self._has_tpl("btn_mine_unequip_x"):
            h, w = frame.shape[:2]
            x_roi = (int(w * 0.72), int(h * 0.69), int(w * 0.80), int(h * 0.83))
            if self._find(frame, "btn_mine_unequip_x", threshold=0.48, roi=x_roi) is not None:
                return True
        return False

    def _allowed_shadow_set(self) -> Set[str]:
        raw = self.config.allowed_shadows
        if not raw:
            return set(vision.FISHING_SHADOW_CLASSES)
        return {str(s).strip().lower() for s in raw if str(s).strip()}

    def _is_shadow_allowed(self, label: str) -> bool:
        return str(label or "").strip().lower() in self._allowed_shadow_set()

    def _state_prepare_rod(self) -> bool:
        """
        Chuẩn bị cần câu trước khi quăng:
        - Trả về `True` nếu phát hiện nhân vật ĐÃ ĐANG THẢ PHAO SẴN (không phải IDLE) -> vào thẳng theo dõi cá!
        - Trả về `False` nếu đang ở trạng thái RẢNH (IDLE) và đã đảm bảo cầm cần -> sẵn sàng bấm Quăng cần!
        """
        self._set_state(FishingState.PREPARE_ROD)
        frame = self._capture_bgr()
        if self._handle_fishing_popups(frame):
            return False
        if not self._is_idle_screen(frame):
            return True
        self._ensure_rod_equipped(frame, force_slot_fallback=True)
        return False

    def _wait_until_idle(self, max_wait_sec: float = 2.4) -> bool:
        """Đợi màn hình chuyển về trạng thái RẢNH (IDLE) sau khi thu cần bỏ bóng hoặc bấm kết quả."""
        deadline = time.monotonic() + max(0.25, float(max_wait_sec))
        while time.monotonic() < deadline:
            self._check_stop()
            fr = self._capture_bgr_fast()
            if self._handle_fishing_popups(fr):
                return True
            if self._is_idle_screen(fr):
                return True
            self._wait(0.10)
        return False

    def _state_cast_and_watch(self, already_casting: bool = False) -> str:
        """
        Quăng cần và theo dõi real-time (KHÔNG timeout 35s thừa):
        - Nếu đang RẢNH (`not already_casting`): bấm nút Quăng cần `(cast_x, cast_y)` (763, 336) và xác nhận
          màn hình chuyển sang trạng thái câu (rời IDLE). Nếu bấm quăng chưa ăn -> trả `'idle'` để quăng lại ngay!
        - Trong lúc thả phao:
          * Dấu '!' trên đầu bóng cá (mặt nước) -> báo "Cá xuất hiện" & quét lọc bóng ngay (KHÔNG giật sớm!).
          * Dấu '!' TRÊN ĐẦU NHÂN VẬT -> bấm nút KÉO CẦN `(reel_x, reel_y)` (845, 424) NGAY LẬP TỨC -> `'bite'`.
          * Bóng bị lọc bỏ -> bấm nút KÉO CẦN `(reel_x, reel_y)` để thu phao -> đợi về IDLE -> `'skipped'`.
          * Màn hình tự về RẢNH (IDLE) -> trả `'idle'` để quăng lại tức thì!
          * Popup sửa cần / thẻ cá xuất hiện sớm -> xử lý xong & trả `'repaired'` / `'caught'`.
        """
        self._set_state(FishingState.CAST_AND_WATCH)
        cx, cy = self._get_cast_pos()
        rx, ry = self._get_reel_pos()

        if not already_casting:
            self._set_phase("Đang quăng cần")
            self._tap(cx, cy)
            self.summary.casts_done += 1
            self._emit_progress()
            self._log(
                f"Quăng cần ({cx}, {cy}) [Lượt #{self.summary.casts_done} • Nút kéo ({rx}, {ry}) • Map AI: {self.config.model_name}]...",
                level="info",
            )
            # Xác nhận nhân vật thực sự đã quăng phao xuống nước (rời trạng thái IDLE)
            cast_confirm_deadline = time.monotonic() + 2.0
            entered_fishing = False
            while time.monotonic() < cast_confirm_deadline:
                self._wait(0.14)
                fr_chk = self._capture_bgr_fast()
                pop = self._handle_fishing_popups(fr_chk)
                if pop == "repair":
                    return "repaired"
                if pop in ("catch", "card_pack"):
                    return "caught"
                if not self._is_idle_screen(fr_chk):
                    entered_fishing = True
                    break
            if not entered_fishing:
                self._log("Quăng cần chưa vào trạng thái câu (vẫn đang rảnh) -> kiểm tra cần & quăng lại ngay!", level="warn")
                return "idle"
            # Chờ đủ để camera xoay xong góc ngang & thân cần hạ xuống (tránh nhận nhầm thân cần dựng đứng!)
            self._wait(0.85)
        else:
            self._log(f"Phát hiện đang thả phao sẵn -> vào thẳng chế độ canh cá cắn (nút kéo {rx}, {ry})!", level="info")

        self._set_phase("Đang chờ cá")
        shadow_interval = max(0.18, float(self.config.shadow_scan_interval_sec or 0.45))
        last_shadow_scan = 0.0
        last_popup_check = 0.0
        last_extra_popup_check = 0.0
        last_idle_check = 0.0
        last_fg_check = time.monotonic()
        skip_streak = 0
        skip_confirm_needed = max(1, int(self.config.skip_confirm_hits or 2))
        bite_tpl = self._tpl_path("icon_fish_bite") if self._has_tpl("icon_fish_bite") else None
        filter_enabled = bool(self.config.enable_shadow_filter)
        shadow_conf = max(0.15, min(0.95, float(self.config.shadow_conf or 0.45)))
        warned_missing_shadow_model = False
        low_conf_bite_streak = 0
        idle_streak = 0
        fish_appeared_logged = False
        allowed_shadow_hits = 0
        allowed_shadow_locked = False

        while True:
            self._check_stop()
            self._consume_paused_sec()
            loop_t0 = time.monotonic()

            frame = self._capture_bgr_fast()
            cx, cy = self._get_cast_pos()
            rx, ry = self._get_reel_pos()

            # Nếu đang giữa trận kéo Cá khổng lồ (có thanh máu đỏ đỉnh màn hình) -> vào thẳng REEL_AND_COLLECT!
            if vision.has_giant_fish_hp_bar(frame):
                self._log("Phát hiện thanh máu 'Cá khổng lồ' -> chuyển ngay sang chế độ kéo Cá khổng lồ!", level="ok")
                return "bite"

            # 1. Ưu tiên CAO NHẤT: Dò & phân loại dấu chấm than '!'
            #    - `bite`: '!' TRÊN ĐẦU NHÂN VẬT -> CÁ CẮN THẬT -> Bấm NÚT KÉO CẦN (rx, ry) NGAY LẬP TỨC!
            #    - `fish_appear`: '!' TRÊN MẶT NƯỚC / ĐẦU CÁ -> CÁ MỚI XUẤT HIỆN -> KHÔNG giật sớm!
            cls_res = vision.classify_fishing_exclamations(
                frame,
                template_path=bite_tpl,
                use_ai=True,
                ai_conf=0.28,
            )
            m_bite = cls_res.get("bite")
            m_appear = cls_res.get("fish_appear")

            if m_bite is not None:
                # Khi cá ĐÃ xuất hiện (fish_appeared_logged=True) -> phản xạ kéo ngay ở nhịp đầu tiên (>= 0.28)
                # để không bị trễ cửa sổ ~0.95s của game!
                is_strong = (
                    (m_bite.label != "fish_bite_ai")
                    or (m_bite.score >= 0.34)
                    or (fish_appeared_logged and m_bite.score >= 0.28)
                )
                if is_strong:
                    self._tap(rx, ry)
                    self._set_phase("Cá cắn")
                    self._log(
                        f"Cá cắn! Phát hiện '!' trên đầu nhân vật [{m_bite.label}] ({m_bite.x}, {m_bite.y}, conf={m_bite.score:.2f}) "
                        f"-> KÉO CẦN ({rx}, {ry}) NGAY!",
                        level="ok",
                    )
                    return "bite"
                low_conf_bite_streak += 1
                if low_conf_bite_streak >= 2:
                    self._tap(rx, ry)
                    self._set_phase("Cá cắn")
                    self._log(
                        f"Cá cắn! Phát hiện '!' trên đầu nhân vật [{m_bite.label} x2] ({m_bite.x}, {m_bite.y}, conf={m_bite.score:.2f}) "
                        f"-> KÉO CẦN ({rx}, {ry}) NGAY!",
                        level="ok",
                    )
                    return "bite"
            else:
                low_conf_bite_streak = 0

            if m_appear is not None and not fish_appeared_logged:
                fish_appeared_logged = True
                self.summary.fish_appeared += 1
                self._set_phase("Cá xuất hiện")
                self._log(
                    f"Cá xuất hiện! ('!' trên bóng cá tại {m_appear.x}, {m_appear.y}, conf={m_appear.score:.2f} -> chờ cá cắn)",
                    level="info",
                )
                # Kích hoạt quét AI lọc bóng ngay khi cá vừa xuất hiện
                last_shadow_scan = 0.0

            now = time.monotonic()

            # 2. Kiểm tra popup & IDLE: giãn nhịp khi cá ĐÃ xuất hiện để tối đa FPS canh '!' không bị trễ!
            popup_interval = 1.20 if fish_appeared_logged else 0.55
            if (now - last_popup_check) >= popup_interval:
                last_popup_check = now
                pop = self._handle_fishing_popups(frame)
                if pop == "repair":
                    return "repaired"
                if pop in ("catch", "card_pack"):
                    return "caught"
                if pop in ("wheel", "exit_dismissed", "confirm_sell"):
                    idle_streak = 0
                    continue
                if (not fish_appeared_logged) and (now - last_extra_popup_check) >= 2.0:
                    last_extra_popup_check = now
                    if self._dismiss_unexpected_popup_if_any(frame):
                        idle_streak = 0
                        continue

            idle_interval = 1.00 if fish_appeared_logged else 0.50
            if (now - last_idle_check) >= idle_interval:
                last_idle_check = now
                if self._is_idle_screen(frame):
                    idle_streak += 1
                    if idle_streak >= 2:
                        self._log("Phát hiện nhân vật đang RẢNH (chưa thả phao) -> quăng cần lại ngay!", level="warn")
                        return "idle"
                else:
                    idle_streak = 0

            # Kiểm tra chống văng ra màn hình chính LDPlayer định kỳ mỗi 30s
            # (TUYỆT ĐỐI KHÔNG gọi `dumpsys` 200-900ms khi cá đã xuất hiện và sắp cắn!)
            if (not fish_appeared_logged) and (now - last_fg_check) >= 30.0:
                last_fg_check = now
                if self._is_on_launcher():
                    raise _GameCrashed("Game bị văng ra màn hình chính LDPlayer")

            # 3. AI Lọc bóng cá (YOLO26 ONNX 320x320) — tự dừng khi đã khóa chắc bóng hợp lệ để tối đa FPS canh '!'
            if filter_enabled and (not allowed_shadow_locked) and (now - last_shadow_scan) >= shadow_interval:
                last_shadow_scan = now
                shadows = vision.find_fishing_shadows_onnx(
                    frame,
                    model_name=self.config.model_name,
                    models_dir=self.models_dir,
                    conf_threshold=shadow_conf,
                )
                if shadows is None:
                    if not warned_missing_shadow_model:
                        warned_missing_shadow_model = True
                        self._log(
                            f"AI Lọc bóng: không nạp được model '{self.config.model_name}.onnx' trong {self.models_dir}!",
                            level="warn",
                        )
                    skip_streak = 0
                elif shadows:
                    allowed_hits = [s for s in shadows if self._is_shadow_allowed(s.label)]
                    top = allowed_hits[0] if allowed_hits else shadows[0]
                    if self.summary.last_shadow != top.label:
                        self.summary.last_shadow = top.label
                        self._emit_progress()
                        if allowed_hits:
                            self._log(
                                f"AI Lọc bóng [{self.config.model_name}]: nhận diện '{top.label}' (conf={top.score:.2f}) -> GIỮ CÂU!",
                                level="info",
                            )
                    if allowed_hits:
                        skip_streak = 0
                        allowed_shadow_hits += 1
                        if allowed_shadow_hits >= 2:
                            allowed_shadow_locked = True
                    else:
                        allowed_shadow_hits = 0
                        skip_streak += 1
                        if skip_streak >= skip_confirm_needed:
                            self.summary.shadows_skipped += 1
                            self._set_phase(f"Bỏ bóng {top.label}")
                            self._log(
                                f"AI Lọc bóng [{self.config.model_name}]: phát hiện '{top.label}' ({top.score:.2f}) "
                                f"không thuộc danh sách câu -> thu cần ({rx}, {ry}) quăng lại! (Đã bỏ: {self.summary.shadows_skipped})",
                                level="warn",
                            )
                            self._tap(rx, ry)
                            self._wait_until_idle(max_wait_sec=2.4)
                            return "skipped"
                else:
                    skip_streak = 0

            # Nhịp thở nhẹ (~22 FPS tối đa) khi chụp WGC <1ms để không đốt CPU/GPU vô ích
            loop_dt = time.monotonic() - loop_t0
            if loop_dt < 0.045:
                self._wait(0.045 - loop_dt)

    def _state_reel_and_collect(self) -> None:
        """
        Giai đoạn kéo cá & dằn co nhiều đợt (hỗ trợ ĐẦY ĐỦ Cá khổng lồ bóng 6, 7 có thanh máu đỏ!):
        - Sau cú kéo đợt #1, tiếp tục quét tốc độ cao (`screencap_bgr_fast`):
          * Thấy thẻ kết quả bắt cá -> bấm 'Bảo quản' / 'Bán ngay' (kèm xác thực 2 bước nhanh) -> xong!
          * Thấy hộp thoại sửa cần -> tự sửa cần -> xong!
          * Thấy thanh máu đỏ 'Cá khổng lồ' (`has_giant_fish_hp_bar`) -> tự động bật chế độ kéo zoom-xa
            ~30 FPS (`find_exclamation_above_nameplate(zoomed_out=True)`) + Edge-Trigger chống bấm đúp,
            giật chính xác từng đợt #2, #3, #4... cho tới khi thanh máu về 0 hiện thẻ cá!
          * Thấy dấu '!' TRÊN ĐẦU NHÂN VẬT xuất hiện tiếp (cá thường dằn co) -> tiếp tục kéo!
          * Thấy màn hình quay về RẢNH (IDLE) -> cá đã tuột / chạy mất -> thoát NGAY để quăng lại!
        """
        self._set_state(FishingState.REEL_AND_COLLECT)
        self._set_phase("Đang kéo cá (đợt #1)")

        pull_count = 1
        last_pull_ts = time.monotonic()
        max_silent_sec = 28.0
        bite_tpl = self._tpl_path("icon_fish_bite") if self._has_tpl("icon_fish_bite") else None
        low_conf_bite_streak = 0
        idle_streak = 0
        last_idle_check = 0.0
        last_popup_guard = 0.0
        giant_mode = False
        giant_logged = False
        bite_cleared_after_pull = False

        # Đợi ngắn để dấu '!' đợt #1 vừa bấm kịp tắt và animation kéo bắt đầu
        self._wait(0.35)

        while True:
            self._check_stop()
            paused_extra = self._consume_paused_sec()
            if paused_extra > 0:
                last_pull_ts += paused_extra

            now = time.monotonic()
            loop_t0 = now
            silent_limit = 45.0 if giant_logged else max_silent_sec
            if (now - last_pull_ts) >= silent_limit:
                break

            frame = self._capture_bgr_fast()
            rx, ry = self._get_reel_pos()

            # 1. Ưu tiên kiểm tra thẻ bắt cá, gói thẻ & sửa cần
            pop = self._handle_fishing_popups(frame)
            if pop in ("catch", "card_pack"):
                self._set_phase("Câu thành công")
                if pull_count > 1:
                    kind = "Cá khổng lồ" if giant_logged else "cá dằn co"
                    self._log(f"Hoàn tất kéo {kind} ({pull_count} đợt kéo)!", level="ok")
                self._wait_until_idle(max_wait_sec=0.9)
                return
            if pop == "repair":
                self._wait_until_idle(max_wait_sec=1.5)
                return
            if pop in ("wheel", "exit_dismissed", "confirm_sell"):
                continue

            # 1.5. Nhận diện thanh máu đỏ 'Cá khổng lồ' (bóng 6, 7 - camera zoom xa)
            is_giant_now = vision.has_giant_fish_hp_bar(frame)
            if is_giant_now:
                giant_mode = True
                self._current_catch_is_giant = True
                idle_streak = 0
                if not giant_logged:
                    giant_logged = True
                    self._set_phase(f"Cá khổng lồ (đợt #{pull_count})")
                    self._log(
                        "Phát hiện thanh máu 'Cá khổng lồ' (bóng 6/7) -> bật chế độ kéo zoom-xa tốc độ cao!",
                        level="ok",
                    )
            elif giant_mode:
                # Thanh máu vừa biến mất (cá sắp lên bờ hoặc vừa tuột) -> vẫn cho phép bắt thẻ kết quả
                giant_mode = False

            # 2. Kéo dằn co nhiều đợt (cá khổng lồ & cá thường):
            #    Hạ cooldown xuống 0.25s cho Cá khổng lồ (vì nhịp kéo tiếp theo có thể bật sau chỉ ~0.15s!)
            pull_cooldown_sec = 0.25 if giant_mode else 0.50
            cls_res = vision.classify_fishing_exclamations(
                frame,
                template_path=bite_tpl,
                use_ai=(not giant_mode),
                ai_conf=0.28,
                zoomed_out=giant_mode,
            )
            m_bite = cls_res.get("bite")
            if m_bite is None:
                bite_cleared_after_pull = True
                low_conf_bite_streak = 0
            elif (now - last_pull_ts) >= pull_cooldown_sec and (
                bite_cleared_after_pull or (now - last_pull_ts) >= 1.35
            ):
                is_strong = (m_bite.label != "fish_bite_ai") or (m_bite.score >= 0.28)
                if is_strong or (low_conf_bite_streak + 1 >= 2):
                    self._tap(rx, ry)
                    pull_count += 1
                    last_pull_ts = time.monotonic()
                    low_conf_bite_streak = 0
                    idle_streak = 0
                    bite_cleared_after_pull = False
                    phase_lbl = (
                        f"Cá khổng lồ (đợt #{pull_count})"
                        if giant_mode
                        else f"Đang kéo cá (đợt #{pull_count})"
                    )
                    self._set_phase(phase_lbl)
                    self._log(
                        f"{'Cá khổng lồ' if giant_mode else 'Dằn co cá'} (đợt #{pull_count}): thấy '!' trên đầu nhân vật "
                        f"[{m_bite.label}] ({m_bite.x}, {m_bite.y}, conf={m_bite.score:.2f}) -> KÉO TIẾP ({rx}, {ry})!",
                        level="ok",
                    )
                    continue
                low_conf_bite_streak += 1

            # 3. Phát hiện quay về RẢNH (IDLE) -> cá tuột / chạy trốn -> thoát NGAY để quăng cần lại tức thì!
            if (not giant_mode) and (now - last_pull_ts) >= 0.90 and (now - last_idle_check) >= 0.25:
                last_idle_check = now
                if self._is_idle_screen(frame):
                    idle_streak += 1
                    if idle_streak >= 2:
                        self.summary.fish_missed += 1
                        self._set_phase("Cá tuột — quăng lại")
                        self._log(
                            f"Nhân vật đã về trạng thái RẢNH sau {pull_count} đợt kéo (cá tuột / chạy mất) -> quăng lại ngay!",
                            level="warn",
                        )
                        return
                else:
                    idle_streak = 0

            # 4. Lá chắn popup bất ngờ định kỳ ~1.0s (chỉ khi không đang đánh Cá khổng lồ)
            if (not giant_mode) and (now - last_popup_guard) >= 1.00:
                last_popup_guard = now
                self._dismiss_unexpected_popup_if_any(frame)

            # Giới hạn ~30 FPS (khớp nhịp WGC 33ms) để Cá khổng lồ siêu mượt mà không busy-spin 100% CPU
            loop_dt = time.monotonic() - loop_t0
            if loop_dt < 0.032:
                self._wait(0.032 - loop_dt)

        self.summary.fish_missed += 1
        self._emit_progress()
        self._log(f"Kéo cá quá {int(45 if giant_logged else max_silent_sec)}s không thấy kết quả -> chuẩn bị quăng lại!", level="warn")

    # ------------------------------------------------------------------
    # Chế độ Siêu chính xác: Đọc RAM Read-Only (KHÔNG CẦN ĐỌC DẤU '!')
    # ------------------------------------------------------------------
    def _close_memory_sensor(self) -> None:
        if self._mem_sensor is not None:
            try:
                self._mem_sensor.close()
            except Exception:
                pass
            self._mem_sensor = None

    def _invalidate_memory_address(self) -> None:
        if self._mem_sensor is not None:
            self._mem_sensor.invalidate_address()

    def _tap_open_balo(self) -> None:
        bx, by = self._scaled_pos(917, 303)  # Tương ứng (1223, 404) trên 1280x720
        self._tap(bx, by)

    def _tap_close_balo(self) -> None:
        bx, by = self._scaled_pos(922, 45)   # Tương ứng (1230, 60) trên 1280x720
        self._tap(bx, by)

    def _ensure_memory_sensor_ready(self) -> bool:
        """
        Gắn & hiệu chuẩn cảm biến đọc RAM Read-Only cho tab hiện tại.
        Trả về True nếu đã khóa xong `baloAddress` và sẵn sàng đọc trạng thái câu `<0.05ms`;
        trả về False nếu người dùng tắt chế độ RAM hoặc không gắn/hiệu chuẩn được (tự fallback về Vision).
        """
        if not bool(getattr(self.config, "use_memory_sensor", True)):
            self.summary.sensor_mode = "vision"
            return False

        now = time.monotonic()
        if now < self._mem_disabled_until:
            self.summary.sensor_mode = "vision"
            return False

        if self._mem_sensor is not None and self._mem_sensor.is_ready and not self._mem_sensor.is_stale:
            self.summary.sensor_mode = "memory"
            return True

        # Dọn popup / đảm bảo đang ở Sảnh trước khi mở Balo hiệu chuẩn
        fr = self._capture_bgr()
        self._handle_fishing_popups(fr)

        if self._mem_sensor is None:
            offsets = fishing_memory.load_fishing_offsets(self.config.resolved_offsets_path())
            self._mem_sensor = fishing_memory.FishingMemorySensor(
                serial=self.serial,
                offsets=offsets,
            )

        if self._mem_sensor.reader is None:
            if not self._mem_sensor.attach():
                self._log(
                    f"Cảm biến RAM không khả dụng ({self._mem_sensor.last_error}) -> tự động fallback sang chế độ Vision!",
                    level="warn",
                )
                self._mem_disabled_until = time.monotonic() + 90.0
                self.summary.sensor_mode = "vision"
                self._emit_progress()
                return False

        # Nếu đang thả phao -> thu cần về RẢNH trước rồi mới mở Balo hiệu chuẩn
        if not self._is_idle_screen(self._capture_bgr_fast()):
            rx, ry = self._get_reel_pos()
            self._tap(rx, ry)
            self._wait_until_idle(max_wait_sec=2.0)

        ok, msg = self._mem_sensor.calibrate(
            open_balo_fn=self._tap_open_balo,
            close_balo_fn=self._tap_close_balo,
            wait_fn=self._wait,
            stop_check=self._check_stop,
            log_fn=self._log,
        )
        # Xác thực Balo đã đóng sạch (nếu vẫn == 300 thì nhấn Back)
        if ok and self._mem_sensor is not None:
            snap_chk = self._mem_sensor.read_snapshot()
            if snap_chk.ok and snap_chk.balo_state == int(self._mem_sensor.offsets.balo_open_value):
                self._back()
                self._wait(0.45)

        if ok:
            self.summary.sensor_mode = "memory"
            self._emit_progress()
            self._log(f"Câu cá RAM (không cần dấu '!'): {msg}", level="ok")
            return True

        self._log(
            f"Hiệu chuẩn RAM chưa thành công ({msg}) -> tự động fallback sang chế độ Vision (thử lại sau 60s)!",
            level="warn",
        )
        self._mem_disabled_until = time.monotonic() + 60.0
        self.summary.sensor_mode = "vision"
        self._emit_progress()
        return False

    def _run_memory_fishing_cycle(self) -> None:
        """
        Vòng câu cá thuần cảm biến RAM Read-Only (KHÔNG CẦN ĐỌC DẤU '!' — 0% bị che khuất!):
          - Chạy 1 chu kỳ hoàn chỉnh từ Rảnh (0) -> Quăng cần -> Lọc bóng ở (4) -> Kéo ngay ở (5) /
            Cá khổng lồ (15 / 17) / Cá choáng spam 50ms ở (24) -> Xử lý kết quả ở (9) (Cá / Gói thẻ / Rác)
            hoặc Sửa cần ở (11) hoặc Thất bại/Đứt dây ở (8 / 12).
          - Giữ trọn lá chắn 24/7: mất mạng, vòng quay 7h, popup, văng game, OOM reboot.
        """
        assert self._mem_sensor is not None
        sensor = self._mem_sensor
        GS = fishing_memory.GameFishState

        pull_delay_sec = max(0.0, min(1.5, float(getattr(self.config, "pull_delay_ms", 0) or 0) / 1000.0))
        filter_enabled = bool(self.config.enable_shadow_filter)
        fast_filter = bool(getattr(self.config, "fast_shadow_filter", True))
        shadow_conf = max(0.15, min(0.95, float(self.config.shadow_conf or 0.45)))
        skip_confirm_needed = max(1, int(self.config.skip_confirm_hits or 2))
        shadow_interval = max(0.18, float(self.config.shadow_scan_interval_sec or 0.45))

        prev_state: int = -1
        state_entered_ts: float = time.monotonic()
        is_giant = False
        skipped_this_cast = False
        shadow_locked_allowed = False
        allowed_shadow_hits = 0
        skip_streak = 0
        last_shadow_scan = 0.0
        last_pull_ts = 0.0
        last_cast_ts = 0.0
        last_popup_check = 0.0
        last_fg_check = time.monotonic()
        cast_fail_streak = 0
        warned_missing_shadow_model = False
        seen_active_fishing = False
        cycle_start_ts = time.monotonic()

        self._set_state(FishingState.CAST_AND_WATCH)

        while True:
            self._check_stop()
            paused_extra = self._consume_paused_sec()
            if paused_extra > 0:
                last_cast_ts += paused_extra
                last_pull_ts += paused_extra
                cycle_start_ts += paused_extra
                state_entered_ts += paused_extra

            snap = sensor.read_snapshot()
            if not snap.ok or not snap.is_valid:
                if sensor.is_stale:
                    self._log(
                        f"Cảm biến RAM báo mất đồng bộ ({snap.error}) -> kiểm tra Sảnh & hiệu chuẩn lại địa chỉ!",
                        level="warn",
                    )
                    self._capture_bgr(check_crash=True)
                    sensor.invalidate_address()
                    return
                self._wait(0.04)
                continue

            st = int(snap.fish_state)
            now = time.monotonic()
            if st != prev_state:
                state_entered_ts = now
            cx, cy = self._get_cast_pos()
            rx, ry = self._get_reel_pos()

            # Watchdog chống kẹt 1 fishState quá lâu (tương đương luồng MONITOR của LTFishingVIP!)
            stuck_sec = now - state_entered_ts
            stuck_limit = 95.0 if st == int(GS.WAITING) else (40.0 if st != int(GS.IDLE) else 0.0)
            if stuck_limit > 0.0 and stuck_sec >= stuck_limit:
                self._log(
                    f"[RAM Watchdog] Kẹt quá {int(stuck_sec)}s ở state={st} ({snap.label}) -> kiểm tra popup & hiệu chuẩn lại RAM!",
                    level="warn",
                )
                fr_chk = self._capture_bgr(check_crash=True)
                self._handle_fishing_popups(fr_chk)
                self._dismiss_unexpected_popup_if_any(fr_chk)
                sensor.invalidate_address()
                return

            # Đóng Balo ngay nếu vô tình đang mở (balo_state == 300)
            if snap.balo_state == int(sensor.offsets.balo_open_value) and st == int(GS.IDLE):
                self._tap_close_balo()
                self._wait(0.45)
                continue

            # 1. RẢNH (state == 0): Dọn popup, kiểm tra cầm cần qua RAM, rồi quăng cần!
            if st == int(GS.IDLE):
                if seen_active_fishing:
                    return
                self._set_state(FishingState.PREPARE_ROD)
                self._set_phase("Đang rảnh (RAM)")

                if (now - last_popup_check) >= 0.45:
                    last_popup_check = now
                    fr = self._capture_bgr(check_crash=True)
                    pop = self._handle_fishing_popups(fr)
                    if pop:
                        if self._reached_max_fish():
                            return
                        continue

                if not snap.holding_rod:
                    self._log("RAM báo chưa cầm cần câu -> tự động rút cần!", level="warn")
                    self._ensure_rod_equipped(force_slot_fallback=True)
                    self._wait(0.35)
                    continue

                if (now - last_cast_ts) >= 1.15:
                    cast_fail_streak += 1
                    if cast_fail_streak >= 6:
                        self._log("Kẹt trạng thái Rảnh (0) sau 6 lần quăng -> kiểm tra lại cần & hiệu chuẩn RAM!", level="warn")
                        self._ensure_rod_equipped(force_slot_fallback=True)
                        sensor.invalidate_address()
                        return
                    self._set_state(FishingState.CAST_AND_WATCH)
                    self._set_phase("Đang quăng cần (RAM)")
                    self._tap(cx, cy)
                    last_cast_ts = time.monotonic()
                    self.summary.casts_done += 1
                    self._emit_progress()
                    self._log(
                        f"[RAM] Quăng cần ({cx}, {cy}) [Lượt #{self.summary.casts_done} • Map AI: {self.config.model_name}]",
                        level="info",
                    )
                    self._wait(0.20)
                    prev_state = st
                    continue

            # 2. ĐANG THẢ CẦN (1) & ĐÃ THẢ CẦN CHỜ CÁ (3)
            elif st in (int(GS.CASTING), int(GS.WAITING)):
                seen_active_fishing = True
                cast_fail_streak = 0
                if st == int(GS.CASTING) and prev_state != st:
                    is_giant = False
                    self._current_catch_is_giant = False
                    skipped_this_cast = False
                    shadow_locked_allowed = False
                    allowed_shadow_hits = 0
                    skip_streak = 0
                    self._set_phase("Đang thả cần (RAM)")
                elif st == int(GS.WAITING) and prev_state != st:
                    self._set_phase("Đang chờ cá (RAM)")

                if (now - last_popup_check) >= 3.0:
                    last_popup_check = now
                    fr = self._capture_bgr_fast()
                    pop = self._handle_fishing_popups(fr)
                    if pop in ("repair", "catch", "card_pack"):
                        return
                    self._dismiss_unexpected_popup_if_any(fr)
                if (now - last_fg_check) >= 25.0:
                    last_fg_check = now
                    if self._is_on_launcher():
                        raise _GameCrashed("Game bị văng ra màn hình chính LDPlayer")

            # 3. CÁ XUẤT HIỆN (4): Chạy AI lọc bóng (nếu bật)
            elif st == int(GS.FISH_APPEARED):
                seen_active_fishing = True
                cast_fail_streak = 0
                if prev_state != st:
                    self.summary.fish_appeared += 1
                    self._set_phase("Cá xuất hiện (RAM)")
                    self._log("[RAM] Cá xuất hiện quanh phao!", level="info")
                    last_shadow_scan = 0.0

                if filter_enabled and (not shadow_locked_allowed) and (not skipped_this_cast) and (now - last_shadow_scan) >= shadow_interval:
                    last_shadow_scan = now
                    fr = self._capture_bgr_fast()
                    shadows = vision.find_fishing_shadows_onnx(
                        fr,
                        model_name=self.config.model_name,
                        models_dir=self.models_dir,
                        conf_threshold=shadow_conf,
                    )
                    if shadows is None:
                        if not warned_missing_shadow_model:
                            warned_missing_shadow_model = True
                            self._log(
                                f"AI Lọc bóng: không nạp được model '{self.config.model_name}.onnx' trong {self.models_dir}!",
                                level="warn",
                            )
                        skip_streak = 0
                    elif shadows:
                        allowed_hits = [s for s in shadows if self._is_shadow_allowed(s.label)]
                        top = allowed_hits[0] if allowed_hits else shadows[0]
                        if self.summary.last_shadow != top.label:
                            self.summary.last_shadow = top.label
                            self._emit_progress()
                            if allowed_hits:
                                self._log(
                                    f"[RAM] AI Lọc bóng [{self.config.model_name}]: '{top.label}' ({top.score:.2f}) -> GIỮ CÂU!",
                                    level="info",
                                )
                        if allowed_hits:
                            skip_streak = 0
                            allowed_shadow_hits += 1
                            if allowed_shadow_hits >= 2:
                                shadow_locked_allowed = True
                        else:
                            allowed_shadow_hits = 0
                            skip_streak += 1
                            early_skip = fast_filter and (float(top.score) >= 0.72)
                            if early_skip or skip_streak >= skip_confirm_needed:
                                skipped_this_cast = True
                                self.summary.shadows_skipped += 1
                                self._set_phase(f"Bỏ bóng {top.label}")
                                mode_tag = " [Lọc nhanh]" if early_skip and skip_streak < skip_confirm_needed else ""
                                self._log(
                                    f"[RAM] AI Lọc bóng{mode_tag}: '{top.label}' ({top.score:.2f}) không chọn câu -> thu cần ({rx}, {ry})! (Đã bỏ: {self.summary.shadows_skipped})",
                                    level="warn",
                                )
                                self._tap(rx, ry)
                                self._wait(0.25)

            # 4. CÁ THƯỜNG CẮN (5): Giật cần NGAY LẬP TỨC!
            elif st == int(GS.FISH_BITE):
                seen_active_fishing = True
                if prev_state != st or (now - last_pull_ts) >= 0.45:
                    if pull_delay_sec > 0:
                        self._wait(pull_delay_sec)
                    self._tap(rx, ry)
                    last_pull_ts = time.monotonic()
                    self._set_state(FishingState.REEL_AND_COLLECT)
                    self._set_phase("Cá cắn — Kéo ngay! (RAM)")
                    self._log(f"[RAM] Cá cắn (state=5) -> KÉO CẦN ({rx}, {ry}) NGAY!", level="ok")

            # 5. ĐANG KÉO CÁ (6) / CÁ BAY LÊN (7)
            elif st in (int(GS.REELING), int(GS.FISH_FLYING)):
                seen_active_fishing = True
                if prev_state != st:
                    self._set_state(FishingState.REEL_AND_COLLECT)
                    self._set_phase("Đang kéo cá (RAM)" if st == int(GS.REELING) else "Cá bay lên (RAM)")

            # 6. CÁ KHỔNG LỒ (VIP): CẮN (15) / LƯỚT KÉO (17) / CHOÁNG SPAM 50ms (24)!
            elif st == int(GS.GIANT_BITE):
                seen_active_fishing = True
                is_giant = True
                self._current_catch_is_giant = True
                if prev_state != st:
                    if pull_delay_sec > 0:
                        self._wait(pull_delay_sec)
                    self._tap(rx, ry)
                    last_pull_ts = time.monotonic()
                    self._set_state(FishingState.REEL_AND_COLLECT)
                    self._set_phase("Cá khổng lồ cắn! (RAM)")
                    self._log(f"[RAM] Cá khổng lồ cắn (state=15) -> KÉO NGAY ({rx}, {ry})!", level="ok")

            elif st == int(GS.GIANT_FISHING):
                seen_active_fishing = True
                is_giant = True
                self._current_catch_is_giant = True
                if prev_state != st:
                    self._set_state(FishingState.REEL_AND_COLLECT)
                    self._set_phase("Đang câu Cá khổng lồ (RAM)")

            elif st == int(GS.GIANT_GLIDING):
                seen_active_fishing = True
                is_giant = True
                self._current_catch_is_giant = True
                if prev_state != st or (now - last_pull_ts) >= 0.28:
                    if pull_delay_sec > 0:
                        self._wait(pull_delay_sec)
                    self._tap(rx, ry)
                    last_pull_ts = time.monotonic()
                    self._set_state(FishingState.REEL_AND_COLLECT)
                    self._set_phase("Cá khổng lồ đang lướt — kéo! (RAM)")
                    if prev_state != st:
                        self._log(f"[RAM] Cá khổng lồ (state=17) -> KÉO TIẾP ({rx}, {ry})!", level="ok")

            elif st == int(GS.GIANT_REELING):
                seen_active_fishing = True
                is_giant = True
                if prev_state != st:
                    self._set_phase("Đang kéo Cá khổng lồ (RAM)")

            elif st == int(GS.GIANT_STUNNED):
                seen_active_fishing = True
                is_giant = True
                self._current_catch_is_giant = True
                if prev_state != st:
                    self._set_state(FishingState.REEL_AND_COLLECT)
                    self._set_phase("Cá khổng lồ CHOÁNG — spam kéo! (RAM)")
                    self._log("[RAM] Cá khổng lồ CHOÁNG (state=24) -> SPAM KÉO 50ms!", level="ok")
                    if pull_delay_sec > 0:
                        self._wait(pull_delay_sec)
                self._tap(rx, ry)
                last_pull_ts = time.monotonic()
                prev_state = st
                self._wait(0.05)
                continue

            elif st == int(GS.GIANT_UNSTUNNED):
                seen_active_fishing = True
                is_giant = True
                if prev_state != st:
                    self._set_phase("Cá hết choáng (RAM)")

            elif st == int(GS.GIANT_TO_BAG):
                seen_active_fishing = True
                is_giant = True
                self._current_catch_is_giant = True
                if prev_state != st:
                    self._set_phase("Cá khổng lồ vào balo! (RAM)")
                    self._log("[RAM] Hạ gục Cá khổng lồ (state=20) -> chờ lên thẻ kết quả!", level="ok")

            # 7. CÂU THÀNH CÔNG (9): Xử lý Thẻ cá / Gói thẻ (3 bước) / Rác!
            elif st == int(GS.SUCCESS):
                seen_active_fishing = True
                self._set_state(FishingState.REEL_AND_COLLECT)
                self._set_phase("Câu thành công (RAM)")
                if is_giant and prev_state != st:
                    self._log("[RAM] Hoàn tất kéo Cá khổng lồ -> xử lý thẻ kết quả!", level="ok")
                # Đợi ngắn 0.35s để animation thẻ kết quả (nút Bán ngay / Bảo quản / Khoe) bung đầy đủ!
                self._wait(0.35)
                handled_result = False
                res_deadline = time.monotonic() + 5.0
                while time.monotonic() < res_deadline:
                    self._check_stop()
                    fr = self._capture_bgr_fast()
                    pop = self._handle_fishing_popups(fr)
                    if pop in ("catch", "card_pack", "confirm_sell"):
                        handled_result = True
                        break
                    snap_now = sensor.read_snapshot()
                    if snap_now.ok and snap_now.fish_state != int(GS.SUCCESS):
                        handled_result = True
                        break
                    self._wait(0.12)
                if not handled_result:
                    self._log("[RAM] State=9 quá 5s chưa thấy nút thẻ cá/gói thẻ -> kiểm tra popup phụ!", level="warn")
                    self._dismiss_unexpected_popup_if_any(self._capture_bgr_fast())
                wait_leave = time.monotonic() + 2.5
                while time.monotonic() < wait_leave:
                    sn = sensor.read_snapshot()
                    if sn.ok and sn.fish_state != int(GS.SUCCESS):
                        break
                    self._wait(0.10)
                return

            # 8. CẦN HỎNG (11): Chờ hộp thoại sửa cần & tự sửa!
            elif st == int(GS.ROD_BROKEN):
                seen_active_fishing = True
                self._set_phase("Cần hỏng — tự sửa (RAM)")
                self._log("[RAM] Phát hiện cần câu hỏng (state=11) -> chờ hộp thoại sửa cần!", level="warn")
                rep_deadline = time.monotonic() + 4.5
                while time.monotonic() < rep_deadline:
                    self._check_stop()
                    fr = self._capture_bgr_fast()
                    if self._handle_fishing_popups(fr) == "repair":
                        return
                    self._wait(0.18)
                return

            # 9. THẤT BẠI (8) / ĐỨT DÂY (12)
            elif st in (int(GS.FAILED), int(GS.LINE_BROKEN)):
                seen_active_fishing = True
                if prev_state not in (int(GS.FAILED), int(GS.LINE_BROKEN)):
                    if not skipped_this_cast:
                        self.summary.fish_missed += 1
                        self._emit_progress()
                        reason = "Đứt dây" if st == int(GS.LINE_BROKEN) else "Câu thất bại"
                        self._set_phase(f"{reason} (RAM)")
                        self._log(f"[RAM] {reason} (state={st}) -> chuẩn bị quăng lại!", level="warn")
                self._wait(0.12)

            prev_state = st
            self._wait(0.025)

    # ------------------------------------------------------------------
    # Điểm chạy chính của Chức năng C — Tự động Câu cá
    # ------------------------------------------------------------------
    def run(self) -> FishingSummary:
        self.summary = FishingSummary(
            status="Đang chạy",
            model_name=str(self.config.model_name or "all"),
            sensor_mode="memory" if bool(getattr(self.config, "use_memory_sensor", True)) else "vision",
            started_at=time.time(),
            updated_at=datetime.now().strftime("%H:%M:%S"),
        )
        self._emit_progress()

        goal_txt = f"{self.config.max_fish} con" if self.config.max_fish > 0 else "liên tục tới khi Dừng"
        filter_txt = (
            f"BẬT ({self.config.model_name}, giữ {len(self._allowed_shadow_set())}/21 loại)"
            if self.config.enable_shadow_filter
            else "TẮT (câu mọi bóng)"
        )
        use_mem = bool(getattr(self.config, "use_memory_sensor", True))
        if use_mem:
            sensor_txt = f"Đọc RAM Read-Only (không cần dấu '!' • delay {int(getattr(self.config, 'pull_delay_ms', 0) or 0)}ms • Fallback Vision)"
            bite_model_loaded = True
        else:
            bite_model_loaded = vision.preload_fishing_bite_model()
            sensor_txt = (
                f"Vision AI ONNX ({os.path.basename(bite_model_loaded)} • {vision.get_onnx_runtime_info()})"
                if bite_model_loaded
                else "Fallback HSV/Template (chưa thấy models/fishing_bite.onnx)"
            )
        self._log(
            f"Chức năng C (Câu cá) bắt đầu • Cần ô #{self.config.rod_slot} • Cảm biến: {sensor_txt} • AI Lọc bóng: {filter_txt} • Mục tiêu: {goal_txt}.",
            level="ok" if bite_model_loaded else "warn",
        )

        try:
            max_restarts = max(0, int(self.config.max_crash_restarts))
            crash_count = 0
            need_lobby_wait = False
            prev_fish_caught = 0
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
                unit_label="con",
                auto_recover=bool(getattr(self.config, "auto_recover_disconnect", True)),
                max_recoveries=4,
                recovery_reset_sec=600.0,
                wait_boot_sec=110.0,
                relaunch_wait_sec=7.0,
                clear_onnx_on_cleanup=True,
            )

            while True:
                self._check_stop()
                if self.config.max_fish > 0 and self.summary.fish_caught >= self.config.max_fish:
                    self.summary.elapsed_sec = int(max(0.0, time.time() - (self.summary.started_at or time.time())))
                    self.summary.status = "Xong"
                    self.summary.note = (
                        f"Câu xong {self.summary.fish_caught} con ({self._format_rarity_summary()} | "
                        f"Bỏ lọc: {self.summary.shadows_skipped}, Sửa: {self.summary.repairs_done})"
                    )
                    self._set_state(FishingState.COMPLETED)
                    self._log(f"Chức năng C hoàn tất mục tiêu: {self.summary.note}", level="ok")
                    break

                if self.summary.fish_caught > prev_fish_caught:
                    health_guard.note_unit_completed(self.summary.fish_caught - prev_fish_caught, gc_every=10)
                    prev_fish_caught = self.summary.fish_caught

                lobby_wait_sec = max(120.0, float(getattr(self.config, "lobby_timeout_sec", 180.0) or 180.0))

                if health_guard.check_and_prevent_oom():
                    self._close_memory_sensor()
                    need_lobby_wait = True
                    crash_count = 0
                    continue

                try:
                    if need_lobby_wait:
                        self._invalidate_memory_address()
                        self._wait_lobby_ready_after_relaunch(timeout_sec=lobby_wait_sec)
                        self._last_fg_check_ts = time.monotonic() + 8.0
                        need_lobby_wait = False
                        crash_count = 0

                    if self._ensure_game_foreground(force_check=(crash_count > 0)):
                        self._invalidate_memory_address()
                        self._wait_lobby_ready_after_relaunch(timeout_sec=lobby_wait_sec)
                        self._last_fg_check_ts = time.monotonic() + 8.0
                        crash_count = 0

                    if self._ensure_memory_sensor_ready():
                        self._run_memory_fishing_cycle()
                    else:
                        already_casting = self._state_prepare_rod()
                        outcome = self._state_cast_and_watch(already_casting=already_casting)
                        if outcome == "bite":
                            self._state_reel_and_collect()
                    crash_count = 0
                except _StoppedByUser:
                    raise
                except _NetworkReloadNeeded as exc:
                    self._log(f"Câu cá: {exc} -> chờ tải lại Sảnh & rút cần câu tiếp!", level="warn")
                    need_lobby_wait = True
                    crash_count = 0
                    continue
                except _GameFrozen as exc:
                    self._log(f"Câu cá: {exc} -> leo thang reboot tab {self.serial} qua Watchdog!", level="warn")
                    if health_guard.try_recover_from_error("device offline"):
                        need_lobby_wait = True
                        crash_count = 0
                        continue
                    raise RuntimeError(str(exc))
                except _GameCrashed:
                    crash_count += 1
                    if crash_count > max_restarts:
                        if health_guard.try_recover_from_error("device offline"):
                            need_lobby_wait = True
                            crash_count = 0
                            continue
                        raise RuntimeError(f"Game bị văng quá {max_restarts + 1} lần liên tiếp khi Câu cá.")
                    pkg = self.config.game_package or "com.vng.playtogether"
                    self._log(f"Câu cá: game bị văng (lần {crash_count}/{max_restarts}) -> mở lại {pkg}!", level="warn")
                    if hasattr(self.adb, "launch_app"):
                        self.adb.launch_app(self.serial, pkg)
                    self._wait(8.0)
                    need_lobby_wait = True
                except Exception as exc:
                    err_txt = str(exc)
                    if is_adb_disconnect_error(err_txt) and health_guard.try_recover_from_error(err_txt):
                        need_lobby_wait = True
                        crash_count = 0
                        continue
                    raise

        except _StoppedByUser:
            self.summary.elapsed_sec = int(max(0.0, time.time() - (self.summary.started_at or time.time())))
            self.summary.status = "Đã dừng"
            self.summary.note = f"Đã câu {self.summary.fish_caught} con ({self._format_rarity_summary()} — dừng thủ công)"
            self._set_state(FishingState.STOPPED)
            self._log(f"Chức năng C (Câu cá) đã dừng tức thì ({self.summary.note}).", level="warn")
        except Exception as exc:
            failed_state = self.state.value
            safe_err = sanitize_secret(str(exc), "")
            self.summary.status = "Lỗi"
            self.summary.note = safe_err
            self._set_state(FishingState.COMPLETED)
            self._log(f"Chức năng C lỗi tại {failed_state}: {safe_err}", level="error")
        finally:
            self._close_memory_sensor()

        return self.summary
