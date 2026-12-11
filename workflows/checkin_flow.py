"""
Chức năng Điểm danh (chạy độc lập TRƯỚC Chức năng A) — Finite State Machine (FSM):
1. Đảm bảo vào Sảnh chính:
   - Nếu đang ở màn hình Login -> đăng nhập ZingID (từ dòng CSV cấu hình), nếu đã ở trong game -> chạy tiếp ngay.
   - Nếu là acc mới hiện Điều khoản Dịch vụ -> bấm 'Đồng ý tất cả' (btn_agree_all).
   - Nếu hiện Vòng quay đầu ngày -> bấm nút cam 'GO!' ĐÚNG 1 LẦN -> bấm OK -> gửi ESC/Back để đóng (không quay quảng cáo).
   - Đóng các popup sự kiện/điểm danh còn lại bằng kết hợp nút X + phím Back (tuyệt đối không bấm Back lúc đang loading).
2. Hộp thư (Điện thoại -> Hộp thư): Nhận tất cả -> Mở tất cả -> OK -> đóng về sảnh.
3. Nhiệm vụ hàng ngày: nếu acc có VIP thì bấm hết '+ Hoàn thành ngay' (kéo xuống quét hết) -> bấm hết 'Nhận' -> nhận Kim cương tím (3 KC) -> đóng về sảnh.
4. Quà tặng hôm nay: chỉ nhận nút 'Nhận' xanh dương (mốc 1) và nút tím '+ Nhận' (bỏ qua mọi nút xem quảng cáo) -> đóng về sảnh.
5. Vé theo mùa (Play Pass): kéo sang trái về đầu rồi quét sang phải, dùng OpenCV phát hiện và bấm nhận mọi ô phát sáng lấp lánh ở hàng dưới (Vé miễn phí).
6. Cửa hàng: kéo xuống chậm từng nhịp, bấm nhận hết các nút tím '+ Nhận phần thưởng' (kể cả ô nhiều lượt như 0/5) -> đóng về sảnh.
7. KHÔNG đăng xuất ở cuối luồng — giữ nguyên đăng nhập ở Sảnh chính để chạy nối tiếp Chức năng A (Thu hoạch).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from adb_client import ADBClient
from blackbox import BlackboxRecorder
import vision
from .harvest_flow import (
    AccountRecord,
    _AccountRestricted,
    _GameCrashed,
    _GameFrozen,
    _StoppedByUser,
    advance_intro_cutscene,
    dismiss_notification_permission,
    get_app_root,
    load_accounts_csv,
    mark_account_restricted,
    sanitize_secret,
    save_account_assets,
    wipe_and_redownload_game,
)


class CheckinState(str, Enum):
    IDLE = "IDLE"
    ENSURE_IN_LOBBY = "ENSURE_IN_LOBBY"
    CLAIM_MAIL = "CLAIM_MAIL"
    DAILY_QUESTS = "DAILY_QUESTS"
    TODAY_GIFT = "TODAY_GIFT"
    LITTLE_MOUSE_EVENT = "LITTLE_MOUSE_EVENT"
    SNOWFIELD_EVENT = "SNOWFIELD_EVENT"
    CHRISTMAS_EVENT = "CHRISTMAS_EVENT"
    FAST_GROWTH_EVENT = "FAST_GROWTH_EVENT"
    PLAY_PASS = "PLAY_PASS"
    SHOP_FREE_REWARDS = "SHOP_FREE_REWARDS"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"


@dataclass
class CheckinConfig:
    screen_width: int = 960
    screen_height: int = 540
    game_package: str = "com.vng.playtogether"
    max_crash_restarts: int = 4
    poll_interval_sec: float = 0.35
    match_threshold: float = 0.80

    # Dòng tài khoản CSV (1-based) dùng khi game đang ở màn hình Login; 0 = dùng acc đang mở (nếu ở Login thì lấy dòng 1)
    account_row: int = 0

    # Bật/tắt từng bước để dễ test độc lập
    enable_wheel: bool = True
    enable_mail: bool = True
    enable_daily_quests: bool = True
    enable_today_gift: bool = True
    enable_little_mouse_event: bool = True
    enable_snowfield_event: bool = True
    enable_christmas_event: bool = True
    enable_fast_growth_event: bool = True
    enable_play_pass: bool = True
    enable_shop: bool = True

    # Giới hạn kéo cuộn cho các màn danh sách
    quest_max_scrolls: int = 1
    gift_max_scrolls: int = 4
    pass_max_swipes: int = 4
    shop_max_scrolls: int = 25

    # Timeout cho giai đoạn vào sảnh & quay vòng quay (mặc định 180s để đủ thời gian load game sau crash/login)
    lobby_timeout_sec: float = 180.0
    lobby_settle_sec: float = 2.5
    wheel_spin_wait_sec: float = 7.0
    zing_submit_verify_sec: float = 10.0

    # Đường dẫn tương đối theo APP_ROOT
    accounts_csv: str = ""
    templates_dir: str = ""

    def resolved_paths(self) -> Tuple[str, str]:
        root = get_app_root()
        acc = self.accounts_csv or os.path.join(root, "data", "accounts.csv")
        tpl = self.templates_dir or os.path.join(root, "templates")
        return acc, tpl


@dataclass
class CheckinSummary:
    status: str = "Sẵn sàng"  # Sẵn sàng | Đang chạy | Xong | Cần xử lý thủ công | Đã dừng | Lỗi
    username: str = ""
    wheel_spun: int = 0
    mail_claimed: int = 0
    quest_instant: int = 0
    quest_claimed: int = 0
    quest_diamond: int = 0
    gift_claimed: int = 0
    little_mouse_claimed: int = 0
    snowfield_claimed: int = 0
    christmas_claimed: int = 0
    fast_growth_claimed: int = 0
    pass_claimed: int = 0
    shop_claimed: int = 0
    purple_diamonds: Optional[int] = None
    coupons: Optional[int] = None
    last_state: str = CheckinState.IDLE.value
    note: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "username": self.username,
            "wheel_spun": self.wheel_spun,
            "mail_claimed": self.mail_claimed,
            "quest_instant": self.quest_instant,
            "quest_claimed": self.quest_claimed,
            "quest_diamond": self.quest_diamond,
            "gift_claimed": self.gift_claimed,
            "little_mouse_claimed": self.little_mouse_claimed,
            "snowfield_claimed": self.snowfield_claimed,
            "christmas_claimed": self.christmas_claimed,
            "fast_growth_claimed": self.fast_growth_claimed,
            "pass_claimed": self.pass_claimed,
            "shop_claimed": self.shop_claimed,
            "purple_diamonds": self.purple_diamonds,
            "coupons": self.coupons,
            "last_state": self.last_state,
            "note": self.note,
            "updated_at": self.updated_at,
        }


class CheckinWorkflow:
    """
    Máy trạng thái hữu hạn (FSM) cho Chức năng Điểm danh, gắn với 1 tab LDPlayer (serial).
    Hoàn tất ở Sảnh chính mà KHÔNG đăng xuất để sẵn sàng nối tiếp Chức năng A.
    """

    def __init__(
        self,
        adb: ADBClient,
        serial: str,
        config: CheckinConfig,
        stop_event: threading.Event,
        log_cb: Optional[Callable[[str, str, str], None]] = None,
        progress_cb: Optional[Callable[[Dict], None]] = None,
        pause_event: Optional[threading.Event] = None,
        intro_expected: bool = False,
        propagate_restricted: bool = False,
    ) -> None:
        self.adb = adb
        self.serial = serial
        self.config = config
        self.stop_event = stop_event
        self.pause_event = pause_event
        self._log_cb = log_cb
        self._progress_cb = progress_cb
        self._propagate_restricted = bool(propagate_restricted)

        self.accounts_csv, self.templates_dir = config.resolved_paths()
        self.state: CheckinState = CheckinState.IDLE
        self.summary = CheckinSummary()
        self._active_secret: str = ""
        self._last_fg_check_ts: float = 0.0
        self._wheel_spun_done: bool = False
        self._wheel_close_fails: int = 0
        self._paused_accum_sec: float = 0.0
        self._intro_expected: bool = bool(intro_expected)
        self._in_popup_guard: bool = False
        self._last_npc_dialogue_ts: float = 0.0
        self._npc_hand_taps: int = 0
        self._last_npc_hand_pos: Optional[Tuple[int, int]] = None
        snap_dir = os.path.join(get_app_root(), "data", "debug_snapshots")
        self._blackbox = BlackboxRecorder(snapshots_dir=snap_dir, serial=self.serial, max_frames=4, min_interval_sec=0.8)

    # ------------------------------------------------------------------
    # Tiện ích nội bộ: log an toàn, chờ ngắt tức thì, chụp ảnh, OpenCV
    # ------------------------------------------------------------------
    def _log(self, message: str, level: str = "info") -> None:
        safe_msg = sanitize_secret(message, self._active_secret)
        if self._log_cb:
            self._log_cb(f"[Điểm danh] {safe_msg}", self.serial, level)

    def _consume_paused_sec(self) -> float:
        sec = self._paused_accum_sec
        self._paused_accum_sec = 0.0
        return sec

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise _StoppedByUser()
        if self.pause_event is not None and self.pause_event.is_set():
            pause_t0 = time.monotonic()
            self._log("Đang tạm dừng — bạn có thể thao tác tay trên LDPlayer, xong bấm 'Tiếp tục'!", level="warn")
            while self.pause_event.is_set():
                if self.stop_event.wait(0.15):
                    raise _StoppedByUser()
            paused_dur = time.monotonic() - pause_t0
            self._paused_accum_sec += paused_dur
            self._last_fg_check_ts = time.monotonic()
            self._log(f"Tiếp tục chạy từ đúng vị trí vừa tạm dừng (đã dừng {paused_dur:.1f}s)!", level="ok")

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

    def _set_state(self, new_state: CheckinState) -> None:
        self.state = new_state
        self.summary.last_state = new_state.value
        self.summary.updated_at = datetime.now().strftime("%H:%M:%S")
        self._emit_progress()

    def _emit_progress(self) -> None:
        if not self._progress_cb:
            return
        payload = self.summary.to_dict()
        payload["serial"] = self.serial
        payload["state"] = self.state.value
        self._progress_cb(payload)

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
            self._log(f"Phát hiện game bị văng ra màn hình chính -> tự mở lại {pkg}!", level="warn")
            self.adb.launch_app(self.serial, pkg)
            self._wait(6.0)
            self._last_fg_check_ts = time.monotonic() + 5.0
            return True
        return False

    def _dismiss_unexpected_popup_if_any(self, frame: np.ndarray) -> bool:
        """
        Lá chắn toàn cục trên MỌI màn hình:
        1. Nếu xuất hiện khung chat NPC giới thiệu content mới / hướng dẫn -> tap khung thoại để qua như tutorial!
        2. Nếu vừa gặp thoại NPC và có bàn tay chỉ dẫn tutorial_hand -> bấm theo bàn tay!
        3. Nếu phát hiện popup quảng cáo/ưu đãi bật đè bất ngờ (nút X trắng viền đen + 2 mép phủ tối) -> bấm X đóng ngay!
        """
        if self._in_popup_guard:
            return False

        # 1. Hội thoại NPC giới thiệu content mới / hướng dẫn ở mọi màn hình
        if vision.has_npc_dialogue_box(frame):
            self._in_popup_guard = True
            try:
                h, w = frame.shape[:2]
                tx, ty = int(w * 0.55), int(h * 0.85)
                self._last_npc_dialogue_ts = time.monotonic()
                self._npc_hand_taps = 0
                self._last_npc_hand_pos = None
                self._log(
                    f"[{self.state.value}] Phát hiện khung thoại NPC giới thiệu content mới -> bấm ({tx}, {ty}) đi tiếp!",
                    level="info",
                )
                self._tap(tx, ty)
                self._wait(0.45)
                return True
            finally:
                self._in_popup_guard = False

        # 2. Nếu vừa mới đóng thoại NPC (<= 6s, tối đa 3 nhịp) mà xuất hiện bàn tay chỉ dẫn tutorial thật (threshold=0.90)
        #    -> bấm theo bàn tay! KHÔNG gia hạn timer vô hạn & chặn click nhầm icon giấy trắng HUD khi Sảnh đang sáng rõ.
        if (
            self._last_npc_dialogue_ts > 0.0
            and (time.monotonic() - self._last_npc_dialogue_ts) <= 6.0
            and self._npc_hand_taps < 3
            and self._has_tpl("tutorial_hand")
        ):
            m_hand = vision.find_tutorial_hand(frame, self._tpl_path("tutorial_hand"), threshold=0.90)
            if m_hand is not None:
                h, w = frame.shape[:2]
                # Nếu Sảnh đang sáng rõ (không có lớp phủ tối spotlight tutorial) và match rơi vào góc HUD trái (avatar / Nhiệm vụ hàng ngày) -> bỏ qua!
                if m_hand.x <= int(w * 0.16) and m_hand.y <= int(h * 0.42):
                    m_phone_chk, phone_dimmed = self._find_clear_phone(frame)
                    if m_phone_chk is not None and not phone_dimmed:
                        self._last_npc_dialogue_ts = 0.0
                        self._npc_hand_taps = 0
                        self._last_npc_hand_pos = None
                        return False

                # Chống lặp tại cùng 1 tọa độ giả (màn hình không chuyển sang bước tiếp theo)
                if (
                    self._last_npc_hand_pos is not None
                    and abs(m_hand.x - self._last_npc_hand_pos[0]) <= 14
                    and abs(m_hand.y - self._last_npc_hand_pos[1]) <= 14
                ):
                    self._last_npc_dialogue_ts = 0.0
                    self._npc_hand_taps = 0
                    self._last_npc_hand_pos = None
                    return False

                self._in_popup_guard = True
                try:
                    self._npc_hand_taps += 1
                    self._last_npc_hand_pos = (m_hand.x, m_hand.y)
                    self._log(
                        f"[{self.state.value}] Tiếp tục hướng dẫn NPC ({self._npc_hand_taps}/3) -> bấm theo bàn tay ({m_hand.x}, {m_hand.y}, score={m_hand.score:.2f})",
                        level="info",
                    )
                    self._tap(m_hand.x, m_hand.y)
                    self._wait(0.55)
                    return True
                finally:
                    self._in_popup_guard = False

        # 3. Popup quảng cáo / ưu đãi có nút X trắng viền đen bật bất ngờ
        tpl = self._tpl_path("btn_popup_close_white_x")
        if not os.path.isfile(tpl):
            return False
        m_pop_x = vision.find_unexpected_popup_close_x(frame, tpl)
        if m_pop_x is None:
            return False
        self._in_popup_guard = True
        try:
            self._log(
                f"[{self.state.value}] Phát hiện popup ưu đãi bật bất ngờ -> tự bấm X trắng ({m_pop_x.x}, {m_pop_x.y}) đóng lại!",
                level="warn",
            )
            self._tap(m_pop_x.x, m_pop_x.y)
            self._wait(0.65)
            return True
        finally:
            self._in_popup_guard = False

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
        if key == "btn_mail_open_all":
            open_thr = max(0.66, thr - 0.06)
            m_open = vision.find_open_all_button(frame, self._tpl_path(key), threshold=open_thr, roi=roi)
            if m_open is not None:
                return m_open
        return vision.find_template(frame, self._tpl_path(key), threshold=thr, roi=roi)

    def _find_all(
        self,
        frame: np.ndarray,
        key: str,
        threshold: Optional[float] = None,
        min_dist: Optional[int] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[vision.MatchResult]:
        thr = self.config.match_threshold if threshold is None else threshold
        return vision.find_all_templates(
            frame,
            self._tpl_path(key),
            threshold=thr,
            min_dist=min_dist,
            roi=roi,
        )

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
        patch_mean = float(np.mean(frame[y1:y2, x1:x2]))
        return patch_mean / tpl_mean

    def _find_clear_phone(self, frame: np.ndarray) -> Tuple[Optional[vision.MatchResult], bool]:
        m = self._find(frame, "icon_phone")
        if m is None:
            return None, False
        ratio = self._template_brightness_ratio(frame, m, "icon_phone")
        return m, (ratio < 0.75)

    def _is_colorful_match(self, frame: np.ndarray, match: vision.MatchResult, key: str, min_sat: float = 35.0) -> bool:
        """
        Kiểm tra vùng khớp trên màn hình có màu sắc sáng tương đương ảnh mẫu gốc hay không.
        Loại bỏ 100% nút bị khóa màu XÁM (patch_sat ~ 0..15) dù cấu trúc chữ giống hệt nút tím/xanh.
        """
        patch_sat = vision.compute_patch_mean_saturation(frame, match)
        tpl = vision.load_template(self._tpl_path(key))
        if tpl is None:
            return patch_sat >= min_sat
        tpl_hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
        tpl_sat = float(np.mean(tpl_hsv[:, :, 1]))
        if tpl_sat < 20.0:
            return True
        return patch_sat >= min(min_sat, tpl_sat * 0.55) and (patch_sat / tpl_sat) >= 0.55

    def _tap(self, x: int, y: int) -> None:
        self._check_stop()
        self.adb.tap(self.serial, x, y)

    def _back(self) -> None:
        self._check_stop()
        self.adb.keyevent(self.serial, "KEYCODE_BACK")

    def _swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 550) -> None:
        self._check_stop()
        self.adb.swipe(self.serial, x1, y1, x2, y2, duration_ms=duration_ms)

    def _wait_for_template(
        self,
        key: str,
        timeout_sec: float,
        threshold: Optional[float] = None,
    ) -> Optional[vision.MatchResult]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            m = self._find(frame, key, threshold=threshold)
            if m is not None:
                return m
            self._wait(self.config.poll_interval_sec)
        return None

    def _reenter_panel_if_in_lobby(
        self,
        frame: np.ndarray,
        icon_key: str,
        panel_label: str,
        reenter_budget: List[int],
    ) -> bool:
        """
        Tự sửa sai khi đang thao tác trong một mục (Nhiệm vụ / Quà hôm nay / Vé mùa / Cửa hàng)
        nhưng lỡ gửi dư ESC/tap làm thoát ra ngoài Sảnh chính:
        Nếu thấy chính logo của mục đó đang HIỆN SÁNG RÕ trên Sảnh -> lập tức bấm vào lại!
        """
        if not reenter_budget or reenter_budget[0] <= 0 or not self._has_tpl(icon_key):
            return False
        m = self._find(frame, icon_key)
        if m is None:
            return False
        if self._template_brightness_ratio(frame, m, icon_key) < 0.75:
            return False
        reenter_budget[0] -= 1
        self._tap(m.x, m.y)
        self._log(
            f"Phát hiện lỡ thoát ra Sảnh khi đang ở '{panel_label}' (thấy {icon_key} sáng rõ) -> bấm vào lại ({m.x}, {m.y})!",
            level="warn",
        )
        self._wait(0.95)
        return True

    def _find_all_trimmed(
        self,
        frame: np.ndarray,
        key: str,
        threshold: Optional[float] = None,
        trim_top: int = 0,
        trim_bottom: int = 0,
        trim_side: int = 0,
    ) -> List[vision.MatchResult]:
        """
        So khớp phần lõi bên trong ảnh mẫu (gọt nhẹ viền trên/dưới/2 bên trong RAM)
        để tránh ảnh hưởng khi ảnh cắt dính chữ bộ đếm phía trên (VD: 'Ngày 0/5' -> '1/5' ở Cửa hàng).
        """
        tpl = vision.load_template(self._tpl_path(key))
        if tpl is None:
            return []
        th, tw = tpl.shape[:2]
        if th > (trim_top + trim_bottom + 12) and tw > (trim_side * 2 + 16):
            y2 = th - trim_bottom if trim_bottom > 0 else th
            x2 = tw - trim_side if trim_side > 0 else tw
            core = tpl[trim_top:y2, trim_side:x2]
        else:
            core = tpl
        thr = self.config.match_threshold if threshold is None else threshold
        return vision.find_all_templates_from_array(frame, core, threshold=thr, label=key)

    def _dismiss_rewards_loop(
        self,
        *,
        max_sec: float = 6.0,
        allow_open_all: bool = False,
        allow_popup_claim: bool = False,
        return_if_seen: Sequence[str] = ("btn_close_x",),
        require_dismiss_action: bool = False,
        before_frame: Optional[np.ndarray] = None,
    ) -> int:
        """
        Đóng nhanh các bảng phần thưởng sau khi bấm Nhận:
        - Ưu tiên bấm 'Mở tất cả' (btn_mail_open_all) nếu có hộp quà.
        - Bấm nút xanh 'OK' (btn_ok_blue, ngưỡng nhạy) cho bảng KẾT QUẢ / Phần thưởng / Hoàn thành mua hàng.
        - Nếu gặp màn hình thẻ quà ('Nhấn vào màn hình để tiếp tục', không có OK),
          tap vùng dưới giữa màn hình để thoát bảng thưởng rồi tiếp tục nhận các mốc kế tiếp.
        """
        handled = 0
        card_taps = 0
        ok_thr = max(0.72, self.config.match_threshold - 0.06)
        deadline = time.monotonic() + max_sec
        start_ts = time.monotonic()

        while time.monotonic() < deadline:
            frame = self._capture_bgr()

            if allow_open_all:
                m_open = self._find(frame, "btn_mail_open_all", threshold=ok_thr)
                if m_open:
                    self._tap(m_open.x, m_open.y)
                    handled += 1
                    # Mở hộp có hiệu ứng nối tiếp -> gia hạn thời gian để xử lý trọn vẹn màn mở hộp/thẻ quà!
                    deadline = max(deadline, time.monotonic() + 8.0)
                    self._log(f"Bấm 'Mở tất cả' ({m_open.x}, {m_open.y})", level="ok")
                    self._wait(0.45)
                    continue

            m_ok = self._find(frame, "btn_ok_blue", threshold=ok_thr)
            if m_ok:
                self._tap(m_ok.x, m_ok.y)
                handled += 1
                self._log(f"Bấm 'OK' đóng bảng thưởng ({m_ok.x}, {m_ok.y})", level="info")
                self._wait(0.32)
                continue

            if allow_popup_claim:
                h, w = frame.shape[:2]
                m_pop_claim = self._find(
                    frame,
                    "btn_claim_blue",
                    threshold=ok_thr,
                    roi=(int(w * 0.30), int(h * 0.55), int(w * 0.70), int(h * 0.92)),
                )
                if m_pop_claim:
                    self._tap(m_pop_claim.x, m_pop_claim.y)
                    handled += 1
                    self._log(f"Bấm 'Nhận' trong popup quà đến ({m_pop_claim.x}, {m_pop_claim.y})", level="info")
                    self._wait(0.30)
                    continue

            # Đặc trị màn thẻ phần thưởng BASIC ('Nhấn vào màn hình để chuyển sang phần tiếp theo.'):
            # TUYỆT ĐỐI không thoát non khi nền BASIC vẫn còn phủ màn hình — tap nhịp nhàng + xen kẽ ESC tới khi đóng hẳn!
            is_basic_card = vision.is_basic_reward_card_screen(frame)
            if is_basic_card:
                h, w = frame.shape[:2]
                tx, ty = w // 2, int(h * 0.88)
                card_taps += 1
                handled += 1
                if card_taps >= 5 and (card_taps % 2 == 1):
                    self._back()
                    self._log(f"Thẻ thưởng BASIC chưa đóng -> gửi ESC/Back [nhịp {card_taps}]", level="info")
                else:
                    self._tap(tx, ty)
                    self._log(f"Tap màn hình đóng thẻ thưởng BASIC ({tx}, {ty}) [nhịp {card_taps}]", level="info")
                self._wait(0.45)
                continue

            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if m_phone and not phone_dimmed:
                break

            can_return_panel = (not require_dismiss_action) or (handled > 0)
            if can_return_panel:
                panel_visible = False
                for k in return_if_seen:
                    m_k = self._find(frame, k)
                    if m_k and self._template_brightness_ratio(frame, m_k, k) >= 0.78:
                        panel_visible = True
                        break
                if panel_visible:
                    break
                if handled > 0 and before_frame is not None and vision.compute_frame_diff(before_frame, frame) < 10.0:
                    break

            # Đặc trị màn hình 'Nhấp vào màn hình để mở hộp' (chỉ kiểm tra sau khi xác nhận KHÔNG có icon_phone / btn_close_x sáng rõ):
            # PHẢI tap giữa màn hình (lên hộp quà) để mở hộp — KHÔNG gửi ESC/Back vì Back không mở được hộp!
            if vision.is_tap_to_open_box_screen(frame):
                h, w = frame.shape[:2]
                tx = w // 2
                ty = int(h * 0.56) if (card_taps % 2 == 0) else int(h * 0.86)
                card_taps += 1
                handled += 1
                deadline = max(deadline, time.monotonic() + 5.0)
                self._tap(tx, ty)
                self._log(f"Nhấp màn hình để mở hộp ({tx}, {ty}) [nhịp {card_taps}]", level="ok")
                self._wait(0.55)
                continue

            # Nếu gặp màn thẻ bài / 'Nhấp vào màn hình để mở hộp' (không có nút OK) -> luân phiên tap giữa & dưới màn hình
            if (time.monotonic() - start_ts) >= 0.30 and card_taps < 16:
                h, w = frame.shape[:2]
                tx = w // 2
                ty = int(h * 0.56) if (card_taps % 2 == 0) else int(h * 0.86)
                self._tap(tx, ty)
                card_taps += 1
                handled += 1
                self._log(f"Tap màn hình mở hộp / đóng bảng thưởng ({tx}, {ty}) [nhịp {card_taps}]", level="info")
                self._wait(0.42)
                continue

            self._wait(min(0.2, self.config.poll_interval_sec))

        return handled

    def _return_to_lobby(self, max_attempts: int = 8) -> bool:
        """Đóng panel hiện tại bằng kết hợp mở hộp/OK/nút X/phím Back + tap phá kẹt cho tới khi icon Điện thoại sáng rõ."""
        wheel_thr = max(0.72, self.config.match_threshold - 0.06)
        next_frame: Optional[np.ndarray] = None
        stale_back_count = 0
        for attempt in range(max_attempts):
            frame = next_frame if next_frame is not None else self._capture_bgr()
            next_frame = None
            h, w = frame.shape[:2]

            # Bảo hiểm: nếu Vòng quay đầu ngày trồi lên bất ngờ -> quay 1 lần rồi đóng (không bấm Back bỏ qua!)
            m_wheel = self._find(frame, "btn_wheel_go", threshold=wheel_thr)
            if m_wheel:
                if self.config.enable_wheel and not self._wheel_spun_done:
                    self._handle_daily_wheel_once(m_wheel)
                else:
                    self._wheel_close_fails += 1
                    if self.config.enable_wheel and self._wheel_close_fails >= 3:
                        self._log("Vòng quay không đóng được bằng ESC (khả năng chưa quay xong) -> thử bấm GO! lại", level="warn")
                        self._wheel_spun_done = False
                        self._wheel_close_fails = 0
                        continue
                    self._back()
                    self._wait(0.9)
                continue

            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if m_phone and not phone_dimmed:
                return True

            # Nếu còn sót hộp quà chưa mở ('Mở tất cả') hoặc màn 'Nhấp vào màn hình để mở hộp' / thẻ BASIC -> xử lý ngay!
            m_open = self._find(frame, "btn_mail_open_all", threshold=wheel_thr)
            if m_open:
                self._tap(m_open.x, m_open.y)
                self._log(f"Về sảnh: thấy 'Mở tất cả' còn sót -> bấm ({m_open.x}, {m_open.y})", level="ok")
                self._wait(0.55)
                stale_back_count = 0
                continue

            if vision.is_basic_reward_card_screen(frame):
                tx = w // 2
                ty = int(h * 0.86)
                self._tap(tx, ty)
                self._log(f"Về sảnh: phát hiện thẻ quà BASIC -> tap ({tx}, {ty})", level="info")
                self._wait(0.5)
                stale_back_count = 0
                continue

            # QUAN TRỌNG: Nếu thấy icon Điện thoại bị phủ tối (phone_dimmed=True), rất có thể là hộp thoại
            # 'Bạn có chắc muốn thoát trò chơi không?' (có nút OK xanh dương!).
            # TUYỆT ĐỐI KHÔNG bấm btn_ok_blue khi phone_dimmed -> dùng Back để HỦY thoát game!
            if m_phone and phone_dimmed:
                m_close = self._find(frame, "btn_close_x")
                if m_close and self._template_brightness_ratio(frame, m_close, "btn_close_x") >= 0.72:
                    self._tap(m_close.x, m_close.y)
                    self._wait(0.4)
                    after_x = self._capture_bgr()
                    if vision.compute_frame_diff(frame, after_x) < 2.5:
                        self._log(f"Nút X ({m_close.x}, {m_close.y}) không đóng được popup -> tự chuyển gửi ESC/Back!", level="info")
                        self._back()
                        self._wait(0.4)
                    else:
                        next_frame = after_x
                    continue
                self._log("Đang ở Sảnh có hộp thoại phủ tối (tránh bấm nhầm OK thoát game) -> gửi Back để Hủy", level="info")
                self._back()
                self._wait(0.4)
                continue

            # Chỉ bấm nút OK khi KHÔNG có icon Điện thoại bị mờ VÀ nút OK nằm chính giữa (không phải hộp thoại 2 nút Hủy | OK)
            m_ok = self._find(frame, "btn_ok_blue")
            if m_ok and (w * 0.38 <= m_ok.x <= w * 0.62):
                self._tap(m_ok.x, m_ok.y)
                self._wait(0.32)
                stale_back_count = 0
                continue

            m_close = self._find(frame, "btn_close_x")
            if m_close and self._template_brightness_ratio(frame, m_close, "btn_close_x") >= 0.72:
                self._tap(m_close.x, m_close.y)
                self._wait(0.4)
                after_x = self._capture_bgr()
                if vision.compute_frame_diff(frame, after_x) < 2.5:
                    self._log(f"Nút X ({m_close.x}, {m_close.y}) không đóng được panel -> tự chuyển gửi ESC/Back!", level="info")
                    self._back()
                    self._wait(0.4)
                else:
                    next_frame = after_x
                stale_back_count = 0
                continue

            if vision.is_tap_to_open_box_screen(frame):
                tx = w // 2
                ty = int(h * 0.56) if (attempt % 2 == 0) else int(h * 0.86)
                self._tap(tx, ty)
                self._log(f"Về sảnh: phát hiện màn 'Nhấp vào màn hình để mở hộp' -> tap ({tx}, {ty})", level="ok")
                self._wait(0.55)
                stale_back_count = 0
                continue

            if stale_back_count >= 2:
                tx = w // 2
                ty = int(h * 0.56) if (stale_back_count % 2 == 0) else int(h * 0.86)
                self._tap(tx, ty)
                self._log(f"ESC/Back không có tác dụng (khả năng màn mở hộp/thẻ quà) -> tap màn hình ({tx}, {ty})", level="warn")
                self._wait(0.5)
                stale_back_count += 1
            else:
                self._back()
                self._wait(0.45)
                after_back = self._capture_bgr()
                if vision.compute_frame_diff(frame, after_back) < 2.0:
                    stale_back_count += 1
                else:
                    stale_back_count = 0
                next_frame = after_back
            if attempt == max_attempts - 1:
                frame2 = next_frame if next_frame is not None else self._capture_bgr()
                m2, d2 = self._find_clear_phone(frame2)
                return bool(m2 and not d2)
        return False

    def _find_clear_lobby_icon(
        self,
        key: str,
        timeout_sec: float = 4.0,
    ) -> Optional[vision.MatchResult]:
        """
        Tìm một icon trên Sảnh chính (icon_phone, icon_daily_quest, icon_today_gift, icon_play_pass, icon_shop)
        ở trạng thái SÁNG RÕ (không bị vòng quay / popup phủ tối che).
        Nếu trong lúc chờ thấy Vòng quay trồi lên muộn -> tự xử lý quay 1 lần rồi tìm lại!
        """
        wheel_thr = max(0.72, self.config.match_threshold - 0.06)
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            frame = self._capture_bgr()

            # Nếu Vòng quay bất ngờ trồi lên muộn khi vừa vào bước này -> quay 1 lần ngay!
            m_wheel = self._find(frame, "btn_wheel_go", threshold=wheel_thr)
            if m_wheel:
                if self.config.enable_wheel and not self._wheel_spun_done:
                    self._handle_daily_wheel_once(m_wheel)
                else:
                    self._back()
                    self._wait(1.2)
                deadline = max(deadline, time.monotonic() + 4.0)
                continue

            m = self._find(frame, key)
            if m is not None:
                ratio = self._template_brightness_ratio(frame, m, key)
                if ratio >= 0.75:
                    return m
                # Icon bị phủ tối do popup bất ngờ che -> thử dọn về sảnh rồi tìm lại
                self._return_to_lobby(max_attempts=4)
                deadline = max(deadline, time.monotonic() + 3.0)
                continue

            self._wait(self.config.poll_interval_sec)
        return None

    # ------------------------------------------------------------------
    # Điểm chạy chính của Chức năng Điểm danh
    # ------------------------------------------------------------------
    def _pick_account(self, accounts: Optional[List[AccountRecord]]) -> Optional[AccountRecord]:
        pool = accounts if accounts is not None else load_accounts_csv(self.accounts_csv)
        if not pool:
            return None
        row = int(self.config.account_row or 0)
        if row <= 0:
            return pool[0]
        idx = min(len(pool), max(1, row)) - 1
        return pool[idx]

    def run(self, accounts: Optional[List[AccountRecord]] = None) -> CheckinSummary:
        acc = self._pick_account(accounts)
        self.summary = CheckinSummary(
            status="Đang chạy",
            username=acc.username if acc else "(Acc đang đăng nhập)",
            updated_at=datetime.now().strftime("%H:%M:%S"),
        )
        self._active_secret = acc.password if acc else ""
        self._wheel_spun_done = False
        self._wheel_close_fails = 0
        self._emit_progress()

        self._log("Bắt đầu luồng Điểm danh (giữ nguyên đăng nhập khi xong để nối tiếp Thu hoạch).", level="ok")

        try:
            max_restarts = max(0, int(self.config.max_crash_restarts))
            crash_attempt = -1
            while True:
                crash_attempt += 1
                if crash_attempt > max_restarts:
                    break
                self._ensure_game_foreground(force_check=True)
                try:
                    self._run_flow_once(acc)
                    break
                except _AccountRestricted as exc:
                    if self._propagate_restricted:
                        raise
                    info = exc.info or {}
                    restricted_json = os.path.join(get_app_root(), "data", "restricted_accounts.json")
                    entry = mark_account_restricted(restricted_json, acc.username, info) if acc else info
                    note = str(entry.get("note") or "Bị hạn chế đăng nhập")
                    self.summary.status = "Bị hạn chế"
                    self.summary.note = note
                    self._log(
                        f"{note} -> đã đánh dấu cứng bị hạn chế, xóa dữ liệu game & tải lại!",
                        level="error",
                    )
                    wipe_and_redownload_game(self)
                    self._intro_expected = True
                    break
                except (_GameCrashed, _GameFrozen) as exc:
                    if crash_attempt >= max_restarts:
                        if isinstance(exc, _GameFrozen):
                            raise RuntimeError(
                                f"{exc} — đã tắt và mở lại game {max_restarts + 1} lần vẫn chưa vào được."
                            )
                        raise RuntimeError(f"Game bị văng ra màn hình chính quá {max_restarts + 1} lần liên tiếp.")
                    pkg = self.config.game_package or "com.vng.playtogether"
                    if isinstance(exc, _GameFrozen):
                        self._log(
                            f"{exc} (lần {crash_attempt + 1}/{max_restarts}) -> tắt hẳn app {pkg} (force-stop) và mở lại!",
                            level="warn",
                        )
                        if hasattr(self.adb, "force_stop_app"):
                            try:
                                self.adb.force_stop_app(self.serial, pkg)
                            except Exception:
                                pass
                        self._wait(2.5)
                    else:
                        self._log(
                            f"Game bị văng tại {self.state.value} (lần {crash_attempt + 1}/{max_restarts}) -> tự mở lại {pkg}",
                            level="warn",
                        )
                    if hasattr(self.adb, "launch_app"):
                        self.adb.launch_app(self.serial, pkg)
                    self._wait(6.0)
                    # Cho thêm 5s khởi động trước khi quét lại foreground để tránh nhận nhầm lúc splash
                    self._last_fg_check_ts = time.monotonic() + 5.0

            if self.summary.status == "Đang chạy":
                self.summary.status = "Xong"
                self.summary.note = self._build_summary_text()
            self._set_state(CheckinState.COMPLETED)
            self._log(f"Hoàn tất Điểm danh: {self.summary.note} (KHÔNG đăng xuất — sẵn sàng chạy Chức năng A).", level="ok")

        except _AccountRestricted:
            raise
        except _StoppedByUser:
            self.summary.status = "Đã dừng"
            self.summary.note = "Người dùng dừng thủ công"
            self._set_state(CheckinState.STOPPED)
            self._log("Đã dừng tức thì theo yêu cầu.", level="warn")
        except Exception as exc:
            safe_err = sanitize_secret(str(exc), self._active_secret)
            self.summary.status = "Lỗi"
            self.summary.note = safe_err
            self._set_state(CheckinState.COMPLETED)
            self._log(f"Lỗi tại {self.state.value}: {safe_err}", level="error")
        finally:
            self._active_secret = ""

        return self.summary

    def _build_summary_text(self) -> str:
        s = self.summary
        extra_parts = []
        if s.little_mouse_claimed > 0:
            extra_parts.append(f"CN:{s.little_mouse_claimed}")
        if s.snowfield_claimed > 0:
            extra_parts.append(f"ĐT:{s.snowfield_claimed}")
        if s.christmas_claimed > 0:
            extra_parts.append(f"GS:{s.christmas_claimed}")
        if s.fast_growth_claimed > 0:
            extra_parts.append(f"LN:{s.fast_growth_claimed}")
        extra_str = (" | " + " | ".join(extra_parts)) if extra_parts else ""
        assets_txt = vision.format_shop_assets_note(s.purple_diamonds, s.coupons)
        assets_str = f" | {assets_txt}" if assets_txt else ""
        return (
            f"Quay:{s.wheel_spun} | Thư:{s.mail_claimed} | "
            f"NV(VIP:{s.quest_instant},Nhận:{s.quest_claimed},KC:{s.quest_diamond}) | "
            f"Quà:{s.gift_claimed}{extra_str} | Vé mùa:{s.pass_claimed} | Shop:{s.shop_claimed}{assets_str}"
        )

    def _run_flow_once(self, acc: Optional[AccountRecord]) -> None:
        # 1. Vào Sảnh chính (Login nếu cần + Điều khoản acc mới + Vòng quay 1 lần + Dọn popup)
        ok, reason = self._state_ensure_in_lobby(acc)
        if not ok:
            self.summary.status = "Cần xử lý thủ công"
            self.summary.note = reason
            self._log(reason, level="warn")
            return

        # 2. Hộp thư (Nhận tất cả -> Mở tất cả -> OK)
        if self.config.enable_mail:
            self._state_claim_mail()

        # 3. Nhiệm vụ hàng ngày (VIP Hoàn thành ngay -> Nhận thưởng -> Kim cương tím)
        if self.config.enable_daily_quests:
            self._state_daily_quests()

        # 4. Quà tặng hôm nay (Nhận xanh + tím có dấu +, bỏ qua QC)
        if self.config.enable_today_gift:
            self._state_today_gift()

        # 4b. Sự kiện bổ sung (kiểm tra HẾT tất cả sự kiện đang bật, TUYỆT ĐỐI không thoát sớm khi 1 sự kiện không tồn tại!):
        #     Thứ tự tự nhiên từ trên xuống trên thanh Sự kiện:
        #     1. Chuột nhỏ xin chào (Làng hộp nhạc)
        #     2. Bảng điểm danh Đồng tuyết
        #     3. Lịch Quà Tặng Giáng Sinh
        #     4. Bảng điểm danh Lớn nhanh như thổi
        #     Giữ nguyên bảng Sự kiện mở sẵn cho tới khi kiểm tra xong mục cuối cùng rồi mới về Sảnh!
        enabled_events: List[str] = []
        if self.config.enable_little_mouse_event:
            enabled_events.append("little_mouse")
        if self.config.enable_snowfield_event:
            enabled_events.append("snowfield")
        if self.config.enable_christmas_event:
            enabled_events.append("christmas")
        if self.config.enable_fast_growth_event:
            enabled_events.append("fast_growth")

        event_panel_open = False
        if enabled_events:
            if not self._has_tpl("icon_event"):
                self._log("Bỏ qua các sự kiện bổ sung vì chưa cắt mẫu icon_event.png", level="warn")
            elif not self._open_event_panel_if_needed(False, "Bảng Sự kiện"):
                self._log("Không thấy icon 'Sự kiện' trên Sảnh -> bỏ qua các sự kiện bổ sung", level="warn")
            else:
                event_panel_open = True
                for idx, ev_name in enumerate(enabled_events):
                    keep_open = idx < (len(enabled_events) - 1)
                    if ev_name == "little_mouse":
                        event_panel_open = self._state_little_mouse_event(
                            panel_already_open=event_panel_open,
                            keep_panel_open=keep_open,
                        )
                    elif ev_name == "snowfield":
                        event_panel_open = self._state_snowfield_event(
                            panel_already_open=event_panel_open,
                            keep_panel_open=keep_open,
                        )
                    elif ev_name == "christmas":
                        event_panel_open = self._state_christmas_event(
                            panel_already_open=event_panel_open,
                            keep_panel_open=keep_open,
                        )
                    elif ev_name == "fast_growth":
                        event_panel_open = self._state_fast_growth_event(
                            panel_already_open=event_panel_open,
                            keep_panel_open=keep_open,
                        )
        if event_panel_open:
            self._return_to_lobby()

        # 5. Vé theo mùa (Play Pass — quét trái/phải nhận ô lấp lánh hàng dưới)
        if self.config.enable_play_pass:
            self._state_play_pass()

        # 6. Cửa hàng (kéo chậm nhận hết '+ Nhận phần thưởng')
        if self.config.enable_shop:
            self._state_shop_free_rewards()

    # ------------------------------------------------------------------
    # State 1: ENSURE_IN_LOBBY (Login nếu ở ngoài + Điều khoản + Vòng quay 1 lần + Popup)
    # ------------------------------------------------------------------
    def _do_zing_login(self, acc: AccountRecord) -> Tuple[bool, str]:
        """Nhập form ZingID an toàn (tương tự Chức năng A: neo theo ô password, quét lại nút submit)."""
        deadline = time.monotonic() + 20.0
        user_m = pass_m = submit_m = None
        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            user_m = self._find(frame, "zing_user_field")
            pass_m = self._find(frame, "zing_pass_field")
            submit_m = self._find(frame, "btn_zing_submit")
            if pass_m or user_m or submit_m:
                break
            self._wait(self.config.poll_interval_sec)

        if not (pass_m or user_m or submit_m):
            return False, "Không thấy form đăng nhập ZingID"

        if user_m:
            ux, uy = user_m.x, user_m.y
        elif pass_m:
            ux = pass_m.x
            uy = max(20, pass_m.y - max(44, int(self.config.screen_height * 0.092)))
        else:
            ux = submit_m.x
            uy = max(20, submit_m.y - max(96, int(self.config.screen_height * 0.20)))

        self._tap(ux, uy)
        self._wait(0.35)
        self.adb.clear_text_field(self.serial, max_chars=40)
        self._wait(0.2)
        self.adb.input_text(self.serial, acc.username)
        self._log(f"Đã nhập tài khoản '{acc.username}'", level="info")
        self._wait(0.4)

        if pass_m:
            px, py = pass_m.x, pass_m.y
        else:
            px, py = ux, min(self.config.screen_height - 20, uy + max(44, int(self.config.screen_height * 0.092)))

        self._tap(px, py)
        self._wait(0.35)
        self.adb.clear_text_field(self.serial, max_chars=40)
        self._wait(0.2)
        self.adb.input_text(self.serial, acc.password)
        self._log("Đã nhập mật khẩu (đã ẩn)", level="info")
        self._wait(0.45)

        after_frame = self._capture_bgr()
        submit_after = self._find(after_frame, "btn_zing_submit") or submit_m
        if submit_after:
            self._tap(submit_after.x, submit_after.y)
        else:
            sx, sy = px, min(self.config.screen_height - 20, py + max(52, int(self.config.screen_height * 0.108)))
            self._tap(sx, sy)
        self._log("Đã gửi lệnh đăng nhập ZingID -> chờ vào game (không gửi ESC khi đang loading)", level="info")

        verify_deadline = time.monotonic() + self.config.zing_submit_verify_sec
        while time.monotonic() < verify_deadline:
            self._wait(self.config.poll_interval_sec)
            frame = self._capture_bgr()
            if self._find(frame, "captcha_prompt"):
                return False, "Phát hiện CAPTCHA / xác minh — dừng để xử lý thủ công"
            if vision.is_login_restricted_dialog(frame):
                raise _AccountRestricted("Đăng nhập bị hạn chế", info=vision.extract_login_restricted_info(frame))
            still_form = bool(
                self._find(frame, "zing_pass_field")
                or self._find(frame, "zing_user_field")
                or self._find(frame, "btn_zing_submit")
            )
            if not still_form:
                return True, ""

        return False, "Form ZingID không chuyển sau khi đăng nhập (sai mật khẩu hoặc CAPTCHA)"

    def _handle_daily_wheel_once(self, go_match: vision.MatchResult) -> None:
        """
        Quay vòng quay đầu ngày ĐÚNG 1 LẦN -> xác nhận vòng quay thật sự xoay -> bấm OK -> bấm Back/ESC đóng.
        Chống trường hợp cú tap đầu bị nuốt khi bảng vòng quay vừa mở (chưa hết animation).
        """
        wheel_thr = max(0.72, self.config.match_threshold - 0.06)
        # Chờ nhẹ để bảng vòng quay ổn định xong hiệu ứng zoom-in rồi mới bấm GO!
        self._wait(0.8)

        spun_confirmed = False
        got_ok_reward = False
        target = go_match

        for tap_try in range(1, 4):
            before = self._capture_bgr()
            fresh_go = self._find(before, "btn_wheel_go", threshold=wheel_thr)
            if fresh_go:
                target = fresh_go
            elif self._find(before, "btn_ok_blue"):
                got_ok_reward = True
                spun_confirmed = True
                break

            h, w = before.shape[:2]
            wheel_roi_before = before[int(h * 0.22) : int(h * 0.88), int(w * 0.25) : int(w * 0.75)]

            self._tap(target.x, target.y)
            self._log(
                f"Bấm 'GO!' quay vòng quay đầu ngày ({target.x}, {target.y})"
                + (f" [thử lần {tap_try}]" if tap_try > 1 else " — chỉ quay 1 lần"),
                level="ok",
            )

            # Kiểm chứng trong 1.8s xem vòng quay có thật sự bắt đầu xoay / đổi trạng thái không
            verify_deadline = time.monotonic() + 1.8
            while time.monotonic() < verify_deadline:
                self._wait(0.45)
                curr = self._capture_bgr()
                if self._find(curr, "btn_ok_blue"):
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
            self._log(f"Tap 'GO!' lần {tap_try} chưa thấy vòng quay xoay -> bấm lại!", level="warn")

        # Chờ vòng quay dừng và hiện nút OK xanh để nhận thưởng
        if spun_confirmed:
            spin_deadline = time.monotonic() + max(5.0, float(self.config.wheel_spin_wait_sec))
            while time.monotonic() < spin_deadline:
                frame = self._capture_bgr()
                m_ok = self._find(frame, "btn_ok_blue")
                if m_ok:
                    self._tap(m_ok.x, m_ok.y)
                    got_ok_reward = True
                    self._log(f"Nhận thưởng vòng quay -> bấm OK ({m_ok.x}, {m_ok.y})", level="ok")
                    self._wait(1.2)
                    break
                self._wait(self.config.poll_interval_sec)

        if spun_confirmed or got_ok_reward:
            self._wheel_spun_done = True
            self._wheel_close_fails = 0
            self.summary.wheel_spun = 1
            self._emit_progress()
            # Nhấn ESC / Back để đóng bảng vòng quay (không quay lần 2 quảng cáo)
            self._back()
            self._log("Gửi phím Back/ESC đóng bảng vòng quay đầu ngày", level="info")
            self._wait(1.2)
        else:
            self._log("Chưa xác nhận được vòng quay đã xoay -> sẽ thử lại ở nhịp kế tiếp", level="warn")

    def _state_ensure_in_lobby(self, acc: Optional[AccountRecord]) -> Tuple[bool, str]:
        self._set_state(CheckinState.ENSURE_IN_LOBBY)
        base_timeout = max(0.05, float(self.config.lobby_timeout_sec))
        start_ts = time.monotonic()
        deadline = start_ts + base_timeout
        hard_deadline = start_ts + max(base_timeout * 1.5, base_timeout + 30.0)

        def _extend_deadline(extra_sec: float = 90.0) -> None:
            nonlocal deadline
            deadline = min(hard_deadline, max(deadline, time.monotonic() + extra_sec))

        # Cờ chỉ bật khi ĐÃ THẤY popup trong Sảnh (btn_close_x hoặc vòng quay), TUYỆT ĐỐI không bật khi đang loading
        # hay vừa bấm Đồng ý điều khoản / vừa mở lại game sau crash!
        saw_lobby_popup = False
        last_back_ts = 0.0
        dimmed_phone_since: Optional[float] = None
        static_popup_since: Optional[float] = None
        clear_phone_since: Optional[float] = None
        clear_phone_hits = 0
        prev_frame: Optional[np.ndarray] = None
        post_login_grace_until: float = time.monotonic() + 4.0
        dimmed_wait_sec = 3.0
        static_wait_sec = 4.0
        # Sau khi vừa load vào Sảnh, Play Together hiện Sảnh sáng rõ 1-3s rồi MỚI đẩy Vòng quay / Popup lên!
        # Vì vậy phải xác nhận icon Điện thoại sáng rõ ổn định liên tục >= 4.0s (và >= 3 khung hình)
        # trước khi coi là đã sạch vòng quay & popup.
        lobby_settle_sec = max(0.0, float(self.config.lobby_settle_sec))
        wheel_thr = max(0.72, self.config.match_threshold - 0.06)

        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            paused_extra = self._consume_paused_sec()
            if paused_extra > 0:
                deadline += paused_extra
                hard_deadline += paused_extra
                start_ts += paused_extra
            now = time.monotonic()
            frame_diff = vision.compute_frame_diff(prev_frame, frame) if prev_frame is not None else 99.0
            prev_frame = frame

            if self._find(frame, "captcha_prompt"):
                return False, "Phát hiện CAPTCHA / xác minh — dừng để xử lý thủ công"

            # Acc bị hạn chế -> kiểm tra TRƯỚC mọi nhánh bấm OK để không bấm bỏ qua hộp thoại!
            if dismiss_notification_permission(self, frame):
                continue
            if vision.is_login_restricted_dialog(frame):
                raise _AccountRestricted("Đăng nhập bị hạn chế", info=vision.extract_login_restricted_info(frame))

            # Hội thoại cắt cảnh NPC (sự kiện Ellin mới / cắt cảnh lần đầu):
            # Luôn bấm qua khung thoại NPC màu kem có ngôi sao cam bất kể _intro_expected!
            if vision.has_npc_dialogue_box(frame):
                fh, fw = frame.shape[:2]
                self._tap(int(fw * 0.55), int(fh * 0.85))
                self._log("Phát hiện hộp thoại sự kiện/NPC -> bấm khung thoại để qua câu", level="info")
                self._wait(0.55)
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                _extend_deadline(90.0)
                continue

            # Cắt cảnh lần đầu sau khi xóa data & tải lại -> bấm theo bàn tay chỉ dẫn
            if self._intro_expected and advance_intro_cutscene(self, frame):
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                _extend_deadline(90.0)
                continue

            # 1. Kiểm tra nếu đang ở màn hình Login -> đăng nhập tự động nếu có CSV
            if self._find(frame, "zing_pass_field") or self._find(frame, "zing_user_field") or self._find(frame, "btn_zing_submit"):
                if not acc:
                    return False, "Đang ở form ZingID nhưng data/accounts.csv trống"
                ok, reason = self._do_zing_login(acc)
                if not ok:
                    return False, reason
                # Sau khi submit login xong -> TUYỆT ĐỐI không bấm ESC trong lúc đang loading vào sảnh
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                prev_frame = None
                post_login_grace_until = time.monotonic() + 5.0
                _extend_deadline(120.0)
                continue

            m_zing = self._find(frame, "btn_zing")
            if m_zing:
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                self._tap(m_zing.x, m_zing.y)
                self._log("Tap nút ZingID 'Z'", level="info")
                _extend_deadline(120.0)
                self._wait(0.8)
                continue

            m_login = self._find(frame, "btn_login_account")
            if m_login:
                if not acc:
                    return False, "Đang ở màn Login nhưng data/accounts.csv trống"
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                self._tap(m_login.x, m_login.y)
                self._log("Tap 'Đăng nhập tài khoản'", level="info")
                _extend_deadline(120.0)
                self._wait(0.8)
                continue

            # 2. Acc mới: Điều khoản dịch vụ -> bấm 'Đồng ý tất cả'
            # LƯU Ý: Sau khi bấm Đồng ý, game còn loading lâu mới vào Sảnh -> KHÔNG bật saw_lobby_popup!
            m_agree = self._find(frame, "btn_agree_all")
            if m_agree:
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                self._tap(m_agree.x, m_agree.y)
                self._log(f"Acc mới: bấm 'Đồng ý tất cả' điều khoản ({m_agree.x}, {m_agree.y}) -> chờ game load vào Sảnh", level="ok")
                post_login_grace_until = time.monotonic() + 5.0
                _extend_deadline(120.0)
                self._wait(1.5)
                continue

            # 3. Vòng quay đầu ngày -> LUÔN ưu tiên kiểm tra TRƯỚC nhánh phone_dimmed để không bấm ESC nhầm!
            m_wheel = self._find(frame, "btn_wheel_go", threshold=wheel_thr)
            if m_wheel:
                saw_lobby_popup = True
                dimmed_phone_since = None
                static_popup_since = None
                clear_phone_since = None
                clear_phone_hits = 0
                if self.config.enable_wheel and not self._wheel_spun_done:
                    self._handle_daily_wheel_once(m_wheel)
                else:
                    self._wheel_close_fails += 1
                    if self.config.enable_wheel and self._wheel_close_fails >= 3:
                        self._log("Vòng quay không đóng được bằng ESC (khả năng chưa quay xong) -> bấm GO! lại", level="warn")
                        self._wheel_spun_done = False
                        self._wheel_close_fails = 0
                        continue
                    self._log("Vòng quay đã quay 1 lần -> gửi Back/ESC đóng lại", level="info")
                    self._back()
                    self._wait(1.2)
                last_back_ts = time.monotonic()
                _extend_deadline(90.0)
                continue

            # 4. Đã vào Sảnh chính (icon Điện thoại sáng rõ không bị popup che)
            # Chờ ổn định liên tục 4.0s (và >= 3 nhịp quét) để bắt trọn Vòng quay / Popup trồi lên trễ!
            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if m_phone and not phone_dimmed:
                dimmed_phone_since = None
                static_popup_since = None
                clear_phone_hits += 1
                if clear_phone_since is None:
                    clear_phone_since = now
                    deadline = max(deadline, now + lobby_settle_sec + 3.0)
                    self._log(
                        f"Thấy Sảnh chính sáng rõ -> chờ ổn định {lobby_settle_sec:.0f}s xem có Vòng quay / Popup bật lên không...",
                        level="info",
                    )
                    self._wait(self.config.poll_interval_sec)
                    continue
                if clear_phone_hits >= 3 and (now - clear_phone_since) >= lobby_settle_sec:
                    self._log("Sảnh chính đã ổn định sạch popup -> bắt đầu các bước Điểm danh", level="ok")
                    self._intro_expected = False
                    return True, ""
                self._wait(self.config.poll_interval_sec)
                continue
            else:
                clear_phone_since = None
                clear_phone_hits = 0

            # 5. Đóng popup sự kiện / điểm danh bằng nút X (nếu bấm X không đóng được -> tự chuyển ESC/Back ngay!)
            m_close = self._find(frame, "btn_close_x")
            if m_close:
                saw_lobby_popup = True
                dimmed_phone_since = None
                static_popup_since = None
                self._tap(m_close.x, m_close.y)
                self._log(f"Đóng popup bằng nút X ({m_close.x}, {m_close.y})", level="info")
                self._wait(0.9)
                after_x = self._capture_bgr()
                if vision.compute_frame_diff(frame, after_x) < 2.5:
                    self._log(f"Popup không đóng khi bấm X ({m_close.x}, {m_close.y}) -> tự chuyển gửi ESC/Back!", level="warn")
                    self._back()
                    self._wait(0.9)
                last_back_ts = time.monotonic()
                _extend_deadline(90.0)
                continue

            # 6. Popup có nút OK (CHỈ bấm khi KHÔNG phải hộp thoại thoát game: không có icon_phone bị mờ
            #    và nút OK nằm chính giữa màn hình — tuyệt đối không bấm OK của hộp thoại 'Hủy | OK' thoát game!)
            h_f, w_f = frame.shape[:2]
            m_ok = self._find(frame, "btn_ok_blue")
            if m_ok and not phone_dimmed and (w_f * 0.38 <= m_ok.x <= w_f * 0.62):
                dimmed_phone_since = None
                static_popup_since = None
                self._tap(m_ok.x, m_ok.y)
                self._log(f"Đóng thông báo / bảng thưởng bằng nút OK ({m_ok.x}, {m_ok.y})", level="info")
                last_back_ts = time.monotonic()
                _extend_deadline(90.0)
                self._wait(0.8)
                continue

            # 7. Nếu thấy icon Điện thoại bị phủ tối: CHỜ ỔN ĐỊNH 3.0s trước khi gửi Back!
            # Chỉ nhánh này CHẮC CHẮN 100% game đã load xong vào Sảnh (vì đã thấy icon Điện thoại).
            if m_phone and phone_dimmed:
                static_popup_since = None
                if now < post_login_grace_until:
                    self._wait(self.config.poll_interval_sec)
                    continue
                if dimmed_phone_since is None:
                    dimmed_phone_since = now
                    self._log(
                        "Thấy màn phủ tối đè lên Sảnh -> chờ ổn định 3.0s kiểm tra Vòng quay/Popup (chưa bấm ESC vội)",
                        level="info",
                    )
                    self._wait(self.config.poll_interval_sec)
                    continue
                if (now - dimmed_phone_since) >= dimmed_wait_sec:
                    saw_lobby_popup = True
                    dimmed_phone_since = None
                    self._log("Popup phủ tối không có nút GO/X sau 3.0s -> gửi 1 lần Back/ESC để đóng", level="info")
                    self._back()
                    last_back_ts = now
                    _extend_deadline(90.0)
                    self._wait(1.3)
                    continue
                self._wait(self.config.poll_interval_sec)
                continue
            else:
                dimmed_phone_since = None

            # 8. Chỉ gửi Back cho popup toàn màn hình không có nút X khi:
            #    - Đã từng thấy popup trong Sảnh (saw_lobby_popup == True)
            #    - Đã qua thời gian chờ sau login/mở lại game
            #    - VÀ màn hình ĐỨNG YÊN TĨNH (frame_diff < 1.5 liên tục >= 4.0s — tuyệt đối KHÔNG bấm ESC lúc đang loading!)
            if saw_lobby_popup and now >= post_login_grace_until:
                if frame_diff < 1.5:
                    if static_popup_since is None:
                        static_popup_since = now
                    elif (now - static_popup_since) >= static_wait_sec and (now - last_back_ts) >= static_wait_sec:
                        self._log("Phát hiện popup tĩnh trong Sảnh không có nút X -> gửi 1 lần Back/ESC", level="info")
                        self._back()
                        last_back_ts = now
                        static_popup_since = None
                else:
                    # Màn hình đang chuyển động / loading -> reset bộ đếm, KHÔNG bấm ESC!
                    static_popup_since = None

            self._wait(self.config.poll_interval_sec)

        elapsed = int(time.monotonic() - start_ts)
        # Chờ quá ngưỡng (mặc định 180s = 3 phút) mà chưa vào được Sảnh -> nghi game bị treo -> tắt hẳn app và mở lại!
        raise _GameFrozen(f"Chờ quá {elapsed}s chưa vào được Sảnh chính (nghi game bị treo)")

    # ------------------------------------------------------------------
    # State 2: CLAIM_MAIL (Điện thoại -> Hộp thư -> Nhận tất cả -> Mở tất cả -> OK)
    # ------------------------------------------------------------------
    def _state_claim_mail(self) -> None:
        self._set_state(CheckinState.CLAIM_MAIL)
        if not self._has_tpl("icon_mail"):
            self._log("Bỏ qua Hộp thư vì chưa cắt ảnh mẫu icon_mail.png", level="warn")
            return

        m_phone = self._find_clear_lobby_icon("icon_phone", timeout_sec=5.0)
        if not m_phone:
            self._log("Không thấy icon Điện thoại sáng rõ để mở Hộp thư -> bỏ qua bước Thư", level="warn")
            return

        self._tap(m_phone.x, m_phone.y)
        self._wait(0.8)

        m_mail = self._wait_for_template("icon_mail", timeout_sec=5.0)
        if not m_mail:
            self._log("Không thấy icon Hộp thư trong Điện thoại -> quay lại Sảnh", level="warn")
            self._return_to_lobby()
            return

        self._tap(m_mail.x, m_mail.y)
        self._log(f"Mở Hộp thư ({m_mail.x}, {m_mail.y})", level="info")
        self._wait(0.75)

        m_claim_all = self._wait_for_template("btn_mail_claim_all", timeout_sec=3.0)
        if m_claim_all:
            before_mail = self._capture_bgr()
            self._tap(m_claim_all.x, m_claim_all.y)
            self.summary.mail_claimed += 1
            self._emit_progress()
            self._log(f"Bấm 'Nhận tất cả' trong Hộp thư ({m_claim_all.x}, {m_claim_all.y})", level="ok")
            self._wait(0.55)
            # Xử lý hộp quà: Mở tất cả -> OK -> thẻ phần thưởng (nếu có)
            self._dismiss_rewards_loop(
                max_sec=8.0,
                allow_open_all=True,
                return_if_seen=("btn_close_x", "btn_mail_claim_all"),
                before_frame=before_mail,
            )
        else:
            self._log("Hộp thư không có nút 'Nhận tất cả' (hoặc không có thư mới)", level="info")

        self._return_to_lobby()

    # ------------------------------------------------------------------
    # State 3: DAILY_QUESTS (VIP Hoàn thành ngay -> Nhận thưởng -> Kim cương tím 3 KC)
    # ------------------------------------------------------------------
    def _state_daily_quests(self) -> None:
        self._set_state(CheckinState.DAILY_QUESTS)
        if not self._has_tpl("icon_daily_quest"):
            self._log("Bỏ qua Nhiệm vụ hàng ngày vì chưa cắt mẫu icon_daily_quest.png", level="warn")
            return

        m_icon = self._find_clear_lobby_icon("icon_daily_quest", timeout_sec=4.0)
        if not m_icon:
            self._log("Không thấy icon 'Nhiệm vụ hàng ngày' trên Sảnh -> bỏ qua", level="warn")
            return

        self._tap(m_icon.x, m_icon.y)
        self._log(f"Mở 'Nhiệm vụ hàng ngày' ({m_icon.x}, {m_icon.y})", level="info")
        self._wait(0.75)

        w, h = self.config.screen_width, self.config.screen_height
        max_scrolls = max(1, int(self.config.quest_max_scrolls))
        ok_thr = max(0.72, self.config.match_threshold - 0.06)
        claim_thr = max(0.72, self.config.match_threshold - 0.06)
        reenter_budget = [2]

        def _scroll_quests_to_top(swipes: int) -> None:
            for _ in range(max(1, swipes)):
                before_up = self._capture_bgr()
                self._swipe(w // 2, int(h * 0.28), w // 2, int(h * 0.84), duration_ms=360)
                self._wait(0.3)
                after_up = self._capture_bgr()
                if vision.compute_frame_diff(before_up, after_up) < 1.5:
                    break

        def _find_quest_claims(frame: np.ndarray) -> List[vision.MatchResult]:
            # Quét cả mẫu gốc lẫn bản gọt nhẹ viền (tránh sót nút sát mép danh sách) + lọc màu xanh sáng
            raw = self._find_all_trimmed(
                frame,
                "btn_claim_blue",
                threshold=claim_thr,
                trim_top=2,
                trim_bottom=2,
                trim_side=2,
            )
            if not raw:
                raw = self._find_all(frame, "btn_claim_blue", threshold=claim_thr)
            filtered = [
                m
                for m in raw
                if self._is_colorful_match(frame, m, "btn_claim_blue")
                and not vision.has_ad_clapperboard_icon(frame, m)
            ]
            filtered.sort(key=lambda m: (m.y, m.x))
            return filtered

        def _claim_visible_quests_loop(max_claims: int = 25) -> int:
            claimed_here = 0
            empty_scans = 0
            for _ in range(max_claims):
                frame = self._capture_bgr()

                if self._reenter_panel_if_in_lobby(frame, "icon_daily_quest", "Nhiệm vụ hàng ngày", reenter_budget):
                    empty_scans = 0
                    continue

                # Nếu vẫn còn bảng thưởng / nút OK / Mở tất cả đang che danh sách -> đóng trước!
                m_open = self._find(frame, "btn_mail_open_all", threshold=ok_thr)
                if m_open:
                    self._tap(m_open.x, m_open.y)
                    self._wait(0.45)
                    empty_scans = 0
                    continue

                m_ok = self._find(frame, "btn_ok_blue", threshold=ok_thr)
                if m_ok:
                    self._tap(m_ok.x, m_ok.y)
                    self._wait(0.4)
                    empty_scans = 0
                    continue

                claims = _find_quest_claims(frame)
                if not claims:
                    empty_scans += 1
                    # Nếu nút X của bảng Nhiệm vụ đang bị phủ tối / không thấy -> có thể còn thẻ quà đang mở!
                    m_x = self._find(frame, "btn_close_x")
                    panel_clear = bool(
                        m_x and self._template_brightness_ratio(frame, m_x, "btn_close_x") >= 0.78
                    )
                    if not panel_clear and empty_scans <= 2:
                        self._dismiss_rewards_loop(
                            max_sec=2.2,
                            allow_open_all=True,
                            allow_popup_claim=True,
                            return_if_seen=("btn_close_x",),
                        )
                        self._wait(0.3)
                        continue
                    # Chỉ chờ thêm 1 nhịp refresh khi VỪA nhận món ở trang này (để hiệu ứng thu gọn danh sách chạy xong)
                    if claimed_here > 0 and empty_scans < 2:
                        self._wait(0.38)
                        continue
                    break

                empty_scans = 0
                target = claims[0]
                self._tap(target.x, target.y)
                self.summary.quest_claimed += 1
                claimed_here += 1
                self._emit_progress()
                self._log(
                    f"Nhận thưởng nhiệm vụ #{self.summary.quest_claimed} ({target.x}, {target.y})",
                    level="ok",
                )
                self._wait(0.32)
                self._dismiss_rewards_loop(
                    max_sec=3.0,
                    allow_open_all=True,
                    allow_popup_claim=True,
                    return_if_seen=("btn_close_x",),
                    before_frame=frame,
                )
                self._wait(0.12)
            return claimed_here

        # Bước 3a: Nếu có gói VIP -> bấm hết '+ Hoàn thành ngay' và kéo xuống quét gọn
        scrolled_down_vip = 0
        if self._has_tpl("btn_quest_instant"):
            next_vip_frame: Optional[np.ndarray] = None
            for step in range(max_scrolls + 1):
                empty_vip = 0
                tapped_vip_here = 0
                for _ in range(15):
                    frame = next_vip_frame if next_vip_frame is not None else self._capture_bgr()
                    next_vip_frame = None
                    m_ok = self._find(frame, "btn_ok_blue", threshold=ok_thr)
                    if m_ok:
                        self._tap(m_ok.x, m_ok.y)
                        self._wait(0.22)
                        empty_vip = 0
                        continue
                    instants = self._find_all(frame, "btn_quest_instant", threshold=claim_thr)
                    if not instants:
                        empty_vip += 1
                        if tapped_vip_here > 0 and empty_vip < 2:
                            self._wait(0.25)
                            continue
                        break
                    empty_vip = 0
                    tapped_vip_here += 1
                    target = instants[0]
                    self._tap(target.x, target.y)
                    self.summary.quest_instant += 1
                    self._emit_progress()
                    self._log(
                        f"VIP: bấm '+ Hoàn thành ngay' #{self.summary.quest_instant} ({target.x}, {target.y})",
                        level="ok",
                    )
                    self._wait(0.26)
                    f_after = self._capture_bgr()
                    m_ok = self._find(f_after, "btn_ok_blue", threshold=ok_thr)
                    if m_ok:
                        self._tap(m_ok.x, m_ok.y)
                        self._wait(0.22)
                    else:
                        next_vip_frame = f_after

                if step < max_scrolls:
                    before = next_vip_frame if next_vip_frame is not None else self._capture_bgr()
                    next_vip_frame = None
                    self._swipe(w // 2, int(h * 0.80), w // 2, int(h * 0.26), duration_ms=320)
                    self._wait(0.28)
                    after = self._capture_bgr()
                    if vision.compute_frame_diff(before, after) < 1.5:
                        break
                    next_vip_frame = after
                    scrolled_down_vip += 1

            # Kéo gọn về đầu danh sách (đúng số nhịp đã kéo xuống)
            if scrolled_down_vip > 0:
                _scroll_quests_to_top(max(1, scrolled_down_vip))

        # Bước 3b: Nhận thưởng tất cả các nhiệm vụ đã hoàn thành ('Nhận' xanh dương)
        if self._has_tpl("btn_claim_blue"):
            scrolled_down_claim = 0
            claimed_after_scroll = 0
            for step in range(max_scrolls + 1):
                c_here = _claim_visible_quests_loop(max_claims=25)
                if step > 0:
                    claimed_after_scroll += c_here

                if step < max_scrolls:
                    before = self._capture_bgr()
                    self._swipe(w // 2, int(h * 0.80), w // 2, int(h * 0.26), duration_ms=360)
                    self._wait(0.38)
                    after = self._capture_bgr()
                    if vision.compute_frame_diff(before, after) < 1.5:
                        # Kiểm tra xem có phải chưa chạm đáy mà bị popup che không
                        m_x = self._find(after, "btn_close_x")
                        panel_clear = bool(
                            m_x and self._template_brightness_ratio(after, m_x, "btn_close_x") >= 0.78
                        )
                        if not panel_clear:
                            self._dismiss_rewards_loop(
                                max_sec=2.5,
                                allow_open_all=True,
                                allow_popup_claim=True,
                                return_if_seen=("btn_close_x",),
                            )
                            continue
                        break
                    scrolled_down_claim += 1

            # Chỉ kéo ngược lên đầu quét chốt khi ở phía dưới CÓ nhận thêm nhiệm vụ (tránh kéo lên thừa khi đã sạch!)
            if scrolled_down_claim > 0 and claimed_after_scroll > 0:
                _scroll_quests_to_top(max(1, scrolled_down_claim))
                _claim_visible_quests_loop(max_claims=15)

        # Bước 3c: Nhận ô Kim cương tím (3 KC) ở góc trên phải khi đã đủ mốc (thử 2 nhịp chờ thanh điểm chạy xong)
        if self._has_tpl("btn_quest_diamond"):
            dia_thr = max(0.70, self.config.match_threshold - 0.08)
            m_dia = None
            before_dia = None
            for dia_try in range(2):
                frame = self._capture_bgr()
                cand = self._find(frame, "btn_quest_diamond", threshold=dia_thr)
                if cand and self._is_colorful_match(frame, cand, "btn_quest_diamond"):
                    m_dia = cand
                    before_dia = frame
                    break
                if dia_try == 0:
                    self._wait(0.45)

            if m_dia and before_dia is not None:
                self._tap(m_dia.x, m_dia.y)
                self._log(f"Bấm nhận thưởng Kim cương tím 3 KC ({m_dia.x}, {m_dia.y})", level="ok")
                self._wait(0.55)
                after_dia = self._capture_bgr()
                if (
                    vision.compute_frame_diff(before_dia, after_dia) >= 2.0
                    or self._find(after_dia, "btn_ok_blue", threshold=ok_thr)
                ):
                    self.summary.quest_diamond = 1
                    self._emit_progress()
                self._dismiss_rewards_loop(
                    max_sec=4.0,
                    allow_open_all=True,
                    allow_popup_claim=True,
                    return_if_seen=("btn_close_x",),
                    before_frame=before_dia,
                )
            else:
                self._log("Chưa đủ điểm hoặc không thấy ô Kim cương tím 3 KC sẵn nhận", level="info")

        self._return_to_lobby()

    # ------------------------------------------------------------------
    # State 4: TODAY_GIFT (Quà tặng hôm nay — CHỈ nhận nút xanh 'Nhận' & tím '+ Nhận', bỏ qua QC)
    # ------------------------------------------------------------------
    def _state_today_gift(self) -> None:
        self._set_state(CheckinState.TODAY_GIFT)
        if not self._has_tpl("icon_today_gift"):
            self._log("Bỏ qua Quà tặng hôm nay vì chưa cắt mẫu icon_today_gift.png", level="warn")
            return

        m_icon = self._find_clear_lobby_icon("icon_today_gift", timeout_sec=4.0)
        if not m_icon:
            self._log("Không thấy icon 'Quà tặng hôm nay' trên Sảnh -> bỏ qua", level="warn")
            return

        self._tap(m_icon.x, m_icon.y)
        self._log(f"Mở 'Quà tặng hôm nay' ({m_icon.x}, {m_icon.y})", level="info")
        self._wait(0.75)

        w, h = self.config.screen_width, self.config.screen_height
        max_scrolls = max(1, int(self.config.gift_max_scrolls))
        plus_thr = max(0.68, self.config.match_threshold - 0.10)
        reenter_budget = [2]

        if self.config.enable_today_gift:
            next_gift_frame: Optional[np.ndarray] = None
            for step in range(max_scrolls + 1):
                # QUAN TRỌNG: Bấm nhận phần quà FREE mốc 1 (nút xanh dương 'Nhận') TRƯỚC,
                # bắt buộc click OK hoặc tap màn hình để thoát bảng thưởng, rồi nhận hết các phần quà VIP '+ Nhận'!
                empty_scans = 0
                for _ in range(16):
                    frame = next_gift_frame if next_gift_frame is not None else self._capture_bgr()
                    next_gift_frame = None
                    if self._reenter_panel_if_in_lobby(frame, "icon_today_gift", "Quà tặng hôm nay", reenter_budget):
                        empty_scans = 0
                        continue
                    target = None
                    target_kind = ""

                    # Nếu đang kẹt nút OK / Mở tất cả / thẻ BASIC từ phần thưởng trước -> bấm đóng trước khi quét tiếp
                    m_open_pre = self._find(frame, "btn_mail_open_all", threshold=plus_thr)
                    if m_open_pre:
                        self._tap(m_open_pre.x, m_open_pre.y)
                        self._wait(0.45)
                        continue
                    m_ok_pre = self._find(frame, "btn_ok_blue", threshold=plus_thr)
                    if m_ok_pre:
                        self._tap(m_ok_pre.x, m_ok_pre.y)
                        self._wait(0.35)
                        continue
                    if vision.is_basic_reward_card_screen(frame):
                        self._dismiss_rewards_loop(
                            max_sec=8.0,
                            allow_open_all=True,
                            return_if_seen=("btn_close_x",),
                            require_dismiss_action=True,
                        )
                        continue

                    # Ưu tiên 1: Nút xanh dương 'Nhận' (quà Free mốc 1)
                    free_hsv = vision.find_today_gift_free_buttons(frame)
                    if free_hsv:
                        target = free_hsv[0]
                        target_kind = "Nhận (Quà Free)"

                    if target is None and self._has_tpl("btn_claim_blue"):
                        blue_list = [
                            m for m in self._find_all(frame, "btn_claim_blue")
                            if self._is_colorful_match(frame, m, "btn_claim_blue")
                            and not vision.has_ad_clapperboard_icon(frame, m)
                        ]
                        if blue_list:
                            target = blue_list[0]
                            target_kind = "Nhận (Quà Free)"

                    # Ưu tiên 2: Nút tím '+ Nhận' ĐÃ SÁNG MÀU (kết hợp cả HSV viên thuốc tím lẫn template, loại 100% nút xám & QC!)
                    if target is None:
                        vip_hsv = vision.find_today_gift_vip_buttons(frame)
                        if vip_hsv:
                            target = vip_hsv[0]
                            target_kind = "+ Nhận (VIP)"

                    if target is None and self._has_tpl("btn_gift_claim_plus"):
                        plus_list = [
                            m for m in self._find_all_trimmed(frame, "btn_gift_claim_plus", threshold=plus_thr, trim_top=2, trim_bottom=2, trim_side=2)
                            if self._is_colorful_match(frame, m, "btn_gift_claim_plus")
                        ]
                        if plus_list:
                            target = plus_list[0]
                            target_kind = "+ Nhận (VIP)"

                    if target is None:
                        # Nếu vừa mới nhận xong món trước, chờ thêm 0.55s quét lại 1 nhịp đề phòng nút VIP mốc kế tiếp đang chuyển từ xám sang tím
                        if empty_scans == 0 and self.summary.gift_claimed > 0:
                            empty_scans += 1
                            self._wait(0.55)
                            continue
                        break

                    empty_scans = 0
                    self._tap(target.x, target.y)
                    self.summary.gift_claimed += 1
                    self._emit_progress()
                    self._log(
                        f"Quà tặng hôm nay: bấm '{target_kind}' #{self.summary.gift_claimed} ({target.x}, {target.y})",
                        level="ok",
                    )
                    self._wait(0.32)
                    # Bắt buộc bấm OK hoặc tap màn hình để thoát bảng thưởng rồi mới quét tiếp nút VIP!
                    self._dismiss_rewards_loop(
                        max_sec=7.5,
                        allow_open_all=True,
                        return_if_seen=("btn_close_x",),
                        require_dismiss_action=True,
                        before_frame=frame,
                    )
                    # Chờ ngắn cho mốc VIP kế tiếp chuyển hẳn từ màu xám sang màu tím sáng
                    self._wait(0.30)

                if step < max_scrolls:
                    before = self._capture_bgr()
                    self._swipe(w // 2, int(h * 0.80), w // 2, int(h * 0.28), duration_ms=360)
                    self._wait(0.3)
                    after = self._capture_bgr()
                    if vision.compute_frame_diff(before, after) < 1.5:
                        break
                    next_gift_frame = after

        self._return_to_lobby()

    # ------------------------------------------------------------------
    # Tiện ích chung cho nhóm Sự kiện bổ sung (quét toàn bộ thanh trái, không bỏ sót)
    # ------------------------------------------------------------------
    def _find_event_card_on_frame(
        self,
        frame: np.ndarray,
        tpl_key: str,
        threshold: float,
        roi: Tuple[int, int, int, int],
        trim_bottom: int = 0,
    ) -> Optional[vision.MatchResult]:
        m = self._find(frame, tpl_key, threshold=threshold, roi=roi)
        if m is not None or trim_bottom <= 0:
            return m
        tpl = vision.load_template(self._tpl_path(tpl_key))
        if tpl is None:
            return None
        th, tw = tpl.shape[:2]
        if th <= trim_bottom + 16:
            return None
        core = tpl[: th - trim_bottom, :]
        x1, y1, x2, y2 = roi
        sub = frame[y1:y2, x1:x2]
        if sub.size == 0 or core.shape[0] > sub.shape[0] or core.shape[1] > sub.shape[1]:
            return None
        matches = vision.find_all_templates_from_array(sub, core, threshold=threshold, label=tpl_key)
        if not matches:
            return None
        best = matches[0]
        return vision.MatchResult(
            x=int(x1 + best.x),
            y=int(y1 + best.y),
            w=best.w,
            h=best.h,
            score=best.score,
            label=tpl_key,
        )

    def _open_event_panel_if_needed(self, panel_already_open: bool, event_label: str) -> bool:
        """Mở bảng Sự kiện từ Sảnh nếu chưa mở; trả về True nếu bảng đang mở sẵn sàng."""
        if panel_already_open:
            self._log(f"Đang sẵn trong bảng 'Sự kiện' -> kiểm tra mục '{event_label}'", level="info")
            return True
        m_icon = self._find_clear_lobby_icon("icon_event", timeout_sec=4.0)
        if not m_icon:
            self._log(f"Không thấy icon 'Sự kiện' trên Sảnh -> bỏ qua {event_label}", level="warn")
            return False
        self._tap(m_icon.x, m_icon.y)
        self._log(f"Mở mục 'Sự kiện' ({m_icon.x}, {m_icon.y}) để kiểm tra '{event_label}'", level="info")
        self._wait(0.95)
        w, h = self.config.screen_width, self.config.screen_height
        # Chọn chắc chắn tab 'Giới hạn' (góc trên trái thanh danh mục Sự kiện)
        self._tap(int(w * 0.08), int(h * 0.07))
        self._wait(0.55)
        return True

    def _find_event_in_sidebar(
        self,
        tpl_key: str,
        panel_label: str,
        reenter_budget: List[int],
        *,
        trim_bottom: int = 0,
        try_normal_tab: bool = True,
    ) -> Optional[vision.MatchResult]:
        """
        Quét TOÀN BỘ thanh danh mục bên trái của bảng Sự kiện theo 2 chiều (hiện tại -> kéo xuống đáy
        -> kéo ngược lên đỉnh) để đảm bảo không bao giờ bỏ sót bất kỳ sự kiện nào dù danh sách dài
        hay trước đó thanh cuộn đang nằm ở giữa/cuối.
        """
        w, h = self.config.screen_width, self.config.screen_height
        left_roi = (0, int(h * 0.10), int(w * 0.30), h)
        ev_thr = max(0.66, self.config.match_threshold - 0.12)

        def _scan_dir(down: bool, max_swipes: int) -> Optional[vision.MatchResult]:
            stale = 0
            for step in range(max_swipes + 1):
                frame = self._capture_bgr()
                if self._reenter_panel_if_in_lobby(frame, "icon_event", panel_label, reenter_budget):
                    self._tap(int(w * 0.08), int(h * 0.07))
                    self._wait(0.55)
                    stale = 0
                    continue
                m = self._find_event_card_on_frame(frame, tpl_key, ev_thr, left_roi, trim_bottom=trim_bottom)
                if m is not None:
                    return m
                if step >= max_swipes:
                    break
                before_left = frame[int(h * 0.12) : int(h * 0.92), 0 : int(w * 0.27)]
                if down:
                    self._swipe(int(w * 0.14), int(h * 0.80), int(w * 0.14), int(h * 0.28), duration_ms=460)
                else:
                    self._swipe(int(w * 0.14), int(h * 0.28), int(w * 0.14), int(h * 0.80), duration_ms=460)
                self._wait(0.42)
                after = self._capture_bgr()
                m_after = self._find_event_card_on_frame(after, tpl_key, ev_thr, left_roi, trim_bottom=trim_bottom)
                if m_after is not None:
                    return m_after
                after_left = after[int(h * 0.12) : int(h * 0.92), 0 : int(w * 0.27)]
                if vision.compute_frame_diff(before_left, after_left) < 1.5:
                    stale += 1
                    if stale >= 2:
                        break
                else:
                    stale = 0
            return None

        # 1. Quét từ vị trí hiện tại kéo xuống hết đáy tab 'Giới hạn'
        found = _scan_dir(down=True, max_swipes=10)
        if found is not None:
            return found

        # 2. Kéo ngược lên hết đỉnh tab 'Giới hạn' (đề phòng sự kiện nằm phía trên vị trí cũ)
        found = _scan_dir(down=False, max_swipes=10)
        if found is not None:
            return found

        # 3. Nếu vẫn không thấy -> kiểm tra thêm tab 'Thường có' rồi quay lại 'Giới hạn'
        if try_normal_tab:
            self._tap(int(w * 0.21), int(h * 0.07))
            self._wait(0.55)
            found = _scan_dir(down=True, max_swipes=4)
            if found is not None:
                return found
            # Trả về tab 'Giới hạn' để các sự kiện tiếp theo không bị lệch tab
            self._tap(int(w * 0.08), int(h * 0.07))
            self._wait(0.5)
        return None

    def _sample_claimable_tile(
        self,
        detector_fn: Callable[[np.ndarray], Optional[vision.MatchResult]],
        samples: int = 3,
        interval_sec: float = 0.35,
    ) -> Tuple[np.ndarray, Optional[vision.MatchResult]]:
        """
        Lấy mẫu đa khung hình (mặc định 3 nhịp) để bắt chắc chắn các ô có hiệu ứng lấp lánh / nhấp nháy,
        tránh bỏ sót nếu khung hình đầu chụp đúng pha mờ của animation.
        """
        last_frame = self._capture_bgr()
        for i in range(max(1, samples)):
            frame = last_frame if i == 0 else self._capture_bgr()
            last_frame = frame
            tile = detector_fn(frame)
            if tile is not None:
                return frame, tile
            if i < samples - 1:
                self._wait(interval_sec)
        return last_frame, None

    # ------------------------------------------------------------------
    # State 4b-0: LITTLE_MOUSE_EVENT (Sự kiện bổ sung — 'Chuột nhỏ xin chào' 7 ngày)
    # ------------------------------------------------------------------
    def _state_little_mouse_event(self, panel_already_open: bool = False, keep_panel_open: bool = False) -> bool:
        self._set_state(CheckinState.LITTLE_MOUSE_EVENT)
        if not self._has_tpl("icon_event") or not self._has_tpl("event_little_mouse"):
            self._log("Bỏ qua 'Chuột nhỏ xin chào' vì thiếu mẫu icon_event / event_little_mouse", level="warn")
            if panel_already_open and not keep_panel_open:
                self._return_to_lobby()
                return False
            return panel_already_open

        if not self._open_event_panel_if_needed(panel_already_open, "Chuột nhỏ xin chào"):
            return False

        reenter_budget = [2]
        m_ev = self._find_event_in_sidebar("event_little_mouse", "Sự kiện (Chuột nhỏ xin chào)", reenter_budget)
        if m_ev is None:
            self._log("Không thấy mục 'Chuột nhỏ xin chào' ở thanh Sự kiện -> tiếp tục kiểm tra các sự kiện khác", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(m_ev.x, m_ev.y)
        self._log(f"Mở 'Chuột nhỏ xin chào' ({m_ev.x}, {m_ev.y})", level="ok")
        self._wait(0.9)

        board_frame, tile = self._sample_claimable_tile(vision.find_little_mouse_claimable_tile, samples=3)
        if tile is None:
            self._log("Chuột nhỏ xin chào: hôm nay đã nhận rồi (không có ô mở khóa)", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(tile.x, tile.y)
        self.summary.little_mouse_claimed += 1
        self._emit_progress()
        self._log(f"Chuột nhỏ xin chào: bấm nhận quà ({tile.x}, {tile.y}) [{tile.label}]", level="ok")
        self._wait(0.65)
        self._dismiss_rewards_loop(
            max_sec=11.0,
            allow_open_all=True,
            return_if_seen=("btn_close_x",),
            require_dismiss_action=True,
            before_frame=board_frame,
        )
        if keep_panel_open:
            return True
        self._return_to_lobby()
        return False

    # ------------------------------------------------------------------
    # State 4b-1: SNOWFIELD_EVENT (Sự kiện bổ sung — icon 'Sự kiện' -> Bảng điểm danh Đồng tuyết)
    # ------------------------------------------------------------------
    def _state_snowfield_event(self, panel_already_open: bool = False, keep_panel_open: bool = False) -> bool:
        """
        Mở mục 'Sự kiện' (icon lịch xanh lá) -> tab 'Giới hạn' -> chọn 'Bảng điểm danh Đồng tuyết'
        -> bấm ô ngày đang sáng màu vàng chanh rực để điểm danh.
        Trả về True nếu đang giữ bảng Sự kiện mở sẵn cho các sự kiện phía sau.
        """
        self._set_state(CheckinState.SNOWFIELD_EVENT)
        if not self._has_tpl("icon_event") or not self._has_tpl("event_snowfield_checkin"):
            self._log("Bỏ qua Điểm danh Đồng tuyết vì thiếu mẫu icon_event / event_snowfield_checkin", level="warn")
            if panel_already_open and not keep_panel_open:
                self._return_to_lobby()
                return False
            return panel_already_open

        if not self._open_event_panel_if_needed(panel_already_open, "Bảng điểm danh Đồng tuyết"):
            return False

        reenter_budget = [2]
        m_snow = self._find_event_in_sidebar("event_snowfield_checkin", "Sự kiện (Đồng tuyết)", reenter_budget)
        if m_snow is None:
            self._log("Không thấy mục 'Bảng điểm danh Đồng tuyết' ở thanh bên trái -> tiếp tục kiểm tra các sự kiện khác", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(m_snow.x, m_snow.y)
        self._log(f"Mở 'Bảng điểm danh Đồng tuyết' ({m_snow.x}, {m_snow.y})", level="ok")
        self._wait(0.85)

        board_frame, tile = self._sample_claimable_tile(vision.find_snowfield_claimable_tile, samples=3)
        if tile is None:
            self._log("Bảng điểm danh Đồng tuyết: hôm nay đã nhận rồi (không thấy ô vàng chanh)", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(tile.x, tile.y)
        self.summary.snowfield_claimed += 1
        self._emit_progress()
        self._log(f"Bảng điểm danh Đồng tuyết: bấm nhận quà ngày hôm nay ({tile.x}, {tile.y})", level="ok")
        self._wait(0.65)
        self._dismiss_rewards_loop(
            max_sec=11.0,
            allow_open_all=True,
            return_if_seen=("btn_close_x",),
            require_dismiss_action=True,
            before_frame=board_frame,
        )
        if keep_panel_open:
            return True
        self._return_to_lobby()
        return False

    # ------------------------------------------------------------------
    # State 4b-2: CHRISTMAS_EVENT (Sự kiện bổ sung — icon 'Sự kiện' -> kéo thanh trái -> Lịch Quà Tặng Giáng Sinh)
    # ------------------------------------------------------------------
    def _state_christmas_event(self, panel_already_open: bool = False, keep_panel_open: bool = False) -> bool:
        self._set_state(CheckinState.CHRISTMAS_EVENT)
        if not self._has_tpl("icon_event") or not self._has_tpl("event_christmas_calendar"):
            self._log("Bỏ qua Sự kiện Quà Giáng Sinh vì thiếu mẫu icon_event / event_christmas_calendar", level="warn")
            if panel_already_open and not keep_panel_open:
                self._return_to_lobby()
                return False
            return panel_already_open

        if not self._open_event_panel_if_needed(panel_already_open, "Lịch Quà Tặng Giáng Sinh"):
            return False

        reenter_budget = [2]
        m_xmas = self._find_event_in_sidebar("event_christmas_calendar", "Sự kiện (Quà Giáng Sinh)", reenter_budget)
        if m_xmas is None:
            self._log("Không thấy mục 'Lịch Quà Tặng Giáng Sinh' ở thanh bên trái -> tiếp tục kiểm tra các sự kiện khác", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(m_xmas.x, m_xmas.y)
        self._log(f"Mở 'Lịch Quà Tặng Giáng Sinh' ({m_xmas.x}, {m_xmas.y})", level="ok")
        self._wait(0.95)

        cal_frame, tile = self._sample_claimable_tile(vision.find_christmas_glowing_tile, samples=3)
        if tile is None:
            self._log("Lịch Quà Tặng Giáng Sinh: hôm nay đã nhận rồi (không thấy ô phát sáng)", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(tile.x, tile.y)
        self.summary.christmas_claimed += 1
        self._emit_progress()
        self._log(f"Lịch Quà Tặng Giáng Sinh: bấm nhận quà ngày hôm nay ({tile.x}, {tile.y})", level="ok")
        self._wait(0.65)
        self._dismiss_rewards_loop(
            max_sec=11.0,
            allow_open_all=True,
            return_if_seen=("btn_close_x",),
            require_dismiss_action=True,
            before_frame=cal_frame,
        )
        if keep_panel_open:
            return True
        self._return_to_lobby()
        return False

    # ------------------------------------------------------------------
    # State 4b-3: FAST_GROWTH_EVENT (Bảng điểm danh Lớn nhanh như thổi — nhóm Sự kiện Nông trại)
    # ------------------------------------------------------------------
    def _state_fast_growth_event(self, panel_already_open: bool = False, keep_panel_open: bool = False) -> bool:
        self._set_state(CheckinState.FAST_GROWTH_EVENT)
        if not self._has_tpl("icon_event") or not self._has_tpl("event_fast_growth"):
            self._log("Bỏ qua 'Lớn nhanh như thổi' vì thiếu mẫu icon_event / event_fast_growth", level="warn")
            if panel_already_open and not keep_panel_open:
                self._return_to_lobby()
                return False
            return panel_already_open

        if not self._open_event_panel_if_needed(panel_already_open, "Lớn nhanh như thổi"):
            return False

        reenter_budget = [2]
        # Gọt 26px dưới ảnh mẫu event_fast_growth để không bị ảnh hưởng bởi dòng đồng hồ đếm ngược ngày giờ
        m_fg = self._find_event_in_sidebar(
            "event_fast_growth",
            "Sự kiện (Lớn nhanh như thổi)",
            reenter_budget,
            trim_bottom=26,
        )
        if m_fg is None:
            self._log("Acc này không có mục 'Bảng điểm danh Lớn nhanh như thổi' -> tiếp tục kiểm tra các mục còn lại", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(m_fg.x, m_fg.y)
        self._log(f"Mở 'Bảng điểm danh Lớn nhanh như thổi' ({m_fg.x}, {m_fg.y})", level="ok")
        self._wait(0.95)

        board_frame, tile = self._sample_claimable_tile(vision.find_fast_growth_claimable_tile, samples=3)
        if tile is None:
            self._log("Bảng điểm danh Lớn nhanh như thổi: hôm nay đã nhận rồi (không có ô mở khóa)", level="info")
            if keep_panel_open:
                return True
            self._return_to_lobby()
            return False

        self._tap(tile.x, tile.y)
        self.summary.fast_growth_claimed += 1
        self._emit_progress()
        self._log(
            f"Bảng điểm danh Lớn nhanh như thổi: bấm nhận quà ({tile.x}, {tile.y}) [{tile.label}]",
            level="ok",
        )
        self._wait(0.65)
        self._dismiss_rewards_loop(
            max_sec=11.0,
            allow_open_all=True,
            return_if_seen=("btn_close_x",),
            require_dismiss_action=True,
            before_frame=board_frame,
        )
        if keep_panel_open:
            return True
        self._return_to_lobby()
        return False

    # ------------------------------------------------------------------
    # State 5: PLAY_PASS (Vé theo mùa — kéo trái/phải nhận mọi ô phát sáng ở hàng dưới)
    # ------------------------------------------------------------------
    def _state_play_pass(self) -> None:
        self._set_state(CheckinState.PLAY_PASS)
        if not self._has_tpl("icon_play_pass"):
            self._log("Bỏ qua Vé theo mùa vì chưa cắt mẫu icon_play_pass.png", level="warn")
            return

        m_icon = self._find_clear_lobby_icon("icon_play_pass", timeout_sec=4.0)
        if not m_icon:
            self._log("Không thấy icon 'Vé theo mùa' trên Sảnh -> bỏ qua", level="warn")
            return

        self._tap(m_icon.x, m_icon.y)
        self._log(f"Mở 'Vé theo mùa' (Play Pass) ({m_icon.x}, {m_icon.y})", level="info")
        self._wait(0.85)

        w, h = self.config.screen_width, self.config.screen_height
        row_y = int(h * 0.72)

        # Kéo sang trái trước (vuốt từ trái sang phải) để đảm bảo quét từ cấp đầu tiên
        for _ in range(3):
            before = self._capture_bgr()
            self._swipe(int(w * 0.25), row_y, int(w * 0.82), row_y, duration_ms=380)
            self._wait(0.4)
            after = self._capture_bgr()
            if vision.compute_frame_diff(before, after) < 1.5:
                break

        # Quét dần từ trái sang phải, bấm mọi ô phát sáng lấp lánh ở hàng dưới (Vé miễn phí)
        max_swipes = max(1, int(self.config.pass_max_swipes))
        reenter_budget = [2]
        ok_thr = max(0.72, self.config.match_threshold - 0.06)
        for step in range(max_swipes + 1):
            skipped_xs: List[int] = []
            for attempt_idx in range(10):
                frame = self._capture_bgr()
                if self._reenter_panel_if_in_lobby(frame, "icon_play_pass", "Vé theo mùa", reenter_budget):
                    skipped_xs.clear()
                    continue

                glowing = [
                    m
                    for m in vision.find_glowing_pass_tiles(frame)
                    if not any(abs(m.x - sx) < 42 for sx in skipped_xs)
                ]
                # Chống trượt pha tối của animation lấp lánh: nếu lần đầu của trang chưa thấy -> lấy mẫu thêm 2 khung hình!
                if not glowing and attempt_idx == 0:
                    for _ in range(2):
                        self._wait(0.32)
                        frame = self._capture_bgr()
                        glowing = [
                            m
                            for m in vision.find_glowing_pass_tiles(frame)
                            if not any(abs(m.x - sx) < 42 for sx in skipped_xs)
                        ]
                        if glowing:
                            break
                if not glowing:
                    break

                tile = glowing[0]
                before_tap = frame
                self._tap(tile.x, tile.y)
                self._log(
                    f"Vé theo mùa: nhận ô lấp lánh hàng dưới tại ({tile.x}, {tile.y}) [w={tile.w}px]",
                    level="ok",
                )
                self._wait(0.62)

                after_tap = self._capture_bgr()
                diff = vision.compute_frame_diff(before_tap, after_tap)
                has_popup = (
                    bool(self._find(after_tap, "btn_ok_blue", threshold=ok_thr))
                    or bool(self._find(after_tap, "btn_mail_open_all", threshold=ok_thr))
                    or vision.is_basic_reward_card_screen(after_tap)
                    or vision.is_tap_to_open_box_screen(after_tap)
                    or diff >= 2.5
                )
                if not has_popup:
                    skipped_xs.append(tile.x)
                    continue

                self.summary.pass_claimed += 1
                self._emit_progress()
                self._dismiss_rewards_loop(
                    max_sec=10.0,
                    allow_open_all=True,
                    return_if_seen=("btn_close_x",),
                    require_dismiss_action=True,
                    before_frame=before_tap,
                )

            if step < max_swipes:
                before = self._capture_bgr()
                self._swipe(int(w * 0.82), row_y, int(w * 0.25), row_y, duration_ms=460)
                self._wait(0.4)
                after = self._capture_bgr()
                if vision.compute_frame_diff(before, after) < 1.5:
                    break

        self._return_to_lobby()

    # ------------------------------------------------------------------
    # State 6: SHOP_FREE_REWARDS (Cửa hàng — nhận hết '+ Nhận phần thưởng' & mở sạch hộp bốc thăm)
    # ------------------------------------------------------------------
    @staticmethod
    def _is_same_box_detail_screen(ref_frame: np.ndarray, curr_frame: np.ndarray) -> bool:
        """So sánh góc trên trái + góc dưới trái (nút Thông tin xác suất / thời gian) để biết đã quay về màn Chi tiết Hộp."""
        h, w = ref_frame.shape[:2]
        if curr_frame.shape[:2] != (h, w):
            curr_frame = cv2.resize(curr_frame, (w, h))
        top_diff = vision.compute_frame_diff(
            ref_frame[0 : int(h * 0.12), 0 : int(w * 0.35)],
            curr_frame[0 : int(h * 0.12), 0 : int(w * 0.35)],
        )
        bot_diff = vision.compute_frame_diff(
            ref_frame[int(h * 0.82) : h, 0 : int(w * 0.22)],
            curr_frame[int(h * 0.82) : h, 0 : int(w * 0.22)],
        )
        return top_diff < 8.0 and bot_diff < 8.0

    def _handle_shop_box_detail(self, initial_detail_frame: np.ndarray) -> int:
        """
        Đang ở màn hình Chi tiết Hộp trong Cửa hàng (VD: Hộp viking rồng / Hộp mũ bóng chày P):
        1. Lặp bấm nút tím to '+ Nhận thưởng' góc dưới phải cho tới khi hết lượt (0/5 -> 5/5).
        2. Mỗi lượt: chờ tới 22s để chịu được animation dài của quà hiếm (thuyền rồng/đồ tím),
           tap mở hộp -> tap qua màn thẻ TRENDY/EPIC/BASIC -> CHỈ thoát khi đã thật sự quay về Chi tiết Hộp!
        3. Khi hết lượt (nút chuyển sang '14 giờ ... Còn lại' / xám) -> bấm X trắng góc trên phải / Back
           và xác nhận đã rời hẳn màn Chi tiết Hộp quay về danh sách Cửa hàng.
        """
        opened = 0
        ref_frame = initial_detail_frame
        w, h = self.config.screen_width, self.config.screen_height
        ok_thr = max(0.72, self.config.match_threshold - 0.06)

        for turn in range(1, 13):
            frame = ref_frame if turn == 1 else self._capture_bgr()
            box_btn = vision.find_shop_box_claim_button(frame)
            if not box_btn:
                break

            self._tap(box_btn.x, box_btn.y)
            opened += 1
            self.summary.shop_claimed += 1
            self._emit_progress()
            self._log(
                f"Cửa hàng (Mở hộp): bấm '+ Nhận thưởng' lượt #{turn} ({box_btn.x}, {box_btn.y})",
                level="ok",
            )
            self._wait(0.42)

            # Xử lý chu trình mở hộp với timeout rộng 22s (đủ cho cả đồ hiếm có cutscene/animation dài!)
            open_deadline = time.monotonic() + 22.0
            tapped_screen = 0
            saw_left_detail = False
            returned_to_detail = False
            while time.monotonic() < open_deadline:
                cur = self._capture_bgr()

                m_ok = self._find(cur, "btn_ok_blue", threshold=ok_thr)
                if m_ok:
                    self._tap(m_ok.x, m_ok.y)
                    saw_left_detail = True
                    self._wait(0.32)
                    continue

                m_open_all = self._find(cur, "btn_mail_open_all", threshold=ok_thr)
                if m_open_all:
                    self._tap(m_open_all.x, m_open_all.y)
                    saw_left_detail = True
                    self._wait(0.35)
                    continue

                in_detail = self._is_same_box_detail_screen(ref_frame, cur)
                if not in_detail:
                    saw_left_detail = True
                    # Đang ở màn hộp gỗ chờ mở HOẶC animation đồ hiếm / thẻ kết quả -> tap giữa-dưới màn hình nhịp nhàng
                    tx, ty = w // 2, int(h * 0.62) if tapped_screen == 0 else int(h * 0.86)
                    self._tap(tx, ty)
                    tapped_screen += 1
                    self._log(f"Mở hộp / qua màn thưởng ({tx}, {ty}) [nhịp {tapped_screen}]", level="info")
                    self._wait(0.55 if tapped_screen == 1 else 0.48)
                    continue

                # Đã thật sự quay lại màn hình Chi tiết Hộp
                if saw_left_detail:
                    returned_to_detail = True
                    self._wait(0.22)
                    break

                # Trường hợp hiếm: bấm '+ Nhận thưởng' mà chưa rời Chi tiết hộp sau 2s -> thoát tránh lặp vô hạn
                if tapped_screen == 0 and (open_deadline - time.monotonic()) < 19.5:
                    break
                self._wait(0.22)

            # Nếu quá 22s mà vẫn kẹt trên màn thưởng -> thử gửi thêm ESC/tap để quay lại Chi tiết Hộp
            if saw_left_detail and not returned_to_detail:
                self._log("Animation mở hộp kéo dài > 22s -> gửi thêm tap/ESC để về màn Chi tiết Hộp", level="warn")
                for _ in range(4):
                    cur = self._capture_bgr()
                    if self._is_same_box_detail_screen(ref_frame, cur):
                        break
                    self._tap(w // 2, int(h * 0.86))
                    self._wait(0.6)
                    cur2 = self._capture_bgr()
                    if self._is_same_box_detail_screen(ref_frame, cur2):
                        break
                    self._back()
                    self._wait(0.6)

            if not saw_left_detail:
                break

        # Đóng chắc chắn màn hình Chi tiết Hộp quay lại danh sách Cửa hàng (kể cả khi nút đã đổi sang '14 giờ Còn lại' 5/5)
        for close_try in range(5):
            cur = self._capture_bgr()
            if not self._is_same_box_detail_screen(ref_frame, cur):
                break
            if close_try in (0, 2):
                self._tap(int(w * 0.964), int(h * 0.056))
                self._log("Đóng màn Chi tiết Hộp (X góc trên phải) -> quay về danh sách Cửa hàng", level="info")
            else:
                self._log("Gửi ESC/Back đóng màn Chi tiết Hộp -> quay về Cửa hàng", level="info")
                self._back()
            self._wait(0.65)

        return opened

    def _state_shop_free_rewards(self) -> None:
        """
        Cửa hàng (kết hợp đầy đủ + an toàn tuyệt đối):
        1. Kéo dọc theo LỀ PHẢI TRỐNG (x = 95%) từ trên xuống dưới để tuyệt đối không chạm nhầm gói mua.
        2. Ở các mục phía trên (Hộp bốc thăm, Quà, Sản phẩm đặc biệt):
           - Mở sạch các Hộp miễn phí (Hộp viking rồng, Hộp mũ bóng chày P — 0/5 -> 5/5 qua _handle_shop_box_detail).
           - Nhận hết các nút '+ Nhận phần thưởng' (nền tím 2 dòng & nền vàng mục Sản phẩm đặc biệt, đóng gọn thẻ BASIC).
        3. Khi kéo tới cuối Cửa hàng (mục 'Sản phẩm tiền tệ' — phát hiện thẻ gói '3 Kim cương tím' shop_free_diamond_3):
           - CHỈ kiểm tra và nhận đúng gói 3 Kim cương miễn phí (ngay dưới thẻ shop_free_diamond_3),
             bỏ qua toàn bộ các gói mua/tiền tệ xung quanh (5000, 10000, 25000, 13, 20...) rồi đóng Cửa hàng ngay!
        """
        self._set_state(CheckinState.SHOP_FREE_REWARDS)
        if not self._has_tpl("icon_shop"):
            self._log("Bỏ qua Cửa hàng vì chưa cắt mẫu icon_shop.png", level="warn")
            return

        m_icon = self._find_clear_lobby_icon("icon_shop", timeout_sec=4.0)
        if not m_icon:
            self._log("Không thấy icon 'Cửa hàng' trên Sảnh -> bỏ qua", level="warn")
            return

        self._tap(m_icon.x, m_icon.y)
        self._log(f"Mở 'Cửa hàng' ({m_icon.x}, {m_icon.y})", level="info")
        self._wait(0.95)

        w, h = self.config.screen_width, self.config.screen_height
        max_scrolls = max(1, int(self.config.shop_max_scrolls))
        shop_thr = max(0.72, self.config.match_threshold - 0.08)
        dia_thr = max(0.74, self.config.match_threshold - 0.06)
        btn_thr = max(0.68, self.config.match_threshold - 0.12)
        stale_scrolls = 0
        reenter_budget = [2]
        reached_currency_end = False
        next_shop_frame: Optional[np.ndarray] = None
        top_assets_scans = 0
        last_shop_frame: Optional[np.ndarray] = None

        for step in range(max_scrolls + 1):
            skipped_pts: List[Tuple[int, int]] = []
            claimed_on_this_view = False
            empty_rescan_done = False

            for _ in range(25):
                frame = next_shop_frame if next_shop_frame is not None else self._capture_bgr()
                next_shop_frame = None
                last_shop_frame = frame

                # Quét Kim cương tím (thanh trên cùng) + Vé Coupon (hàng 'Thông tin xác suất') trên mỗi trang cuộn cho tới khi đọc đủ cả 2
                if top_assets_scans < 8 and (
                    self.summary.purple_diamonds is None or self.summary.coupons is None
                ):
                    scanned = vision.extract_shop_assets(frame)
                    got_new = False
                    if self.summary.purple_diamonds is None and scanned.get("purple_diamonds") is not None:
                        self.summary.purple_diamonds = scanned["purple_diamonds"]
                        got_new = True
                    if self.summary.coupons is None and scanned.get("coupons") is not None:
                        self.summary.coupons = scanned["coupons"]
                        got_new = True
                    if got_new:
                        top_assets_scans += 1
                        self._log(
                            f"Cửa hàng: quét tài sản -> {vision.format_shop_assets_note(self.summary.purple_diamonds, self.summary.coupons)}",
                            level="info",
                        )

                # Tự sửa sai: nếu lỡ thoát ra Sảnh (thấy logo Cửa hàng sáng rõ) -> bấm mở lại ngay!
                if self._reenter_panel_if_in_lobby(frame, "icon_shop", "Cửa hàng", reenter_budget):
                    skipped_pts.clear()
                    stale_scrolls = 0
                    continue

                # Nếu đang ở trong màn Chi tiết Hộp -> mở hết lượt (0/5 -> 5/5) rồi đóng về Cửa hàng
                if vision.find_shop_box_claim_button(frame):
                    self._handle_shop_box_detail(frame)
                    claimed_on_this_view = True
                    self._wait(0.45)
                    continue

                # Đóng nút OK / Mở tất cả / thẻ thưởng BASIC nếu vẫn còn sót
                if vision.is_basic_reward_card_screen(frame) or self._find(frame, "btn_mail_open_all", threshold=shop_thr):
                    self._dismiss_rewards_loop(
                        max_sec=9.0,
                        allow_open_all=True,
                        return_if_seen=("btn_close_x",),
                        require_dismiss_action=True,
                    )
                    claimed_on_this_view = True
                    continue

                m_ok_pre = self._find(frame, "btn_ok_blue", threshold=shop_thr)
                if m_ok_pre:
                    self._tap(m_ok_pre.x, m_ok_pre.y)
                    self._wait(0.35)
                    continue

                # Vùng CUỐI CỬA HÀNG ('Sản phẩm tiền tệ'): hễ thấy thẻ 3 Kim cương tím -> CHỈ nhận đúng gói 3 KC này rồi thoát!
                if self._has_tpl("shop_free_diamond_3"):
                    m_dia = self._find(frame, "shop_free_diamond_3", threshold=dia_thr)
                    if m_dia is not None:
                        # Nếu thẻ 3 KC mới ló ở sát mép dưới (nút '+ Nhận phần thưởng' phía dưới có thể bị khuất) -> kéo nhẹ 1 nhịp ở lề phải trống cho hiện trọn thẻ!
                        if m_dia.y + m_dia.h // 2 + 72 > h:
                            safe_x = int(w * 0.95)
                            self._log(
                                "Cửa hàng (Cuối trang): thẻ 3 Kim cương sát mép dưới -> kéo nhẹ để hiện đủ nút nhận",
                                level="info",
                            )
                            self._swipe(safe_x, int(h * 0.72), safe_x, int(h * 0.42), duration_ms=420)
                            self._wait(0.5)
                            frame = self._capture_bgr()
                            m_dia_retry = self._find(frame, "shop_free_diamond_3", threshold=dia_thr)
                            if m_dia_retry is not None:
                                m_dia = m_dia_retry
                        reached_currency_end = True
                        card_roi = (
                            max(0, m_dia.x - m_dia.w // 2 - 8),
                            max(0, m_dia.y + m_dia.h // 2 - 4),
                            min(w, m_dia.x + m_dia.w // 2 + 10),
                            min(h, m_dia.y + m_dia.h // 2 + max(58, int(m_dia.h * 1.15))),
                        )
                        m_claim = None
                        if self._has_tpl("btn_shop_claim_plus"):
                            c_btn = self._find(frame, "btn_shop_claim_plus", threshold=btn_thr, roi=card_roi)
                            if c_btn and self._is_colorful_match(frame, c_btn, "btn_shop_claim_plus"):
                                m_claim = c_btn
                            else:
                                for tm in self._find_all_trimmed(
                                    frame,
                                    "btn_shop_claim_plus",
                                    threshold=btn_thr,
                                    trim_top=4,
                                    trim_bottom=2,
                                    trim_side=2,
                                ):
                                    if (
                                        card_roi[0] <= tm.x <= card_roi[2]
                                        and card_roi[1] <= tm.y <= card_roi[3]
                                        and self._is_colorful_match(frame, tm, "btn_shop_claim_plus")
                                    ):
                                        m_claim = tm
                                        break
                        if m_claim is not None:
                            self._tap(m_claim.x, m_claim.y)
                            self.summary.shop_claimed += 1
                            self._emit_progress()
                            self._log(
                                f"Cửa hàng (Cuối trang): bấm nhận gói 3 Kim cương miễn phí ({m_claim.x}, {m_claim.y})",
                                level="ok",
                            )
                            self._wait(0.6)
                            self._dismiss_rewards_loop(
                                max_sec=9.0,
                                allow_open_all=True,
                                return_if_seen=("btn_close_x",),
                                require_dismiss_action=True,
                                before_frame=frame,
                            )
                        else:
                            self._log("Cửa hàng (Cuối trang): gói 3 Kim cương đã nhận rồi -> đóng Cửa hàng", level="info")
                        break

                # Các mục phía trên Cửa hàng: gộp 3 nguồn (Hộp bốc thăm, nút tím '+ Nhận phần thưởng', mục Sản phẩm đặc biệt)
                candidates: List[vision.MatchResult] = []
                if self._has_tpl("btn_shop_claim_plus"):
                    raw_tpl = self._find_all_trimmed(
                        frame,
                        "btn_shop_claim_plus",
                        threshold=shop_thr,
                        trim_top=4,
                        trim_bottom=2,
                        trim_side=2,
                    )
                    for m in raw_tpl:
                        if self._is_colorful_match(frame, m, "btn_shop_claim_plus"):
                            candidates.append(m)

                for hm in vision.find_shop_purple_claim_buttons(frame):
                    if not any((hm.x - c.x) ** 2 + (hm.y - c.y) ** 2 < 45 * 45 for c in candidates):
                        candidates.append(hm)

                if self._has_tpl("btn_shop_special_plus"):
                    for sm in vision.find_shop_special_claim_buttons(
                        frame,
                        self._tpl_path("btn_shop_special_plus"),
                        threshold=0.91,
                    ):
                        if not any((sm.x - c.x) ** 2 + (sm.y - c.y) ** 2 < 45 * 45 for c in candidates):
                            candidates.append(sm)

                candidates.sort(key=lambda m: (m.y, m.x))
                btns = [
                    m
                    for m in candidates
                    if not any((m.x - sx) ** 2 + (m.y - sy) ** 2 < 36 * 36 for sx, sy in skipped_pts)
                ]
                if not btns:
                    if claimed_on_this_view and not empty_rescan_done:
                        empty_rescan_done = True
                        self._wait(0.45)
                        continue
                    break

                empty_rescan_done = False
                target = btns[0]
                before_tap = frame
                self._tap(target.x, target.y)
                self._log(
                    f"Cửa hàng: bấm '+ Nhận phần thưởng' tại ({target.x}, {target.y}) [{target.label} score={target.score}]",
                    level="ok",
                )
                self._wait(0.42)

                after_tap = self._capture_bgr()

                # Nhánh A: Vừa mở màn hình Chi tiết Hộp -> mở sạch mọi lượt (0/5 -> 5/5)!
                if vision.find_shop_box_claim_button(after_tap):
                    opened = self._handle_shop_box_detail(after_tap)
                    if opened > 0:
                        claimed_on_this_view = True
                    else:
                        skipped_pts.append((target.x, target.y))
                    self._wait(0.32)
                    continue

                # Nhánh B: Nhận trực tiếp (Sản phẩm đặc biệt / Quà miễn phí -> OK hoặc thẻ BASIC)
                diff = vision.compute_frame_diff(before_tap, after_tap)
                if (
                    diff < 2.0
                    and not vision.is_basic_reward_card_screen(after_tap)
                    and not self._find(after_tap, "btn_ok_blue", threshold=shop_thr)
                    and not self._find(after_tap, "btn_mail_open_all", threshold=shop_thr)
                ):
                    skipped_pts.append((target.x, target.y))
                    next_shop_frame = after_tap
                    continue

                claimed_on_this_view = True
                self.summary.shop_claimed += 1
                self._emit_progress()
                self._dismiss_rewards_loop(
                    max_sec=8.0,
                    allow_open_all=True,
                    return_if_seen=("btn_close_x",),
                    require_dismiss_action=True,
                    before_frame=before_tap,
                )

            if reached_currency_end:
                break

            if step < max_scrolls:
                before = frame
                # Kéo dọc theo LỀ PHẢI TRỐNG (x = 95%) để không bao giờ bấm nhầm vào thẻ mua hàng!
                safe_x = int(w * 0.95)
                self._swipe(safe_x, int(h * 0.82), safe_x, int(h * 0.28), duration_ms=380)
                self._wait(0.38)
                after = self._capture_bgr()
                if vision.compute_frame_diff(before, after) < 1.5:
                    m_x = self._find(after, "btn_close_x")
                    shop_clear = bool(
                        m_x and self._template_brightness_ratio(after, m_x, "btn_close_x") >= 0.78
                    )
                    if not shop_clear and not self._reenter_panel_if_in_lobby(after, "icon_shop", "Cửa hàng", reenter_budget):
                        self._dismiss_rewards_loop(
                            max_sec=2.5,
                            allow_open_all=True,
                            return_if_seen=("btn_close_x",),
                        )
                        continue
                    stale_scrolls += 1
                    if stale_scrolls >= 2:
                        self._log("Cửa hàng: đã kéo chạm đáy trang -> đóng Cửa hàng", level="info")
                        break
                else:
                    stale_scrolls = 0
                    next_shop_frame = after

        # Cập nhật lại số Kim cương tím mới nhất trên thanh header trước khi thoát Cửa hàng (sau khi đã nhận 3 KC)
        try:
            final_shop_frame = self._capture_bgr() if reached_currency_end else last_shop_frame
            if final_shop_frame is not None:
                final_scan = vision.extract_shop_assets(final_shop_frame)
                if final_scan.get("purple_diamonds") is not None:
                    self.summary.purple_diamonds = final_scan["purple_diamonds"]
                if self.summary.coupons is None and final_scan.get("coupons") is not None:
                    self.summary.coupons = final_scan["coupons"]
        except Exception:
            pass

        if self.summary.purple_diamonds is not None or self.summary.coupons is not None:
            assets_txt = vision.format_shop_assets_note(self.summary.purple_diamonds, self.summary.coupons)
            uname = (self.summary.username or "").strip()
            if uname and not uname.startswith("("):
                assets_json = os.path.join(get_app_root(), "data", "account_assets.json")
                save_account_assets(
                    assets_json,
                    uname,
                    purple_diamonds=self.summary.purple_diamonds,
                    coupons=self.summary.coupons,
                )
            self._log(f"Cửa hàng: đã lưu cứng tài sản acc -> {assets_txt}", level="ok")

        self._return_to_lobby()
