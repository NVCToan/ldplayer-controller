"""
Local Web Server kết nối giao diện Stitch (Obsidian Command) với ADBClient,
OpenCV Vision và Finite State Machine (workflows/harvest_flow.py) cho LDPlayer.

Đặc điểm chính:
- Portable 100%: mọi đường dẫn tính theo APP_ROOT (hỗ trợ đóng gói PyInstaller .exe).
- Chạy song song độc lập nhiều tab LDPlayer theo serial (mỗi tab giữ worker/state riêng).
- Dừng tức thì bằng threading.Event; bảo mật tuyệt đối (không lộ mật khẩu trên UI/log/results.csv).
- Chạy bằng thư viện chuẩn Python — tự mở giao diện khi chạy `python web_server.py`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import webbrowser
from dataclasses import asdict, dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from adb_client import ADBClient, find_adb_executable, get_windows_memory_percent
import blackbox
import disk_cleaner
import mining_planner
import vision
from workflows.checkin_flow import (
    CheckinConfig,
    CheckinState,
    CheckinSummary,
    CheckinWorkflow,
)
from workflows.harvest_flow import (
    AccountProgress,
    HarvestConfig,
    HarvestState,
    HarvestWorkflow,
    clear_failed_accounts,
    derive_tab_failed_csv_path,
    load_account_assets,
    load_accounts_csv,
    load_failed_accounts_public,
    load_restricted_accounts,
    load_tab_checkpoint,
    mark_checkpoint_done,
    mark_checkpoint_range,
    remove_failed_account,
    reset_tab_checkpoint,
    summarize_tab_checkpoint,
    unmark_account_restricted,
    unmark_checkpoint_done,
)
from workflows.mining_flow import (
    ZONE_OBBY,
    ZONE_ZOMBIE,
    MiningConfig,
    MiningState,
    MiningSummary,
    MiningWorkflow,
)
from workflows.fishing_flow import (
    DEFAULT_ALLOWED_SHADOWS,
    FishingConfig,
    FishingState,
    FishingSummary,
    FishingWorkflow,
)


def get_app_root() -> str:
    """Thư mục gốc ghi dữ liệu (data/, templates/) — hỗ trợ cả script lẫn PyInstaller .exe."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_bundle_root() -> str:
    """Thư mục chứa tài nguyên đóng gói sẵn (web_ui/index.html) khi chạy PyInstaller."""
    return getattr(sys, "_MEIPASS", get_app_root())


APP_ROOT = get_app_root()
BUNDLE_ROOT = get_bundle_root()
DATA_DIR = os.path.join(APP_ROOT, "data")
TEMPLATES_DIR = os.path.join(APP_ROOT, "templates")
ACCOUNTS_CSV_PATH = os.path.join(DATA_DIR, "accounts.csv")
RESULTS_CSV_PATH = os.path.join(DATA_DIR, "results.csv")
FAILED_ACCOUNTS_CSV_PATH = os.path.join(DATA_DIR, "failed_accounts.csv")
CHECKPOINTS_JSON_PATH = os.path.join(DATA_DIR, "tab_checkpoints.json")
RESTRICTED_JSON_PATH = os.path.join(DATA_DIR, "restricted_accounts.json")
ASSETS_JSON_PATH = os.path.join(DATA_DIR, "account_assets.json")
CONFIG_JSON_PATH = os.path.join(DATA_DIR, "config.json")
DEBUG_SNAPSHOTS_DIR = os.path.join(DATA_DIR, "debug_snapshots")

_CANDIDATE_UI = os.path.join(BUNDLE_ROOT, "web_ui", "index.html")
WEB_UI_PATH = (
    _CANDIDATE_UI if os.path.isfile(_CANDIDATE_UI) else os.path.join(APP_ROOT, "web_ui", "index.html")
)

VALID_TEMPLATE_KEYS = {item["key"] for item in vision.ALL_TEMPLATES}


def _ensure_dirs_and_files() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(TEMPLATES_DIR, exist_ok=True)
    if not os.path.isfile(ACCOUNTS_CSV_PATH):
        with open(ACCOUNTS_CSV_PATH, mode="w", encoding="utf-8-sig", newline="") as f:
            f.write("username,password\n")


def _safe_serial_slug(serial: str) -> str:
    """Chuyển serial ADB (VD: emulator-5554, 127.0.0.1:5555) thành tên file an toàn."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (serial or "").strip()).strip("_")
    return slug or "tab"


def _cleanup_stale_mei_dirs() -> None:
    """
    Dọn sạch các thư mục tạm `_MEI*` cũ của LDController.exe còn sót lại trong %TEMP%
    (khi app bị tắt nóng / crash đột ngột) để không bao giờ tích tụ rác ổ C:.
    """
    if not getattr(sys, "frozen", False):
        return
    try:
        current_mei = os.path.abspath(getattr(sys, "_MEIPASS", ""))
        tmp_dir = tempfile.gettempdir()
        for name in os.listdir(tmp_dir):
            if not name.startswith("_MEI"):
                continue
            full = os.path.abspath(os.path.join(tmp_dir, name))
            if full == current_mei or not os.path.isdir(full):
                continue
            # Chỉ xóa thư mục tạm của chính LDController (có thư mục web_ui bên trong)
            if os.path.isdir(os.path.join(full, "web_ui")):
                shutil.rmtree(full, ignore_errors=True)
    except Exception:
        pass


@dataclass
class FeatureConfig:
    id: str
    code: str
    name: str
    description: str
    icon: str
    param_label: str
    param_unit: str
    param_value: int
    action_type: str  # "fsm_harvest" | "tap" | "key"
    tap_x: int = 480
    tap_y: int = 270
    keycode: str = "KEYCODE_WAKEUP"
    enabled: bool = False
    paused: bool = False
    run_count: int = 0
    last_run: str = "Sẵn sàng"


def _default_features() -> Dict[str, FeatureConfig]:
    """Bộ chức năng (Điểm danh đặt TRƯỚC A/B/C/D) chuẩn độ phân giải 960x540 DPI 160."""
    return {
        "CHECKIN": FeatureConfig(
            id="CHECKIN",
            code="ĐD",
            name="Chức năng Điểm danh — Quay, Thư, NV, Quà, Vé mùa & Shop",
            description="Chạy độc lập trước A: Điều khoản → Quay 1 lần → Hộp thư → NV VIP & 3 KC → Quà hôm nay (bỏ QC) → Vé mùa → Cửa hàng (không đăng xuất).",
            icon="event_available",
            param_label="Nhịp kéo Shop:",
            param_unit="nhịp",
            param_value=25,
            action_type="fsm_checkin",
            tap_x=480,
            tap_y=270,
        ),
        "A": FeatureConfig(
            id="A",
            code="A",
            name="Chức năng A — Thu hoạch Tick xanh & Trồng Hoa tím (CSV)",
            description="FSM 8 trạng thái: Đăng nhập ZingID → Dọn popup → Vào nhà → Thu hoạch & Trồng 3 chậu → Đăng xuất.",
            icon="yard",
            param_label="Số chậu tối đa:",
            param_unit="chậu",
            param_value=3,
            action_type="fsm_harvest",
            tap_x=135,
            tap_y=415,
        ),
        "B": FeatureConfig(
            id="B",
            code="B",
            name="Chức năng B — Tự động Đập đá (Mining)",
            description="Tự dịch chuyển Obby Race ↔ Zombie Virus, xoay camera tìm đá, đập tự sửa búa & bấm Bảo quản.",
            icon="hardware",
            param_label="Đổi khu sau:",
            param_unit="giây",
            param_value=45,
            action_type="fsm_mining",
            tap_x=763,
            tap_y=336,
        ),
        "C": FeatureConfig(
            id="C",
            code="C",
            name="Chức năng C — Tự động Câu cá (AI Lọc bóng 5 Map)",
            description="Tự rút cần (#1–8), quăng cần, lọc 21 bóng cá bằng 5 model ONNX, canh chấm than '!' kéo cá, tự sửa cần & dọn popup 24/7.",
            icon="phishing",
            param_label="Vị trí cần:",
            param_unit="ô",
            param_value=2,
            action_type="fsm_fishing",
            tap_x=763,
            tap_y=336,
        ),
        "D": FeatureConfig(
            id="D",
            code="D",
            name="Chức năng D — Chống treo & giữ kết nối ADB",
            description="Định kỳ gửi tín hiệu đánh thức tab LDPlayer để duy trì kết nối ADB ổn định.",
            icon="sync_problem",
            param_label="Kiểm tra mỗi:",
            param_unit="giây",
            param_value=60,
            action_type="key",
            tap_x=480,
            tap_y=270,
            keycode="KEYCODE_WAKEUP",
        ),
    }


@dataclass
class TabSession:
    serial: str
    screen_size: List[int] = field(default_factory=lambda: [960, 540])
    features: Dict[str, FeatureConfig] = field(default_factory=_default_features)
    stop_events: Dict[str, threading.Event] = field(default_factory=dict)
    pause_events: Dict[str, threading.Event] = field(default_factory=dict)
    harvest_cfg: HarvestConfig = field(default_factory=HarvestConfig)
    checkin_cfg: CheckinConfig = field(default_factory=CheckinConfig)
    mining_cfg: MiningConfig = field(default_factory=MiningConfig)
    fishing_cfg: FishingConfig = field(default_factory=FishingConfig)
    fsm_state: str = HarvestState.IDLE.value
    checkin_state: str = CheckinState.IDLE.value
    checkin_summary: Dict = field(default_factory=lambda: CheckinSummary().to_dict())
    mining_state: str = MiningState.IDLE.value
    mining_summary: Dict = field(default_factory=lambda: MiningSummary().to_dict())
    fishing_state: str = FishingState.IDLE.value
    fishing_summary: Dict = field(default_factory=lambda: FishingSummary().to_dict())
    current_acc_idx: int = 0
    total_acc: int = 0
    current_username: str = ""
    harvested_total: int = 0
    planted_total: int = 0
    account_progress: List[Dict] = field(default_factory=list)
    accounts_csv: str = ACCOUNTS_CSV_PATH
    accounts_csv_label: str = "accounts.csv"
    failed_accounts_csv: str = FAILED_ACCOUNTS_CSV_PATH
    last_png: Optional[bytes] = None


class ControllerEngine:
    """
    Quản lý đa tab LDPlayer độc lập theo serial, danh sách CSV, 16 ảnh mẫu OpenCV,
    cấu hình portable (data/config.json) và luồng log thời gian thực.
    """

    def __init__(self, auto_scan: bool = True) -> None:
        _ensure_dirs_and_files()
        self.lock = threading.Lock()
        self.adb_path: str = find_adb_executable(extra_roots=[APP_ROOT]) or ""
        self._adb_client_inst: Optional[ADBClient] = None
        self._adb_client_path: str = ""
        self.devices: List[Dict] = []
        self.target_serial: str = ""
        self.logs: List[Dict] = []
        self.sessions: Dict[str, TabSession] = {}
        self.default_harvest_cfg: HarvestConfig = HarvestConfig(
            min_account_duration_sec=390,
            accounts_csv=ACCOUNTS_CSV_PATH,
            results_csv=RESULTS_CSV_PATH,
            templates_dir=TEMPLATES_DIR,
        )
        self.default_checkin_cfg: CheckinConfig = CheckinConfig(
            accounts_csv=ACCOUNTS_CSV_PATH,
            templates_dir=TEMPLATES_DIR,
        )
        self.default_mining_cfg: MiningConfig = MiningConfig(
            templates_dir=TEMPLATES_DIR,
        )
        self.default_fishing_cfg: FishingConfig = FishingConfig(
            templates_dir=TEMPLATES_DIR,
            models_dir=os.path.join(APP_ROOT, "models", "fishing"),
        )
        self.default_feature_overrides: Dict[str, Dict] = {}
        self.tab_csv_map: Dict[str, Dict[str, str]] = {}
        self._rebooting_serials: set = set()
        self._disk_watchdog_stop = threading.Event()
        self.disk_guard = disk_cleaner.get_shared_disk_guard()
        self.disk_guard._log_fn = lambda msg, lvl="info": self.add_log(msg, serial="system", level=lvl)

        self._load_config_json()
        # Tạo sẵn phiên mặc định để UI luôn hiển thị đẹp ngay cả khi chưa cắm LDPlayer
        self._get_or_create_session("__default__")

        self.add_log(
            f"Hệ thống sẵn sàng (APP_ROOT: {os.path.basename(APP_ROOT)}). Chuẩn khuyến nghị: LDPlayer 960×540 DPI 160.",
            level="info",
        )
        # Luồng giám sát ổ C nền dùng chung cho toàn bộ ứng dụng (Điểm danh, A, B, C, D & khi rảnh)
        threading.Thread(target=self._disk_watchdog_loop, daemon=True, name="disk-watchdog").start()
        if auto_scan:
            self.scan_devices()

    # ------------------------------------------------------------------
    # Cấu hình bền vững data/config.json (Portable)
    # ------------------------------------------------------------------
    def _load_config_json(self) -> None:
        if not os.path.isfile(CONFIG_JSON_PATH):
            return
        try:
            with open(CONFIG_JSON_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw.get("adb_path"), str) and raw["adb_path"].strip():
                saved_adb = raw["adb_path"].strip()
                if os.path.isdir(saved_adb) and os.path.isfile(os.path.join(saved_adb, "adb.exe")):
                    saved_adb = os.path.join(saved_adb, "adb.exe")
                if os.path.isfile(saved_adb):
                    self.adb_path = saved_adb
                else:
                    detected = find_adb_executable(extra_roots=[APP_ROOT])
                    if detected:
                        self.adb_path = detected
            h_raw = raw.get("harvest_config")
            if isinstance(h_raw, dict):
                self._apply_harvest_dict(self.default_harvest_cfg, h_raw)
            c_raw = raw.get("checkin_config")
            if isinstance(c_raw, dict):
                self._apply_checkin_dict(self.default_checkin_cfg, c_raw)
            m_raw = raw.get("mining_config")
            if isinstance(m_raw, dict):
                self._apply_mining_dict(self.default_mining_cfg, m_raw)
            fish_raw = raw.get("fishing_config")
            if isinstance(fish_raw, dict):
                self._apply_fishing_dict(self.default_fishing_cfg, fish_raw)
            f_raw = raw.get("features")
            if isinstance(f_raw, dict):
                self.default_feature_overrides = f_raw
            tcsv_raw = raw.get("tab_csvs")
            if isinstance(tcsv_raw, dict):
                cleaned_map: Dict[str, Dict[str, str]] = {}
                for ser, info in tcsv_raw.items():
                    if isinstance(ser, str) and isinstance(info, dict):
                        fname = os.path.basename(str(info.get("file", "")).strip())
                        lbl = str(info.get("label", "")).strip() or fname
                        if fname:
                            cleaned_map[ser] = {"file": fname, "label": lbl}
                self.tab_csv_map = cleaned_map
            disk_raw = raw.get("disk_guard")
            if isinstance(disk_raw, dict):
                if "enabled" in disk_raw:
                    self.disk_guard.enabled = bool(disk_raw["enabled"])
                if "red_threshold_percent" in disk_raw:
                    try:
                        self.disk_guard.red_threshold_percent = max(
                            2.0, min(30.0, float(disk_raw["red_threshold_percent"]))
                        )
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass

    def _save_config_json(self) -> None:
        try:
            with self.lock:
                session = self._active_session_locked()
                h = session.harvest_cfg
                c = session.checkin_cfg
                m = session.mining_cfg
                fi = session.fishing_cfg
                payload = {
                    "adb_path": self.adb_path,
                    "disk_guard": {
                        "enabled": self.disk_guard.enabled,
                        "red_threshold_percent": self.disk_guard.red_threshold_percent,
                    },
                    "fishing_config": {
                        "rod_slot": fi.rod_slot,
                        "model_name": fi.model_name,
                        "enable_shadow_filter": fi.enable_shadow_filter,
                        "shadow_conf": fi.shadow_conf,
                        "allowed_shadows": list(fi.allowed_shadows),
                        "catch_action": fi.catch_action,
                        "sell_rarities": list(fi.sell_rarities),
                        "keep_crown": bool(fi.keep_crown),
                        "keep_new": bool(fi.keep_new),
                        "keep_new_record": bool(fi.keep_new_record),
                        "max_fish": fi.max_fish,
                        "cast_timeout_sec": fi.cast_timeout_sec,
                        "shadow_scan_interval_sec": fi.shadow_scan_interval_sec,
                        "skip_confirm_hits": fi.skip_confirm_hits,
                        "cast_x": fi.cast_x,
                        "cast_y": fi.cast_y,
                        "reel_x": fi.reel_x,
                        "reel_y": fi.reel_y,
                        "use_memory_sensor": bool(fi.use_memory_sensor),
                        "pull_delay_ms": int(fi.pull_delay_ms),
                        "fast_shadow_filter": bool(fi.fast_shadow_filter),
                        "keep_giant_fish": bool(fi.keep_giant_fish),
                        "auto_capture_rare": bool(fi.auto_capture_rare),
                        "auto_reboot_ram_percent": fi.auto_reboot_ram_percent,
                        "auto_reboot_interval_min": fi.auto_reboot_interval_min,
                        "auto_recover_disconnect": fi.auto_recover_disconnect,
                    },
                    "mining_config": {
                        "nav_mode": m.nav_mode,
                        "start_zone": m.start_zone,
                        "max_rocks": m.max_rocks,
                        "zone_switch_sec": m.zone_switch_sec,
                        "zone_switch_sec_obby": m.zone_switch_sec_obby,
                        "zone_switch_sec_zombie": m.zone_switch_sec_zombie,
                        "max_mine_sec": m.max_mine_sec,
                        "max_miss_retries": m.max_miss_retries,
                        "joystick_x": m.joystick_x,
                        "joystick_y": m.joystick_y,
                        "hit_x": m.hit_x,
                        "hit_y": m.hit_y,
                        "hammer_slot": m.hammer_slot,
                        "match_threshold": m.match_threshold,
                        "auto_reboot_ram_percent": m.auto_reboot_ram_percent,
                        "auto_reboot_interval_min": m.auto_reboot_interval_min,
                        "auto_recover_disconnect": m.auto_recover_disconnect,
                    },
                    "checkin_config": {
                        "poll_interval_sec": c.poll_interval_sec,
                        "match_threshold": c.match_threshold,
                        "account_row": c.account_row,
                        "enable_wheel": c.enable_wheel,
                        "enable_mail": c.enable_mail,
                        "enable_daily_quests": c.enable_daily_quests,
                        "enable_today_gift": c.enable_today_gift,
                        "enable_little_mouse_event": c.enable_little_mouse_event,
                        "enable_snowfield_event": c.enable_snowfield_event,
                        "enable_christmas_event": c.enable_christmas_event,
                        "enable_fast_growth_event": c.enable_fast_growth_event,
                        "enable_play_pass": c.enable_play_pass,
                        "enable_shop": c.enable_shop,
                        "quest_max_scrolls": c.quest_max_scrolls,
                        "gift_max_scrolls": c.gift_max_scrolls,
                        "pass_max_swipes": c.pass_max_swipes,
                        "shop_max_scrolls": c.shop_max_scrolls,
                        "lobby_timeout_sec": c.lobby_timeout_sec,
                    },
                    "harvest_config": {
                        "poll_interval_sec": h.poll_interval_sec,
                        "match_threshold": h.match_threshold,
                        "max_pots": h.max_pots,
                        "harvest_delay_sec": h.harvest_delay_sec,
                        "plant_delay_sec": h.plant_delay_sec,
                        "joystick_x": h.joystick_x,
                        "joystick_y": h.joystick_y,
                        "joystick_dx": h.joystick_dx,
                        "joystick_dy": h.joystick_dy,
                        "joystick_hold_ms": h.joystick_hold_ms,
                        "walk_max_steps": h.walk_max_steps,
                        "scene_diff_threshold": h.scene_diff_threshold,
                        "tap_safe_blank_on_popup": h.tap_safe_blank_on_popup,
                        "safe_blank_x": h.safe_blank_x,
                        "safe_blank_y": h.safe_blank_y,
                        "pot_coords": h.pot_coords,
                        "start_row": h.start_row,
                        "end_row": h.end_row,
                        "run_checkin_before_harvest": h.run_checkin_before_harvest,
                        "use_failed_accounts": h.use_failed_accounts,
                        "skip_done_today": h.skip_done_today,
                        "min_account_duration_sec": h.min_account_duration_sec,
                        "auto_recover_disconnect": h.auto_recover_disconnect,
                        "enable_blackbox": h.enable_blackbox,
                    },
                    "features": {
                        fid: {
                            "name": f.name,
                            "param_value": f.param_value,
                            "tap_x": f.tap_x,
                            "tap_y": f.tap_y,
                            "action_type": f.action_type,
                            "keycode": f.keycode,
                        }
                        for fid, f in session.features.items()
                    },
                    "tab_csvs": {
                        ser: {"file": info["file"], "label": info["label"]}
                        for ser, info in self.tab_csv_map.items()
                        if info.get("file")
                    },
                }
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(CONFIG_JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    @staticmethod
    def _apply_harvest_dict(cfg: HarvestConfig, data: Dict) -> None:
        int_fields = (
            "max_pots",
            "joystick_x",
            "joystick_y",
            "joystick_dx",
            "joystick_dy",
            "joystick_hold_ms",
            "walk_max_steps",
            "safe_blank_x",
            "safe_blank_y",
            "start_row",
            "end_row",
            "min_account_duration_sec",
        )
        float_fields = ("poll_interval_sec", "match_threshold", "scene_diff_threshold", "harvest_delay_sec", "plant_delay_sec")
        for key in int_fields:
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = int(data[key])
                if key == "max_pots":
                    val = max(1, min(10, val))
                elif key == "joystick_hold_ms":
                    val = max(300, min(10000, val))
                elif key == "walk_max_steps":
                    val = max(1, min(12, val))
                elif key == "start_row":
                    val = max(1, val)
                elif key == "end_row":
                    val = max(0, val)
                elif key == "min_account_duration_sec":
                    val = max(0, min(3600, val))
                setattr(cfg, key, val)
        for key in float_fields:
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = float(data[key])
                if key == "poll_interval_sec":
                    val = max(0.2, min(5.0, val))
                elif key == "match_threshold":
                    val = max(0.5, min(0.99, val))
                elif key == "scene_diff_threshold":
                    val = max(2.0, min(100.0, val))
                elif key in ("harvest_delay_sec", "plant_delay_sec"):
                    val = max(0.5, min(30.0, val))
                setattr(cfg, key, val)
        if "tap_safe_blank_on_popup" in data:
            cfg.tap_safe_blank_on_popup = bool(data["tap_safe_blank_on_popup"])
        if "run_checkin_before_harvest" in data:
            cfg.run_checkin_before_harvest = bool(data["run_checkin_before_harvest"])
        if "use_failed_accounts" in data:
            cfg.use_failed_accounts = bool(data["use_failed_accounts"])
        if "skip_done_today" in data:
            cfg.skip_done_today = bool(data["skip_done_today"])
        if "auto_recover_disconnect" in data:
            cfg.auto_recover_disconnect = bool(data["auto_recover_disconnect"])
        if "enable_blackbox" in data:
            cfg.enable_blackbox = bool(data["enable_blackbox"])
        if "pot_coords" in data and isinstance(data["pot_coords"], list):
            cleaned: List[List[int]] = []
            for pair in data["pot_coords"]:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    cleaned.append([int(pair[0]), int(pair[1])])
            cfg.pot_coords = cleaned

    @staticmethod
    def _apply_checkin_dict(cfg: CheckinConfig, data: Dict) -> None:
        int_fields = ("account_row", "quest_max_scrolls", "gift_max_scrolls", "pass_max_swipes", "shop_max_scrolls")
        float_fields = ("poll_interval_sec", "match_threshold", "lobby_timeout_sec")
        bool_fields = (
            "enable_wheel",
            "enable_mail",
            "enable_daily_quests",
            "enable_today_gift",
            "enable_little_mouse_event",
            "enable_snowfield_event",
            "enable_christmas_event",
            "enable_fast_growth_event",
            "enable_play_pass",
            "enable_shop",
        )
        for key in int_fields:
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = int(data[key])
                if key == "account_row":
                    val = max(0, val)
                elif key == "shop_max_scrolls":
                    val = max(1, min(60, val))
                else:
                    val = max(1, min(25, val))
                setattr(cfg, key, val)
        for key in float_fields:
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = float(data[key])
                if key == "poll_interval_sec":
                    val = max(0.2, min(5.0, val))
                elif key == "match_threshold":
                    val = max(0.5, min(0.99, val))
                elif key == "lobby_timeout_sec":
                    val = max(30.0, min(600.0, val))
                setattr(cfg, key, val)
        for key in bool_fields:
            if key in data:
                setattr(cfg, key, bool(data[key]))

    @staticmethod
    def _apply_mining_dict(cfg: MiningConfig, data: Dict) -> None:
        if "nav_mode" in data and str(data["nav_mode"]) in ("robot", "fixed"):
            cfg.nav_mode = str(data["nav_mode"])
        if "start_zone" in data and str(data["start_zone"]) in (ZONE_OBBY, ZONE_ZOMBIE):
            cfg.start_zone = str(data["start_zone"])
        int_fields = ("max_rocks", "max_miss_retries", "joystick_x", "joystick_y", "hit_x", "hit_y", "hammer_slot")
        float_fields = (
            "zone_switch_sec",
            "zone_switch_sec_obby",
            "zone_switch_sec_zombie",
            "max_mine_sec",
            "match_threshold",
            "poll_interval_sec",
            "auto_reboot_ram_percent",
            "auto_reboot_interval_min",
        )
        for key in int_fields:
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = int(data[key])
                if key == "max_rocks":
                    val = max(0, min(10000, val))
                elif key == "max_miss_retries":
                    val = max(1, min(10, val))
                elif key == "hammer_slot":
                    val = max(0, min(8, val))
                setattr(cfg, key, val)
        for key in float_fields:
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = float(data[key])
                if key == "zone_switch_sec":
                    val = max(10.0, min(600.0, val))
                elif key in ("zone_switch_sec_obby", "zone_switch_sec_zombie"):
                    val = 0.0 if val <= 0.0 else max(10.0, min(600.0, val))
                elif key == "max_mine_sec":
                    val = max(8.0, min(120.0, val))
                elif key == "match_threshold":
                    val = max(0.5, min(0.99, val))
                elif key == "poll_interval_sec":
                    val = max(0.2, min(3.0, val))
                elif key == "auto_reboot_ram_percent":
                    val = max(0.0, min(95.0, val))
                elif key == "auto_reboot_interval_min":
                    val = max(0.0, min(720.0, val))
                setattr(cfg, key, val)
        if "auto_recover_disconnect" in data:
            cfg.auto_recover_disconnect = bool(data["auto_recover_disconnect"])

    @staticmethod
    def _apply_fishing_dict(cfg: FishingConfig, data: Dict) -> None:
        if "model_name" in data and str(data["model_name"]).strip():
            cfg.model_name = os.path.basename(str(data["model_name"]).strip()).replace(".onnx", "")
        if "catch_action" in data and str(data["catch_action"]) in ("store", "sell_now"):
            cfg.catch_action = str(data["catch_action"])
        if "sell_rarities" in data and isinstance(data["sell_rarities"], list):
            valid_r = set(vision.FISH_RARITY_KEYS)
            cfg.sell_rarities = [
                str(r).strip().lower() for r in data["sell_rarities"] if str(r).strip().lower() in valid_r
            ]
        for key in ("keep_crown", "keep_new", "keep_new_record", "keep_giant_fish"):
            if key in data:
                setattr(cfg, key, bool(data[key]))
        if "allowed_shadows" in data and isinstance(data["allowed_shadows"], list):
            valid_set = set(vision.FISHING_SHADOW_CLASSES)
            cleaned = [str(s).strip().lower() for s in data["allowed_shadows"] if str(s).strip().lower() in valid_set]
            if cleaned:
                cfg.allowed_shadows = cleaned
        for key in ("rod_slot", "max_fish", "skip_confirm_hits", "cast_x", "cast_y", "reel_x", "reel_y", "pull_delay_ms"):
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = int(data[key])
                if key == "rod_slot":
                    val = max(0, min(8, val))
                elif key == "max_fish":
                    val = max(0, min(50000, val))
                elif key == "skip_confirm_hits":
                    val = max(1, min(5, val))
                elif key == "pull_delay_ms":
                    val = max(0, min(1500, val))
                setattr(cfg, key, val)
        for key in ("shadow_conf", "cast_timeout_sec", "shadow_scan_interval_sec", "auto_reboot_ram_percent", "auto_reboot_interval_min"):
            if key in data and data[key] is not None and str(data[key]).strip() != "":
                val = float(data[key])
                if key == "shadow_conf":
                    val = max(0.15, min(0.95, val))
                elif key == "cast_timeout_sec":
                    val = max(0.0, min(120.0, val))
                elif key == "shadow_scan_interval_sec":
                    val = max(0.18, min(3.0, val))
                elif key == "auto_reboot_ram_percent":
                    val = max(0.0, min(95.0, val))
                elif key == "auto_reboot_interval_min":
                    val = max(0.0, min(720.0, val))
                setattr(cfg, key, val)
        for key in ("enable_shadow_filter", "auto_recover_disconnect", "use_memory_sensor", "fast_shadow_filter", "auto_capture_rare"):
            if key in data:
                setattr(cfg, key, bool(data[key]))

    def _resolve_tab_failed_csv(self, tab_csv_path: str, tab_csv_label: str) -> str:
        is_custom = os.path.abspath(tab_csv_path) != os.path.abspath(ACCOUNTS_CSV_PATH)
        if not is_custom:
            return FAILED_ACCOUNTS_CSV_PATH
        return derive_tab_failed_csv_path(DATA_DIR, tab_csv_label, is_custom=True)

    def _get_or_create_session(self, serial: str) -> TabSession:
        key = serial or "__default__"
        if key not in self.sessions:
            feats = _default_features()
            for fid, ov in self.default_feature_overrides.items():
                if fid == "D" and fid in feats and isinstance(ov, dict):
                    for attr in ("name", "param_value", "tap_x", "tap_y", "action_type", "keycode"):
                        if attr in ov and ov[attr] is not None:
                            setattr(feats[fid], attr, ov[attr])
            tab_csv_path = ACCOUNTS_CSV_PATH
            tab_csv_label = "accounts.csv"
            saved_csv = self.tab_csv_map.get(key)
            if saved_csv and saved_csv.get("file"):
                cand_path = os.path.join(DATA_DIR, os.path.basename(saved_csv["file"]))
                if os.path.isfile(cand_path):
                    tab_csv_path = cand_path
                    tab_csv_label = saved_csv.get("label") or os.path.basename(cand_path)
            tab_failed_path = self._resolve_tab_failed_csv(tab_csv_path, tab_csv_label)

            h = HarvestConfig(
                screen_width=960,
                screen_height=540,
                poll_interval_sec=self.default_harvest_cfg.poll_interval_sec,
                match_threshold=self.default_harvest_cfg.match_threshold,
                max_pots=self.default_harvest_cfg.max_pots,
                harvest_delay_sec=self.default_harvest_cfg.harvest_delay_sec,
                plant_delay_sec=self.default_harvest_cfg.plant_delay_sec,
                joystick_x=self.default_harvest_cfg.joystick_x,
                joystick_y=self.default_harvest_cfg.joystick_y,
                joystick_dx=self.default_harvest_cfg.joystick_dx,
                joystick_dy=self.default_harvest_cfg.joystick_dy,
                joystick_hold_ms=self.default_harvest_cfg.joystick_hold_ms,
                walk_max_steps=self.default_harvest_cfg.walk_max_steps,
                scene_diff_threshold=self.default_harvest_cfg.scene_diff_threshold,
                tap_safe_blank_on_popup=self.default_harvest_cfg.tap_safe_blank_on_popup,
                safe_blank_x=self.default_harvest_cfg.safe_blank_x,
                safe_blank_y=self.default_harvest_cfg.safe_blank_y,
                pot_coords=[list(p) for p in self.default_harvest_cfg.pot_coords],
                start_row=self.default_harvest_cfg.start_row,
                end_row=self.default_harvest_cfg.end_row,
                run_checkin_before_harvest=self.default_harvest_cfg.run_checkin_before_harvest,
                use_failed_accounts=self.default_harvest_cfg.use_failed_accounts,
                skip_done_today=self.default_harvest_cfg.skip_done_today,
                min_account_duration_sec=self.default_harvest_cfg.min_account_duration_sec,
                auto_recover_disconnect=self.default_harvest_cfg.auto_recover_disconnect,
                enable_blackbox=self.default_harvest_cfg.enable_blackbox,
                accounts_csv=tab_csv_path,
                results_csv=RESULTS_CSV_PATH,
                failed_accounts_csv=tab_failed_path,
                checkpoint_json=CHECKPOINTS_JSON_PATH,
                restricted_json=RESTRICTED_JSON_PATH,
                csv_label=tab_csv_label,
                templates_dir=TEMPLATES_DIR,
            )
            c = CheckinConfig(
                screen_width=960,
                screen_height=540,
                poll_interval_sec=self.default_checkin_cfg.poll_interval_sec,
                match_threshold=self.default_checkin_cfg.match_threshold,
                account_row=self.default_checkin_cfg.account_row,
                enable_wheel=self.default_checkin_cfg.enable_wheel,
                enable_mail=self.default_checkin_cfg.enable_mail,
                enable_daily_quests=self.default_checkin_cfg.enable_daily_quests,
                enable_today_gift=self.default_checkin_cfg.enable_today_gift,
                enable_little_mouse_event=self.default_checkin_cfg.enable_little_mouse_event,
                enable_snowfield_event=self.default_checkin_cfg.enable_snowfield_event,
                enable_christmas_event=self.default_checkin_cfg.enable_christmas_event,
                enable_fast_growth_event=self.default_checkin_cfg.enable_fast_growth_event,
                enable_play_pass=self.default_checkin_cfg.enable_play_pass,
                enable_shop=self.default_checkin_cfg.enable_shop,
                quest_max_scrolls=self.default_checkin_cfg.quest_max_scrolls,
                gift_max_scrolls=self.default_checkin_cfg.gift_max_scrolls,
                pass_max_swipes=self.default_checkin_cfg.pass_max_swipes,
                shop_max_scrolls=self.default_checkin_cfg.shop_max_scrolls,
                lobby_timeout_sec=self.default_checkin_cfg.lobby_timeout_sec,
                accounts_csv=tab_csv_path,
                templates_dir=TEMPLATES_DIR,
            )
            m = MiningConfig(
                screen_width=960,
                screen_height=540,
                nav_mode=self.default_mining_cfg.nav_mode,
                start_zone=self.default_mining_cfg.start_zone,
                max_rocks=self.default_mining_cfg.max_rocks,
                zone_switch_sec=self.default_mining_cfg.zone_switch_sec,
                zone_switch_sec_obby=self.default_mining_cfg.zone_switch_sec_obby,
                zone_switch_sec_zombie=self.default_mining_cfg.zone_switch_sec_zombie,
                max_mine_sec=self.default_mining_cfg.max_mine_sec,
                max_miss_retries=self.default_mining_cfg.max_miss_retries,
                joystick_x=self.default_mining_cfg.joystick_x,
                joystick_y=self.default_mining_cfg.joystick_y,
                hit_x=self.default_mining_cfg.hit_x,
                hit_y=self.default_mining_cfg.hit_y,
                hammer_slot=self.default_mining_cfg.hammer_slot,
                match_threshold=self.default_mining_cfg.match_threshold,
                auto_reboot_ram_percent=self.default_mining_cfg.auto_reboot_ram_percent,
                auto_reboot_interval_min=self.default_mining_cfg.auto_reboot_interval_min,
                auto_recover_disconnect=self.default_mining_cfg.auto_recover_disconnect,
                templates_dir=TEMPLATES_DIR,
            )
            fi = FishingConfig(
                screen_width=960,
                screen_height=540,
                rod_slot=self.default_fishing_cfg.rod_slot,
                model_name=self.default_fishing_cfg.model_name,
                enable_shadow_filter=self.default_fishing_cfg.enable_shadow_filter,
                shadow_conf=self.default_fishing_cfg.shadow_conf,
                allowed_shadows=list(self.default_fishing_cfg.allowed_shadows),
                catch_action=self.default_fishing_cfg.catch_action,
                sell_rarities=list(self.default_fishing_cfg.sell_rarities),
                keep_crown=self.default_fishing_cfg.keep_crown,
                keep_new=self.default_fishing_cfg.keep_new,
                keep_new_record=self.default_fishing_cfg.keep_new_record,
                max_fish=self.default_fishing_cfg.max_fish,
                cast_timeout_sec=self.default_fishing_cfg.cast_timeout_sec,
                shadow_scan_interval_sec=self.default_fishing_cfg.shadow_scan_interval_sec,
                skip_confirm_hits=self.default_fishing_cfg.skip_confirm_hits,
                cast_x=self.default_fishing_cfg.cast_x,
                cast_y=self.default_fishing_cfg.cast_y,
                reel_x=self.default_fishing_cfg.reel_x,
                reel_y=self.default_fishing_cfg.reel_y,
                use_memory_sensor=self.default_fishing_cfg.use_memory_sensor,
                pull_delay_ms=self.default_fishing_cfg.pull_delay_ms,
                fast_shadow_filter=self.default_fishing_cfg.fast_shadow_filter,
                keep_giant_fish=self.default_fishing_cfg.keep_giant_fish,
                auto_capture_rare=self.default_fishing_cfg.auto_capture_rare,
                auto_reboot_ram_percent=self.default_fishing_cfg.auto_reboot_ram_percent,
                auto_reboot_interval_min=self.default_fishing_cfg.auto_reboot_interval_min,
                auto_recover_disconnect=self.default_fishing_cfg.auto_recover_disconnect,
                templates_dir=TEMPLATES_DIR,
                models_dir=os.path.join(APP_ROOT, "models", "fishing"),
            )
            feats["A"].param_value = h.max_pots
            feats["B"].param_value = int(m.zone_switch_sec_obby or m.zone_switch_sec)
            feats["B"].tap_x = m.hit_x
            feats["B"].tap_y = m.hit_y
            feats["C"].param_value = max(1, int(fi.rod_slot or 2))
            feats["C"].tap_x = fi.cast_x
            feats["C"].tap_y = fi.cast_y
            feats["CHECKIN"].param_value = c.shop_max_scrolls
            self.sessions[key] = TabSession(
                serial=key,
                features=feats,
                harvest_cfg=h,
                checkin_cfg=c,
                mining_cfg=m,
                fishing_cfg=fi,
                accounts_csv=tab_csv_path,
                accounts_csv_label=tab_csv_label,
                failed_accounts_csv=tab_failed_path,
            )
        return self.sessions[key]

    def _active_session_locked(self) -> TabSession:
        return self._get_or_create_session(self.target_serial or "__default__")

    def _client(self) -> ADBClient:
        with self.lock:
            cur_path = self.adb_path
            if self._adb_client_inst is None or self._adb_client_path != cur_path:
                old = self._adb_client_inst
                self._adb_client_inst = ADBClient(cur_path)
                self._adb_client_path = cur_path
            else:
                old = None
            inst = self._adb_client_inst
        if old is not None:
            try:
                old.close_shells()
            except Exception:
                pass
        return inst

    def _disk_watchdog_loop(self) -> None:
        """Kiểm tra dung lượng ổ C định kỳ mỗi 60s; nếu báo đỏ (< 10% trống) sẽ tự dọn an toàn."""
        # Đợi ngắn lúc khởi động để UI/server lên xong trước
        if self._disk_watchdog_stop.wait(5.0):
            return
        while not self._disk_watchdog_stop.is_set():
            try:
                self.disk_guard.check_and_auto_clean(adb_path=self.adb_path, app_root=APP_ROOT)
            except Exception:
                pass
            if self._disk_watchdog_stop.wait(60.0):
                break

    def clean_disk_now(self) -> Dict:
        """Dọn rác ổ C ngay lập tức theo yêu cầu thủ công từ giao diện."""
        return self.disk_guard.run_clean_now(
            adb_path=self.adb_path,
            app_root=APP_ROOT,
            reason="thủ công",
        )

    def shutdown(self) -> None:
        """Dừng toàn bộ tab và đóng sạch Persistent ADB Shell Pool."""
        self._disk_watchdog_stop.set()
        self.toggle_all(False, all_tabs=True)
        with self.lock:
            inst = self._adb_client_inst
        if inst is not None:
            try:
                inst.close_shells()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Nhật ký hệ thống (ADB Log)
    # ------------------------------------------------------------------
    def add_log(self, message: str, serial: Optional[str] = None, level: str = "info") -> None:
        entry = {
            "ts": datetime.now().strftime("%H:%M:%S"),
            "serial": serial or self.target_serial or "system",
            "message": str(message),
            "level": level,  # info | ok | warn | error
        }
        with self.lock:
            self.logs.insert(0, entry)
            del self.logs[250:]

    def clear_logs(self) -> None:
        with self.lock:
            self.logs.clear()

    # ------------------------------------------------------------------
    # Quét & chuyển đổi Tab LDPlayer
    # ------------------------------------------------------------------
    def scan_devices(self) -> List[Dict]:
        if not self.adb_path or not os.path.isfile(self.adb_path):
            detected = find_adb_executable(extra_roots=[APP_ROOT])
            if detected and os.path.isfile(detected):
                with self.lock:
                    self.adb_path = detected
                self._save_config_json()
                self.add_log(f"Đã tự động dò thấy ADB tại: {detected}", level="ok")
            else:
                self.add_log(
                    f"Không tìm thấy adb.exe tại: {self.adb_path or '(trống)'} — Hãy mở LDPlayer rồi bấm Quét lại hoặc nhập đường dẫn thư mục LDPlayer.",
                    level="warn",
                )
                with self.lock:
                    self.devices = []
                return []

        try:
            client = self._client()
            raw = client.list_devices()
            instance_map = client.list_ldplayer_instances()
            result = []
            for idx, dev in enumerate(raw):
                result.append(
                    {
                        "name": client.resolve_device_name(dev.serial, idx, instance_map),
                        "serial": dev.serial,
                        "state": dev.state,
                        "online": dev.state == "device",
                    }
                )

            with self.lock:
                self.devices = result
                for d in result:
                    self._get_or_create_session(d["serial"])
                online = [d for d in result if d["online"]]
                if online:
                    if not any(d["serial"] == self.target_serial for d in online):
                        self.target_serial = online[0]["serial"]
                else:
                    self.target_serial = ""
                active_serial = self.target_serial

            if active_serial:
                size = self._client().get_screen_size(active_serial)
                if size:
                    with self.lock:
                        sess = self._get_or_create_session(active_serial)
                        sess.screen_size = [size[0], size[1]]
                        sess.harvest_cfg.screen_width = size[0]
                        sess.harvest_cfg.screen_height = size[1]
                        sess.checkin_cfg.screen_width = size[0]
                        sess.checkin_cfg.screen_height = size[1]
                        sess.mining_cfg.screen_width = size[0]
                        sess.mining_cfg.screen_height = size[1]
                self.add_log(
                    f"Phát hiện {len(online)} tab LDPlayer online. Đang target: {active_serial}",
                    serial=active_serial,
                    level="ok",
                )
            else:
                self.add_log(
                    "Chưa thấy tab LDPlayer nào bật ADB (Cài đặt → Khác → Gỡ lỗi ADB → Mở kết nối cục bộ).",
                    level="warn",
                )
            return result
        except Exception as exc:
            self.add_log(f"Lỗi quét ADB: {exc}", level="error")
            return []

    def set_target(self, serial: str) -> bool:
        with self.lock:
            found = next((d for d in self.devices if d["serial"] == serial), None)
            if not found:
                return False
            self.target_serial = serial
            sess = self._get_or_create_session(serial)

        try:
            size = self._client().get_screen_size(serial)
            if size:
                with self.lock:
                    sess.screen_size = [size[0], size[1]]
                    sess.harvest_cfg.screen_width = size[0]
                    sess.harvest_cfg.screen_height = size[1]
                    sess.checkin_cfg.screen_width = size[0]
                    sess.checkin_cfg.screen_height = size[1]
                    sess.mining_cfg.screen_width = size[0]
                    sess.mining_cfg.screen_height = size[1]
        except Exception:
            pass

        self.add_log(f"Đã chuyển target sang {found['name']} ({serial})", serial=serial, level="info")
        return True

    def set_adb_path(self, path: str) -> None:
        cleaned = (path or "").strip().strip('"')
        if cleaned and os.path.isdir(cleaned):
            candidate = os.path.join(cleaned, "adb.exe")
            if os.path.isfile(candidate):
                cleaned = candidate
        with self.lock:
            self.adb_path = cleaned
        self._save_config_json()
        self.add_log(f"Đã cập nhật đường dẫn ADB: {self.adb_path}", level="info")
        self.scan_devices()

    # ------------------------------------------------------------------
    # Tài khoản CSV (hỗ trợ gắn file CSV RIÊNG cho từng tab LDPlayer!) — ẩn hoàn toàn mật khẩu
    # ------------------------------------------------------------------
    def get_public_accounts(self, csv_path: Optional[str] = None) -> List[Dict]:
        path = csv_path or ACCOUNTS_CSV_PATH
        records = load_accounts_csv(path)
        return [r.to_public_dict() for r in records]

    def import_accounts_csv(
        self,
        csv_text: str,
        serial: Optional[str] = None,
        filename: str = "",
    ) -> Dict:
        text = (csv_text or "").strip()
        if not text:
            return {"ok": False, "error": "Nội dung CSV trống."}

        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            return {"ok": False, "error": "File CSV thiếu dòng tiêu đề (username,password)."}

        norm_fields = {(f or "").strip().lower() for f in reader.fieldnames}
        if "username" not in norm_fields or "password" not in norm_fields:
            return {"ok": False, "error": "CSV phải có đủ 2 cột 'username' và 'password'."}

        cleaned_rows = []
        for row in reader:
            norm = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            u = norm.get("username", "")
            p = norm.get("password", "")
            if u:
                cleaned_rows.append({"username": u, "password": p})

        if not cleaned_rows:
            return {"ok": False, "error": "Không tìm thấy dòng tài khoản hợp lệ nào trong file CSV."}

        target = (serial or self.target_serial or "").strip()
        is_tab_specific = bool(target and target != "__default__")
        clean_label = os.path.basename((filename or "").strip())

        if is_tab_specific:
            with self.lock:
                sess = self._get_or_create_session(target)
                if sess.features["A"].enabled:
                    return {
                        "ok": False,
                        "error": f"Tab {target} đang chạy Chức năng A — hãy Dừng tab này trước khi Import CSV mới!",
                    }
            stored_name = f"accounts_{_safe_serial_slug(target)}.csv"
            dest_path = os.path.join(DATA_DIR, stored_name)
            display_label = clean_label or stored_name
        else:
            stored_name = "accounts.csv"
            dest_path = ACCOUNTS_CSV_PATH
            display_label = clean_label or "accounts.csv"

        os.makedirs(DATA_DIR, exist_ok=True)
        with open(dest_path, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["username", "password"])
            writer.writeheader()
            writer.writerows(cleaned_rows)

        with self.lock:
            if is_tab_specific:
                sess = self._get_or_create_session(target)
                tab_failed_path = self._resolve_tab_failed_csv(dest_path, display_label)
                sess.accounts_csv = dest_path
                sess.accounts_csv_label = display_label
                sess.failed_accounts_csv = tab_failed_path
                sess.harvest_cfg.accounts_csv = dest_path
                sess.harvest_cfg.failed_accounts_csv = tab_failed_path
                sess.harvest_cfg.csv_label = display_label
                sess.checkin_cfg.accounts_csv = dest_path
                sess.account_progress = [
                    AccountProgress(index=i + 1, username=r["username"]).to_dict()
                    for i, r in enumerate(cleaned_rows)
                ]
                sess.total_acc = len(cleaned_rows)
                sess.current_acc_idx = 0
                self.tab_csv_map[target] = {"file": stored_name, "label": display_label}
            else:
                # Chỉ cập nhật các tab đang dùng file chung data/accounts.csv (không đụng tab có CSV riêng!)
                for sess in self.sessions.values():
                    if os.path.abspath(sess.accounts_csv) == os.path.abspath(ACCOUNTS_CSV_PATH):
                        sess.accounts_csv_label = display_label
                        sess.failed_accounts_csv = FAILED_ACCOUNTS_CSV_PATH
                        sess.harvest_cfg.failed_accounts_csv = FAILED_ACCOUNTS_CSV_PATH
                        sess.harvest_cfg.csv_label = display_label
                        if not sess.features["A"].enabled:
                            sess.account_progress = [
                                AccountProgress(index=i + 1, username=r["username"]).to_dict()
                                for i, r in enumerate(cleaned_rows)
                            ]
                            sess.total_acc = len(cleaned_rows)
                            sess.current_acc_idx = 0

        if is_tab_specific:
            reset_tab_checkpoint(CHECKPOINTS_JSON_PATH, target, csv_label=display_label)
        else:
            reset_tab_checkpoint(CHECKPOINTS_JSON_PATH, "__default__", csv_label=display_label)

        self._save_config_json()
        if is_tab_specific:
            fail_name = os.path.basename(self._resolve_tab_failed_csv(dest_path, display_label))
            self.add_log(
                f"Đã gắn CSV riêng '{display_label}' ({len(cleaned_rows)} acc → data/{stored_name}, file lỗi riêng: data/{fail_name}) cho tab {target}.",
                serial=target,
                level="ok",
            )
        else:
            self.add_log(
                f"Đã Import đè file chung data/accounts.csv thành công ({len(cleaned_rows)} tài khoản; mật khẩu được ẩn an toàn).",
                level="ok",
            )
        return {
            "ok": True,
            "count": len(cleaned_rows),
            "file": stored_name,
            "label": display_label,
            "serial": target,
            "is_custom": is_tab_specific,
        }

    def reset_tab_accounts_csv(self, serial: Optional[str] = None) -> Dict:
        """Đưa tab được chọn quay về dùng file CSV chung data/accounts.csv."""
        target = (serial or self.target_serial or "").strip()
        if not target or target == "__default__":
            return {"ok": False, "error": "Chưa chọn tab LDPlayer cụ thể."}
        records = load_accounts_csv(ACCOUNTS_CSV_PATH)
        with self.lock:
            sess = self._get_or_create_session(target)
            if sess.features["A"].enabled:
                return {
                    "ok": False,
                    "error": f"Tab {target} đang chạy Chức năng A — hãy Dừng tab này trước khi đổi file CSV!",
                }
            sess.accounts_csv = ACCOUNTS_CSV_PATH
            sess.accounts_csv_label = "accounts.csv"
            sess.failed_accounts_csv = FAILED_ACCOUNTS_CSV_PATH
            sess.harvest_cfg.accounts_csv = ACCOUNTS_CSV_PATH
            sess.harvest_cfg.failed_accounts_csv = FAILED_ACCOUNTS_CSV_PATH
            sess.harvest_cfg.csv_label = "accounts.csv"
            sess.checkin_cfg.accounts_csv = ACCOUNTS_CSV_PATH
            sess.account_progress = [
                AccountProgress(index=r.index, username=r.username).to_dict()
                for r in records
            ]
            sess.total_acc = len(records)
            sess.current_acc_idx = 0
            self.tab_csv_map.pop(target, None)
        reset_tab_checkpoint(CHECKPOINTS_JSON_PATH, target, csv_label="accounts.csv")
        self._save_config_json()
        self.add_log(
            f"Tab {target} đã chuyển về dùng file CSV chung data/accounts.csv ({len(records)} acc).",
            serial=target,
            level="info",
        )
        return {"ok": True, "count": len(records)}

    # ------------------------------------------------------------------
    # Checkpoint theo ngày + Đánh dấu DONE thủ công + File lỗi riêng từng tab
    # ------------------------------------------------------------------
    def _resolve_target_serial(self, serial: Optional[str] = None) -> str:
        return (serial or self.target_serial or "__default__").strip() or "__default__"

    def get_tab_failed_csv_path(self, serial: Optional[str] = None) -> str:
        with self.lock:
            sess = self._get_or_create_session(self._resolve_target_serial(serial))
            return sess.failed_accounts_csv or FAILED_ACCOUNTS_CSV_PATH

    def clear_tab_failed_accounts(self, serial: Optional[str] = None) -> Dict:
        target = self._resolve_target_serial(serial)
        with self.lock:
            sess = self._get_or_create_session(target)
            fail_path = sess.failed_accounts_csv or FAILED_ACCOUNTS_CSV_PATH
        clear_failed_accounts(fail_path)
        fname = os.path.basename(fail_path)
        self.add_log(
            f"Đã xóa sạch danh sách tài khoản lỗi của tab (data/{fname})",
            serial=None if target == "__default__" else target,
            level="info",
        )
        return {"ok": True, "file": fname}

    def set_account_done(
        self,
        username: str,
        done: bool,
        serial: Optional[str] = None,
    ) -> Dict:
        """Đánh dấu hoặc bỏ đánh dấu DONE thủ công cho 1 tài khoản của tab đang chọn."""
        u_clean = (username or "").strip()
        if not u_clean:
            return {"ok": False, "error": "Thiếu tên tài khoản (username)."}
        target = self._resolve_target_serial(serial)
        with self.lock:
            sess = self._get_or_create_session(target)
            csv_label = sess.accounts_csv_label or os.path.basename(sess.accounts_csv or ACCOUNTS_CSV_PATH)
            fail_path = sess.failed_accounts_csv or FAILED_ACCOUNTS_CSV_PATH

        if done:
            mark_checkpoint_done(
                CHECKPOINTS_JSON_PATH,
                target,
                u_clean,
                csv_label=csv_label,
                source="manual",
                status="Xong (Thủ công)",
                note="Đánh dấu thủ công",
            )
            remove_failed_account(fail_path, u_clean)
        else:
            unmark_checkpoint_done(CHECKPOINTS_JSON_PATH, target, u_clean)

        # Đồng bộ luôn bộ đệm progress trong RAM nếu acc đó không đang chạy
        with self.lock:
            sess = self._get_or_create_session(target)
            for item in sess.account_progress:
                if item.get("username") == u_clean and item.get("status") != "Đang chạy":
                    if done:
                        item["status"] = "Xong (Thủ công)"
                        item["note"] = "Đánh dấu thủ công"
                        item["updated_at"] = datetime.now().strftime("%H:%M:%S")
                    else:
                        item["status"] = "Chờ"
                        item["note"] = ""
                        item["updated_at"] = ""

        self.add_log(
            f"{'Đánh dấu DONE thủ công' if done else 'Bỏ đánh dấu DONE'} tài khoản '{u_clean}'",
            serial=None if target == "__default__" else target,
            level="ok" if done else "info",
        )
        return {"ok": True, "username": u_clean, "done": bool(done)}

    def mark_accounts_range_done(
        self,
        start_row: int,
        end_row: int,
        done: bool = True,
        serial: Optional[str] = None,
    ) -> Dict:
        """Đánh dấu hoặc bỏ đánh dấu DONE thủ công hàng loạt theo khoảng dòng 1-based của tab."""
        try:
            s_idx = int(start_row)
            e_idx = int(end_row)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Khoảng dòng phải là số nguyên hợp lệ."}
        if s_idx < 1 or e_idx < s_idx:
            return {"ok": False, "error": "Khoảng dòng không hợp lệ (cần: 1 ≤ Từ dòng ≤ Đến dòng)."}

        target = self._resolve_target_serial(serial)
        with self.lock:
            sess = self._get_or_create_session(target)
            csv_path = sess.accounts_csv or ACCOUNTS_CSV_PATH
            csv_label = sess.accounts_csv_label or os.path.basename(csv_path)
            fail_path = sess.failed_accounts_csv or FAILED_ACCOUNTS_CSV_PATH

        records = load_accounts_csv(csv_path)
        chosen = [r.username for r in records if s_idx <= r.index <= e_idx]
        if not chosen:
            return {"ok": False, "error": f"Không có tài khoản nào trong khoảng dòng #{s_idx} → #{e_idx}."}

        mark_checkpoint_range(
            CHECKPOINTS_JSON_PATH,
            target,
            chosen,
            done=bool(done),
            csv_label=csv_label,
            source="manual",
            note="Đánh dấu thủ công",
        )
        if done:
            for u in chosen:
                remove_failed_account(fail_path, u)

        chosen_set = set(chosen)
        now_t = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            sess = self._get_or_create_session(target)
            for item in sess.account_progress:
                if item.get("username") in chosen_set and item.get("status") != "Đang chạy":
                    if done:
                        item["status"] = "Xong (Thủ công)"
                        item["note"] = "Đánh dấu thủ công"
                        item["updated_at"] = now_t
                    else:
                        item["status"] = "Chờ"
                        item["note"] = ""
                        item["updated_at"] = ""

        self.add_log(
            f"{'Đã đánh dấu DONE thủ công' if done else 'Đã bỏ DONE'} {len(chosen)} tài khoản (#{s_idx} → #{e_idx})",
            serial=None if target == "__default__" else target,
            level="ok" if done else "info",
        )
        return {"ok": True, "count": len(chosen), "start_row": s_idx, "end_row": e_idx, "done": bool(done)}

    def reset_tab_daily_progress(self, serial: Optional[str] = None) -> Dict:
        """Reset toàn bộ tiến độ DONE hôm nay của riêng 1 tab (để chạy lại từ đầu trong cùng ngày)."""
        target = self._resolve_target_serial(serial)
        with self.lock:
            sess = self._get_or_create_session(target)
            if sess.features["A"].enabled:
                return {
                    "ok": False,
                    "error": f"Tab {target} đang chạy Chức năng A — hãy Dừng tab này trước khi Reset tiến độ hôm nay!",
                }
            csv_label = sess.accounts_csv_label or os.path.basename(sess.accounts_csv or ACCOUNTS_CSV_PATH)
            sess.account_progress = []
            sess.current_acc_idx = 0
            sess.current_username = ""

        reset_tab_checkpoint(CHECKPOINTS_JSON_PATH, target, csv_label=csv_label)
        self.add_log(
            f"Đã reset tiến độ DONE hôm nay của tab ({csv_label}) — lần bật tới sẽ chạy lại từ tài khoản #1.",
            serial=None if target == "__default__" else target,
            level="info",
        )
        return {"ok": True, "serial": target}

    # ------------------------------------------------------------------
    # Quản lý 16 ảnh mẫu OpenCV (templates/<key>.png)
    # ------------------------------------------------------------------
    def crop_template(
        self,
        key: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        serial: Optional[str] = None,
    ) -> Dict:
        if key not in VALID_TEMPLATE_KEYS:
            return {"ok": False, "error": f"Tên ảnh mẫu không hợp lệ: {key}"}

        target = serial or self.target_serial
        if not target:
            return {"ok": False, "error": "Chưa có tab LDPlayer đang target để cắt ảnh mẫu."}

        with self.lock:
            sess = self._get_or_create_session(target)
            png_bytes = sess.last_png

        if not png_bytes:
            try:
                png_bytes = self.capture_png(target)
            except Exception as exc:
                return {"ok": False, "error": f"Không chụp được màn hình nền: {exc}"}

        save_path = os.path.join(TEMPLATES_DIR, f"{key}.png")
        try:
            w, h = vision.crop_and_save_template(png_bytes, x1, y1, x2, y2, save_path)
            self.add_log(
                f"Đã cắt và lưu ảnh mẫu templates/{key}.png ({w}×{h}px)",
                serial=target,
                level="ok",
            )
            return {
                "ok": True,
                "key": key,
                "size": [w, h],
                "templates": vision.list_template_status(TEMPLATES_DIR),
            }
        except Exception as exc:
            self.add_log(f"Lỗi cắt ảnh mẫu {key}: {exc}", serial=target, level="error")
            return {"ok": False, "error": str(exc)}

    def delete_template(self, key: str) -> Dict:
        if key not in VALID_TEMPLATE_KEYS:
            return {"ok": False, "error": "Tên ảnh mẫu không hợp lệ."}
        path = os.path.join(TEMPLATES_DIR, f"{key}.png")
        if os.path.isfile(path):
            os.remove(path)
            self.add_log(f"Đã xóa ảnh mẫu templates/{key}.png", level="info")
        return {"ok": True, "templates": vision.list_template_status(TEMPLATES_DIR)}

    # ------------------------------------------------------------------
    # Workers chạy nền độc lập theo từng serial
    # ------------------------------------------------------------------
    def _feature_checkin_worker(
        self,
        serial: str,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        with self.lock:
            sess = self._get_or_create_session(serial)
            c_cfg = CheckinConfig(
                screen_width=sess.screen_size[0],
                screen_height=sess.screen_size[1],
                poll_interval_sec=sess.checkin_cfg.poll_interval_sec,
                match_threshold=sess.checkin_cfg.match_threshold,
                account_row=sess.checkin_cfg.account_row,
                enable_wheel=sess.checkin_cfg.enable_wheel,
                enable_mail=sess.checkin_cfg.enable_mail,
                enable_daily_quests=sess.checkin_cfg.enable_daily_quests,
                enable_today_gift=sess.checkin_cfg.enable_today_gift,
                enable_little_mouse_event=sess.checkin_cfg.enable_little_mouse_event,
                enable_snowfield_event=sess.checkin_cfg.enable_snowfield_event,
                enable_christmas_event=sess.checkin_cfg.enable_christmas_event,
                enable_fast_growth_event=sess.checkin_cfg.enable_fast_growth_event,
                enable_play_pass=sess.checkin_cfg.enable_play_pass,
                enable_shop=sess.checkin_cfg.enable_shop,
                quest_max_scrolls=sess.checkin_cfg.quest_max_scrolls,
                gift_max_scrolls=sess.checkin_cfg.gift_max_scrolls,
                pass_max_swipes=sess.checkin_cfg.pass_max_swipes,
                shop_max_scrolls=sess.checkin_cfg.shop_max_scrolls,
                lobby_timeout_sec=sess.checkin_cfg.lobby_timeout_sec,
                lobby_settle_sec=sess.checkin_cfg.lobby_settle_sec,
                accounts_csv=sess.accounts_csv,
                templates_dir=TEMPLATES_DIR,
            )

        def on_progress(data: Dict) -> None:
            with self.lock:
                s = self._get_or_create_session(serial)
                s.checkin_state = data["state"]
                s.checkin_summary = data
                s.features["CHECKIN"].last_run = f"{data['state']} • {data.get('status', '')}"

        try:
            wf = CheckinWorkflow(
                adb=self._client(),
                serial=serial,
                config=c_cfg,
                stop_event=stop_event,
                log_cb=self.add_log,
                progress_cb=on_progress,
                pause_event=pause_event,
            )
            wf.run()
        except Exception as exc:
            self.add_log(f"Chức năng Điểm danh lỗi không mong muốn: {exc}", serial=serial, level="error")
        finally:
            now_str = datetime.now().strftime("%H:%M:%S")
            with self.lock:
                s = self._get_or_create_session(serial)
                s.features["CHECKIN"].enabled = False
                s.features["CHECKIN"].paused = False
                s.features["CHECKIN"].run_count += 1
                s.features["CHECKIN"].last_run = f"{s.checkin_state} ({now_str})"
                s.stop_events.pop("CHECKIN", None)
                s.pause_events.pop("CHECKIN", None)

    def _feature_a_worker(
        self,
        serial: str,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        with self.lock:
            sess = self._get_or_create_session(serial)
            h_cfg = HarvestConfig(
                screen_width=sess.screen_size[0],
                screen_height=sess.screen_size[1],
                poll_interval_sec=sess.harvest_cfg.poll_interval_sec,
                match_threshold=sess.harvest_cfg.match_threshold,
                max_pots=sess.harvest_cfg.max_pots,
                harvest_delay_sec=sess.harvest_cfg.harvest_delay_sec,
                plant_delay_sec=sess.harvest_cfg.plant_delay_sec,
                joystick_x=sess.harvest_cfg.joystick_x,
                joystick_y=sess.harvest_cfg.joystick_y,
                joystick_dx=sess.harvest_cfg.joystick_dx,
                joystick_dy=sess.harvest_cfg.joystick_dy,
                joystick_hold_ms=sess.harvest_cfg.joystick_hold_ms,
                walk_max_steps=sess.harvest_cfg.walk_max_steps,
                scene_diff_threshold=sess.harvest_cfg.scene_diff_threshold,
                tap_safe_blank_on_popup=sess.harvest_cfg.tap_safe_blank_on_popup,
                safe_blank_x=sess.harvest_cfg.safe_blank_x,
                safe_blank_y=sess.harvest_cfg.safe_blank_y,
                pot_coords=[list(p) for p in sess.harvest_cfg.pot_coords],
                start_row=sess.harvest_cfg.start_row,
                end_row=sess.harvest_cfg.end_row,
                run_checkin_before_harvest=sess.harvest_cfg.run_checkin_before_harvest,
                use_failed_accounts=sess.harvest_cfg.use_failed_accounts,
                skip_done_today=sess.harvest_cfg.skip_done_today,
                min_account_duration_sec=sess.harvest_cfg.min_account_duration_sec,
                auto_recover_disconnect=sess.harvest_cfg.auto_recover_disconnect,
                enable_blackbox=sess.harvest_cfg.enable_blackbox,
                accounts_csv=sess.accounts_csv,
                results_csv=RESULTS_CSV_PATH,
                failed_accounts_csv=sess.failed_accounts_csv or FAILED_ACCOUNTS_CSV_PATH,
                checkpoint_json=CHECKPOINTS_JSON_PATH,
                restricted_json=RESTRICTED_JSON_PATH,
                csv_label=sess.accounts_csv_label or os.path.basename(sess.accounts_csv or ACCOUNTS_CSV_PATH),
                templates_dir=TEMPLATES_DIR,
            )
            c_cfg = CheckinConfig(
                screen_width=sess.screen_size[0],
                screen_height=sess.screen_size[1],
                poll_interval_sec=sess.checkin_cfg.poll_interval_sec,
                match_threshold=sess.checkin_cfg.match_threshold,
                account_row=0,
                enable_wheel=sess.checkin_cfg.enable_wheel,
                enable_mail=sess.checkin_cfg.enable_mail,
                enable_daily_quests=sess.checkin_cfg.enable_daily_quests,
                enable_today_gift=sess.checkin_cfg.enable_today_gift,
                enable_little_mouse_event=sess.checkin_cfg.enable_little_mouse_event,
                enable_snowfield_event=sess.checkin_cfg.enable_snowfield_event,
                enable_christmas_event=sess.checkin_cfg.enable_christmas_event,
                enable_fast_growth_event=sess.checkin_cfg.enable_fast_growth_event,
                enable_play_pass=sess.checkin_cfg.enable_play_pass,
                enable_shop=sess.checkin_cfg.enable_shop,
                quest_max_scrolls=sess.checkin_cfg.quest_max_scrolls,
                gift_max_scrolls=sess.checkin_cfg.gift_max_scrolls,
                pass_max_swipes=sess.checkin_cfg.pass_max_swipes,
                shop_max_scrolls=sess.checkin_cfg.shop_max_scrolls,
                lobby_timeout_sec=sess.checkin_cfg.lobby_timeout_sec,
                lobby_settle_sec=sess.checkin_cfg.lobby_settle_sec,
                accounts_csv=sess.accounts_csv,
                templates_dir=TEMPLATES_DIR,
            )

        def on_checkin_progress(data: Dict) -> None:
            with self.lock:
                s = self._get_or_create_session(serial)
                s.checkin_state = data["state"]
                s.checkin_summary = data
                s.features["CHECKIN"].last_run = f"Combo • {data['state']}"

        def on_progress(data: Dict) -> None:
            with self.lock:
                s = self._get_or_create_session(serial)
                s.fsm_state = data["state"]
                s.current_acc_idx = data["current_acc_idx"]
                s.total_acc = data["total_acc"]
                s.current_username = data["current_username"]
                s.harvested_total = data["harvested_total"]
                s.planted_total = data["planted_total"]
                s.account_progress = data["accounts"]
                s.features["A"].last_run = f"{data['state']} • Acc {data['current_acc_idx']}/{data['total_acc']}"

        try:
            wf = HarvestWorkflow(
                adb=self._client(),
                serial=serial,
                config=h_cfg,
                stop_event=stop_event,
                log_cb=self.add_log,
                progress_cb=on_progress,
                checkin_config=c_cfg,
                checkin_progress_cb=on_checkin_progress,
                pause_event=pause_event,
            )
            wf.run()
        except Exception as exc:
            self.add_log(f"Chức năng A lỗi không mong muốn: {exc}", serial=serial, level="error")
        finally:
            now_str = datetime.now().strftime("%H:%M:%S")
            with self.lock:
                s = self._get_or_create_session(serial)
                s.features["A"].enabled = False
                s.features["A"].paused = False
                s.features["A"].run_count += 1
                s.features["A"].last_run = f"{s.fsm_state} ({now_str})"
                s.stop_events.pop("A", None)
                s.pause_events.pop("A", None)

    def _feature_b_mining_worker(
        self,
        serial: str,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        with self.lock:
            sess = self._get_or_create_session(serial)
            m = sess.mining_cfg
            m_cfg = MiningConfig(
                screen_width=sess.screen_size[0],
                screen_height=sess.screen_size[1],
                nav_mode=m.nav_mode,
                start_zone=m.start_zone,
                max_rocks=m.max_rocks,
                zone_switch_sec=m.zone_switch_sec,
                zone_switch_sec_obby=m.zone_switch_sec_obby,
                zone_switch_sec_zombie=m.zone_switch_sec_zombie,
                max_mine_sec=m.max_mine_sec,
                max_miss_retries=m.max_miss_retries,
                joystick_x=m.joystick_x,
                joystick_y=m.joystick_y,
                hit_x=m.hit_x,
                hit_y=m.hit_y,
                hammer_slot=m.hammer_slot,
                match_threshold=m.match_threshold,
                auto_reboot_ram_percent=m.auto_reboot_ram_percent,
                auto_reboot_interval_min=m.auto_reboot_interval_min,
                auto_recover_disconnect=m.auto_recover_disconnect,
                templates_dir=TEMPLATES_DIR,
            )

        def on_mining_progress(data: Dict) -> None:
            with self.lock:
                s = self._get_or_create_session(serial)
                s.mining_state = data["last_state"]
                s.mining_summary = data
                s.features["B"].last_run = f"{data['zone_label']} • Đá:{data['rocks_mined']} • Sửa:{data['repairs_done']}"

        try:
            wf = MiningWorkflow(
                adb=self._client(),
                serial=serial,
                config=m_cfg,
                stop_event=stop_event,
                log_cb=self.add_log,
                progress_cb=on_mining_progress,
                pause_event=pause_event,
            )
            wf.run()
        except Exception as exc:
            self.add_log(f"Chức năng B (Đập đá) lỗi không mong muốn: {exc}", serial=serial, level="error")
        finally:
            now_str = datetime.now().strftime("%H:%M:%S")
            with self.lock:
                s = self._get_or_create_session(serial)
                s.features["B"].enabled = False
                s.features["B"].paused = False
                s.features["B"].run_count += 1
                s.features["B"].last_run = f"Đá:{s.mining_summary.get('rocks_mined', 0)} ({now_str})"
                s.stop_events.pop("B", None)
                s.pause_events.pop("B", None)

    def _feature_c_fishing_worker(
        self,
        serial: str,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        with self.lock:
            sess = self._get_or_create_session(serial)
            fi = sess.fishing_cfg
            fi_cfg = FishingConfig(
                screen_width=sess.screen_size[0],
                screen_height=sess.screen_size[1],
                rod_slot=fi.rod_slot,
                model_name=fi.model_name,
                enable_shadow_filter=fi.enable_shadow_filter,
                shadow_conf=fi.shadow_conf,
                allowed_shadows=list(fi.allowed_shadows),
                catch_action=fi.catch_action,
                sell_rarities=list(fi.sell_rarities),
                keep_crown=fi.keep_crown,
                keep_new=fi.keep_new,
                keep_new_record=fi.keep_new_record,
                max_fish=fi.max_fish,
                cast_timeout_sec=fi.cast_timeout_sec,
                shadow_scan_interval_sec=fi.shadow_scan_interval_sec,
                skip_confirm_hits=fi.skip_confirm_hits,
                cast_x=fi.cast_x,
                cast_y=fi.cast_y,
                reel_x=fi.reel_x,
                reel_y=fi.reel_y,
                use_memory_sensor=fi.use_memory_sensor,
                pull_delay_ms=fi.pull_delay_ms,
                fast_shadow_filter=fi.fast_shadow_filter,
                keep_giant_fish=fi.keep_giant_fish,
                auto_capture_rare=fi.auto_capture_rare,
                auto_reboot_ram_percent=fi.auto_reboot_ram_percent,
                auto_reboot_interval_min=fi.auto_reboot_interval_min,
                auto_recover_disconnect=fi.auto_recover_disconnect,
                templates_dir=TEMPLATES_DIR,
                models_dir=os.path.join(APP_ROOT, "models", "fishing"),
            )

        def on_fishing_progress(data: Dict) -> None:
            with self.lock:
                s = self._get_or_create_session(serial)
                s.fishing_state = data["last_state"]
                s.fishing_summary = data
                s.features["C"].last_run = (
                    f"{'RAM' if data.get('sensor_mode') == 'memory' else 'VIS'} • {data['model_name']} • Cá:{data['fish_caught']} • Thẻ:{data.get('cards_opened', 0)} • Bỏ:{data['shadows_skipped']}"
                )

        try:
            wf = FishingWorkflow(
                adb=self._client(),
                serial=serial,
                config=fi_cfg,
                stop_event=stop_event,
                log_cb=self.add_log,
                progress_cb=on_fishing_progress,
                pause_event=pause_event,
            )
            wf.run()
        except Exception as exc:
            self.add_log(f"Chức năng C (Câu cá) lỗi không mong muốn: {exc}", serial=serial, level="error")
        finally:
            now_str = datetime.now().strftime("%H:%M:%S")
            with self.lock:
                s = self._get_or_create_session(serial)
                s.features["C"].enabled = False
                s.features["C"].paused = False
                s.features["C"].run_count += 1
                s.features["C"].last_run = f"Cá:{s.fishing_summary.get('fish_caught', 0)} ({now_str})"
                s.stop_events.pop("C", None)
                s.pause_events.pop("C", None)

    def _generic_feature_worker(self, serial: str, feat_id: str, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            with self.lock:
                sess = self._get_or_create_session(serial)
                feat = sess.features[feat_id]
                interval_sec = (
                    max(0.15, feat.param_value / 1000.0)
                    if feat.param_unit == "ms"
                    else max(0.5, float(feat.param_value))
                )
                action_type = feat.action_type
                tx, ty, keycode = feat.tap_x, feat.tap_y, feat.keycode

            try:
                client = self._client()
                if action_type == "tap":
                    client.tap(serial, tx, ty)
                    detail = f"Tap nền ({tx}, {ty})"
                else:
                    client.keyevent(serial, keycode)
                    detail = f"Phím {keycode}"

                now_str = datetime.now().strftime("%H:%M:%S")
                with self.lock:
                    sess = self._get_or_create_session(serial)
                    sess.features[feat_id].run_count += 1
                    sess.features[feat_id].last_run = f"Lúc {now_str}"
                self.add_log(f"Chức năng {feat_id} → {detail} — Thành công", serial=serial, level="ok")
            except Exception as exc:
                self.add_log(f"Chức năng {feat_id} lỗi: {exc}", serial=serial, level="error")

            if stop_event.wait(interval_sec):
                break

    def toggle_feature(
        self,
        feat_id: str,
        enabled: Optional[bool] = None,
        serial: Optional[str] = None,
    ) -> Optional[Dict]:
        with self.lock:
            target = serial or self.target_serial
            if not target:
                return None
            sess = self._get_or_create_session(target)
            if feat_id not in sess.features:
                return None

            feat = sess.features[feat_id]
            next_state = (not feat.enabled) if enabled is None else bool(enabled)
            if next_state == feat.enabled:
                return asdict(feat)

            # Tránh bật đồng thời Điểm danh và Thu hoạch A trên cùng 1 tab (tranh giành thao tác)
            if next_state and feat_id == "CHECKIN" and sess.features["A"].enabled:
                return {"__conflict__": "Tab này đang chạy Chức năng A. Muốn chạy nối tiếp Điểm danh → Thu hoạch, hãy tích 'Điểm danh trước khi Thu hoạch' ngay trên Chức năng A rồi bật A!"}
            if next_state and feat_id == "A" and sess.features["CHECKIN"].enabled:
                return {"__conflict__": "Tab này đang chạy Điểm danh lẻ. Muốn chạy nối tiếp Điểm danh → Thu hoạch cho cả CSV, hãy tắt ĐD, tích 'Điểm danh trước khi Thu hoạch' trên thẻ A rồi bật A!"}
            if next_state and feat_id == "B" and (sess.features["A"].enabled or sess.features["CHECKIN"].enabled or sess.features["C"].enabled):
                return {"__conflict__": "Tab này đang chạy Chức năng khác (A / Điểm danh / Câu cá). Hãy tắt trước khi bật Chức năng B (Đập đá)!"}
            if next_state and feat_id == "C" and (sess.features["A"].enabled or sess.features["CHECKIN"].enabled or sess.features["B"].enabled):
                return {"__conflict__": "Tab này đang chạy Chức năng khác (A / Điểm danh / Đập đá). Hãy tắt trước khi bật Chức năng C (Câu cá)!"}
            if next_state and feat_id in ("A", "CHECKIN") and (sess.features["B"].enabled or sess.features["C"].enabled):
                return {"__conflict__": "Tab này đang chạy Đập đá (B) hoặc Câu cá (C). Hãy tắt trước khi bật A / Điểm danh!"}

            feat.enabled = next_state
            feat.paused = False
            if next_state:
                ev = threading.Event()
                pev = threading.Event()
                sess.stop_events[feat_id] = ev
                sess.pause_events[feat_id] = pev
                if feat_id == "CHECKIN":
                    worker_fn = self._feature_checkin_worker
                    worker_args = (target, ev, pev)
                elif feat_id == "A":
                    worker_fn = self._feature_a_worker
                    worker_args = (target, ev, pev)
                elif feat_id == "B":
                    worker_fn = self._feature_b_mining_worker
                    worker_args = (target, ev, pev)
                elif feat_id == "C":
                    worker_fn = self._feature_c_fishing_worker
                    worker_args = (target, ev, pev)
                else:
                    worker_fn = self._generic_feature_worker
                    worker_args = (target, feat_id, ev)
                threading.Thread(target=worker_fn, args=worker_args, daemon=True).start()
            else:
                pev = sess.pause_events.pop(feat_id, None)
                if pev:
                    pev.clear()
                ev = sess.stop_events.pop(feat_id, None)
                if ev:
                    ev.set()

            snapshot = asdict(feat)

        self.add_log(
            f"Chức năng {feat_id} → {'ĐÃ BẬT' if next_state else 'ĐÃ TẮT'}",
            serial=target,
            level="ok" if next_state else "info",
        )
        return snapshot

    def pause_feature(
        self,
        feat_id: str,
        paused: Optional[bool] = None,
        serial: Optional[str] = None,
    ) -> Optional[Dict]:
        """Tạm dừng / Tiếp tục Chức năng đang chạy (giữ nguyên đúng acc & trạng thái FSM hiện tại)."""
        with self.lock:
            target = serial or self.target_serial
            if not target:
                return None
            sess = self._get_or_create_session(target)
            if feat_id not in sess.features:
                return None
            feat = sess.features[feat_id]
            if not feat.enabled:
                return {"__conflict__": "Chức năng này chưa chạy nên không thể tạm dừng."}
            pev = sess.pause_events.get(feat_id)
            if pev is None:
                return {"__conflict__": "Chức năng này không hỗ trợ tạm dừng."}
            next_paused = (not feat.paused) if paused is None else bool(paused)
            feat.paused = next_paused
            if next_paused:
                pev.set()
            else:
                pev.clear()
            snapshot = asdict(feat)

        self.add_log(
            f"Chức năng {feat_id} → {'TẠM DỪNG (có thể thao tác tay, xong bấm Tiếp tục)' if next_paused else 'TIẾP TỤC CHẠY'}",
            serial=target,
            level="warn" if next_paused else "ok",
        )
        return snapshot

    def toggle_all(self, enabled: bool, all_tabs: bool = False) -> None:
        if enabled:
            target = self.target_serial
            if not target:
                self.add_log("Chưa có tab LDPlayer nào đang kết nối để bật chức năng.", level="warn")
                return
            # Bật A + D (tránh bật đồng thời B/C gây xung đột với A trên cùng 1 tab)
            for fid in ("A", "D"):
                self.toggle_feature(fid, enabled=True, serial=target)
        else:
            with self.lock:
                serials = (
                    [s for s in self.sessions.keys() if s != "__default__"]
                    if all_tabs
                    else ([self.target_serial] if self.target_serial else [])
                )
            for ser in serials:
                for fid in ("CHECKIN", "A", "B", "C", "D"):
                    self.toggle_feature(fid, enabled=False, serial=ser)

    def fleet_action(self, action: str, serial: Optional[str] = None) -> Dict:
        """
        Điều khiển đồng loạt toàn đội (Fleet Command):
        - start_a_all / start_b_all: bật A (hoặc B) trên mọi tab online chưa xung đột.
        - pause_all / resume_all / stop_all: tạm dừng / tiếp tục / dừng toàn bộ các tab.
        - sort_windows: sắp xếp gọn cửa sổ LDPlayer qua `ldconsole sortwnd`.
        - restart_tab: khởi động lại đúng 1 tab LDPlayer đang chọn (xả RAM / gỡ treo) trên thread nền.
        """
        act = (action or "").strip().lower()
        with self.lock:
            online_serials = [d["serial"] for d in self.devices if d.get("online")]
            all_serials = [s for s in self.sessions.keys() if s != "__default__"]
            target = (serial or self.target_serial or "").strip()

        if act in ("start_a_all", "start_b_all"):
            fid = "A" if act == "start_a_all" else "B"
            if not online_serials:
                return {"ok": False, "error": "Chưa có tab LDPlayer online nào để bật toàn đội."}
            started = 0
            skipped = 0
            for ser in online_serials:
                res = self.toggle_feature(fid, enabled=True, serial=ser)
                if isinstance(res, dict) and "__conflict__" not in res and res.get("enabled"):
                    started += 1
                else:
                    skipped += 1
            self.add_log(
                f"Fleet Command: Đã bật Chức năng {fid} trên {started}/{len(online_serials)} tab online"
                + (f" (bỏ qua {skipped} tab đang bận chức năng khác)" if skipped else ""),
                level="ok" if started else "warn",
            )
            return {"ok": True, "action": act, "started": started, "skipped": skipped}

        if act in ("pause_all", "resume_all"):
            want_pause = act == "pause_all"
            affected = 0
            for ser in all_serials:
                for fid in ("CHECKIN", "A", "B", "C"):
                    res = self.pause_feature(fid, paused=want_pause, serial=ser)
                    if isinstance(res, dict) and "__conflict__" not in res:
                        affected += 1
            self.add_log(
                f"Fleet Command: Đã {'TẠM DỪNG' if want_pause else 'TIẾP TỤC'} {affected} luồng đang chạy trên toàn đội.",
                level="warn" if want_pause else "ok",
            )
            return {"ok": True, "action": act, "affected": affected}

        if act == "stop_all":
            self.toggle_all(enabled=False, all_tabs=True)
            return {"ok": True, "action": act}

        if act == "sort_windows":
            ok = self._client().sort_ldplayer_windows()
            if ok:
                self.add_log("Fleet Command: Đã sắp xếp gọn các cửa sổ LDPlayer (ldconsole sortwnd).", level="ok")
                return {"ok": True, "action": act}
            self.add_log("Không tìm thấy ldconsole.exe để sắp xếp cửa sổ LDPlayer.", level="warn")
            return {"ok": False, "error": "Không tìm thấy ldconsole.exe cùng thư mục adb.exe."}

        if act == "restart_tab":
            if not target:
                return {"ok": False, "error": "Chưa chọn tab LDPlayer nào để khởi động lại."}
            with self.lock:
                if target in self._rebooting_serials:
                    return {"ok": False, "error": f"Tab {target} đang trong hàng đợi khởi động lại, vui lòng chờ xong!"}
                other_rebooting = bool(self._rebooting_serials)
                self._rebooting_serials.add(target)
            # Dừng các luồng đang chạy trên tab này trước khi reboot
            for fid in ("CHECKIN", "A", "B", "C", "D"):
                self.toggle_feature(fid, enabled=False, serial=target)
            if other_rebooting:
                self.add_log(
                    f"Tab khác đang khởi động lại -> tab {target} xếp hàng chờ tới lượt (chống lỗi ổ ảo InvalidMedium)...",
                    serial=target,
                    level="warn",
                )
            else:
                self.add_log(f"Đang khởi động lại tab {target} (chờ tắt hẳn VirtualBox rồi bật lại)...", serial=target, level="warn")

            def _do_reboot(ser: str) -> None:
                try:
                    ok_rb = self._client().restart_ldplayer_instance(ser, wait_boot_sec=110.0)
                    if ok_rb:
                        self.add_log(f"Tab {ser} đã khởi động lại sạch RAM và online trở lại!", serial=ser, level="ok")
                        self.scan_devices()
                    else:
                        self.add_log(f"Không thể tự khởi động lại tab {ser} (kiểm tra ldconsole.exe / quyền).", serial=ser, level="error")
                finally:
                    with self.lock:
                        self._rebooting_serials.discard(ser)

            threading.Thread(target=_do_reboot, args=(target,), daemon=True).start()
            return {"ok": True, "action": act, "serial": target}

        return {"ok": False, "error": f"Lệnh Fleet không hỗ trợ: {action}"}

    def update_feature_config(self, feat_id: str, payload: Dict, serial: Optional[str] = None) -> Optional[Dict]:
        with self.lock:
            target = serial or self.target_serial or "__default__"
            sess = self._get_or_create_session(target)
            if feat_id not in sess.features:
                return None

            feat = sess.features[feat_id]
            if "name" in payload and str(payload["name"]).strip():
                feat.name = str(payload["name"]).strip()
            if "param_value" in payload and str(payload["param_value"]).strip() != "":
                feat.param_value = max(1, int(payload["param_value"]))
            if "tap_x" in payload and str(payload["tap_x"]).strip() != "":
                feat.tap_x = max(0, int(payload["tap_x"]))
            if "tap_y" in payload and str(payload["tap_y"]).strip() != "":
                feat.tap_y = max(0, int(payload["tap_y"]))
            if "action_type" in payload and payload["action_type"] in ("tap", "key", "fsm_harvest", "fsm_checkin", "fsm_mining", "fsm_fishing"):
                feat.action_type = payload["action_type"]
            if "keycode" in payload and str(payload["keycode"]).strip():
                feat.keycode = str(payload["keycode"]).strip()

            if feat_id == "CHECKIN":
                if "shop_max_scrolls" not in payload and "param_value" in payload:
                    payload = dict(payload, shop_max_scrolls=feat.param_value)
                self._apply_checkin_dict(sess.checkin_cfg, payload)
                feat.param_value = sess.checkin_cfg.shop_max_scrolls
                self._apply_checkin_dict(self.default_checkin_cfg, payload)

            if feat_id == "A":
                if "max_pots" not in payload and "param_value" in payload:
                    payload = dict(payload, max_pots=feat.param_value)
                self._apply_harvest_dict(sess.harvest_cfg, payload)
                feat.param_value = sess.harvest_cfg.max_pots
                feat.tap_x = sess.harvest_cfg.joystick_x
                feat.tap_y = sess.harvest_cfg.joystick_y
                self._apply_harvest_dict(self.default_harvest_cfg, payload)

            if feat_id == "B":
                if "zone_switch_sec" not in payload and "zone_switch_sec_obby" not in payload and "param_value" in payload:
                    payload = dict(payload, zone_switch_sec=feat.param_value)
                    if sess.mining_cfg.zone_switch_sec_obby > 0:
                        payload["zone_switch_sec_obby"] = feat.param_value
                self._apply_mining_dict(sess.mining_cfg, payload)
                feat.param_value = int(sess.mining_cfg.zone_switch_sec_obby or sess.mining_cfg.zone_switch_sec)
                feat.tap_x = sess.mining_cfg.hit_x
                feat.tap_y = sess.mining_cfg.hit_y
                self._apply_mining_dict(self.default_mining_cfg, payload)

            if feat_id == "C":
                if "rod_slot" not in payload and "param_value" in payload:
                    payload = dict(payload, rod_slot=feat.param_value)
                self._apply_fishing_dict(sess.fishing_cfg, payload)
                feat.param_value = max(1, int(sess.fishing_cfg.rod_slot or 2))
                feat.tap_x = sess.fishing_cfg.cast_x
                feat.tap_y = sess.fishing_cfg.cast_y
                self._apply_fishing_dict(self.default_fishing_cfg, payload)

            snapshot = asdict(feat)

        self._save_config_json()
        self.add_log(
            f"Đã lưu cấu hình Chức năng {feat_id}",
            serial=None if target == "__default__" else target,
            level="info",
        )
        return snapshot

    # ------------------------------------------------------------------
    # Thao tác nhanh & chụp màn hình nền
    # ------------------------------------------------------------------
    def quick_action(self, action: str, x: int = 480, y: int = 270, keycode: str = "KEYCODE_BACK") -> Dict:
        with self.lock:
            serial = self.target_serial
        if not serial:
            msg = "Chưa có tab LDPlayer nào đang kết nối ADB."
            self.add_log(msg, level="warn")
            return {"ok": False, "error": msg}

        try:
            client = self._client()
            if action == "tap":
                client.tap(serial, x, y)
                self.add_log(f"Tap nền ({x}, {y}) — Thành công", serial=serial, level="ok")
            elif action == "key":
                client.keyevent(serial, keycode)
                self.add_log(f"Gửi phím {keycode} — Thành công", serial=serial, level="ok")
            else:
                return {"ok": False, "error": f"Hành động không hỗ trợ: {action}"}
            return {"ok": True}
        except Exception as exc:
            self.add_log(f"Lỗi thực thi {action}: {exc}", serial=serial, level="error")
            return {"ok": False, "error": str(exc)}

    def capture_png(self, serial: Optional[str] = None) -> bytes:
        target = serial or self.target_serial
        if not target:
            raise RuntimeError("Chưa chọn tab LDPlayer online.")
        png = self._client().screencap_png(target)
        # Cập nhật lại độ phân giải thực tế từ ảnh PNG và lưu đệm cho công cụ Cắt ảnh mẫu
        try:
            img = vision.decode_png(png)
            h, w = img.shape[:2]
            with self.lock:
                sess = self._get_or_create_session(target)
                sess.last_png = png
                sess.screen_size = [int(w), int(h)]
                sess.harvest_cfg.screen_width = int(w)
                sess.harvest_cfg.screen_height = int(h)
                sess.checkin_cfg.screen_width = int(w)
                sess.checkin_cfg.screen_height = int(h)
                sess.mining_cfg.screen_width = int(w)
                sess.mining_cfg.screen_height = int(h)
        except Exception:
            with self.lock:
                sess = self._get_or_create_session(target)
                sess.last_png = png
        return png

    # ------------------------------------------------------------------
    # Trạng thái tổng hợp trả về cho giao diện Stitch
    # ------------------------------------------------------------------
    def unban_restricted_account(self, username: str) -> Dict:
        u = (username or "").strip()
        if not u:
            return {"ok": False, "error": "Thiếu tên tài khoản."}
        removed = unmark_account_restricted(RESTRICTED_JSON_PATH, u)
        if not removed:
            return {"ok": False, "error": f"Tài khoản '{u}' không nằm trong danh sách hạn chế."}
        self.add_log(f"Đã MỞ KHÓA thủ công tài khoản bị hạn chế '{u}' -> sẽ được chạy lại ở lượt kế tiếp!", level="ok")
        return {"ok": True, "username": u}

    def list_debug_snapshots(self, limit: int = 30) -> List[Dict]:
        return blackbox.list_snapshots(DEBUG_SNAPSHOTS_DIR, limit=limit)

    def clear_debug_snapshots(self) -> Dict:
        removed = blackbox.clear_snapshots(DEBUG_SNAPSHOTS_DIR)
        self.add_log(f"Đã dọn sạch {removed} thư mục ảnh Hộp đen chẩn đoán lỗi.", level="info")
        return {"ok": True, "removed": removed}

    def get_state(self) -> Dict:
        templates_status = vision.list_template_status(TEMPLATES_DIR)
        results_exists = os.path.isfile(RESULTS_CSV_PATH) and os.path.getsize(RESULTS_CSV_PATH) > 0

        with self.lock:
            sess = self._active_session_locked()
            active_serial_key = sess.serial or "__default__"
            active_csv_path = sess.accounts_csv or ACCOUNTS_CSV_PATH
            active_csv_label = sess.accounts_csv_label or os.path.basename(active_csv_path)
            active_csv_file = os.path.basename(active_csv_path)
            active_csv_is_custom = os.path.abspath(active_csv_path) != os.path.abspath(ACCOUNTS_CSV_PATH)
            active_failed_path = sess.failed_accounts_csv or FAILED_ACCOUNTS_CSV_PATH
            active_failed_file = os.path.basename(active_failed_path)
            failed_accounts = load_failed_accounts_public(active_failed_path)
            public_accounts = self.get_public_accounts(active_csv_path)

            # Nạp danh sách acc bị hạn chế (tự động mở khóa nếu đã đến ngày giờ hết hạn!)
            restricted_map, auto_unbanned = load_restricted_accounts(RESTRICTED_JSON_PATH, auto_unban=True)
            if auto_unbanned:
                self.add_log(
                    f"Tự động MỞ KHÓA {len(auto_unbanned)} acc đã hết hạn chế: {', '.join(auto_unbanned)}",
                    level="ok",
                )

            # Nạp tài sản đã quét trong Cửa hàng (Kim cương tím + Vé Coupon — lưu cứng xuyên nhiều ngày)
            assets_map = load_account_assets(ASSETS_JSON_PATH)

            # Nạp checkpoint hôm nay của riêng tab đang target (tự reset khi sang ngày mới)
            cp_entry = load_tab_checkpoint(
                CHECKPOINTS_JSON_PATH,
                active_serial_key,
                expected_csv_label=active_csv_label,
            )
            done_map = cp_entry.get("done", {}) or {}
            cp_summary = summarize_tab_checkpoint(public_accounts, cp_entry)

            # Ghép danh sách tài khoản CSV của RIÊNG tab đang target với tiến độ trực tiếp + checkpoint + hạn chế
            progress_by_user = {p["username"]: dict(p) for p in sess.account_progress}
            merged_accounts = []
            restricted_in_tab = 0
            for acc in public_accounts:
                u = acc["username"]
                p = progress_by_user.get(u)
                cp_info = done_map.get(u)
                r_info = restricted_map.get(u)
                if p:
                    row = dict(p)
                else:
                    row = AccountProgress(index=acc["index"], username=u).to_dict()

                if r_info:
                    restricted_in_tab += 1
                    row["restricted"] = True
                    row["restricted_until"] = r_info.get("restricted_until", "")
                    row["restricted_duration"] = r_info.get("duration_text", "")
                    row["restricted_permanent"] = bool(r_info.get("permanent", False))
                    row["done_today"] = False
                    row["done_source"] = ""
                    row["done_at"] = ""
                    if row.get("status") != "Đang chạy":
                        row["status"] = "Bị hạn chế"
                        row["note"] = r_info.get("note") or "Bị hạn chế đăng nhập"
                        row["updated_at"] = r_info.get("detected_at", "")
                elif cp_info:
                    row["restricted"] = False
                    row["restricted_until"] = ""
                    row["restricted_duration"] = ""
                    row["restricted_permanent"] = False
                    row["done_today"] = True
                    row["done_source"] = cp_info.get("source", "auto")
                    row["done_at"] = cp_info.get("updated_at", "")
                    if row.get("status") not in ("Đang chạy", "Xong", "Xong (Thủ công)", "Bỏ qua"):
                        row["status"] = cp_info.get("status") or (
                            "Xong (Thủ công)" if cp_info.get("source") == "manual" else "Xong"
                        )
                        row["harvested"] = int(cp_info.get("harvested", row.get("harvested", 0)) or 0)
                        row["planted"] = int(cp_info.get("planted", row.get("planted", 0)) or 0)
                        row["note"] = cp_info.get("note") or (
                            "Đánh dấu thủ công" if cp_info.get("source") == "manual" else "Đã xong hôm nay"
                        )
                        row["updated_at"] = cp_info.get("updated_at", "")
                else:
                    row["restricted"] = False
                    row["restricted_until"] = ""
                    row["restricted_duration"] = ""
                    row["restricted_permanent"] = False
                    row["done_today"] = False
                    row["done_source"] = ""
                    row["done_at"] = ""
                    if row.get("status") in ("Xong", "Xong (Thủ công)", "Bỏ qua", "Bị hạn chế") and not sess.features["A"].enabled:
                        row["status"] = "Chờ"
                        row["note"] = ""

                # Gắn cứng số Kim cương tím & Vé Coupon vào phần Ghi chú của acc (bền vững xuyên nhiều ngày)
                a_info = assets_map.get(u)
                if a_info:
                    a_note = str(a_info.get("note") or "").strip()
                    row["purple_diamonds"] = a_info.get("purple_diamonds")
                    row["coupons"] = a_info.get("coupons")
                    row["assets_note"] = a_note
                    if a_note:
                        cur_note = str(row.get("note") or "").strip()
                        if not cur_note:
                            row["note"] = a_note
                        elif a_note not in cur_note and "KC:" not in cur_note:
                            row["note"] = f"{a_note} • {cur_note}"
                else:
                    row["purple_diamonds"] = None
                    row["coupons"] = None
                    row["assets_note"] = ""

                merged_accounts.append(row)

            # Đính kèm tóm tắt trạng thái + file CSV riêng + tiến độ hôm nay của từng tab LDPlayer
            enriched_devices = []
            for dev in self.devices:
                s = self._get_or_create_session(dev["serial"])
                active_cnt = sum(1 for f in s.features.values() if f.enabled)
                s_csv = s.accounts_csv or ACCOUNTS_CSV_PATH
                s_label = s.accounts_csv_label or os.path.basename(s_csv)
                s_is_custom = os.path.abspath(s_csv) != os.path.abspath(ACCOUNTS_CSV_PATH)
                s_accs = self.get_public_accounts(s_csv)
                s_cp = load_tab_checkpoint(CHECKPOINTS_JSON_PATH, dev["serial"], expected_csv_label=s_label)
                s_cp_sum = summarize_tab_checkpoint(s_accs, s_cp)
                s_fail_path = s.failed_accounts_csv or FAILED_ACCOUNTS_CSV_PATH
                s_fail_cnt = len(load_failed_accounts_public(s_fail_path))
                enriched_devices.append(
                    {
                        **dev,
                        "active_count": active_cnt,
                        "any_paused": any(f.enabled and f.paused for f in s.features.values()),
                        "screen_size": list(s.screen_size),
                        "fsm_state": s.fsm_state,
                        "checkin_state": s.checkin_state,
                        "mining_state": s.mining_state,
                        "mining_rocks": int(s.mining_summary.get("rocks_mined", 0) or 0),
                        "fishing_state": s.fishing_state,
                        "fishing_caught": int(s.fishing_summary.get("fish_caught", 0) or 0),
                        "acc_progress": f"{s.current_acc_idx}/{s.total_acc}" if s.total_acc > 0 else "",
                        "feature_a_on": s.features["A"].enabled,
                        "feature_b_on": s.features["B"].enabled,
                        "feature_c_on": s.features["C"].enabled,
                        "checkin_on": s.features["CHECKIN"].enabled,
                        "csv_label": s_label,
                        "csv_is_custom": s_is_custom,
                        "csv_count": len(s_accs),
                        "done_today_count": s_cp_sum["done_count"],
                        "next_index": s_cp_sum["next_index"],
                        "next_username": s_cp_sum["next_username"],
                        "failed_count": s_fail_cnt,
                        "failed_csv_file": os.path.basename(s_fail_path),
                    }
                )

            snapshots_list = blackbox.list_snapshots(DEBUG_SNAPSHOTS_DIR, limit=25)
            disk_info = self.disk_guard.get_usage()
            system_metrics = {
                "ram_percent": get_windows_memory_percent(),
                "disk_free_gb": disk_info.get("free_gb", 0.0),
                "disk_total_gb": disk_info.get("total_gb", 0.0),
                "disk_free_percent": disk_info.get("free_percent", 0.0),
                "disk_used_percent": disk_info.get("used_percent", 0.0),
                "disk_is_red": bool(disk_info.get("is_red", False)),
                "disk_auto_clean_enabled": bool(self.disk_guard.enabled),
                "disk_last_clean_at": self.disk_guard.last_clean_at,
                "disk_last_freed_gb": self.disk_guard.last_freed_gb,
                "online_tabs": sum(1 for d in enriched_devices if d.get("online")),
                "total_tabs": len(enriched_devices),
                "running_tabs": sum(1 for d in enriched_devices if d.get("active_count", 0) > 0),
                "paused_tabs": sum(1 for d in enriched_devices if d.get("any_paused")),
                "fleet_done_today": sum(int(d.get("done_today_count", 0) or 0) for d in enriched_devices),
                "fleet_total_csv": sum(int(d.get("csv_count", 0) or 0) for d in enriched_devices),
                "fleet_failed": sum(int(d.get("failed_count", 0) or 0) for d in enriched_devices),
                "fleet_rocks_mined": sum(int(d.get("mining_rocks", 0) or 0) for d in enriched_devices),
                "debug_snapshots_count": len(snapshots_list),
                "persistent_shell": True,
                "fast_capture": True,
            }

            h = sess.harvest_cfg
            c = sess.checkin_cfg
            m = sess.mining_cfg
            fi = sess.fishing_cfg
            fishing_models = vision.list_fishing_models(os.path.join(APP_ROOT, "models", "fishing"))
            harvest_tpls = [t for t in templates_status if t.get("group") == "harvest"]
            checkin_tpls = [t for t in templates_status if t.get("group") == "checkin"]
            mining_tpls = [t for t in templates_status if t.get("group") == "mining"]
            return {
                "app_root": APP_ROOT,
                "adb_path": self.adb_path,
                "adb_valid": bool(self.adb_path and os.path.isfile(self.adb_path)),
                "devices": enriched_devices,
                "target_serial": self.target_serial,
                "screen_size": list(sess.screen_size),
                "features": [asdict(f) for f in sess.features.values()],
                "checkin_status": {
                    "state": sess.checkin_state,
                    "running": sess.features["CHECKIN"].enabled,
                    "summary": dict(sess.checkin_summary),
                },
                "mining_status": {
                    "state": sess.mining_state,
                    "running": sess.features["B"].enabled,
                    "summary": dict(sess.mining_summary),
                },
                "fishing_status": {
                    "state": sess.fishing_state,
                    "running": sess.features["C"].enabled,
                    "summary": dict(sess.fishing_summary),
                },
                "fishing_models": fishing_models,
                "fishing_shadow_classes": list(vision.FISHING_SHADOW_CLASSES),
                "fishing_config": {
                    "rod_slot": fi.rod_slot,
                    "model_name": fi.model_name,
                    "enable_shadow_filter": fi.enable_shadow_filter,
                    "shadow_conf": fi.shadow_conf,
                    "allowed_shadows": list(fi.allowed_shadows),
                    "catch_action": fi.catch_action,
                    "sell_rarities": list(fi.sell_rarities),
                    "keep_crown": bool(fi.keep_crown),
                    "keep_new": bool(fi.keep_new),
                    "keep_new_record": bool(fi.keep_new_record),
                    "max_fish": fi.max_fish,
                    "cast_timeout_sec": fi.cast_timeout_sec,
                    "shadow_scan_interval_sec": fi.shadow_scan_interval_sec,
                    "skip_confirm_hits": fi.skip_confirm_hits,
                    "cast_x": fi.cast_x,
                    "cast_y": fi.cast_y,
                    "reel_x": fi.reel_x,
                    "reel_y": fi.reel_y,
                    "use_memory_sensor": bool(fi.use_memory_sensor),
                    "pull_delay_ms": int(fi.pull_delay_ms),
                    "fast_shadow_filter": bool(fi.fast_shadow_filter),
                    "keep_giant_fish": bool(fi.keep_giant_fish),
                    "auto_capture_rare": bool(fi.auto_capture_rare),
                    "auto_reboot_ram_percent": fi.auto_reboot_ram_percent,
                    "auto_reboot_interval_min": fi.auto_reboot_interval_min,
                    "auto_recover_disconnect": fi.auto_recover_disconnect,
                },
                "mining_config": {
                    "nav_mode": m.nav_mode,
                    "start_zone": m.start_zone,
                    "max_rocks": m.max_rocks,
                    "zone_switch_sec": m.zone_switch_sec,
                    "zone_switch_sec_obby": m.zone_switch_sec_obby,
                    "zone_switch_sec_zombie": m.zone_switch_sec_zombie,
                    "effective_zone_switch_obby": m.get_effective_zone_switch_sec(ZONE_OBBY),
                    "effective_zone_switch_zombie": m.get_effective_zone_switch_sec(ZONE_ZOMBIE),
                    "max_mine_sec": m.max_mine_sec,
                    "max_miss_retries": m.max_miss_retries,
                    "joystick_x": m.joystick_x,
                    "joystick_y": m.joystick_y,
                    "hit_x": m.hit_x,
                    "hit_y": m.hit_y,
                    "hammer_slot": m.hammer_slot,
                    "match_threshold": m.match_threshold,
                    "auto_reboot_ram_percent": m.auto_reboot_ram_percent,
                    "auto_reboot_interval_min": m.auto_reboot_interval_min,
                    "auto_recover_disconnect": m.auto_recover_disconnect,
                },
                "checkin_config": {
                    "poll_interval_sec": c.poll_interval_sec,
                    "match_threshold": c.match_threshold,
                    "account_row": c.account_row,
                    "enable_wheel": c.enable_wheel,
                    "enable_mail": c.enable_mail,
                    "enable_daily_quests": c.enable_daily_quests,
                    "enable_today_gift": c.enable_today_gift,
                    "enable_little_mouse_event": c.enable_little_mouse_event,
                    "enable_snowfield_event": c.enable_snowfield_event,
                    "enable_christmas_event": c.enable_christmas_event,
                    "enable_fast_growth_event": c.enable_fast_growth_event,
                    "enable_play_pass": c.enable_play_pass,
                    "enable_shop": c.enable_shop,
                    "quest_max_scrolls": c.quest_max_scrolls,
                    "gift_max_scrolls": c.gift_max_scrolls,
                    "pass_max_swipes": c.pass_max_swipes,
                    "shop_max_scrolls": c.shop_max_scrolls,
                    "lobby_timeout_sec": c.lobby_timeout_sec,
                },
                "harvest_status": {
                    "state": sess.fsm_state,
                    "current_acc_idx": sess.current_acc_idx,
                    "total_acc": sess.total_acc or len(public_accounts),
                    "current_username": sess.current_username,
                    "harvested_total": sess.harvested_total,
                    "planted_total": sess.planted_total,
                    "running": sess.features["A"].enabled,
                },
                "harvest_config": {
                    "poll_interval_sec": h.poll_interval_sec,
                    "match_threshold": h.match_threshold,
                    "max_pots": h.max_pots,
                    "harvest_delay_sec": h.harvest_delay_sec,
                    "plant_delay_sec": h.plant_delay_sec,
                    "joystick_x": h.joystick_x,
                    "joystick_y": h.joystick_y,
                    "joystick_dx": h.joystick_dx,
                    "joystick_dy": h.joystick_dy,
                    "joystick_hold_ms": h.joystick_hold_ms,
                    "walk_max_steps": h.walk_max_steps,
                    "scene_diff_threshold": h.scene_diff_threshold,
                    "tap_safe_blank_on_popup": h.tap_safe_blank_on_popup,
                    "safe_blank_x": h.safe_blank_x,
                    "safe_blank_y": h.safe_blank_y,
                    "pot_coords": h.pot_coords,
                    "start_row": h.start_row,
                    "end_row": h.end_row,
                    "run_checkin_before_harvest": h.run_checkin_before_harvest,
                    "use_failed_accounts": h.use_failed_accounts,
                    "skip_done_today": h.skip_done_today,
                    "min_account_duration_sec": h.min_account_duration_sec,
                    "auto_recover_disconnect": h.auto_recover_disconnect,
                    "enable_blackbox": h.enable_blackbox,
                },
                "system_metrics": system_metrics,
                "debug_snapshots": snapshots_list,
                "robot_map": mining_planner.get_shared_planner().get_ui_snapshot(),
                "checkpoint": cp_summary,
                "accounts": merged_accounts,
                "accounts_count": len(public_accounts),
                "accounts_csv_label": active_csv_label,
                "accounts_csv_file": active_csv_file,
                "accounts_csv_is_custom": active_csv_is_custom,
                "failed_accounts": failed_accounts,
                "failed_count": len(failed_accounts),
                "failed_csv_file": active_failed_file,
                "restricted_count": restricted_in_tab,
                "restricted_total": len(restricted_map),
                "templates": templates_status,
                "templates_ready": sum(1 for t in templates_status if t["exists"]),
                "templates_total": len(templates_status),
                "templates_harvest_ready": sum(1 for t in harvest_tpls if t["exists"]),
                "templates_harvest_total": len(harvest_tpls),
                "templates_checkin_ready": sum(1 for t in checkin_tpls if t["exists"]),
                "templates_checkin_total": len(checkin_tpls),
                "templates_mining_ready": sum(1 for t in mining_tpls if t["exists"]),
                "templates_mining_total": len(mining_tpls),
                "results_exists": results_exists,
                "logs": list(self.logs[:120]),
            }


ENGINE: Optional[ControllerEngine] = None


def get_engine() -> ControllerEngine:
    global ENGINE
    if ENGINE is None:
        ENGINE = ControllerEngine(auto_scan=True)
    return ENGINE


class RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Giữ console sạch gọn

    def _send_json(self, data: Dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        content: bytes,
        content_type: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(content)

    def _read_json(self) -> Dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        eng = get_engine()
        parsed = urlparse(self.path)

        if parsed.path in ("/", "/index.html"):
            if not os.path.isfile(WEB_UI_PATH):
                self.send_error(HTTPStatus.NOT_FOUND, "Thiếu file web_ui/index.html")
                return
            with open(WEB_UI_PATH, "rb") as f:
                self._send_bytes(f.read(), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            prev_hash = (qs.get("hash", [""])[0] or "").strip()
            st = eng.get_state()
            # Tính hash bỏ qua elapsed_sec (đồng hồ tự đếm trên UI từ started_at) để tránh re-render DOM thừa mỗi giây!
            import hashlib
            st_for_hash = dict(st)
            if isinstance(st_for_hash.get("fishing_status"), dict):
                fs_copy = dict(st_for_hash["fishing_status"])
                if isinstance(fs_copy.get("summary"), dict):
                    sum_copy = dict(fs_copy["summary"])
                    sum_copy.pop("elapsed_sec", None)
                    fs_copy["summary"] = sum_copy
                st_for_hash["fishing_status"] = fs_copy
            raw_sig = json.dumps(st_for_hash, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            cur_hash = hashlib.md5(raw_sig).hexdigest()[:16]
            if prev_hash and prev_hash == cur_hash:
                self._send_json({"unchanged": True, "state_hash": cur_hash})
                return
            st["state_hash"] = cur_hash
            self._send_json(st)
            return

        if parsed.path == "/api/screenshot":
            qs = parse_qs(parsed.query)
            serial = qs.get("serial", [None])[0]
            try:
                png = eng.capture_png(serial)
                self._send_bytes(png, "image/png")
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/template-preview":
            qs = parse_qs(parsed.query)
            key = (qs.get("key", [""])[0] or "").strip()
            if key not in VALID_TEMPLATE_KEYS:
                self.send_error(HTTPStatus.BAD_REQUEST, "Template key không hợp lệ")
                return
            path = os.path.join(TEMPLATES_DIR, f"{key}.png")
            if not os.path.isfile(path):
                self.send_error(HTTPStatus.NOT_FOUND, "Chưa cắt ảnh mẫu này")
                return
            with open(path, "rb") as f:
                self._send_bytes(f.read(), "image/png")
            return

        if parsed.path == "/api/debug/snapshots":
            self._send_json({"ok": True, "snapshots": eng.list_debug_snapshots(limit=30)})
            return

        if parsed.path == "/api/mining/robot-map":
            self._send_json({"ok": True, "robot_map": mining_planner.get_shared_planner().get_ui_snapshot()})
            return

        if parsed.path == "/api/debug/snapshot-image":
            qs = parse_qs(parsed.query)
            snap_id = (qs.get("id", [""])[0] or "").strip()
            fname = (qs.get("file", [""])[0] or "").strip()
            fpath = blackbox.resolve_snapshot_image_path(DEBUG_SNAPSHOTS_DIR, snap_id, fname)
            if not fpath:
                self.send_error(HTTPStatus.NOT_FOUND, "Không tìm thấy ảnh hộp đen")
                return
            ctype = "image/png" if fpath.lower().endswith(".png") else "image/jpeg"
            with open(fpath, "rb") as f:
                self._send_bytes(f.read(), ctype)
            return

        if parsed.path == "/api/results/export":
            if os.path.isfile(RESULTS_CSV_PATH):
                with open(RESULTS_CSV_PATH, "rb") as f:
                    data = f.read()
            else:
                data = "timestamp,serial,username,status,harvested,planted,last_state,note\n".encode("utf-8-sig")
            self._send_bytes(
                data,
                "text/csv; charset=utf-8",
                extra_headers={"Content-Disposition": 'attachment; filename="results.csv"'},
            )
            return

        if parsed.path == "/api/failed-accounts/export":
            qs = parse_qs(parsed.query)
            req_serial = qs.get("serial", [None])[0]
            fail_path = eng.get_tab_failed_csv_path(req_serial)
            fail_fname = os.path.basename(fail_path) or "failed_accounts.csv"
            if os.path.isfile(fail_path):
                with open(fail_path, "rb") as f:
                    data = f.read()
            else:
                data = "username,password,status,last_state,note,timestamp\n".encode("utf-8-sig")
            self._send_bytes(
                data,
                "text/csv; charset=utf-8",
                extra_headers={"Content-Disposition": f'attachment; filename="{fail_fname}"'},
            )
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        eng = get_engine()
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
        except Exception:
            self._send_json({"ok": False, "error": "JSON không hợp lệ"}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/scan":
            eng.scan_devices()
            self._send_json(eng.get_state())
            return

        if parsed.path == "/api/target":
            ok = eng.set_target(str(payload.get("serial", "")))
            self._send_json({"ok": ok, "state": eng.get_state()})
            return

        if parsed.path == "/api/adb-path":
            eng.set_adb_path(str(payload.get("adb_path", "")))
            self._send_json(eng.get_state())
            return

        if parsed.path == "/api/feature/toggle":
            fid = str(payload.get("id", ""))
            enabled = payload.get("enabled", None)
            serial = payload.get("serial", None)
            feat = eng.toggle_feature(fid, enabled=enabled, serial=serial)
            if feat is None:
                self._send_json(
                    {"ok": False, "error": "Chưa chọn tab LDPlayer online hoặc mã chức năng không hợp lệ.", "state": eng.get_state()},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if isinstance(feat, dict) and "__conflict__" in feat:
                self._send_json(
                    {"ok": False, "error": feat["__conflict__"], "state": eng.get_state()},
                    status=HTTPStatus.CONFLICT,
                )
                return
            self._send_json({"ok": True, "feature": feat, "state": eng.get_state()})
            return

        if parsed.path == "/api/feature/pause":
            fid = str(payload.get("id", ""))
            paused = payload.get("paused", None)
            serial = payload.get("serial", None)
            feat = eng.pause_feature(fid, paused=paused, serial=serial)
            if feat is None:
                self._send_json(
                    {"ok": False, "error": "Chưa chọn tab LDPlayer online hoặc mã chức năng không hợp lệ.", "state": eng.get_state()},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if isinstance(feat, dict) and "__conflict__" in feat:
                self._send_json(
                    {"ok": False, "error": feat["__conflict__"], "state": eng.get_state()},
                    status=HTTPStatus.CONFLICT,
                )
                return
            self._send_json({"ok": True, "feature": feat, "state": eng.get_state()})
            return

        if parsed.path == "/api/feature/toggle-all":
            enabled = bool(payload.get("enabled", False))
            all_tabs = bool(payload.get("all_tabs", not enabled))
            eng.toggle_all(enabled=enabled, all_tabs=all_tabs)
            self._send_json(eng.get_state())
            return

        if parsed.path == "/api/feature/config":
            fid = str(payload.get("id", ""))
            serial = payload.get("serial", None)
            feat = eng.update_feature_config(fid, payload, serial=serial)
            self._send_json({"ok": feat is not None, "feature": feat, "state": eng.get_state()})
            return

        if parsed.path == "/api/accounts/import":
            res = eng.import_accounts_csv(
                csv_text=str(payload.get("csv_text", "")),
                serial=payload.get("serial", None),
                filename=str(payload.get("filename", "")),
            )
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/accounts/reset-tab":
            res = eng.reset_tab_accounts_csv(serial=payload.get("serial", None))
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/accounts/reload":
            st = eng.get_state()
            eng.add_log(
                f"Đã nạp lại danh sách CSV ({st.get('accounts_csv_label', 'accounts.csv')})",
                serial=st.get("target_serial") or None,
                level="info",
            )
            self._send_json({"ok": True, "state": st})
            return

        if parsed.path == "/api/failed-accounts/clear":
            res = eng.clear_tab_failed_accounts(serial=payload.get("serial", None))
            res["state"] = eng.get_state()
            self._send_json(res)
            return

        if parsed.path == "/api/checkpoint/toggle":
            res = eng.set_account_done(
                username=str(payload.get("username", "")),
                done=bool(payload.get("done", True)),
                serial=payload.get("serial", None),
            )
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/checkpoint/mark-range":
            res = eng.mark_accounts_range_done(
                start_row=payload.get("start_row", 1),
                end_row=payload.get("end_row", 1),
                done=bool(payload.get("done", True)),
                serial=payload.get("serial", None),
            )
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/checkpoint/reset":
            res = eng.reset_tab_daily_progress(serial=payload.get("serial", None))
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/restricted/unban":
            res = eng.unban_restricted_account(username=str(payload.get("username", "")))
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/templates/crop":
            res = eng.crop_template(
                key=str(payload.get("key", "")).strip(),
                x1=int(payload.get("x1", 0)),
                y1=int(payload.get("y1", 0)),
                x2=int(payload.get("x2", 0)),
                y2=int(payload.get("y2", 0)),
                serial=payload.get("serial", None),
            )
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/templates/delete":
            res = eng.delete_template(str(payload.get("key", "")).strip())
            res["state"] = eng.get_state()
            self._send_json(res)
            return

        if parsed.path == "/api/action":
            res = eng.quick_action(
                action=str(payload.get("action", "")),
                x=int(payload.get("x", 480)),
                y=int(payload.get("y", 270)),
                keycode=str(payload.get("keycode", "KEYCODE_BACK")),
            )
            res["state"] = eng.get_state()
            self._send_json(res)
            return

        if parsed.path == "/api/fleet/action":
            res = eng.fleet_action(
                action=str(payload.get("action", "")),
                serial=payload.get("serial", None),
            )
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/debug/snapshots/clear":
            res = eng.clear_debug_snapshots()
            res["state"] = eng.get_state()
            self._send_json(res)
            return

        if parsed.path == "/api/mining/robot-map/toggle-wall":
            zone = str(payload.get("zone", ZONE_OBBY)).strip()
            gx = int(payload.get("gx", 0))
            gy = int(payload.get("gy", 0))
            res = mining_planner.get_shared_planner().toggle_user_wall(zone, gx, gy)
            res["robot_map"] = mining_planner.get_shared_planner().get_ui_snapshot()
            res["state"] = eng.get_state()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/mining/robot-map/reset":
            zone = payload.get("zone", None)
            zone_arg = str(zone).strip() if zone else None
            mining_planner.get_shared_planner().reset_learned_map(zone_arg)
            eng.add_log(
                f"Đã reset bộ nhớ học AI Robot Hút Bụi ({zone_arg or 'toàn bộ khu'})!",
                level="info",
            )
            self._send_json(
                {
                    "ok": True,
                    "robot_map": mining_planner.get_shared_planner().get_ui_snapshot(),
                    "state": eng.get_state(),
                }
            )
            return

        if parsed.path == "/api/logs/clear":
            eng.clear_logs()
            self._send_json({"ok": True, "state": eng.get_state()})
            return

        if parsed.path == "/api/system/clean-disk":
            res = eng.clean_disk_now()
            res["state"] = eng.get_state()
            self._send_json(res)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LDPlayer Background Controller (Obsidian Command + ADB + FSM)")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ bind local (mặc định 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Cổng web server (mặc định 8765)")
    parser.add_argument("--browser", action="store_true", help="Mở bằng trình duyệt web thay vì cửa sổ Desktop App")
    parser.add_argument("--no-browser", action="store_true", help="Chỉ chạy server nền, không mở giao diện")
    return parser.parse_args()


def _safe_print(msg: str) -> None:
    if sys.stdout is not None:
        try:
            print(msg, flush=True)
        except Exception:
            pass


def _start_http_server(host: str, port: int) -> ThreadingHTTPServer:
    try:
        return ThreadingHTTPServer((host, port), RequestHandler)
    except OSError:
        # Nếu cổng 8765 đang bận, tự chọn cổng rảnh để app không bị lỗi khi mở
        return ThreadingHTTPServer((host, 0), RequestHandler)


def main() -> None:
    _cleanup_stale_mei_dirs()
    args = parse_args()
    eng = get_engine()
    server = _start_http_server(args.host, args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"

    _safe_print(f"LDController (Obsidian Command + ADB + OpenCV FSM) dang chay tai: {url}")
    _safe_print(f"Thu muc goc (APP_ROOT): {APP_ROOT}")

    # Chế độ chỉ chạy server (dùng cho test tự động)
    if args.no_browser:
        _safe_print("Che do server nen (--no-browser). Nhan Ctrl+C de dung.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            eng.shutdown()
            server.server_close()
        return

    # Chế độ Desktop App native bằng pywebview (WebView2 trên Windows — không hiện thanh Chrome)
    if not args.browser:
        try:
            import webview  # type: ignore

            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()

            try:
                webview.settings["ALLOW_DOWNLOADS"] = True
            except Exception:
                pass

            webview.create_window(
                title="LDController — Obsidian Command (ADB + OpenCV FSM)",
                url=url,
                width=1380,
                height=860,
                min_size=(1040, 680),
                background_color="#0f131c",
            )
            webview.start()
            return
        except Exception as exc:
            _safe_print(f"Khong khoi tao duoc cua so Desktop pywebview ({exc}) -> chuyen sang trinh duyet.")
        finally:
            eng.shutdown()
            try:
                server.shutdown()
            except Exception:
                pass
            server.server_close()
        # Nếu webview lỗi trước khi vào vòng lặp thì khởi tạo lại server cho fallback trình duyệt
        server = _start_http_server(args.host, args.port)
        actual_port = server.server_address[1]
        url = f"http://{args.host}:{actual_port}"

    # Fallback: mở bằng trình duyệt mặc định
    _safe_print("Nhan Ctrl+C de dung server.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _safe_print("\nDang dung toan bo luong nen tren moi tab...")
    finally:
        eng.toggle_all(False, all_tabs=True)
        server.server_close()


if __name__ == "__main__":
    main()
