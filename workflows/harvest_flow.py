"""
Chức năng A — Finite State Machine (FSM) 8 trạng thái cho luồng:
Đăng nhập ZingID -> Dọn popup -> Vào nhà -> Đi qua cửa -> Thu hoạch Tick xanh & Trồng Hoa hướng dương tím -> Đăng xuất.

Thiết kế:
- 100% thao tác nền qua ADB + nhận diện OpenCV (không dùng time.sleep đoán mù).
- Dừng tức thì bằng threading.Event.
- Chạy song song độc lập nhiều tab LDPlayer theo serial.
- Bảo mật tuyệt đối: không ghi mật khẩu vào log, UI hay data/results.csv; không vượt CAPTCHA.
- Portable: mọi đường dẫn tính tương đối theo APP_ROOT (hỗ trợ đóng gói PyInstaller .exe).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from adb_client import ADBClient
from blackbox import BlackboxRecorder
import vision
from workflows.runtime_guard import (
    RuntimeHealthGuard,
    is_adb_disconnect_error,
    is_oom_error,
    release_process_memory,
)


_RESULTS_CSV_LOCK = threading.Lock()
_FAILED_CSV_LOCK = threading.Lock()
_CHECKPOINTS_LOCK = threading.Lock()


def get_app_root() -> str:
    """
    Trả về thư mục gốc ứng dụng (APP_ROOT):
    - Khi đóng gói PyInstaller (--onefile / --onedir): thư mục chứa file .exe.
    - Khi chạy script Python bình thường: thư mục gốc dự án ldplayer-controller.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sanitize_secret(text: str, secret: str) -> str:
    """Ẩn tuyệt đối mật khẩu nếu vô tình xuất hiện trong chuỗi log hoặc thông báo lỗi."""
    if not text:
        return ""
    if secret:
        return str(text).replace(secret, "***")
    return str(text)


class HarvestState(str, Enum):
    IDLE = "IDLE"
    INIT_ACCOUNT = "INIT_ACCOUNT"
    LOGIN_PROMPT = "LOGIN_PROMPT"
    LOGIN_METHODS = "LOGIN_METHODS"
    ZING_FORM = "ZING_FORM"
    WAIT_AND_CLEAR_POPUPS = "WAIT_AND_CLEAR_POPUPS"
    CHECKIN = "CHECKIN"
    GO_HOME = "GO_HOME"
    FARM_TUTORIAL = "FARM_TUTORIAL"
    WALK_INTO_HOUSE = "WALK_INTO_HOUSE"
    HARVEST_AND_PLANT = "HARVEST_AND_PLANT"
    LOGOUT = "LOGOUT"
    NEXT_ACCOUNT = "NEXT_ACCOUNT"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"


@dataclass
class AccountRecord:
    index: int
    username: str
    password: str

    def to_public_dict(self) -> Dict:
        return {"index": self.index, "username": self.username}


@dataclass
class AccountProgress:
    index: int
    username: str
    status: str = "Chờ"  # Chờ | Đang chạy | Xong | Bỏ qua | Cần xử lý thủ công | Lỗi
    harvested: int = 0
    planted: int = 0
    last_state: str = "IDLE"
    note: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict:
        return {
            "index": self.index,
            "username": self.username,
            "status": self.status,
            "harvested": self.harvested,
            "planted": self.planted,
            "last_state": self.last_state,
            "note": self.note,
            "updated_at": self.updated_at,
        }


@dataclass
class HarvestConfig:
    # Độ phân giải chuẩn LDPlayer: 960x540 DPI 160
    screen_width: int = 960
    screen_height: int = 540
    game_package: str = "com.vng.playtogether"
    max_crash_restarts: int = 4
    poll_interval_sec: float = 0.45
    match_threshold: float = 0.80
    max_pots: int = 3
    harvest_delay_sec: float = 2.0
    plant_delay_sec: float = 3.5

    # Joystick ảo ở góc dưới trái cho 960x540 (có thể chỉnh trên UI)
    joystick_x: int = 135
    joystick_y: int = 415
    joystick_dx: int = 0
    joystick_dy: int = -110
    joystick_hold_ms: int = 2500
    walk_max_steps: int = 8
    walk_timeout_sec: float = 20.0
    walk_max_retries: int = 2
    scene_diff_threshold: float = 18.0

    # Vùng trống an toàn khi cần tap đóng popup (tùy chọn)
    tap_safe_blank_on_popup: bool = False
    safe_blank_x: int = 480
    safe_blank_y: int = 40

    # Danh sách tọa độ 3 chậu dự phòng khi chưa cắt mẫu icon_seed_pot.png
    pot_coords: List[List[int]] = field(default_factory=list)

    # Chia dải dòng CSV (1-based; end_row = 0 nghĩa là chạy hết danh sách) để chạy song song nhiều tab
    start_row: int = 1
    end_row: int = 0

    # Chế độ chạy nối tiếp (Combo CSV): Điểm danh đầy đủ -> Thu hoạch & Trồng cây -> Đăng xuất -> Acc kế tiếp
    run_checkin_before_harvest: bool = False
    # Chế độ chạy lại danh sách tài khoản bị lỗi của tab
    use_failed_accounts: bool = False
    # Tự động bỏ qua các tài khoản đã XONG trong ngày hôm nay (Resume bền vững sau crash / dừng / tắt app)
    skip_done_today: bool = True
    # Thời gian tối thiểu (giây) giữ mỗi tài khoản trước khi đăng xuất sang acc khác (0 = tắt; 360 = 6 phút)
    min_account_duration_sec: int = 0
    # Tự động khởi động lại tab LDPlayer (quit + launch qua ldconsole) giữa 2 acc để xả sạch RAM leak
    # của VirtualBox Headless Frontend: cứ mỗi N acc HOẶC khi RAM Windows >= ngưỡng % (0 = tắt)
    auto_reboot_every_n_accounts: int = 12
    auto_reboot_ram_percent: float = 75.0
    # Tự động hồi phục (reconnect / reboot LDPlayer) khi gặp lỗi mất kết nối ADB giữa chừng (tối đa 2 lần)
    auto_recover_disconnect: bool = True
    # Tự động ghi Hộp đen (4 ảnh cuối) vào data/debug_snapshots khi 1 acc bị lỗi / cần xử lý thủ công
    enable_blackbox: bool = True

    # Timeout cho từng giai đoạn FSM
    login_prompt_timeout_sec: float = 45.0
    login_methods_timeout_sec: float = 20.0
    zing_form_timeout_sec: float = 25.0
    zing_submit_verify_sec: float = 10.0
    popup_timeout_sec: float = 180.0
    go_home_timeout_sec: float = 35.0
    farm_tutorial_timeout_sec: float = 160.0
    farm_tutorial_settle_sec: float = 4.0
    logout_timeout_sec: float = 45.0

    # Đường dẫn tương đối theo APP_ROOT (tự động giải quyết nếu để trống)
    accounts_csv: str = ""
    results_csv: str = ""
    failed_accounts_csv: str = ""
    checkpoint_json: str = ""
    restricted_json: str = ""
    csv_label: str = ""
    templates_dir: str = ""

    def resolved_paths(self) -> Tuple[str, str, str]:
        root = get_app_root()
        acc = self.accounts_csv or os.path.join(root, "data", "accounts.csv")
        res = self.results_csv or os.path.join(root, "data", "results.csv")
        tpl = self.templates_dir or os.path.join(root, "templates")
        return acc, res, tpl

    def resolved_failed_csv(self) -> str:
        if self.failed_accounts_csv:
            return self.failed_accounts_csv
        if self.results_csv:
            return os.path.join(os.path.dirname(os.path.abspath(self.results_csv)), "failed_accounts.csv")
        return os.path.join(get_app_root(), "data", "failed_accounts.csv")

    def resolved_checkpoint_json(self) -> str:
        if self.checkpoint_json:
            return self.checkpoint_json
        if self.results_csv:
            return os.path.join(os.path.dirname(os.path.abspath(self.results_csv)), "tab_checkpoints.json")
        return os.path.join(get_app_root(), "data", "tab_checkpoints.json")

    def resolved_restricted_json(self) -> str:
        if self.restricted_json:
            return self.restricted_json
        if self.results_csv:
            return os.path.join(os.path.dirname(os.path.abspath(self.results_csv)), "restricted_accounts.json")
        return os.path.join(get_app_root(), "data", "restricted_accounts.json")


def load_accounts_csv(csv_path: str) -> List[AccountRecord]:
    """Đọc danh sách tài khoản từ CSV (username,password). Hỗ trợ UTF-8 BOM."""
    if not csv_path or not os.path.isfile(csv_path):
        return []
    records: List[AccountRecord] = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            norm = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            username = norm.get("username", "")
            password = norm.get("password", "")
            if not username:
                continue
            records.append(AccountRecord(index=len(records) + 1, username=username, password=password))
    return records


def append_result_csv(
    results_csv: str,
    *,
    serial: str,
    username: str,
    status: str,
    harvested: int,
    planted: int,
    last_state: str,
    note: str,
) -> None:
    """
    Ghi 1 dòng kết quả vào data/results.csv (an toàn đa luồng cho nhiều tab chạy song song).
    Tuyệt đối KHÔNG có cột mật khẩu.
    """
    fieldnames = [
        "timestamp",
        "serial",
        "username",
        "status",
        "harvested",
        "planted",
        "last_state",
        "note",
    ]
    parent = os.path.dirname(os.path.abspath(results_csv))
    if parent:
        os.makedirs(parent, exist_ok=True)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "serial": serial,
        "username": username,
        "status": status,
        "harvested": int(harvested),
        "planted": int(planted),
        "last_state": last_state,
        "note": note,
    }

    with _RESULTS_CSV_LOCK:
        file_exists = os.path.isfile(results_csv) and os.path.getsize(results_csv) > 0
        with open(results_csv, mode="a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


FAILED_CSV_FIELDS = ["username", "password", "status", "last_state", "note", "timestamp"]


def record_failed_account(
    failed_csv: str,
    *,
    username: str,
    password: str,
    status: str,
    last_state: str,
    note: str,
) -> None:
    """
    Lưu / cập nhật 1 tài khoản bị lỗi vào data/failed_accounts.csv (không trùng username,
    an toàn đa luồng, tương thích 100% với load_accounts_csv để chạy lại sau).
    """
    u_clean = (username or "").strip()
    if not u_clean or not failed_csv:
        return
    parent = os.path.dirname(os.path.abspath(failed_csv))
    if parent:
        os.makedirs(parent, exist_ok=True)

    new_row = {
        "username": u_clean,
        "password": password or "",
        "status": (status or "LOI").strip(),
        "last_state": (last_state or "").strip(),
        "note": (note or "").replace("\r", " ").replace("\n", " ").strip(),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with _FAILED_CSV_LOCK:
        rows: List[Dict[str, str]] = []
        updated = False
        if os.path.isfile(failed_csv):
            try:
                with open(failed_csv, mode="r", encoding="utf-8-sig", newline="") as f:
                    for r in csv.DictReader(f):
                        norm = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
                        ru = norm.get("username", "")
                        if not ru:
                            continue
                        if ru == u_clean:
                            # Giữ lại mật khẩu cũ nếu lượt mới không có
                            if not new_row["password"] and norm.get("password"):
                                new_row["password"] = norm["password"]
                            rows.append(new_row)
                            updated = True
                        else:
                            rows.append({k: norm.get(k, "") for k in FAILED_CSV_FIELDS})
            except Exception:
                rows = []
        if not updated:
            rows.append(new_row)
        with open(failed_csv, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FAILED_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def remove_failed_account(failed_csv: str, username: str) -> bool:
    """Tự động gỡ tài khoản khỏi data/failed_accounts.csv khi đã chạy lại thành công (XONG)."""
    u_clean = (username or "").strip()
    if not u_clean or not failed_csv or not os.path.isfile(failed_csv):
        return False
    with _FAILED_CSV_LOCK:
        rows: List[Dict[str, str]] = []
        removed = False
        try:
            with open(failed_csv, mode="r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    norm = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
                    ru = norm.get("username", "")
                    if not ru:
                        continue
                    if ru == u_clean:
                        removed = True
                        continue
                    rows.append({k: norm.get(k, "") for k in FAILED_CSV_FIELDS})
        except Exception:
            return False
        if not removed:
            return False
        with open(failed_csv, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FAILED_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return True


def load_failed_accounts_public(failed_csv: str) -> List[Dict]:
    """Đọc danh sách tài khoản lỗi để hiển thị trên UI (tuyệt đối KHÔNG trả về mật khẩu)."""
    if not failed_csv or not os.path.isfile(failed_csv):
        return []
    out: List[Dict] = []
    with _FAILED_CSV_LOCK:
        try:
            with open(failed_csv, mode="r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    norm = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
                    u = norm.get("username", "")
                    if not u:
                        continue
                    out.append(
                        {
                            "index": len(out) + 1,
                            "username": u,
                            "status": norm.get("status", "LOI"),
                            "last_state": norm.get("last_state", ""),
                            "note": norm.get("note", ""),
                            "timestamp": norm.get("timestamp", ""),
                        }
                    )
        except Exception:
            return []
    return out


def clear_failed_accounts(failed_csv: str) -> None:
    """Xóa sạch danh sách tài khoản lỗi trong file failed CSV chỉ định."""
    if not failed_csv:
        return
    parent = os.path.dirname(os.path.abspath(failed_csv))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with _FAILED_CSV_LOCK:
        with open(failed_csv, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FAILED_CSV_FIELDS)
            writer.writeheader()


def derive_tab_failed_csv_path(data_dir: str, csv_label: str, is_custom: bool = True) -> str:
    """
    Suy ra đường dẫn file lỗi riêng theo tên file CSV gốc của từng tab.
    - Tab dùng CSV chung (accounts.csv) -> data/failed_accounts.csv (tương thích ngược).
    - Tab dùng CSV riêng (VD: accounts-1-36-tab0.csv) -> data/accounts-1-36-tab0_fail.csv.
    """
    if not is_custom:
        return os.path.join(data_dir, "failed_accounts.csv")
    base = os.path.basename((csv_label or "").strip())
    stem, _ = os.path.splitext(base)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not safe_stem or safe_stem.lower() == "accounts":
        return os.path.join(data_dir, "failed_accounts.csv")
    if safe_stem.lower().endswith("_fail"):
        fname = f"{safe_stem}.csv"
    else:
        fname = f"{safe_stem}_fail.csv"
    return os.path.join(data_dir, fname)


CHECKPOINT_RESET_HOUR_LOCAL = 7  # Play Together VNG reset ngày mới lúc 07:00 sáng giờ Việt Nam (00:00 UTC)


def today_date_str(
    now: Optional[datetime] = None,
    reset_hour: int = CHECKPOINT_RESET_HOUR_LOCAL,
) -> str:
    """
    Ngày game hiện tại dạng YYYY-MM-DD tính theo mốc reset 07:00 sáng giờ Việt Nam:
    - Từ 00:00 đến 06:59 sáng hôm nay vẫn thuộc ngày game hôm qua (chạy xuyên đêm KHÔNG bị reset giữa chừng!).
    - Đúng 07:00 sáng tự động sang ngày game mới -> tự reset tiến độ DONE về 0.
    """
    dt = now or datetime.now()
    game_day = dt - timedelta(hours=int(reset_hour))
    return game_day.strftime("%Y-%m-%d")


def _read_checkpoints_file_unlocked(checkpoint_path: str) -> Dict[str, Dict]:
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        return {}
    try:
        with open(checkpoint_path, mode="r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}


def _write_checkpoints_file_unlocked(checkpoint_path: str, data: Dict[str, Dict]) -> None:
    if not checkpoint_path:
        return
    parent = os.path.dirname(os.path.abspath(checkpoint_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{checkpoint_path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp_path, mode="w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp_path, checkpoint_path)


def _blank_checkpoint_entry(day: str, csv_label: str = "") -> Dict:
    return {
        "date": day,
        "csv_label": csv_label or "",
        "done": {},
        "last_done_username": "",
        "updated_at": "",
    }


def load_tab_checkpoint(
    checkpoint_path: str,
    serial: str,
    *,
    today: Optional[str] = None,
    expected_csv_label: Optional[str] = None,
) -> Dict:
    """
    Đọc checkpoint hôm nay cho 1 tab LDPlayer (tuyệt đối không chứa mật khẩu).
    Tự động trả rỗng nếu đã sang ngày mới hoặc tab đổi sang file CSV khác.
    """
    day = today or today_date_str()
    key = (serial or "__default__").strip() or "__default__"
    with _CHECKPOINTS_LOCK:
        all_data = _read_checkpoints_file_unlocked(checkpoint_path)
    entry = all_data.get(key)
    if not isinstance(entry, dict):
        return _blank_checkpoint_entry(day, expected_csv_label or "")
    if str(entry.get("date", "")).strip() != day:
        return _blank_checkpoint_entry(day, expected_csv_label or "")
    saved_label = str(entry.get("csv_label", "")).strip()
    if expected_csv_label and saved_label and saved_label != expected_csv_label:
        return _blank_checkpoint_entry(day, expected_csv_label)
    done_raw = entry.get("done")
    done_clean: Dict[str, Dict] = {}
    if isinstance(done_raw, dict):
        for u, info in done_raw.items():
            u_clean = str(u or "").strip()
            if not u_clean:
                continue
            if isinstance(info, dict):
                done_clean[u_clean] = {
                    "source": str(info.get("source", "auto") or "auto"),
                    "status": str(info.get("status", "Xong") or "Xong"),
                    "updated_at": str(info.get("updated_at", "") or ""),
                    "harvested": int(info.get("harvested", 0) or 0),
                    "planted": int(info.get("planted", 0) or 0),
                    "note": str(info.get("note", "") or ""),
                }
            else:
                done_clean[u_clean] = {
                    "source": "auto",
                    "status": "Xong",
                    "updated_at": "",
                    "harvested": 0,
                    "planted": 0,
                    "note": "",
                }
    return {
        "date": day,
        "csv_label": saved_label or (expected_csv_label or ""),
        "done": done_clean,
        "last_done_username": str(entry.get("last_done_username", "") or ""),
        "updated_at": str(entry.get("updated_at", "") or ""),
    }


def mark_checkpoint_done(
    checkpoint_path: str,
    serial: str,
    username: str,
    *,
    csv_label: str = "",
    source: str = "auto",
    status: str = "Xong",
    harvested: int = 0,
    planted: int = 0,
    note: str = "",
    today: Optional[str] = None,
) -> Dict:
    """Đánh dấu 1 username là đã DONE hôm nay cho tab (ghi atomic, không lưu mật khẩu)."""
    u_clean = (username or "").strip()
    day = today or today_date_str()
    key = (serial or "__default__").strip() or "__default__"
    if not u_clean or not checkpoint_path:
        return _blank_checkpoint_entry(day, csv_label)

    now_time = datetime.now().strftime("%H:%M:%S")
    now_full = f"{day} {now_time}"
    with _CHECKPOINTS_LOCK:
        all_data = _read_checkpoints_file_unlocked(checkpoint_path)
        entry = all_data.get(key)
        if not isinstance(entry, dict) or str(entry.get("date", "")).strip() != day:
            entry = _blank_checkpoint_entry(day, csv_label)
        elif csv_label and entry.get("csv_label") and entry.get("csv_label") != csv_label:
            entry = _blank_checkpoint_entry(day, csv_label)
        if not isinstance(entry.get("done"), dict):
            entry["done"] = {}
        if csv_label:
            entry["csv_label"] = csv_label
        entry["done"][u_clean] = {
            "source": "manual" if source == "manual" else "auto",
            "status": status or ("Xong (Thủ công)" if source == "manual" else "Xong"),
            "updated_at": now_time,
            "harvested": int(harvested or 0),
            "planted": int(planted or 0),
            "note": (note or "").replace("\r", " ").replace("\n", " ").strip(),
        }
        entry["last_done_username"] = u_clean
        entry["updated_at"] = now_full
        all_data[key] = entry
        _write_checkpoints_file_unlocked(checkpoint_path, all_data)
        return dict(entry)


def unmark_checkpoint_done(
    checkpoint_path: str,
    serial: str,
    username: str,
    *,
    today: Optional[str] = None,
) -> Dict:
    """Bỏ đánh dấu DONE hôm nay cho 1 username (để tab chạy lại acc đó)."""
    u_clean = (username or "").strip()
    day = today or today_date_str()
    key = (serial or "__default__").strip() or "__default__"
    if not checkpoint_path:
        return _blank_checkpoint_entry(day)

    now_full = f"{day} {datetime.now().strftime('%H:%M:%S')}"
    with _CHECKPOINTS_LOCK:
        all_data = _read_checkpoints_file_unlocked(checkpoint_path)
        entry = all_data.get(key)
        if not isinstance(entry, dict) or str(entry.get("date", "")).strip() != day:
            return _blank_checkpoint_entry(day)
        done_map = entry.get("done")
        if isinstance(done_map, dict) and u_clean in done_map:
            done_map.pop(u_clean, None)
            if entry.get("last_done_username") == u_clean:
                entry["last_done_username"] = next(reversed(done_map.keys()), "")
            entry["updated_at"] = now_full
            all_data[key] = entry
            _write_checkpoints_file_unlocked(checkpoint_path, all_data)
        return dict(entry)


def mark_checkpoint_range(
    checkpoint_path: str,
    serial: str,
    usernames: List[str],
    *,
    done: bool = True,
    csv_label: str = "",
    source: str = "manual",
    note: str = "Đánh dấu thủ công",
    today: Optional[str] = None,
) -> Dict:
    """Đánh dấu hoặc bỏ đánh dấu DONE hàng loạt nhiều username trong 1 lần ghi atomic."""
    day = today or today_date_str()
    key = (serial or "__default__").strip() or "__default__"
    cleaned = [str(u or "").strip() for u in usernames if str(u or "").strip()]
    if not checkpoint_path:
        return _blank_checkpoint_entry(day, csv_label)

    now_time = datetime.now().strftime("%H:%M:%S")
    now_full = f"{day} {now_time}"
    with _CHECKPOINTS_LOCK:
        all_data = _read_checkpoints_file_unlocked(checkpoint_path)
        entry = all_data.get(key)
        if not isinstance(entry, dict) or str(entry.get("date", "")).strip() != day:
            entry = _blank_checkpoint_entry(day, csv_label)
        elif csv_label and entry.get("csv_label") and entry.get("csv_label") != csv_label:
            entry = _blank_checkpoint_entry(day, csv_label)
        if not isinstance(entry.get("done"), dict):
            entry["done"] = {}
        if csv_label:
            entry["csv_label"] = csv_label

        if done:
            for u in cleaned:
                entry["done"][u] = {
                    "source": "manual" if source == "manual" else "auto",
                    "status": "Xong (Thủ công)" if source == "manual" else "Xong",
                    "updated_at": now_time,
                    "harvested": 0,
                    "planted": 0,
                    "note": note,
                }
            if cleaned:
                entry["last_done_username"] = cleaned[-1]
        else:
            for u in cleaned:
                entry["done"].pop(u, None)
            if entry.get("last_done_username") not in entry["done"]:
                entry["last_done_username"] = next(reversed(entry["done"].keys()), "")

        entry["updated_at"] = now_full
        all_data[key] = entry
        _write_checkpoints_file_unlocked(checkpoint_path, all_data)
        return dict(entry)


def reset_tab_checkpoint(
    checkpoint_path: str,
    serial: str,
    *,
    csv_label: str = "",
    today: Optional[str] = None,
) -> Dict:
    """Reset toàn bộ tiến độ hôm nay của riêng 1 tab LDPlayer (không ảnh hưởng các tab khác)."""
    day = today or today_date_str()
    key = (serial or "__default__").strip() or "__default__"
    entry = _blank_checkpoint_entry(day, csv_label)
    entry["updated_at"] = f"{day} {datetime.now().strftime('%H:%M:%S')}"
    if not checkpoint_path:
        return entry
    with _CHECKPOINTS_LOCK:
        all_data = _read_checkpoints_file_unlocked(checkpoint_path)
        all_data[key] = entry
        _write_checkpoints_file_unlocked(checkpoint_path, all_data)
    return entry


def summarize_tab_checkpoint(accounts: List[Dict], checkpoint_entry: Dict) -> Dict:
    """Tổng hợp số acc đã xong / còn lại / acc kế tiếp để hiển thị trực tiếp trên UI từng tab."""
    done_map = checkpoint_entry.get("done") if isinstance(checkpoint_entry.get("done"), dict) else {}
    total = len(accounts)
    done_cnt = 0
    next_idx = 0
    next_user = ""
    for acc in accounts:
        u = str(acc.get("username", "")).strip()
        if u in done_map:
            done_cnt += 1
        elif not next_user:
            next_idx = int(acc.get("index", 0) or 0)
            next_user = u
    return {
        "date": str(checkpoint_entry.get("date", "") or today_date_str()),
        "csv_label": str(checkpoint_entry.get("csv_label", "") or ""),
        "done_count": done_cnt,
        "total_count": total,
        "remaining_count": max(0, total - done_cnt),
        "last_done_username": str(checkpoint_entry.get("last_done_username", "") or ""),
        "next_index": next_idx,
        "next_username": next_user,
        "updated_at": str(checkpoint_entry.get("updated_at", "") or ""),
    }


class _StoppedByUser(Exception):
    """Ngoại lệ nội bộ để ngắt luồng FSM tức thì khi stop_event được bật."""


class _GameCrashed(Exception):
    """Ngoại lệ nội bộ khi phát hiện game bị văng ra màn hình chính Android (launcher)."""


class _GameFrozen(Exception):
    """Ngoại lệ nội bộ khi chờ quá 3 phút (180s) chưa vào được game/Sảnh (nghi treo app -> cần force-stop mở lại)."""


_RESTRICTED_LOCK = threading.Lock()


def _read_restricted_unlocked(json_path: str) -> Dict[str, Dict]:
    if not json_path or not os.path.isfile(json_path):
        return {}
    try:
        with open(json_path, mode="r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_restricted_unlocked(json_path: str, data: Dict[str, Dict]) -> None:
    if not json_path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    tmp_path = f"{json_path}.tmp"
    with open(tmp_path, mode="w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, json_path)


def _parse_restricted_until(until_str: str) -> Optional[datetime]:
    raw = (until_str or "").strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def load_restricted_accounts(
    json_path: str,
    *,
    now: Optional[datetime] = None,
    auto_unban: bool = True,
) -> Tuple[Dict[str, Dict], List[str]]:
    """
    Đọc danh sách acc bị hạn chế lưu cứng (xuyên suốt nhiều ngày, không reset theo ngày).
    Nếu `auto_unban=True`: tự động mở khóa mọi acc đã quá thời điểm `restricted_until`.
    Trả về (active_restricted_map, newly_unbanned_usernames).
    """
    ref_now = now or datetime.now()
    unbanned: List[str] = []
    with _RESTRICTED_LOCK:
        data = _read_restricted_unlocked(json_path)
        if auto_unban and data:
            changed = False
            for u in list(data.keys()):
                entry = data.get(u) or {}
                if entry.get("permanent"):
                    continue
                until_dt = _parse_restricted_until(str(entry.get("restricted_until", "")))
                if until_dt is not None and ref_now >= until_dt:
                    del data[u]
                    unbanned.append(u)
                    changed = True
            if changed:
                _write_restricted_unlocked(json_path, data)
        return {k: dict(v) for k, v in data.items() if isinstance(v, dict)}, unbanned


def mark_account_restricted(
    json_path: str,
    username: str,
    info: Optional[Dict[str, object]] = None,
    *,
    now: Optional[datetime] = None,
) -> Dict:
    """Đánh dấu cứng 1 tài khoản bị hạn chế kèm thời lượng & ngày giờ hết hạn."""
    u = (username or "").strip()
    if not u:
        return {}
    ref_now = now or datetime.now()
    src = info or {}
    duration_text = str(src.get("duration_text") or "Không rõ thời hạn")
    restricted_until = str(src.get("restricted_until") or "")
    started_at = str(src.get("started_at") or "")
    permanent = bool(src.get("permanent", False))
    note = str(src.get("note") or f"Bị hạn chế ({duration_text})")
    entry = {
        "username": u,
        "duration_text": duration_text,
        "restricted_until": restricted_until,
        "started_at": started_at,
        "permanent": permanent,
        "detected_at": ref_now.strftime("%Y-%m-%d %H:%M:%S"),
        "note": note,
    }
    with _RESTRICTED_LOCK:
        data = _read_restricted_unlocked(json_path)
        data[u] = entry
        _write_restricted_unlocked(json_path, data)
    return dict(entry)


def unmark_account_restricted(json_path: str, username: str) -> bool:
    """Mở khóa thủ công 1 tài khoản khỏi danh sách bị hạn chế."""
    u = (username or "").strip()
    if not u:
        return False
    with _RESTRICTED_LOCK:
        data = _read_restricted_unlocked(json_path)
        if u not in data:
            return False
        del data[u]
        _write_restricted_unlocked(json_path, data)
    return True


_ASSETS_LOCK = threading.Lock()


def _read_assets_unlocked(json_path: str) -> Dict[str, Dict]:
    if not json_path or not os.path.isfile(json_path):
        return {}
    try:
        with open(json_path, mode="r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_assets_unlocked(json_path: str, data: Dict[str, Dict]) -> None:
    if not json_path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    tmp_path = f"{json_path}.tmp"
    with open(tmp_path, mode="w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, json_path)


def load_account_assets(json_path: str) -> Dict[str, Dict]:
    """Đọc số Kim cương tím & Vé Coupon đã lưu cứng của từng acc (bền vững nhiều ngày)."""
    with _ASSETS_LOCK:
        data = _read_assets_unlocked(json_path)
        return {k: dict(v) for k, v in data.items() if isinstance(v, dict)}


def save_account_assets(
    json_path: str,
    username: str,
    *,
    purple_diamonds: Optional[int] = None,
    coupons: Optional[int] = None,
    now: Optional[datetime] = None,
) -> Dict:
    """Lưu cứng số Kim cương tím & Vé Coupon mới nhất của tài khoản vào `data/account_assets.json`."""
    u = (username or "").strip()
    if not u or (purple_diamonds is None and coupons is None):
        return {}
    ref_now = now or datetime.now()
    with _ASSETS_LOCK:
        data = _read_assets_unlocked(json_path)
        prev = data.get(u) if isinstance(data.get(u), dict) else {}
        d_val = int(purple_diamonds) if purple_diamonds is not None else prev.get("purple_diamonds")
        c_val = int(coupons) if coupons is not None else prev.get("coupons")
        note = vision.format_shop_assets_note(d_val, c_val)
        entry = {
            "username": u,
            "purple_diamonds": d_val,
            "coupons": c_val,
            "note": note,
            "updated_at": ref_now.strftime("%Y-%m-%d %H:%M:%S"),
        }
        data[u] = entry
        _write_assets_unlocked(json_path, data)
    return dict(entry)


class _AccountRestricted(Exception):
    """Ngoại lệ nội bộ khi gặp hộp thoại 'ĐĂNG NHẬP BỊ HẠN CHẾ' -> cần đánh dấu ban + xóa dữ liệu game & tải lại."""

    def __init__(self, message: str = "Đăng nhập bị hạn chế", info: Optional[Dict[str, object]] = None) -> None:
        super().__init__(message)
        self.info: Dict[str, object] = dict(info or {})


# Số lần tối đa xóa dữ liệu game + đăng nhập lại cho MỖI tài khoản bị hạn chế (tránh lặp vô hạn nếu acc bị ban thật).
MAX_RESTRICTED_WIPES = 1
# Tải lại dữ liệu game có thể mất nhiều phút: tổng tối đa 30 phút, và coi là treo nếu 5 phút không có gì thay đổi.
REDOWNLOAD_TIMEOUT_SEC = 1800.0
REDOWNLOAD_STALL_SEC = 300.0


def tap_restricted_ok(wf, frame: np.ndarray) -> None:
    """Bấm OK của hộp thoại hạn chế để game quay về màn Login."""
    h, w = frame.shape[:2]
    m_ok = wf._find(frame, "btn_ok_blue", threshold=0.70)
    if m_ok and (w * 0.38 <= m_ok.x <= w * 0.62):
        wf._tap(m_ok.x, m_ok.y)
    else:
        wf._tap(int(w * 0.50), int(h * 0.75))
    wf._wait(1.0)


def dismiss_notification_permission(wf, frame: np.ndarray) -> bool:
    """Nếu gặp hộp thoại Android 'Cho phép gửi thông báo?' -> bấm 'KHÔNG CHO PHÉP' (nút dưới)."""
    if not vision.is_notification_permission_dialog(frame):
        return False
    h, w = frame.shape[:2]
    tx, ty = int(w * 0.50), int(h * 0.66)
    wf._tap(tx, ty)
    wf._log(f"Hộp thoại quyền thông báo Android -> bấm 'KHÔNG CHO PHÉP' ({tx}, {ty})", level="ok")
    wf._wait(1.0)
    return True


def wipe_and_redownload_game(wf, reason: str = "Acc bị HẠN CHẾ đăng nhập") -> None:
    """
    Thoát game -> xóa sạch dữ liệu game (pm clear) -> mở lại -> CHỜ tải dữ liệu xong tới khi hiện màn Login.
    Trong lúc tải KHÔNG áp dụng ngưỡng treo 3 phút (chỉ coi là treo nếu 5 phút màn hình đứng im hoàn toàn).
    `wf` là HarvestWorkflow hoặc CheckinWorkflow (dùng chung các tiện ích _log/_wait/_capture_bgr/_find).
    """
    pkg = wf.config.game_package or "com.vng.playtogether"
    wf._log(f"{reason} -> thoát game, xóa sạch dữ liệu {pkg} rồi tải lại từ đầu...", level="warn")
    try:
        wf.adb.force_stop_app(wf.serial, pkg)
    except Exception:
        pass
    wf._wait(1.5)
    wf.adb.clear_app_data(wf.serial, pkg)
    wf._log("Đã xóa dữ liệu game -> mở lại game và chờ tải dữ liệu tới màn hình Login...", level="ok")
    wf._wait(1.0)
    wf.adb.launch_app(wf.serial, pkg)
    wf._wait(6.0)
    wf._last_fg_check_ts = time.monotonic() + 5.0

    start = time.monotonic()
    last_change = start
    last_log = start
    prev: Optional[np.ndarray] = None
    while True:
        frame = wf._capture_bgr()
        paused = wf._consume_paused_sec()
        if paused > 0:
            start += paused
            last_change += paused
        now = time.monotonic()

        if dismiss_notification_permission(wf, frame):
            last_change = now
            prev = None
            continue

        if (
            wf._find(frame, "btn_login_account")
            or wf._find(frame, "btn_zing")
            or wf._find(frame, "zing_pass_field")
            or wf._find(frame, "zing_user_field")
            or wf._find(frame, "btn_zing_submit")
            or wf._find(frame, "btn_agree_all")
        ):
            wf._log("Đã tải xong dữ liệu -> thấy màn hình Login, tiến hành đăng nhập lại!", level="ok")
            return

        downloading = vision.is_download_screen(frame)
        if downloading or prev is None or vision.compute_frame_diff(prev, frame) >= 0.8:
            last_change = now
        prev = frame

        if now - last_log >= 30.0:
            last_log = now
            wf._log(
                "Đang tải lại dữ liệu game..." if downloading else "Đang chờ game khởi động / hiện màn Login...",
                level="info",
            )
        if now - last_change >= REDOWNLOAD_STALL_SEC:
            raise _GameFrozen(f"Màn hình đứng im {int(REDOWNLOAD_STALL_SEC)}s khi tải lại dữ liệu game")
        if now - start >= REDOWNLOAD_TIMEOUT_SEC:
            raise _GameFrozen(f"Tải lại dữ liệu game quá {int(REDOWNLOAD_TIMEOUT_SEC)}s chưa tới màn Login")
        wf._wait(max(0.5, float(getattr(wf.config, "poll_interval_sec", 0.8))))


def advance_intro_cutscene(wf, frame: np.ndarray) -> bool:
    """
    Vượt phân cảnh cắt cảnh lần đầu (sau khi tải lại dữ liệu): bấm khung thoại NPC (Ellin...) để qua câu,
    hoặc bấm đúng đầu ngón tay bàn tay chỉ dẫn. Trả về True nếu vừa thao tác.
    """
    h, w = frame.shape[:2]
    if vision.has_npc_dialogue_box(frame):
        wf._tap(int(w * 0.55), int(h * 0.85))
        wf._log("Cắt cảnh lần đầu: bấm khung thoại để qua câu", level="info")
        wf._wait(0.55)
        return True
    tpl = wf._tpl_path("tutorial_hand")
    if os.path.isfile(tpl):
        m_hand = vision.find_tutorial_hand(frame, tpl, threshold=0.90)
        if m_hand:
            wf._tap(m_hand.x, m_hand.y)
            wf._log(f"Cắt cảnh lần đầu: bấm theo bàn tay chỉ dẫn ({m_hand.x}, {m_hand.y})", level="ok")
            wf._wait(0.85)
            return True
    return False


class HarvestWorkflow:
    """
    Máy trạng thái hữu hạn (FSM) 8 trạng thái cho Chức năng A, gắn với 1 tab LDPlayer (serial).
    """

    def __init__(
        self,
        adb: ADBClient,
        serial: str,
        config: HarvestConfig,
        stop_event: threading.Event,
        log_cb: Optional[Callable[[str, str, str], None]] = None,
        progress_cb: Optional[Callable[[Dict], None]] = None,
        checkin_config: Optional[object] = None,
        checkin_progress_cb: Optional[Callable[[Dict], None]] = None,
        pause_event: Optional[threading.Event] = None,
    ) -> None:
        self.adb = adb
        self.serial = serial
        self.config = config
        self.stop_event = stop_event
        self.pause_event = pause_event
        self._log_cb = log_cb
        self._progress_cb = progress_cb
        self._checkin_config = checkin_config
        self._checkin_progress_cb = checkin_progress_cb

        self.accounts_csv, self.results_csv, self.templates_dir = config.resolved_paths()
        self.failed_accounts_csv: str = config.resolved_failed_csv()
        self.checkpoint_json: str = config.resolved_checkpoint_json()
        self.restricted_json: str = config.resolved_restricted_json()
        self.state: HarvestState = HarvestState.IDLE
        self.current_acc_idx: int = 0
        self.total_acc: int = 0
        self.current_username: str = ""
        self._active_secret: str = ""
        self.harvested_total: int = 0
        self.planted_total: int = 0
        self.account_progress: List[AccountProgress] = []
        self._last_fg_check_ts: float = 0.0
        self._paused_accum_sec: float = 0.0
        self._last_account_logged_out: bool = False
        self._account_start_ts: float = 0.0
        self._intro_expected: bool = False
        self._in_popup_guard: bool = False
        snap_dir = os.path.join(os.path.dirname(os.path.abspath(self.results_csv)), "debug_snapshots")
        self._blackbox = BlackboxRecorder(snapshots_dir=snap_dir, serial=self.serial, max_frames=4, min_interval_sec=0.8)

    # ------------------------------------------------------------------
    # Tiện ích nội bộ: log an toàn, chờ có thể ngắt/tạm dừng, chụp ảnh, tìm mẫu
    # ------------------------------------------------------------------
    def _log(self, message: str, level: str = "info") -> None:
        safe_msg = sanitize_secret(message, self._active_secret)
        if self._log_cb:
            self._log_cb(safe_msg, self.serial, level)

    def _consume_paused_sec(self) -> float:
        sec = self._paused_accum_sec
        self._paused_accum_sec = 0.0
        return sec

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise _StoppedByUser()
        if self.pause_event is not None and self.pause_event.is_set():
            pause_t0 = time.monotonic()
            self._log(
                f"Đang TẠM DỪNG tại [{self.current_username or 'Acc'}] ({self.state.value}) — "
                "bạn có thể thao tác tay trên LDPlayer, xong bấm 'Tiếp tục' để chạy tiếp!",
                level="warn",
            )
            while self.pause_event.is_set():
                if self.stop_event.wait(0.15):
                    raise _StoppedByUser()
            paused_dur = time.monotonic() - pause_t0
            self._paused_accum_sec += paused_dur
            self._last_fg_check_ts = time.monotonic()
            self._log(
                f"Tiếp tục chạy tại [{self.current_username or 'Acc'}] ({self.state.value}) sau {paused_dur:.1f}s tạm dừng!",
                level="ok",
            )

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

    def _set_state(self, new_state: HarvestState, progress: Optional[AccountProgress] = None) -> None:
        self.state = new_state
        if progress is not None:
            progress.last_state = new_state.value
            progress.updated_at = datetime.now().strftime("%H:%M:%S")
        self._emit_progress()

    def _emit_progress(self) -> None:
        if not self._progress_cb:
            return
        self._progress_cb(
            {
                "serial": self.serial,
                "state": self.state.value,
                "current_acc_idx": self.current_acc_idx,
                "total_acc": self.total_acc,
                "current_username": self.current_username,
                "harvested_total": self.harvested_total,
                "planted_total": self.planted_total,
                "accounts": [p.to_dict() for p in self.account_progress],
            }
        )

    def _tpl_path(self, key: str) -> str:
        return os.path.join(self.templates_dir, f"{key}.png")

    def _is_on_launcher(self) -> bool:
        """Kiểm tra xem game có vừa bị văng ra màn hình chính (LDPlayer launcher) hay không."""
        if not hasattr(self.adb, "get_foreground_package"):
            return False
        pkg = (self.adb.get_foreground_package(self.serial) or "").lower()
        return bool(pkg and "launcher" in pkg)

    def _ensure_game_foreground(self, force_check: bool = False) -> bool:
        """
        Kiểm tra định kỳ (mỗi 10s hoặc khi force_check): nếu đang ở màn hình chính -> mở lại game.
        Trả về True nếu vừa phải mở lại game.
        """
        now = time.monotonic()
        if not force_check and (now - self._last_fg_check_ts) < 10.0:
            return False
        self._last_fg_check_ts = now
        if self._is_on_launcher() and hasattr(self.adb, "launch_app"):
            pkg = self.config.game_package or "com.vng.playtogether"
            self._log(f"Phát hiện game bị văng ra màn hình chính -> tự động mở lại {pkg}!", level="warn")
            self.adb.launch_app(self.serial, pkg)
            self._wait(6.0)
            self._last_fg_check_ts = time.monotonic() + 5.0
            return True
        return False

    def _dismiss_unexpected_popup_if_any(self, frame: np.ndarray) -> bool:
        """
        Lá chắn toàn cục trong HarvestWorkflow:
        1. Bắt khung thoại NPC giới thiệu content mới / hướng dẫn ở mọi màn hình (trừ FARM_TUTORIAL đã có xử lý riêng)
           và tap khung thoại để qua như tutorial.
        2. Tự đóng popup ưu đãi bật bất ngờ (nút X trắng viền đen + nền phủ tối).
        """
        if self._in_popup_guard or self.state in (
            HarvestState.IDLE,
            HarvestState.INIT_ACCOUNT,
            HarvestState.LOGIN_PROMPT,
            HarvestState.LOGIN_METHODS,
            HarvestState.ZING_FORM,
        ):
            return False

        # Bắt hội thoại NPC giới thiệu content mới ở mọi màn hình ngoài GO_HOME / FARM_TUTORIAL
        # (vì GO_HOME chủ động chuyển sang FARM_TUTORIAL để xử lý đầy đủ cả thoại NPC + bàn tay chỉ dẫn)
        if self.state not in (HarvestState.GO_HOME, HarvestState.FARM_TUTORIAL) and vision.has_npc_dialogue_box(frame):
            self._in_popup_guard = True
            try:
                h, w = frame.shape[:2]
                tx, ty = int(w * 0.55), int(h * 0.85)
                self._log(
                    f"[{self.state.value}] Phát hiện khung thoại NPC giới thiệu content mới -> bấm ({tx}, {ty}) đi tiếp!",
                    level="info",
                )
                self._tap(tx, ty)
                self._wait(0.45)
                return True
            finally:
                self._in_popup_guard = False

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
            if self.config.enable_blackbox:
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
        """
        So sánh độ sáng trung bình của vùng khớp trên màn hình với ảnh mẫu gốc.
        Khi có popup phủ lớp nền tối (VD: hộp thoại 'Bạn có chắc muốn thoát trò chơi không?'),
        TM_CCOEFF_NORMED vẫn cho điểm > 0.85 nhưng tỷ lệ độ sáng tụt xuống ~0.45 (< 0.75).
        """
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
        """
        Trả về (match, is_dimmed):
        - (match, False): thấy icon Điện thoại sáng rõ (không bị popup che).
        - (match, True): thấy icon Điện thoại nhưng bị phủ lớp tối của modal/popup.
        - (None, False): chưa thấy icon Điện thoại.
        """
        m = self._find(frame, "icon_phone")
        if m is None:
            return None, False
        ratio = self._template_brightness_ratio(frame, m, "icon_phone")
        return m, (ratio < 0.75)

    def _find_ticks(self, frame: np.ndarray) -> List[vision.MatchResult]:
        tpl = self._tpl_path("tick_xanh")
        if os.path.isfile(tpl):
            # Đã cắt mẫu tick_xanh.png -> chỉ dùng Template Matching để tránh nhận nhầm cỏ/lá xanh ngoài sân
            return vision.find_all_templates(frame, tpl, threshold=self.config.match_threshold)
        return vision.find_green_checkmarks_hsv(frame)

    def _find_tutorial_hand(self, frame: np.ndarray) -> Optional[vision.MatchResult]:
        tpl = self._tpl_path("tutorial_hand")
        if not os.path.isfile(tpl):
            return None
        return vision.find_tutorial_hand(frame, tpl, threshold=0.90)

    def _detect_farm_tutorial(self, frame: np.ndarray) -> bool:
        """
        Nhận biết acc đang bị dính cắt cảnh hướng dẫn lần đầu:
        - NPC Hank (Tutorial Nông trại)
        - Khung thoại NPC tổng quát (VD: Silver Nine hướng dẫn Bẫy cá trong Điện thoại)
        - Bàn tay trắng chỉ dẫn (tutorial_hand)
        """
        if self._find(frame, "npc_hank", threshold=0.78) is not None:
            return True
        if vision.has_npc_dialogue_box(frame):
            return True
        if self._find_tutorial_hand(frame) is not None:
            return True
        return False

    def _tap(self, x: int, y: int) -> None:
        self._check_stop()
        self.adb.tap(self.serial, x, y)

    def _wait_for_template(
        self,
        key: str,
        timeout_sec: float,
        threshold: Optional[float] = None,
    ) -> Optional[vision.MatchResult]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            self._check_stop()
            frame = self._capture_bgr()
            match = self._find(frame, key, threshold=threshold)
            if match is not None:
                return match
            self._wait(self.config.poll_interval_sec)
        return None

    # ------------------------------------------------------------------
    # Điểm chạy chính của toàn bộ danh sách tài khoản CSV
    # ------------------------------------------------------------------
    def run(self, accounts: Optional[List[AccountRecord]] = None) -> List[AccountProgress]:
        if accounts is not None:
            all_accounts = accounts
            source_name = "danh sách truyền trực tiếp"
        elif self.config.use_failed_accounts:
            all_accounts = load_accounts_csv(self.failed_accounts_csv)
            source_name = os.path.basename(self.failed_accounts_csv)
        else:
            all_accounts = load_accounts_csv(self.accounts_csv)
            source_name = os.path.basename(self.accounts_csv)

        # Áp dụng cắt dải dòng CSV (hỗ trợ chạy song song nhiều tab; chế độ chạy lại acc lỗi chạy hết file failed)
        if self.config.use_failed_accounts and accounts is None:
            selected = list(all_accounts)
        else:
            start_idx = max(1, int(self.config.start_row or 1)) - 1
            end_idx = int(self.config.end_row or 0)
            selected = all_accounts[start_idx:end_idx] if end_idx > 0 else all_accounts[start_idx:]

        self.total_acc = len(selected)
        self.account_progress = [
            AccountProgress(index=acc.index, username=acc.username) for acc in selected
        ]

        # Nạp danh sách acc bị hạn chế lưu cứng (tự động mở khóa acc nào đã đến ngày hết hạn!)
        restricted_map: Dict[str, Dict] = {}
        if self.restricted_json:
            restricted_map, auto_unbanned = load_restricted_accounts(self.restricted_json, auto_unban=True)
            if auto_unbanned:
                self._log(
                    f"Tự động MỞ KHÓA {len(auto_unbanned)} acc đã hết thời gian hạn chế: {', '.join(auto_unbanned)}",
                    level="ok",
                )
            for acc, prog in zip(selected, self.account_progress):
                r_info = restricted_map.get(acc.username)
                if r_info:
                    prog.status = "Bị hạn chế"
                    prog.note = str(r_info.get("note") or "Bị hạn chế đăng nhập")
                    prog.updated_at = str(r_info.get("detected_at") or "")

        # Nạp checkpoint hôm nay của riêng tab để tự động bỏ qua các acc đã XONG (auto hoặc thủ công)
        csv_lbl = self.config.csv_label or source_name
        done_today_map: Dict[str, Dict] = {}
        if not self.config.use_failed_accounts and self.config.skip_done_today and self.checkpoint_json:
            cp = load_tab_checkpoint(
                self.checkpoint_json,
                self.serial,
                expected_csv_label=csv_lbl if accounts is None else None,
            )
            done_today_map = cp.get("done", {}) or {}
            for acc, prog in zip(selected, self.account_progress):
                if acc.username in restricted_map:
                    continue
                info = done_today_map.get(acc.username)
                if info:
                    prog.status = info.get("status") or ("Xong (Thủ công)" if info.get("source") == "manual" else "Xong")
                    prog.harvested = int(info.get("harvested", 0) or 0)
                    prog.planted = int(info.get("planted", 0) or 0)
                    prog.updated_at = info.get("updated_at", "")
                    ts_hint = f" lúc {info['updated_at']}" if info.get("updated_at") else ""
                    base_note = info.get("note", "")
                    if info.get("source") == "manual":
                        prog.note = base_note or f"Đã đánh dấu thủ công hôm nay{ts_hint}"
                    else:
                        prog.note = base_note or f"Đã xong hôm nay{ts_hint}"
        self._emit_progress()

        if not selected:
            self._log(
                f"Chức năng A: Danh sách tài khoản trống ({source_name}).",
                level="warn",
            )
            self._set_state(HarvestState.COMPLETED)
            return self.account_progress

        restricted_skipped = sum(1 for acc in selected if acc.username in restricted_map)
        skipped_count = sum(
            1 for acc in selected if acc.username in done_today_map and acc.username not in restricted_map
        )
        remaining_count = len(selected) - skipped_count - restricted_skipped
        if remaining_count == 0 and (skipped_count > 0 or restricted_skipped > 0):
            self._log(
                f"Chức năng A: Không còn acc khả dụng để chạy ({skipped_count} đã xong hôm nay, {restricted_skipped} đang bị hạn chế).",
                level="ok",
            )
            self._set_state(HarvestState.COMPLETED)
            return self.account_progress

        mode_hint = " [CHẠY LẠI ACC LỖI]" if self.config.use_failed_accounts else ""
        hint_parts = []
        if skipped_count > 0:
            hint_parts.append(f"bỏ qua {skipped_count} acc đã xong hôm nay")
        if restricted_skipped > 0:
            hint_parts.append(f"bỏ qua {restricted_skipped} acc đang bị hạn chế")
        resume_hint = f" ({', '.join(hint_parts)}, chạy tiếp {remaining_count} acc)" if hint_parts else ""
        self._log(
            f"Chức năng A{mode_hint} bắt đầu FSM với {len(selected)} tài khoản từ {source_name}{resume_hint} "
            f"(chuẩn {self.config.screen_width}x{self.config.screen_height}).",
            level="ok",
        )

        try:
            health_guard = RuntimeHealthGuard(
                adb=self.adb,
                serial=self.serial,
                game_package=self.config.game_package or "com.vng.playtogether",
                stop_event=self.stop_event,
                log_fn=self._log,
                wait_fn=lambda s: self._wait(s),
                check_stop_fn=self._check_stop,
                ram_threshold_percent=float(getattr(self.config, "auto_reboot_ram_percent", 75.0) or 0.0),
                reboot_every_units=max(0, int(getattr(self.config, "auto_reboot_every_n_accounts", 12) or 0)),
                unit_label="acc",
                auto_recover=bool(self.config.auto_recover_disconnect),
                max_recoveries=2,
                recovery_reset_sec=0.0,
                wait_boot_sec=110.0,
                relaunch_wait_sec=7.0,
                clear_onnx_on_cleanup=False,
            )
            for pos, (acc, prog) in enumerate(zip(selected, self.account_progress), start=1):
                self._check_stop()
                if acc.username in restricted_map:
                    self.current_acc_idx = pos
                    self.current_username = acc.username
                    self._emit_progress()
                    continue
                if acc.username in done_today_map:
                    self.current_acc_idx = pos
                    self.current_username = acc.username
                    self._emit_progress()
                    continue
                self.current_acc_idx = pos
                self.current_username = acc.username
                self._active_secret = acc.password
                self._blackbox.clear()
                prog.status = "Đang chạy"
                self._set_state(HarvestState.INIT_ACCOUNT, prog)
                self._log(f"[Acc {pos}/{self.total_acc}] Bắt đầu xử lý tài khoản '{acc.username}'", level="info")

                disconnect_abort = False
                self._last_account_logged_out = False
                self._account_start_ts = time.monotonic()
                try:
                    self._run_single_account(acc, prog)
                except _StoppedByUser:
                    prog.status = "Đã dừng"
                    prog.note = "Người dùng dừng thủ công"
                    prog.updated_at = datetime.now().strftime("%H:%M:%S")
                    raise
                except Exception as exc:
                    safe_err = sanitize_secret(str(exc), acc.password)
                    prog.status = "Lỗi"
                    prog.note = safe_err
                    prog.updated_at = datetime.now().strftime("%H:%M:%S")
                    self._log(
                        f"[Acc {pos}/{self.total_acc}] '{acc.username}' lỗi tại {self.state.value}: {safe_err}",
                        level="error",
                    )
                    append_result_csv(
                        self.results_csv,
                        serial=self.serial,
                        username=acc.username,
                        status="LOI",
                        harvested=prog.harvested,
                        planted=prog.planted,
                        last_state=self.state.value,
                        note=safe_err,
                    )
                finally:
                    # Tự động đồng bộ file tài khoản lỗi riêng của tab + Checkpoint tiến độ hôm nay
                    if prog.status in ("Xong", "Bỏ qua"):
                        remove_failed_account(self.failed_accounts_csv, acc.username)
                        if self.checkpoint_json:
                            mark_checkpoint_done(
                                self.checkpoint_json,
                                self.serial,
                                acc.username,
                                csv_label=csv_lbl,
                                source="auto",
                                status=prog.status,
                                harvested=prog.harvested,
                                planted=prog.planted,
                                note=prog.note,
                            )
                    elif prog.status == "Bị hạn chế":
                        # Acc bị hạn chế đã được lưu cứng vào restricted_accounts.json -> gỡ khỏi failed_accounts.csv
                        remove_failed_account(self.failed_accounts_csv, acc.username)
                    elif prog.status in ("Lỗi", "Cần xử lý thủ công"):
                        if self.config.enable_blackbox:
                            snap_id = self._blackbox.dump(
                                username=acc.username,
                                state=prog.last_state or self.state.value,
                                reason=prog.note,
                                workflow="A",
                                secret=acc.password,
                            )
                            if snap_id:
                                self._log(f"Hộp đen đã lưu ảnh chẩn đoán lỗi: {snap_id}", level="info")
                        st_code = "CAN_XU_LY_THU_CONG" if prog.status == "Cần xử lý thủ công" else "LOI"
                        record_failed_account(
                            self.failed_accounts_csv,
                            username=acc.username,
                            password=acc.password,
                            status=st_code,
                            last_state=prog.last_state or self.state.value,
                            note=prog.note,
                        )
                        if is_adb_disconnect_error(prog.note):
                            disconnect_abort = True
                    self._active_secret = ""
                    self._set_state(HarvestState.NEXT_ACCOUNT, prog)
                    release_process_memory(clear_templates=False, clear_onnx=False)

                if disconnect_abort:
                    recovered = health_guard.try_recover_from_error(prog.note)
                    if recovered:
                        self._last_fg_check_ts = time.monotonic() + 8.0
                        self._last_account_logged_out = True
                    else:
                        self._log(
                            "Phát hiện mất kết nối ADB / Máy ảo LDPlayer bị sập hoặc thiếu RAM -> "
                            "DỪNG vòng lặp CSV an toàn để không đánh dấu lỗi oan các acc còn lại!",
                            level="error",
                        )
                        break

                # CỔNG CHUYỂN PHIÊN AN TOÀN (Không bao giờ dừng cả danh sách chỉ vì 1 acc lỗi!):
                # Nếu acc vừa chạy chưa về màn Login -> thử đăng xuất khẩn cấp; nếu vẫn kẹt thì tự tắt/mở lại game
                # rồi thử đăng xuất thêm 1 lần nữa. Kể cả trường hợp xấu nhất vẫn ghi acc lỗi vào failed_accounts.csv
                # và TIẾP TỤC chạy acc kế tiếp để treo qua đêm không bị gián đoạn!
                if pos < self.total_acc and not self._last_account_logged_out:
                    st_before = prog.last_state or self.state.value
                    still_at_login = st_before in (
                        HarvestState.LOGIN_PROMPT.value,
                        HarvestState.LOGIN_METHODS.value,
                        HarvestState.ZING_FORM.value,
                    )
                    if not still_at_login:
                        self._log(
                            f"[Acc {pos}/{self.total_acc}] '{acc.username}' chưa đăng xuất về màn Login -> "
                            "tự động thử đăng xuất khẩn cấp trước khi sang acc tiếp theo...",
                            level="warn",
                        )
                        emg_ok, emg_note = self._recover_to_login_for_next_account(prog)
                        if emg_ok:
                            self._last_account_logged_out = True
                            self._log(
                                "Đã đưa game về màn Login an toàn -> chạy tiếp acc kế tiếp!",
                                level="ok",
                            )
                        else:
                            if prog.status not in ("Lỗi", "Cần xử lý thủ công", "Bị hạn chế"):
                                record_failed_account(
                                    self.failed_accounts_csv,
                                    username=acc.username,
                                    password=acc.password,
                                    status="LOI",
                                    last_state=prog.last_state or self.state.value,
                                    note=emg_note or prog.note or "Không thể đăng xuất sạch",
                                )
                            self._log(
                                f"Không thể đăng xuất sạch acc '{acc.username}' ({emg_note}) -> "
                                f"đã lưu vào {os.path.basename(self.failed_accounts_csv)} và TIẾP TỤC chạy acc kế tiếp!",
                                level="warn",
                            )

                # Tự động khởi động lại tab LDPlayer (quit + launch) giữa 2 acc để xả sạch RAM leak VirtualBox!
                if pos < self.total_acc and self._last_account_logged_out:
                    if health_guard.check_and_prevent_oom(count_unit=True):
                        self._last_fg_check_ts = time.monotonic() + 8.0

            self._set_state(HarvestState.COMPLETED)
            self._log(
                f"Chức năng A hoàn tất {self.total_acc} tài khoản (Thu hoạch: {self.harvested_total}, Trồng: {self.planted_total}).",
                level="ok",
            )
        except _StoppedByUser:
            self._active_secret = ""
            self._set_state(HarvestState.STOPPED)
            self._log("Chức năng A đã dừng tức thì theo yêu cầu.", level="warn")

        return self.account_progress

    # ------------------------------------------------------------------
    # FSM 8 trạng thái cho 1 tài khoản (tự mở lại game nếu bị văng ra Home)
    # ------------------------------------------------------------------
    def _run_single_account(self, acc: AccountRecord, prog: AccountProgress) -> None:
        max_restarts = max(0, int(self.config.max_crash_restarts))
        crash_attempt = -1
        while True:
            crash_attempt += 1
            if crash_attempt > max_restarts:
                return
            # Trước khi vào FSM, đảm bảo game đang mở (nếu đang ở màn hình chính -> tự mở lại)
            self._ensure_game_foreground(force_check=True)
            try:
                self._run_single_account_once(acc, prog)
                return
            except _AccountRestricted as exc:
                info = exc.info or {}
                entry = (
                    mark_account_restricted(self.restricted_json, acc.username, info)
                    if self.restricted_json
                    else info
                )
                note = str(entry.get("note") or "Bị hạn chế đăng nhập")
                prog.status = "Bị hạn chế"
                prog.note = note
                prog.last_state = HarvestState.LOGIN_PROMPT.value
                prog.updated_at = datetime.now().strftime("%H:%M:%S")
                self._log(
                    f"[{acc.username}] {note} -> đã ĐÁNH DẤU CỨNG bị hạn chế (tự bỏ qua đến khi hết hạn), "
                    "tiến hành xóa dữ liệu game & tải lại để chạy acc kế tiếp!",
                    level="error",
                )
                append_result_csv(
                    self.results_csv,
                    serial=self.serial,
                    username=acc.username,
                    status="BI_HAN_CHE",
                    harvested=0,
                    planted=0,
                    last_state=HarvestState.LOGIN_PROMPT.value,
                    note=note,
                )
                self._emit_progress()
                # Xóa sạch dữ liệu game và chờ tải xong tới màn hình Login cho acc kế tiếp
                wipe_and_redownload_game(self)
                # Giữ cờ _intro_expected = True sang acc kế tiếp để vượt cắt cảnh lần đầu sau khi xóa data!
                self._intro_expected = True
                # Đã về màn hình Login sạch -> Session Isolation Guard không cần logout nữa
                self._last_account_logged_out = True
                return
            except (_GameCrashed, _GameFrozen) as exc:
                if crash_attempt >= max_restarts:
                    if isinstance(exc, _GameFrozen):
                        raise RuntimeError(
                            f"{exc} — đã tắt hẳn và mở lại game {max_restarts + 1} lần vẫn chưa vào được."
                        )
                    raise RuntimeError(
                        f"Game bị văng ra màn hình chính quá {max_restarts + 1} lần liên tiếp."
                    )
                pkg = self.config.game_package or "com.vng.playtogether"
                if isinstance(exc, _GameFrozen):
                    self._log(
                        f"[{acc.username}] {exc} (lần {crash_attempt + 1}/{max_restarts}) "
                        f"-> tắt hẳn app {pkg} (force-stop) và mở lại!",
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
                        f"[{acc.username}] Game bị văng tại {self.state.value} (lần {crash_attempt + 1}/{max_restarts}) "
                        f"-> tự mở lại {pkg} và chạy lại tài khoản...",
                        level="warn",
                    )
                if hasattr(self.adb, "launch_app"):
                    self.adb.launch_app(self.serial, pkg)
                self._wait(6.0)
                self._last_fg_check_ts = time.monotonic() + 5.0

    def _run_single_account_once(self, acc: AccountRecord, prog: AccountProgress) -> None:
        checkin_note = ""

        # Nếu bật Combo 'Điểm danh -> Thu hoạch': giao toàn quyền pha mở đầu cho CheckinWorkflow!
        # CheckinWorkflow._state_ensure_in_lobby đã xử lý TRỌN VẸN mọi tình huống:
        # - Đang ở màn Login / ZingID -> tự đăng nhập acc từ CSV + đồng ý điều khoản.
        # - Đã đăng nhập sẵn (đang ở Sảnh / Vòng quay / Popup có X / Phủ tối / Đang loading) ->
        #   tự nhận định đã đăng nhập và tiếp tục Điểm danh (không báo lỗi thiếu nút Đăng nhập!).
        if self.config.run_checkin_before_harvest:
            ok_dd, dd_note = self._state_run_checkin(acc, prog)
            if not ok_dd:
                prog.status = "Cần xử lý thủ công"
                prog.note = dd_note
                self._log(f"[{acc.username}] Điểm danh dừng -> {dd_note}", level="warn")
                append_result_csv(
                    self.results_csv,
                    serial=self.serial,
                    username=acc.username,
                    status="CAN_XU_LY_THU_CONG",
                    harvested=0,
                    planted=0,
                    last_state=HarvestState.CHECKIN.value,
                    note=dd_note,
                )
                return
            checkin_note = dd_note
            next_state = HarvestState.GO_HOME
        else:
            # Chế độ Thu hoạch lẻ (không kèm Điểm danh): vẫn hỗ trợ đầy đủ cả acc chưa login lẫn acc đã login sẵn!
            for _entry_round in range(2):
                next_state = self._state_login_prompt(prog)

                if next_state == HarvestState.LOGIN_METHODS:
                    next_state = self._state_login_methods(prog)

                if next_state == HarvestState.ZING_FORM:
                    ok, reason = self._state_zing_form(acc, prog)
                    if not ok:
                        prog.status = "Cần xử lý thủ công"
                        prog.note = reason
                        self._log(f"[{acc.username}] Dừng tài khoản -> {reason}", level="warn")
                        append_result_csv(
                            self.results_csv,
                            serial=self.serial,
                            username=acc.username,
                            status="CAN_XU_LY_THU_CONG",
                            harvested=0,
                            planted=0,
                            last_state=HarvestState.ZING_FORM.value,
                            note=reason,
                        )
                        return
                    next_state = HarvestState.WAIT_AND_CLEAR_POPUPS

                if next_state == HarvestState.WAIT_AND_CLEAR_POPUPS:
                    ok, reason = self._state_wait_and_clear_popups(prog)
                    if not ok and reason == "__NEED_LOGIN__":
                        self._log(
                            f"[{acc.username}] Phát hiện màn hình Đăng nhập xuất hiện muộn -> quay lại đăng nhập!",
                            level="info",
                        )
                        continue
                    if not ok:
                        prog.status = "Cần xử lý thủ công"
                        prog.note = reason
                        self._log(f"[{acc.username}] {reason}", level="warn")
                        append_result_csv(
                            self.results_csv,
                            serial=self.serial,
                            username=acc.username,
                            status="CAN_XU_LY_THU_CONG",
                            harvested=0,
                            planted=0,
                            last_state=HarvestState.WAIT_AND_CLEAR_POPUPS.value,
                            note=reason,
                        )
                        return
                    next_state = HarvestState.GO_HOME
                break

        # State 5 + 5b (nếu dính Tutorial Nông trại lần đầu) + 6: GO_HOME -> WALK_INTO_HOUSE
        if next_state == HarvestState.GO_HOME:
            hit_tutorial = self._state_go_home(prog)
            if hit_tutorial:
                tut_ok, tut_reason = self._state_farm_tutorial(prog)
                if not tut_ok:
                    prog.status = "Cần xử lý thủ công"
                    prog.note = tut_reason
                    self._log(f"[{acc.username}] {tut_reason}", level="warn")
                    append_result_csv(
                        self.results_csv,
                        serial=self.serial,
                        username=acc.username,
                        status="CAN_XU_LY_THU_CONG",
                        harvested=0,
                        planted=0,
                        last_state=HarvestState.FARM_TUTORIAL.value,
                        note=tut_reason,
                    )
                    return
                # Vượt xong Tutorial Nông trại -> ấn thẳng nút 'Nhà ta' trên thanh HUD (không cần mở Điện thoại lại!)
                self._log(f"[{acc.username}] Đã vượt xong Tutorial Nông trại -> bấm thẳng 'Nhà ta' để về sân trước cửa!", level="ok")
                self._go_my_house_direct(prog)

        entered_house = False
        max_walk_attempts = max(1, int(self.config.walk_max_retries) + 1)
        for walk_attempt in range(1, max_walk_attempts + 1):
            entered_house = self._state_walk_into_house(prog, attempt=walk_attempt, total_attempts=max_walk_attempts)
            if entered_house:
                break
            if walk_attempt < max_walk_attempts:
                self._log(
                    f"Quá {self.config.walk_timeout_sec:.0f}s chưa chuyển cảnh vào nhà (lần {walk_attempt}/{max_walk_attempts}) "
                    "-> chọn lại Vào nhà / Nhà ta và đi lại!",
                    level="warn",
                )
                self._state_go_home(prog)
        if not entered_house:
            self._log("Đã thử đi vào nhà tối đa số lần cho phép -> chuyển sang quét trong nhà / đăng xuất", level="warn")

        # State 7: HARVEST_AND_PLANT
        harvested, planted, harvest_note = self._state_harvest_and_plant(prog)
        prog.harvested = harvested
        prog.planted = planted
        self.harvested_total += harvested
        self.planted_total += planted
        if harvest_note:
            prog.note = harvest_note

        # Giữ phiên tối thiểu (VD: đủ 6 phút) cho các acc chạy xong sớm trước khi đăng xuất sang acc kế tiếp
        self._wait_min_account_duration(acc, prog)

        # State 8: LOGOUT
        logout_ok, logout_note = self._state_logout(prog)
        self._last_account_logged_out = bool(logout_ok)
        final_note = "; ".join(p for p in (checkin_note, harvest_note, logout_note) if p)
        if not logout_ok:
            prog.status = "Lỗi"
            prog.note = final_note or "Đăng xuất thất bại"
            status_code = "LOI"
        elif harvested == 0 and planted == 0 and harvest_note and not checkin_note:
            prog.status = "Bỏ qua"
            prog.note = final_note
            status_code = "BO_QUA"
        else:
            prog.status = "Xong"
            prog.note = final_note or f"Thu hoạch {harvested}, trồng {planted}"
            status_code = "XONG"

        append_result_csv(
            self.results_csv,
            serial=self.serial,
            username=acc.username,
            status=status_code,
            harvested=harvested,
            planted=planted,
            last_state=HarvestState.LOGOUT.value,
            note=prog.note,
        )
        self._log(
            f"[{acc.username}] Hoàn tất -> {prog.status} (Thu: {harvested}, Trồng: {planted}) {prog.note}",
            level="ok" if status_code in ("XONG", "BO_QUA") else "warn",
        )

    def _wait_min_account_duration(self, acc: AccountRecord, prog: AccountProgress) -> None:
        """
        Nếu tài khoản hoàn tất sớm hơn cấu hình min_account_duration_sec (VD: 360s = 6 phút),
        giữ nguyên phiên trong game tới khi đủ thời gian tối thiểu rồi mới đăng xuất.
        Vẫn phản hồi dừng/tạm dừng tức thì và hiển thị đếm ngược trên UI.
        """
        min_dur = max(0, int(self.config.min_account_duration_sec or 0))
        if min_dur <= 0 or self._account_start_ts <= 0.0:
            return
        elapsed = time.monotonic() - self._account_start_ts
        if elapsed >= min_dur:
            return
        remain_init = min_dur - elapsed
        self._log(
            f"[{acc.username}] Xong sớm ({elapsed / 60.0:.1f}p < {min_dur / 60.0:.1f}p) -> "
            f"giữ phiên thêm {int(round(remain_init))}s trước khi đăng xuất...",
            level="info",
        )
        orig_note = prog.note
        while True:
            self._check_stop()
            remain = min_dur - (time.monotonic() - self._account_start_ts)
            if remain <= 0:
                break
            mins_lbl = f"{min_dur / 60.0:.1f}".rstrip("0").rstrip(".")
            prog.note = f"Giữ phiên đủ {mins_lbl}p (còn {int(round(remain))}s)"
            prog.updated_at = datetime.now().strftime("%H:%M:%S")
            self._emit_progress()
            self._wait(min(10.0, remain))
        prog.note = orig_note
        self._log(
            f"[{acc.username}] Đã đủ {min_dur}s ({min_dur / 60.0:.1f} phút) -> tiến hành đăng xuất!",
            level="ok",
        )

    # --- State 1: LOGIN_PROMPT ---
    def _state_login_prompt(self, prog: AccountProgress) -> HarvestState:
        self._set_state(HarvestState.LOGIN_PROMPT, prog)
        deadline = time.monotonic() + self.config.login_prompt_timeout_sec
        wheel_thr = max(0.72, self.config.match_threshold - 0.06)

        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            h, w = frame.shape[:2]

            if dismiss_notification_permission(self, frame):
                continue

            if vision.is_login_restricted_dialog(frame):
                raise _AccountRestricted("Đăng nhập bị hạn chế", info=vision.extract_login_restricted_info(frame))

            # Nếu hiện màn hình 'Điều khoản Dịch vụ trò chơi' ngay lúc đầu -> bấm 'Đồng ý tất cả'!
            m_agree = self._find(frame, "btn_agree_all")
            if m_agree:
                self._log(f"Màn hình điều khoản đầu game -> bấm 'Đồng ý tất cả' ({m_agree.x}, {m_agree.y})", level="ok")
                self._tap(m_agree.x, m_agree.y)
                deadline = max(deadline, time.monotonic() + self.config.login_prompt_timeout_sec)
                self._wait(1.2)
                continue

            if (
                self._find(frame, "zing_pass_field")
                or self._find(frame, "zing_user_field")
                or self._find(frame, "btn_zing_submit")
            ):
                self._log("Phát hiện đang sẵn ở form ZingID -> nhảy sang ZING_FORM", level="info")
                return HarvestState.ZING_FORM
            if self._find(frame, "btn_zing"):
                self._log("Phát hiện đang ở màn chọn phương thức -> nhảy sang LOGIN_METHODS", level="info")
                return HarvestState.LOGIN_METHODS

            # Kiểm tra nút Đăng nhập trước khi kiểm tra popup X (vì màn đăng nhập không có icon trong game)
            m_login = self._find(frame, "btn_login_account")
            if m_login:
                self._log(f"Tap 'Đăng nhập tài khoản' ({m_login.x}, {m_login.y})", level="info")
                self._tap(m_login.x, m_login.y)
                self._wait(0.8)
                return HarvestState.LOGIN_METHODS

            # Nhận diện các trạng thái ĐÃ ĐĂNG NHẬP SẴN trong game (tương đồng với CheckinWorkflow!)
            if self._find(frame, "btn_wheel_go", threshold=wheel_thr):
                self._log("Phát hiện đã đăng nhập sẵn (đang hiện Vòng quay đầu ngày) -> chuyển sang dọn popup", level="info")
                return HarvestState.WAIT_AND_CLEAR_POPUPS

            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if m_phone and not phone_dimmed:
                self._log("Phát hiện đã ở Sảnh chính (icon Điện thoại) -> bỏ qua đăng nhập, nhảy sang GO_HOME", level="info")
                return HarvestState.GO_HOME
            if m_phone and phone_dimmed:
                self._log("Phát hiện đã đăng nhập sẵn nhưng có popup phủ tối -> chuyển sang WAIT_AND_CLEAR_POPUPS", level="info")
                return HarvestState.WAIT_AND_CLEAR_POPUPS

            if self._find(frame, "btn_close_x"):
                self._log("Phát hiện đã đăng nhập sẵn (đang có popup/bảng có nút X) -> chuyển sang WAIT_AND_CLEAR_POPUPS", level="info")
                return HarvestState.WAIT_AND_CLEAR_POPUPS

            m_ok = self._find(frame, "btn_ok_blue", threshold=wheel_thr)
            if m_ok and (w * 0.38 <= m_ok.x <= w * 0.62):
                self._log("Phát hiện đã đăng nhập sẵn (thông báo có nút OK) -> chuyển sang WAIT_AND_CLEAR_POPUPS", level="info")
                return HarvestState.WAIT_AND_CLEAR_POPUPS

            if (
                self._detect_farm_tutorial(frame)
                or self._find(frame, "btn_go_home")
                or self._find(frame, "btn_my_house")
            ):
                self._log("Phát hiện đã ở trong game (Tutorial / Menu Vào nhà) -> nhảy sang GO_HOME", level="info")
                return HarvestState.GO_HOME

            self._wait(self.config.poll_interval_sec)

        # KHÔNG báo lỗi thiếu nút đăng nhập khi acc đã đăng nhập sẵn hoặc đang load vào game ->
        # chuyển sang WAIT_AND_CLEAR_POPUPS để chờ Sảnh / dọn popup (và vẫn tự quay lại login nếu nút đăng nhập xuất hiện muộn)!
        self._log(
            f"Sau {self.config.login_prompt_timeout_sec:.0f}s không thấy nút 'Đăng nhập tài khoản' -> "
            "nhận định game đang tải hoặc đã đăng nhập sẵn, chuyển sang chờ vào Sảnh & dọn popup!",
            level="info",
        )
        return HarvestState.WAIT_AND_CLEAR_POPUPS

    # --- State 2: LOGIN_METHODS ---
    def _state_login_methods(self, prog: AccountProgress) -> HarvestState:
        self._set_state(HarvestState.LOGIN_METHODS, prog)
        deadline = time.monotonic() + self.config.login_methods_timeout_sec
        last_retry_login = time.monotonic()

        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            if dismiss_notification_permission(self, frame):
                continue
            if vision.is_login_restricted_dialog(frame):
                raise _AccountRestricted("Đăng nhập bị hạn chế", info=vision.extract_login_restricted_info(frame))
            m_agree = self._find(frame, "btn_agree_all")
            if m_agree:
                self._log(f"Màn hình điều khoản -> bấm 'Đồng ý tất cả' ({m_agree.x}, {m_agree.y})", level="ok")
                self._tap(m_agree.x, m_agree.y)
                self._wait(1.2)
                continue
            if (
                self._find(frame, "zing_pass_field")
                or self._find(frame, "zing_user_field")
                or self._find(frame, "btn_zing_submit")
            ):
                return HarvestState.ZING_FORM

            m_zing = self._find(frame, "btn_zing")
            if m_zing:
                self._log(f"Tap nút ZingID 'Z' ({m_zing.x}, {m_zing.y})", level="info")
                self._tap(m_zing.x, m_zing.y)
                self._wait(0.8)
                return HarvestState.ZING_FORM

            # Nếu cú tap LOGIN_PROMPT trước chưa ăn thì tap lại sau 4s
            if time.monotonic() - last_retry_login >= 4.0:
                m_login = self._find(frame, "btn_login_account")
                if m_login:
                    self._tap(m_login.x, m_login.y)
                    last_retry_login = time.monotonic()

            self._wait(self.config.poll_interval_sec)

        raise TimeoutError(
            f"Quá {self.config.login_methods_timeout_sec:.0f}s không thấy nút ZingID 'Z' (btn_zing.png)."
        )

    # --- State 3: ZING_FORM ---
    def _state_zing_form(self, acc: AccountRecord, prog: AccountProgress) -> Tuple[bool, str]:
        self._set_state(HarvestState.ZING_FORM, prog)
        deadline = time.monotonic() + self.config.zing_form_timeout_sec

        user_match = None
        pass_match = None
        submit_match = None

        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            user_match = self._find(frame, "zing_user_field")
            pass_match = self._find(frame, "zing_pass_field")
            submit_match = self._find(frame, "btn_zing_submit")
            if pass_match or user_match or submit_match:
                break
            self._wait(self.config.poll_interval_sec)

        if not pass_match and not user_match and not submit_match:
            return False, "Không nhận diện được form đăng nhập ZingID (thiếu zing_pass_field / zing_user_field / btn_zing_submit)"

        # Tọa độ ô username: ưu tiên zing_user_field; nếu ô đang nhớ user cũ nên không khớp mẫu
        # thì neo theo zing_pass_field ('Nhập mật khẩu' luôn cố định) và dịch lên ~9.2% chiều cao (~50px ở 960x540).
        if user_match:
            ux, uy = user_match.x, user_match.y
        elif pass_match:
            ux = pass_match.x
            uy = max(20, pass_match.y - max(44, int(self.config.screen_height * 0.092)))
            self._log(f"Ô user đang lưu tên cũ -> neo theo ô mật khẩu, tap ({ux}, {uy})", level="info")
        else:
            ux = submit_match.x
            uy = max(20, submit_match.y - max(96, int(self.config.screen_height * 0.20)))

        # Nhập username (xóa sạch tên cũ trước khi nhập)
        self._tap(ux, uy)
        self._wait(0.35)
        self.adb.clear_text_field(self.serial, max_chars=40)
        self._wait(0.2)
        self.adb.input_text(self.serial, acc.username)
        self._log(f"Đã nhập tài khoản '{acc.username}'", level="info")
        self._wait(0.4)

        # Nhập password (tuyệt đối không ghi password ra log)
        if pass_match:
            px, py = pass_match.x, pass_match.y
        else:
            px, py = ux, min(self.config.screen_height - 20, uy + max(44, int(self.config.screen_height * 0.092)))

        self._tap(px, py)
        self._wait(0.35)
        self.adb.clear_text_field(self.serial, max_chars=40)
        self._wait(0.2)
        self.adb.input_text(self.serial, acc.password)
        self._log("Đã nhập mật khẩu (đã ẩn)", level="info")
        self._wait(0.45)

        # Quét lại nút Đăng nhập SAU khi gõ (vì nút chuyển từ màu xám sang màu cam khi đủ thông tin)
        after_input_frame = self._capture_bgr()
        submit_after = self._find(after_input_frame, "btn_zing_submit") or submit_match
        if submit_after:
            self._tap(submit_after.x, submit_after.y)
        else:
            sx, sy = px, min(self.config.screen_height - 20, py + max(52, int(self.config.screen_height * 0.108)))
            self._tap(sx, sy)
        self._log("Đã gửi lệnh đăng nhập ZingID", level="info")

        # Kiểm tra phản hồi: nếu form biến mất / vào game -> OK; nếu vẫn kẹt form -> sai mật khẩu hoặc CAPTCHA
        verify_deadline = time.monotonic() + self.config.zing_submit_verify_sec
        while time.monotonic() < verify_deadline:
            self._wait(self.config.poll_interval_sec)
            frame = self._capture_bgr()

            # Nếu người dùng cắt thêm mẫu captcha_prompt.png thì dừng ngay không vượt CAPTCHA
            if self._find(frame, "captcha_prompt"):
                return False, "Phát hiện CAPTCHA / xác minh bất thường — dừng để xử lý thủ công"

            if vision.is_login_restricted_dialog(frame):
                raise _AccountRestricted("Đăng nhập bị hạn chế", info=vision.extract_login_restricted_info(frame))

            if self._find(frame, "icon_phone") or self._find(frame, "btn_close_x"):
                return True, ""

            still_form = bool(
                self._find(frame, "zing_pass_field")
                or self._find(frame, "zing_user_field")
                or self._find(frame, "btn_zing_submit")
            )
            if not still_form:
                return True, ""

        return False, "Form ZingID không chuyển sau khi đăng nhập (sai mật khẩu hoặc gặp CAPTCHA/xác minh)"

    # --- State 4: WAIT_AND_CLEAR_POPUPS ---
    def _state_wait_and_clear_popups(self, prog: AccountProgress) -> Tuple[bool, str]:
        self._set_state(HarvestState.WAIT_AND_CLEAR_POPUPS, prog)
        deadline = time.monotonic() + self.config.popup_timeout_sec
        # KHÔNG bấm ESC / KEYCODE_BACK khi game còn đang loading sau khi submit login hoặc mở lại sau crash!
        saw_lobby_popup = False
        last_back_ts = 0.0
        dimmed_phone_since: Optional[float] = None
        static_popup_since: Optional[float] = None
        prev_frame: Optional[np.ndarray] = None
        dimmed_wait_sec = 3.0
        static_wait_sec = 4.0

        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            paused_extra = self._consume_paused_sec()
            if paused_extra > 0:
                deadline += paused_extra
            now = time.monotonic()
            frame_diff = vision.compute_frame_diff(prev_frame, frame) if prev_frame is not None else 99.0
            prev_frame = frame

            if self._find(frame, "captcha_prompt"):
                return False, "Phát hiện CAPTCHA / xác minh bất thường — dừng để xử lý thủ công"

            # Acc bị hạn chế -> phải kiểm tra TRƯỚC mọi nhánh bấm OK để không bấm bỏ qua hộp thoại!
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
                deadline = max(deadline, now + 90.0)
                continue

            # Cắt cảnh lần đầu sau khi xóa data & tải lại -> bấm theo bàn tay chỉ dẫn
            if self._intro_expected and advance_intro_cutscene(self, frame):
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                deadline = max(deadline, now + 90.0)
                continue

            # Nếu màn hình Đăng nhập xuất hiện muộn (sau khi load game lâu) -> báo quay lại luồng Login!
            if (
                self._find(frame, "btn_login_account")
                or self._find(frame, "btn_zing")
                or self._find(frame, "zing_pass_field")
                or self._find(frame, "zing_user_field")
                or self._find(frame, "btn_zing_submit")
            ):
                return False, "__NEED_LOGIN__"

            # Nếu đang ở giữa Tutorial Nông trại -> trả về True để GO_HOME nhận diện và vượt Tutorial ngay!
            if self._detect_farm_tutorial(frame):
                self._log("Phát hiện đang ở Tutorial Nông trại -> chuyển sang GO_HOME/FARM_TUTORIAL", level="info")
                return True, ""

            # Nếu là tài khoản mới hiện Điều khoản Dịch vụ -> bấm 'Đồng ý tất cả' (chưa bật saw_lobby_popup vì còn loading!)
            m_agree = self._find(frame, "btn_agree_all")
            if m_agree:
                saw_lobby_popup = False
                dimmed_phone_since = None
                static_popup_since = None
                self._log(f"Acc mới: bấm 'Đồng ý tất cả' điều khoản ({m_agree.x}, {m_agree.y}) -> chờ game load vào Sảnh", level="ok")
                self._tap(m_agree.x, m_agree.y)
                last_back_ts = now
                deadline = max(deadline, now + 90.0)
                self._wait(1.5)
                continue

            # Vòng quay đầu ngày trong chế độ Thu hoạch lẻ -> gửi Back để đóng (tránh kẹt chờ mờ)
            wheel_thr = max(0.72, self.config.match_threshold - 0.06)
            if self._find(frame, "btn_wheel_go", threshold=wheel_thr):
                saw_lobby_popup = True
                dimmed_phone_since = None
                static_popup_since = None
                self._log("Thấy Vòng quay đầu ngày ở chế độ Thu hoạch lẻ -> gửi Back/ESC đóng lại", level="info")
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                last_back_ts = time.monotonic()
                self._wait(1.2)
                continue

            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if m_phone and not phone_dimmed:
                dimmed_phone_since = None
                static_popup_since = None
                self._log("Đã thấy icon Điện thoại sáng rõ (Sảnh chính) -> sẵn sàng về nhà", level="ok")
                self._intro_expected = False
                return True, ""

            m_close = self._find(frame, "btn_close_x")
            if m_close:
                saw_lobby_popup = True
                dimmed_phone_since = None
                static_popup_since = None
                self._log(f"Đóng popup bằng nút X ({m_close.x}, {m_close.y})", level="info")
                self._tap(m_close.x, m_close.y)
                self._wait(0.9)
                after_x = self._capture_bgr()
                if vision.compute_frame_diff(frame, after_x) < 2.5:
                    self._log(f"Popup không đóng khi bấm X ({m_close.x}, {m_close.y}) -> tự chuyển gửi ESC/Back!", level="warn")
                    self.adb.keyevent(self.serial, "KEYCODE_BACK")
                    self._wait(0.9)
                last_back_ts = time.monotonic()
                deadline = max(deadline, last_back_ts + 90.0)
                continue

            # Popup có nút OK chính giữa (tuyệt đối không bấm khi phone_dimmed để tránh hộp thoại thoát game!)
            h_f, w_f = frame.shape[:2]
            m_ok = self._find(frame, "btn_ok_blue", threshold=wheel_thr)
            if m_ok and not phone_dimmed and (w_f * 0.38 <= m_ok.x <= w_f * 0.62):
                saw_lobby_popup = True
                dimmed_phone_since = None
                static_popup_since = None
                self._log(f"Đóng thông báo bằng nút OK ({m_ok.x}, {m_ok.y})", level="info")
                self._tap(m_ok.x, m_ok.y)
                last_back_ts = time.monotonic()
                self._wait(0.8)
                continue

            if m_phone and phone_dimmed:
                static_popup_since = None
                # Chờ ổn định 3.0s trước khi gửi Back để tránh đóng nhầm popup đang zoom-in
                if dimmed_phone_since is None:
                    dimmed_phone_since = now
                    self._wait(self.config.poll_interval_sec)
                    continue
                if (now - dimmed_phone_since) >= dimmed_wait_sec:
                    saw_lobby_popup = True
                    dimmed_phone_since = None
                    self._log("Phát hiện popup phủ tối đè lên Sảnh (icon Điện thoại bị mờ) -> gửi 1 lần Back để đóng", level="info")
                    self.adb.keyevent(self.serial, "KEYCODE_BACK")
                    last_back_ts = now
                    self._wait(1.4)
                    continue
                self._wait(self.config.poll_interval_sec)
                continue
            else:
                dimmed_phone_since = None

            # Chỉ gửi KEYCODE_BACK khi đã thấy popup trong Sảnh VÀ màn hình đứng yên tĩnh >= 4.0s (tuyệt đối không bấm ESC lúc đang loading!)
            if saw_lobby_popup:
                if frame_diff < 1.5:
                    if static_popup_since is None:
                        static_popup_since = now
                    elif (now - static_popup_since) >= static_wait_sec and (now - last_back_ts) >= static_wait_sec:
                        self._log("Đóng popup tĩnh kế tiếp trong Sảnh bằng phím Back", level="info")
                        self.adb.keyevent(self.serial, "KEYCODE_BACK")
                        if self.config.tap_safe_blank_on_popup:
                            self._tap(self.config.safe_blank_x, self.config.safe_blank_y)
                        last_back_ts = now
                        static_popup_since = None
                else:
                    static_popup_since = None

            self._wait(self.config.poll_interval_sec)

        # Chờ quá popup_timeout_sec (mặc định 180s = 3 phút) mà chưa vào được Sảnh -> nghi treo app -> force-stop & mở lại!
        raise _GameFrozen(
            f"Chờ quá {self.config.popup_timeout_sec:.0f}s chưa vào được Sảnh chính (nghi game bị treo)"
        )

    # --- State 4b: CHECKIN (Chạy nối tiếp trọn bộ Điểm danh trước khi Thu hoạch) ---
    def _state_run_checkin(self, acc: AccountRecord, prog: AccountProgress) -> Tuple[bool, str]:
        from .checkin_flow import CheckinConfig, CheckinWorkflow

        self._set_state(HarvestState.CHECKIN, prog)
        self._log(f"[{acc.username}] Combo CSV: bắt đầu Điểm danh trước khi vào nhà Thu hoạch...", level="ok")

        src_cfg = self._checkin_config
        if isinstance(src_cfg, CheckinConfig):
            c_cfg = CheckinConfig(
                screen_width=self.config.screen_width,
                screen_height=self.config.screen_height,
                game_package=self.config.game_package,
                max_crash_restarts=src_cfg.max_crash_restarts,
                poll_interval_sec=src_cfg.poll_interval_sec,
                match_threshold=src_cfg.match_threshold,
                account_row=0,
                enable_wheel=src_cfg.enable_wheel,
                enable_mail=src_cfg.enable_mail,
                enable_daily_quests=src_cfg.enable_daily_quests,
                enable_today_gift=src_cfg.enable_today_gift,
                enable_little_mouse_event=src_cfg.enable_little_mouse_event,
                enable_snowfield_event=src_cfg.enable_snowfield_event,
                enable_christmas_event=src_cfg.enable_christmas_event,
                enable_fast_growth_event=src_cfg.enable_fast_growth_event,
                enable_play_pass=src_cfg.enable_play_pass,
                enable_shop=src_cfg.enable_shop,
                quest_max_scrolls=src_cfg.quest_max_scrolls,
                gift_max_scrolls=src_cfg.gift_max_scrolls,
                pass_max_swipes=src_cfg.pass_max_swipes,
                shop_max_scrolls=src_cfg.shop_max_scrolls,
                lobby_timeout_sec=src_cfg.lobby_timeout_sec,
                lobby_settle_sec=src_cfg.lobby_settle_sec,
                wheel_spin_wait_sec=src_cfg.wheel_spin_wait_sec,
                zing_submit_verify_sec=src_cfg.zing_submit_verify_sec,
                accounts_csv=self.accounts_csv,
                templates_dir=self.templates_dir,
            )
        else:
            c_cfg = CheckinConfig(
                screen_width=self.config.screen_width,
                screen_height=self.config.screen_height,
                game_package=self.config.game_package,
                match_threshold=self.config.match_threshold,
                accounts_csv=self.accounts_csv,
                templates_dir=self.templates_dir,
            )

        wf_dd = CheckinWorkflow(
            adb=self.adb,
            serial=self.serial,
            config=c_cfg,
            stop_event=self.stop_event,
            log_cb=self._log_cb,
            progress_cb=self._checkin_progress_cb,
            pause_event=self.pause_event,
            intro_expected=self._intro_expected,
            propagate_restricted=True,
        )
        summary = wf_dd.run([acc])
        self._intro_expected = wf_dd._intro_expected
        self._check_stop()
        if summary.status == "Đã dừng":
            raise _StoppedByUser()
        if summary.status in ("Cần xử lý thủ công", "Lỗi"):
            return False, f"Điểm danh dừng: {summary.note}"
        return True, f"ĐD({summary.note})"

    # --- State 5: GO_HOME ---
    def _find_clear_my_house(self, frame: np.ndarray) -> Optional[vision.MatchResult]:
        """
        Tìm nút 'Nhà ta' (btn_my_house) đang sáng rõ trên HUD (xuất hiện khi nhân vật đã ở sẵn
        Nông trại / Vườn nhà nên trong Điện thoại không còn nút 'Vào nhà').
        """
        my_house_thr = max(0.72, self.config.match_threshold - 0.08)
        m = self._find(frame, "btn_my_house", threshold=my_house_thr)
        if m is None:
            return None
        if self._template_brightness_ratio(frame, m, "btn_my_house") < 0.70:
            return None
        return m

    def _state_go_home(self, prog: AccountProgress) -> bool:
        """
        Về sân trước cửa nhà:
        - Nếu đang ở sẵn Nông trại / Vườn nhà (thấy nút 'Nhà ta' btn_my_house sáng rõ trên HUD) ->
          bấm thẳng 'Nhà ta' luôn (KHÔNG cần mở Điện thoại vì lúc này Điện thoại không có nút 'Vào nhà').
        - Ngược lại (đang ở Quảng trường / Sảnh): mở Điện thoại -> bấm 'Vào nhà' (và nhánh phụ 'Nhà ta' nếu có).
        Trả về True nếu phát hiện acc bị dính Tutorial Nông trại (Hank / Bàn tay chỉ dẫn),
        trả về False cho acc bình thường (vào thẳng sân nhà không bị trễ thêm).
        """
        self._set_state(HarvestState.GO_HOME, prog)
        m_go_home = None
        m_direct_my_house = None

        for attempt in range(1, 4):
            frame = self._capture_bgr()
            if self._detect_farm_tutorial(frame):
                return True

            # Nhánh ưu tiên: đã ở sẵn Vườn nhà / Nông trại -> thấy nút 'Nhà ta' sáng rõ ngay trên HUD!
            m_direct_my_house = self._find_clear_my_house(frame)
            if m_direct_my_house:
                self._log(
                    f"Phát hiện đang ở sẵn Vườn nhà / Nông trại (thấy nút 'Nhà ta' trên HUD tại "
                    f"{m_direct_my_house.x}, {m_direct_my_house.y}) -> bấm thẳng 'Nhà ta' (bỏ qua mở Điện thoại)!",
                    level="ok",
                )
                break

            # Nếu menu Điện thoại đang mở sẵn và có luôn nút 'Vào nhà' -> bấm luôn
            m_go_home = self._find(frame, "btn_go_home")
            if m_go_home:
                break

            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if m_phone and phone_dimmed:
                self._log(f"GO_HOME (lần {attempt}): popup phủ tối đang chắn -> gửi 1 lần Back để đóng", level="info")
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(1.0)
                continue
            if not m_phone:
                wait_deadline = time.monotonic() + 6.0
                while time.monotonic() < wait_deadline:
                    f_wait = self._capture_bgr()
                    if self._detect_farm_tutorial(f_wait):
                        return True
                    m_direct_my_house = self._find_clear_my_house(f_wait)
                    if m_direct_my_house:
                        break
                    m_phone = self._find(f_wait, "icon_phone")
                    if m_phone:
                        break
                    self._wait(self.config.poll_interval_sec)
            if m_direct_my_house:
                self._log(
                    f"Thấy nút 'Nhà ta' trên HUD ({m_direct_my_house.x}, {m_direct_my_house.y}) -> bấm thẳng 'Nhà ta'!",
                    level="ok",
                )
                break
            if not m_phone:
                raise TimeoutError("Không tìm thấy icon Điện thoại hoặc nút 'Nhà ta' để về nhà.")

            self._tap(m_phone.x, m_phone.y)
            self._log(f"Mở Điện thoại ({m_phone.x}, {m_phone.y})", level="info")
            self._wait(0.8)

            # Quét ưu tiên 'Vào nhà' (sáng rõ, không bị lớp tối che) và 'Nhà ta' trước;
            # chỉ khi KHÔNG thấy nút về nhà sáng rõ mà phát hiện Tutorial (VD: Bẫy cá / Silver Nine) mới chuyển sang vượt hướng dẫn!
            search_deadline = time.monotonic() + 4.0
            while time.monotonic() < search_deadline:
                f_menu = self._capture_bgr()
                cand_go_home = self._find(f_menu, "btn_go_home")
                if cand_go_home and self._template_brightness_ratio(f_menu, cand_go_home, "btn_go_home") >= 0.72:
                    m_go_home = cand_go_home
                    break
                m_direct_my_house = self._find_clear_my_house(f_menu)
                if m_direct_my_house:
                    break
                if self._detect_farm_tutorial(f_menu):
                    self._log(
                        "Phát hiện Tutorial hướng dẫn (Bẫy cá / NPC / Bàn tay) che mất menu Điện thoại -> chuyển sang vượt hướng dẫn!",
                        level="warn",
                    )
                    return True
                self._wait(self.config.poll_interval_sec)

            if m_go_home or m_direct_my_house:
                break

            self._log(
                f"Chưa thấy nút 'Vào nhà' sau khi tap Điện thoại (lần {attempt}/3) -> gửi Back đóng Điện thoại rồi kiểm tra lại",
                level="warn",
            )
            self.adb.keyevent(self.serial, "KEYCODE_BACK")
            self._wait(1.0)

        if not m_go_home and not m_direct_my_house:
            raise TimeoutError("Không tìm thấy nút 'Vào nhà' (btn_go_home.png) hay 'Nhà ta' (btn_my_house.png).")

        used_direct_my_house = m_direct_my_house is not None
        before_home = self._capture_bgr()
        if used_direct_my_house and m_direct_my_house is not None:
            self._tap(m_direct_my_house.x, m_direct_my_house.y)
            self._log(f"Tap thẳng 'Nhà ta' ({m_direct_my_house.x}, {m_direct_my_house.y})", level="info")
            self._wait(1.0)
        elif m_go_home is not None:
            self._tap(m_go_home.x, m_go_home.y)
            self._log(f"Tap 'Vào nhà' ({m_go_home.x}, {m_go_home.y})", level="info")
            self._wait(1.0)

            # Nhánh phụ: nếu hiện thêm menu chọn 'Nhà ta'
            my_house_thr = max(0.72, self.config.match_threshold - 0.08)
            m_my_house = self._wait_for_template("btn_my_house", timeout_sec=2.0, threshold=my_house_thr)
            if m_my_house:
                self._tap(m_my_house.x, m_my_house.y)
                self._log(f"Tap nhánh phụ 'Nhà ta' ({m_my_house.x}, {m_my_house.y})", level="info")

        # Chờ chuyển cảnh về sân nhà xong (dựa vào frame diff + ổn định trở lại).
        # Acc thường sẽ thoát ngay khi icon_phone ổn định 2 nhịp (không trễ thêm);
        # Acc dính Tutorial lần đầu sẽ phát hiện NPC Hank / Bàn tay trắng và trả về True!
        deadline = time.monotonic() + self.config.go_home_timeout_sec
        saw_transition = False
        prev_frame = before_home
        stable_hits = 0
        static_clear_since: Optional[float] = None
        while time.monotonic() < deadline:
            self._wait(self.config.poll_interval_sec)
            curr = self._capture_bgr()
            if self._detect_farm_tutorial(curr):
                self._log("Phát hiện Tutorial Nông trại lần đầu (NPC Hank / Bàn tay chỉ dẫn) -> tự động vượt hướng dẫn!", level="warn")
                return True
            if vision.compute_frame_diff(before_home, curr) >= self.config.scene_diff_threshold:
                saw_transition = True
                static_clear_since = None
            step_diff = vision.compute_frame_diff(prev_frame, curr)
            m_ph, ph_dim = self._find_clear_phone(curr)
            if saw_transition:
                if step_diff < 5.0 and m_ph and not ph_dim:
                    stable_hits += 1
                    if stable_hits >= 2:
                        return False
                else:
                    stable_hits = 0
            elif used_direct_my_house:
                # Nếu vốn đã đứng ngay sân trước cửa nhà nên bấm 'Nhà ta' không load lại map ->
                # màn hình ổn định 4.0s với icon Điện thoại sáng rõ thì đi vào nhà luôn, không phải đợi hết timeout!
                if step_diff < 5.0 and m_ph and not ph_dim:
                    if static_clear_since is None:
                        static_clear_since = time.monotonic()
                    elif (time.monotonic() - static_clear_since) >= 4.0:
                        self._log("Đã ở sẵn trước cửa nhà sau khi bấm 'Nhà ta' -> chuyển sang đi vào nhà!", level="info")
                        return False
                else:
                    static_clear_since = None
            prev_frame = curr

        # Nếu hết thời gian chờ mà vẫn chưa thấy icon_phone -> kiểm tra nốt 1 lần xem có phải vừa hết cutscene tới Hank không
        final_frame = self._capture_bgr()
        if self._detect_farm_tutorial(final_frame):
            self._log("Phát hiện Tutorial Nông trại (Hank) sau cutscene -> chuyển sang vượt hướng dẫn!", level="warn")
            return True
        return False

    def _go_my_house_direct(self, prog: AccountProgress, _depth: int = 0) -> None:
        """
        Sau khi vượt xong Tutorial (Nông trại hoặc Bẫy cá):
        - Nếu nút 'Nhà ta' (btn_my_house) đã có sẵn ngay trên thanh HUD góc trên phải -> bấm thẳng 'Nhà ta'.
        - Nếu đang ở Sảnh chính (VD: vừa thoát Tutorial Bẫy cá) -> fallback sang _state_go_home mở Điện thoại về nhà
          (và nếu về nhà tiếp tục dính Tutorial Nông trại thì tự vượt luôn!).
        """
        self._set_state(HarvestState.GO_HOME, prog)
        my_house_thr = max(0.72, self.config.match_threshold - 0.08)
        m_my_house = self._wait_for_template("btn_my_house", timeout_sec=3.0, threshold=my_house_thr)
        if not m_my_house:
            self._log("Không thấy nút 'Nhà ta' sẵn trên HUD -> mở Điện thoại Vào nhà", level="info")
            hit_more_tut = self._state_go_home(prog)
            if hit_more_tut and _depth < 2:
                tut_ok, tut_reason = self._state_farm_tutorial(prog)
                if not tut_ok:
                    raise RuntimeError(tut_reason)
                self._go_my_house_direct(prog, _depth=_depth + 1)
            return

        before_home = self._capture_bgr()
        self._tap(m_my_house.x, m_my_house.y)
        self._log(f"Bấm thẳng nút 'Nhà ta' trên HUD ({m_my_house.x}, {m_my_house.y}) — bỏ qua mở Điện thoại!", level="ok")
        self._wait(0.8)

        deadline = time.monotonic() + self.config.go_home_timeout_sec
        saw_transition = False
        prev_frame = before_home
        stable_hits = 0
        while time.monotonic() < deadline:
            self._wait(self.config.poll_interval_sec)
            curr = self._capture_bgr()
            if vision.compute_frame_diff(before_home, curr) >= self.config.scene_diff_threshold:
                saw_transition = True
            if saw_transition:
                step_diff = vision.compute_frame_diff(prev_frame, curr)
                m_ph, ph_dim = self._find_clear_phone(curr)
                if step_diff < 5.0 and m_ph and not ph_dim:
                    stable_hits += 1
                    if stable_hits >= 2:
                        break
                else:
                    stable_hits = 0
            prev_frame = curr

    def _hold_joystick_in_tutorial(self, max_sec: float = 10.0) -> bool:
        """
        Đè giữ Joystick đi thẳng liên tục tới vùng chỉ định trong Tutorial Nông trại (dùng motionevent DOWN/MOVE/UP),
        dừng và nhả ngay lập tức khi NPC Hank hoặc Bàn tay chỉ dẫn xuất hiện!
        Trả về True nếu gặp được Hank/Bàn tay/màn quà, False nếu hết max_sec.
        """
        cx, cy = int(self.config.joystick_x), int(self.config.joystick_y)
        tx, ty = cx + int(self.config.joystick_dx), cy + int(self.config.joystick_dy)
        start_ts = time.monotonic()
        deadline = start_ts + max(2.5, float(max_sec))
        self._log(f"Tutorial Nông trại: ĐÈ GIỮ Joystick đi thẳng tới vùng chỉ định (tối đa {max_sec:.0f}s)...", level="info")

        use_swipe_fallback = not all(
            hasattr(self.adb, fn) for fn in ("touch_down", "touch_move", "touch_up")
        )

        if not use_swipe_fallback:
            before_walk = self._capture_bgr()
            started_with_walk_controls = vision.has_walk_controls(before_walk)
            held = False
            try:
                self.adb.touch_down(self.serial, cx, cy)
                held = True
                self._wait(0.08)
                self.adb.touch_move(self.serial, (cx + tx) // 2, (cy + ty) // 2)
                self._wait(0.08)
                self.adb.touch_move(self.serial, tx, ty)

                checked_motion = False
                controls_gone_hits = 0
                while time.monotonic() < deadline:
                    self._check_stop()
                    self.adb.touch_move(self.serial, tx, ty)
                    frame = self._capture_bgr()
                    if (
                        self._detect_farm_tutorial(frame)
                        or vision.is_basic_reward_card_screen(frame)
                        or self._find(frame, "btn_mail_open_all", threshold=0.74) is not None
                    ):
                        self.adb.touch_up(self.serial, tx, ty)
                        held = False
                        self._log("Tutorial Nông trại: đã tới vùng chỉ định (thấy NPC Hank / Bàn tay) -> nhả Joystick!", level="ok")
                        return True

                    if started_with_walk_controls and (time.monotonic() - start_ts) >= 1.2:
                        if not vision.has_walk_controls(frame):
                            controls_gone_hits += 1
                            if controls_gone_hits >= 2:
                                self.adb.touch_up(self.serial, tx, ty)
                                held = False
                                self._log("Tutorial Nông trại: cụm Joystick/Nhảy đã biến mất (đã kích hoạt cắt cảnh) -> nhả Joystick!", level="ok")
                                return True
                        else:
                            controls_gone_hits = 0

                    if not checked_motion and (time.monotonic() - start_ts) >= 2.0:
                        checked_motion = True
                        if vision.compute_frame_diff(before_walk, frame) < 2.0:
                            self._log("motionevent không tạo chuyển động trong Tutorial -> chuyển sang swipe giữ", level="info")
                            use_swipe_fallback = True
                            break
                    self._wait(0.3)
            except _StoppedByUser:
                raise
            except Exception as exc:
                self._log(f"motionevent lỗi trong Tutorial ({exc}) -> chuyển sang swipe giữ", level="info")
                use_swipe_fallback = True
            finally:
                if held:
                    try:
                        self.adb.touch_up(self.serial, tx, ty)
                    except Exception:
                        pass

            if not use_swipe_fallback:
                return False

        # Fallback: giữ swipe từng nhịp liên tiếp tới khi thấy Hank / Bàn tay
        while time.monotonic() < deadline:
            self._check_stop()
            self.adb.hold_joystick(
                serial=self.serial,
                center_x=cx,
                center_y=cy,
                dx=int(self.config.joystick_dx),
                dy=int(self.config.joystick_dy),
                duration_ms=2600,
            )
            self._wait(0.35)
            frame = self._capture_bgr()
            if (
                self._detect_farm_tutorial(frame)
                or vision.is_basic_reward_card_screen(frame)
                or self._find(frame, "btn_mail_open_all", threshold=0.74) is not None
            ):
                return True
        return False

    # --- State 5b: FARM_TUTORIAL (Tự động vượt cắt cảnh hướng dẫn Nông trại NPC Hank lần đầu) ---
    def _state_farm_tutorial(self, prog: AccountProgress) -> Tuple[bool, str]:
        """
        Tự động vượt toàn bộ Tutorial Nông trại lần đầu (NPC Hank):
        1. Thấy mặt Hank -> tap khung thoại.
        2. Thấy Bàn tay trắng chỉ dẫn (cả 2 hướng TL & TR) -> tap đúng đầu ngón trỏ (Nhà ta, Balo, Hạt cà rốt, Gieo hạt, Cà rốt, Bán...).
        3. Sau khi bấm 'Nhà ta' / thấy màn đi vào ruộng -> ĐÈ GIỮ liên tục Joystick (motionevent) tới đúng vùng chỉ định cho tới khi Hank hiện ra!
        4. Thấy màn nhận cà rốt (thẻ BASIC / Mở tất cả) -> gửi ESC (KEYCODE_BACK) thoát màn nhận quà để lấy cà rốt ra trồng!
        5. Thoát khi thấy icon Điện thoại sáng rõ ổn định (không còn Hank / Bàn tay).
        """
        self._set_state(HarvestState.FARM_TUTORIAL, prog)
        timeout = max(30.0, float(self.config.farm_tutorial_timeout_sec))
        settle_sec = max(0.0, float(self.config.farm_tutorial_settle_sec))
        deadline = time.monotonic() + timeout

        clear_phone_since: Optional[float] = None
        clear_phone_hits = 0
        saw_hank = False
        pending_walk_into_field = False
        walk_attempts = 0
        static_since: Optional[float] = None
        last_static_tap = 0.0
        static_action_idx = 0
        prev_frame: Optional[np.ndarray] = None

        while time.monotonic() < deadline:
            frame = self._capture_bgr()
            paused_extra = self._consume_paused_sec()
            if paused_extra > 0:
                deadline += paused_extra
            now = time.monotonic()
            h, w = frame.shape[:2]
            frame_diff = vision.compute_frame_diff(prev_frame, frame) if prev_frame is not None else 99.0
            prev_frame = frame

            # 1. Ưu tiên cao nhất: Hội thoại của NPC (Hank / Silver Nine Bẫy cá / mọi NPC hướng dẫn) -> tap khung thoại qua câu
            m_hank = self._find(frame, "npc_hank", threshold=0.78)
            has_npc_box = vision.has_npc_dialogue_box(frame)
            if m_hank or has_npc_box:
                if m_hank:
                    saw_hank = True
                clear_phone_since = None
                clear_phone_hits = 0
                static_since = None
                static_action_idx = 0
                pending_walk_into_field = False
                walk_attempts = 0
                tx, ty = int(w * 0.55), int(h * 0.85)
                self._tap(tx, ty)
                npc_lbl = "NPC Hank" if m_hank else "NPC hướng dẫn (Bẫy cá / Tutorial)"
                self._log(f"Tutorial: qua thoại {npc_lbl} ({tx}, {ty})", level="info")
                self._wait(0.55)
                continue

            # 2. Bàn tay trắng chỉ dẫn (đa tỷ lệ + cả 2 hướng TL & TR) -> tap đúng đầu ngón trỏ!
            m_hand = self._find_tutorial_hand(frame)
            if m_hand:
                clear_phone_since = None
                clear_phone_hits = 0
                static_since = None
                static_action_idx = 0
                self._tap(m_hand.x, m_hand.y)
                self._log(
                    f"Tutorial: bấm theo bàn tay chỉ dẫn ({m_hand.x}, {m_hand.y}) [{m_hand.label}={m_hand.score}]",
                    level="ok",
                )
                # Chỉ bật cờ đi vào ruộng khi đang ở Tutorial Nông trại (đã gặp Hank và bàn tay chỉ nút 'Nhà ta' ở góc trên phải)
                if saw_hank and m_hand.y < int(h * 0.25) and m_hand.x > int(w * 0.55):
                    pending_walk_into_field = True
                    walk_attempts = 0
                else:
                    pending_walk_into_field = False
                self._wait(0.85)
                # Closed-Loop: với bong bóng 3D nhỏ như liềm thu hoạch cà rốt, nếu cú tap ngay đầu ngón chưa ăn
                # (màn hình không đổi và bàn tay vẫn ở đúng chỗ đó) -> bấm nhích sâu thêm 16px đúng hướng ngón trỏ!
                after_hand = self._capture_bgr()
                if vision.compute_frame_diff(frame, after_hand) < 2.0:
                    m_still = self._find_tutorial_hand(after_hand)
                    if m_still and abs(m_still.x - m_hand.x) <= 15 and abs(m_still.y - m_hand.y) <= 15:
                        dx_tip = 16 if m_hand.label == "tutorial_hand_tr" else -16
                        tx2 = max(10, min(w - 10, m_hand.x + dx_tip))
                        ty2 = max(10, min(h - 10, m_hand.y - 16))
                        self._tap(tx2, ty2)
                        self._log(
                            f"Tutorial: bấm sâu vào tâm biểu tượng hướng ngón trỏ ({tx2}, {ty2})",
                            level="ok",
                        )
                        self._wait(0.85)
                continue

            # 3. Màn nhận quà Hạt cà rốt (BASIC g_46s / x5 g_81s) -> bấm 'Mở tất cả' (nếu có) và ESC thoát màn nhận quà ngay!
            m_open_all = self._find(frame, "btn_mail_open_all", threshold=0.74)
            if m_open_all:
                clear_phone_since = None
                clear_phone_hits = 0
                static_since = None
                self._tap(m_open_all.x, m_open_all.y)
                self._log(f"Tutorial Nông trại: bấm 'Mở tất cả' ({m_open_all.x}, {m_open_all.y}) + ESC thoát màn quà", level="ok")
                self._wait(0.6)
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.5)
                continue

            if vision.is_basic_reward_card_screen(frame):
                clear_phone_since = None
                clear_phone_hits = 0
                static_since = None
                self._log("Tutorial Nông trại: phát hiện màn nhận quà cà rốt (BASIC) -> gửi ESC thoát để lấy cà rốt ra trồng!", level="ok")
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.55)
                # Nếu màn thẻ chỉ nhận tap thay vì ESC -> tap kèm 1 nhịp an toàn ở giữa dưới
                after_esc = self._capture_bgr()
                if vision.is_basic_reward_card_screen(after_esc):
                    self._tap(w // 2, int(h * 0.85))
                    self._wait(0.5)
                continue

            # 4. Kiểm tra đã hoàn tất Tutorial chưa (icon Điện thoại sáng rõ ổn định, không còn Hank/Bàn tay)
            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if m_phone and not phone_dimmed:
                static_since = None
                pending_walk_into_field = False
                clear_phone_hits += 1
                if clear_phone_since is None:
                    clear_phone_since = now
                    self._log(
                        f"Tutorial Nông trại: thấy icon Điện thoại sáng rõ -> chờ ổn định {settle_sec:.0f}s xác nhận xong hướng dẫn...",
                        level="info",
                    )
                    self._wait(self.config.poll_interval_sec)
                    continue
                if clear_phone_hits >= 3 and (now - clear_phone_since) >= settle_sec:
                    self._log("Đã vượt xong toàn bộ Tutorial Nông trại lần đầu!", level="ok")
                    return True, ""
                self._wait(self.config.poll_interval_sec)
                continue
            else:
                clear_phone_since = None
                clear_phone_hits = 0

            # 5. Nút OK chính giữa (không bấm khi phone_dimmed để tránh hộp thoại thoát game)
            m_ok = self._find(frame, "btn_ok_blue", threshold=0.74)
            if m_ok and not phone_dimmed and (w * 0.38 <= m_ok.x <= w * 0.62):
                self._tap(m_ok.x, m_ok.y)
                self._wait(0.5)
                continue

            # 6. Đoạn đứng trên vỉa hè chờ đi vào ruộng (sau khi hết hội thoại Hank / bấm 'Nhà ta'):
            # Nhận diện trực tiếp nút Nhảy + Joystick (vision.has_walk_controls — bất biến theo góc nhìn nhà/trời!)
            # kết hợp cờ pending_walk_into_field -> ĐÈ GIỮ liên tục Joystick tới vùng chỉ định cho tới khi Hank xuất hiện!
            if (pending_walk_into_field or vision.has_walk_controls(frame)) and walk_attempts < 5:
                walk_attempts += 1
                reached = self._hold_joystick_in_tutorial(max_sec=10.0)
                if reached:
                    pending_walk_into_field = False
                continue

            # 7. Dự phòng khi đã hết thoại NPC & hết bàn tay chỉ dẫn nhưng bảng hướng dẫn (VD: Bẫy cá / Điện thoại)
            # vẫn đang mở tĩnh >= 1.6s -> ưu tiên bấm nút X (nếu có) hoặc luân phiên gửi ESC (KEYCODE_BACK) & tap tiếp để thoát hẳn ra Sảnh!
            if frame_diff < 2.2:
                if static_since is None:
                    static_since = now
                elif (now - static_since) >= 1.6 and (now - last_static_tap) >= 1.8:
                    m_x = self._find(frame, "btn_close_x")
                    if m_x and not phone_dimmed and (static_action_idx % 2 == 0):
                        self._tap(m_x.x, m_x.y)
                        self._log(f"Tutorial: hết thoại & bàn tay -> bấm nút 'X' đóng bảng ({m_x.x}, {m_x.y})", level="info")
                    elif static_action_idx % 2 == 0:
                        self.adb.keyevent(self.serial, "KEYCODE_BACK")
                        self._log("Tutorial: hết thoại & bàn tay -> gửi ESC (Back) kiểm tra thoát về Sảnh!", level="info")
                    else:
                        tx, ty = w // 2, int(h * 0.85)
                        self._tap(tx, ty)
                        self._log(f"Tutorial: tap tiếp tục màn cắt cảnh ({tx}, {ty})", level="info")
                    static_action_idx += 1
                    last_static_tap = now
                    static_since = None
                    self._wait(0.6)
                    continue
            else:
                static_since = None

            self._wait(self.config.poll_interval_sec)

        return False, f"Quá {int(timeout)}s chưa vượt xong Tutorial Nông trại lần đầu (cần xử lý thủ công)"

    # --- State 6: WALK_INTO_HOUSE ---
    def _wait_indoor_loaded(self) -> None:
        self._log("Phát hiện chuyển cảnh loading qua cửa nhà -> chờ phòng tải xong...", level="ok")
        load_deadline = time.monotonic() + 15.0
        while time.monotonic() < load_deadline:
            self._wait(self.config.poll_interval_sec)
            curr = self._capture_bgr()
            m_phone, dimmed = self._find_clear_phone(curr)
            if (m_phone and not dimmed) or self._find_ticks(curr) or self._find(curr, "icon_seed_pot"):
                break
        self._wait(1.5)

    def _state_walk_into_house(
        self,
        prog: AccountProgress,
        attempt: int = 1,
        total_attempts: int = 1,
    ) -> bool:
        """
        Đè giữ Joystick liên tục tới khi thấy chuyển cảnh vào nhà (timeout mặc định 20s).
        - Ưu tiên dùng motionevent DOWN -> MOVE -> giữ liên tục -> UP (Android 11+/LDPlayer 14) cho mượt không giật.
        - Tự kiểm chứng chuyển động sau 2s: nếu game không nhận motionevent thì tự chuyển sang giữ swipe tương thích.
        - Trả về True nếu đã vào nhà, False nếu quá 20s vẫn chưa chuyển cảnh (để gọi lại Nhà ta và đi lại).
        """
        self._set_state(HarvestState.WALK_INTO_HOUSE, prog)
        cx, cy = int(self.config.joystick_x), int(self.config.joystick_y)
        tx, ty = cx + int(self.config.joystick_dx), cy + int(self.config.joystick_dy)
        walk_limit = max(3.0, float(self.config.walk_timeout_sec))
        start_ts = time.monotonic()
        deadline = start_ts + walk_limit

        self._log(
            f"Đè giữ Joystick đi thẳng vào cửa nhà (lần {attempt}/{total_attempts}, tối đa {walk_limit:.0f}s)...",
            level="info",
        )

        # Nhánh 1: Giữ liên tục bằng motionevent (nếu ADBClient hỗ trợ)
        use_swipe_fallback = not all(
            hasattr(self.adb, fn) for fn in ("touch_down", "touch_move", "touch_up")
        )

        if not use_swipe_fallback:
            before_walk = self._capture_bgr()
            held = False
            try:
                self.adb.touch_down(self.serial, cx, cy)
                held = True
                self._wait(0.08)
                self.adb.touch_move(self.serial, (cx + tx) // 2, (cy + ty) // 2)
                self._wait(0.08)
                self.adb.touch_move(self.serial, tx, ty)

                checked_motion = False
                while time.monotonic() < deadline:
                    if self.pause_event is not None and self.pause_event.is_set() and held:
                        try:
                            self.adb.touch_up(self.serial, tx, ty)
                        except Exception:
                            pass
                        held = False
                        self._check_stop()
                        deadline += self._consume_paused_sec()
                        self.adb.touch_down(self.serial, cx, cy)
                        held = True
                        self._wait(0.06)
                        self.adb.touch_move(self.serial, tx, ty)
                    self._check_stop()
                    # Giữ trạng thái kéo tại điểm đích
                    self.adb.touch_move(self.serial, tx, ty)
                    frame = self._capture_bgr()

                    if self._find(frame, "icon_phone") is None:
                        self.adb.touch_up(self.serial, tx, ty)
                        held = False
                        self._wait_indoor_loaded()
                        return True

                    if self._find_ticks(frame) or self._find(frame, "icon_seed_pot"):
                        self.adb.touch_up(self.serial, tx, ty)
                        held = False
                        self._log("Phát hiện đã vào trong nhà (thấy Tick xanh / chậu gieo hạt) -> chờ ổn định", level="ok")
                        self._wait(1.2)
                        return True

                    # Sau 2.2s kiểm tra xem nhân vật có thật sự đang chạy không; nếu đứng yên -> fallback sang swipe
                    if not checked_motion and (time.monotonic() - start_ts) >= 2.2:
                        checked_motion = True
                        motion_diff = vision.compute_frame_diff(before_walk, frame)
                        if motion_diff < 2.0:
                            self._log(
                                f"motionevent không tạo chuyển động (diff={motion_diff:.1f}) -> chuyển sang kéo swipe liên tục",
                                level="info",
                            )
                            use_swipe_fallback = True
                            break

                    self._wait(0.35)
            except _StoppedByUser:
                raise
            except Exception as exc:
                self._log(f"motionevent không khả dụng ({exc}) -> chuyển sang kéo swipe liên tục", level="info")
                use_swipe_fallback = True
            finally:
                if held:
                    try:
                        self.adb.touch_up(self.serial, tx, ty)
                    except Exception:
                        pass

            if not use_swipe_fallback:
                # Đã hết 20s giữ liên tục mà chưa chuyển cảnh
                return False

        # Nhánh 2 (Fallback tương thích): Giữ swipe từng nhịp liên tiếp trong phần thời gian còn lại tới 20s
        step = 0
        while time.monotonic() < deadline:
            self._check_stop()
            step += 1
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms < 400:
                break
            hold_ms = min(int(self.config.joystick_hold_ms), remaining_ms)
            self._log(
                f"Kéo Joystick vào cửa nhà (nhịp {step}, {hold_ms}ms, còn {remaining_ms / 1000.0:.1f}s)",
                level="info",
            )

            swipe_err: List[Exception] = []

            def _do_hold() -> None:
                try:
                    self.adb.hold_joystick(
                        serial=self.serial,
                        center_x=cx,
                        center_y=cy,
                        dx=int(self.config.joystick_dx),
                        dy=int(self.config.joystick_dy),
                        duration_ms=hold_ms,
                    )
                except Exception as exc:
                    swipe_err.append(exc)

            swipe_thread = threading.Thread(target=_do_hold, daemon=True)
            swipe_thread.start()

            saw_loading = False
            saw_indoor_pot = False
            while swipe_thread.is_alive():
                self._check_stop()
                try:
                    mid = self._capture_bgr()
                    if self._find(mid, "icon_phone") is None:
                        saw_loading = True
                    if self._find_ticks(mid) or self._find(mid, "icon_seed_pot"):
                        saw_indoor_pot = True
                except _StoppedByUser:
                    raise
                except Exception:
                    pass
                swipe_thread.join(timeout=0.45)

            if swipe_err:
                raise swipe_err[0]

            after = self._capture_bgr()
            if self._find(after, "icon_phone") is None:
                saw_loading = True
            if self._find_ticks(after) or self._find(after, "icon_seed_pot"):
                saw_indoor_pot = True

            if saw_loading:
                self._wait_indoor_loaded()
                return True

            if saw_indoor_pot:
                self._log("Phát hiện đã vào trong nhà (thấy Tick xanh / chậu gieo hạt) -> chờ ổn định", level="ok")
                self._wait(1.2)
                return True

        return False

    # --- Helpers né vùng HUD (nút Nhảy / Joystick / thanh chat) đè lên icon chậu hoặc Tick xanh ---
    def _hud_overlap_zone(self, x: int, y: int, extra_margin: int = 0) -> Optional[str]:
        """
        Kiểm tra tọa độ (x, y) có rơi vào vùng nút Nhảy góc dưới phải ~(843, 426),
        cụm Joystick + 4 mũi tên di chuyển góc dưới trái ~(150, 405),
        hoặc thanh chat mép dưới (y >= 492) trên khung 960x540 hay không.
        """
        w = max(1, int(self.config.screen_width))
        h = max(1, int(self.config.screen_height))
        sx, sy = w / 960.0, h / 540.0

        jump_x, jump_y = 843.0 * sx, 426.0 * sy
        jump_r = (88.0 + extra_margin) * min(sx, sy)
        if ((x - jump_x) ** 2 + (y - jump_y) ** 2) <= (jump_r ** 2):
            return "jump"

        joy_x, joy_y = 150.0 * sx, 405.0 * sy
        joy_r = (98.0 + extra_margin) * min(sx, sy)
        if ((x - joy_x) ** 2 + (y - joy_y) ** 2) <= (joy_r ** 2):
            return "joystick"

        if y >= (492.0 - extra_margin) * sy:
            return "bottom_bar"

        return None

    def _nudge_joystick_step(self, dx: int, dy: int, duration_ms: int = 550) -> None:
        """Nhích nhân vật 1 đoạn ngắn bằng Joystick để dịch camera tách icon chậu/Tick khỏi nút Nhảy."""
        cx, cy = int(self.config.joystick_x), int(self.config.joystick_y)
        tx = max(10, min(int(self.config.screen_width) - 10, cx + int(dx)))
        ty = max(10, min(int(self.config.screen_height) - 10, cy + int(dy)))

        if all(hasattr(self.adb, fn) for fn in ("touch_down", "touch_move", "touch_up")):
            held = False
            try:
                self.adb.touch_down(self.serial, cx, cy)
                held = True
                self._wait(0.06)
                self.adb.touch_move(self.serial, tx, ty)
                self._wait(max(0.25, duration_ms / 1000.0))
                self.adb.touch_up(self.serial, tx, ty)
                held = False
                self._wait(0.35)
                return
            except _StoppedByUser:
                raise
            except Exception:
                pass
            finally:
                if held:
                    try:
                        self.adb.touch_up(self.serial, tx, ty)
                    except Exception:
                        pass

        self.adb.hold_joystick(
            serial=self.serial,
            center_x=cx,
            center_y=cy,
            dx=int(dx),
            dy=int(dy),
            duration_ms=duration_ms,
        )
        self._wait(0.35)

    def _dodge_hud_overlap(self, zone: str, nudge_idx: int) -> None:
        """
        Chọn hướng bước ngắn để kéo vật thể khỏi nút HUD đang đè lên:
        - Nếu bị nút Nhảy (góc dưới phải) đè: đi sang phải / xuống-phải -> chậu dịch lên-trái vào giữa màn hình!
        - Nếu bị Joystick (góc dưới trái) đè: đi sang trái / xuống-trái -> chậu dịch lên-phải vào giữa màn hình!
        - Nếu bị thanh chat mép dưới đè: đi xuống -> chậu dịch lên vào giữa màn hình!
        """
        if zone == "jump":
            directions = [(100, 60), (110, 0), (0, 100), (-95, -45)]
            zone_label = "nút Nhảy"
        elif zone == "bottom_bar":
            directions = [(0, 105), (90, 75), (-90, 75), (0, -90)]
            zone_label = "thanh chat dưới"
        else:
            directions = [(-100, 60), (-110, 0), (0, 100), (95, -45)]
            zone_label = "nút Di chuyển (Joystick)"
        dx, dy = directions[nudge_idx % len(directions)]
        self._log(
            f"Biểu tượng bị {zone_label} đè lên -> nhích vài bước (dx={dx:+d}, dy={dy:+d}) để tách khỏi {zone_label}!",
            level="warn",
        )
        self._nudge_joystick_step(dx, dy, duration_ms=650)

    # --- State 7: HARVEST_AND_PLANT ---
    def _state_harvest_and_plant(self, prog: AccountProgress) -> Tuple[int, int, str]:
        """
        Vòng lặp hợp nhất động (Unified Sense-Act Loop) cho Thu hoạch & Trồng lại Hoa hướng dương tím:
        - Thay vì tách cứng 2 pha (Thu hoạch xong mới Trồng -> bỏ sót Tick xanh bị khuất chỉ lộ ra khi
          nhân vật chạy đi trồng chậu khác!), ở MỖI vòng lặp bot luôn quét lại khung hình mới nhất:
          + Ưu tiên 1: Nếu thấy bất kỳ Tick xanh nào (kể cả vừa mới lộ ra sau khi trồng chậu #1/#2) -> THU HOẠCH NGAY!
          + Ưu tiên 2: Nếu không có Tick xanh, thấy chậu trống (icon_seed_pot) -> TRỒNG NGAY 1 chậu, rồi quay lại quét cả Tick xanh lẫn chậu trống!
        - Tự ưu tiên các biểu tượng KHÔNG bị nút Nhảy/Joystick đè lên; nếu biểu tượng còn lại bị đè lên
          -> tự nhích vài bước để dịch camera tách biểu tượng ra rồi mới bấm (tránh bấm nhầm thành Nhảy!).
        - Dừng khi đã trồng đủ max_pots (và không còn Tick xanh nào) hoặc quét 3.5s không còn cả Tick xanh lẫn chậu trống.
        """
        self._set_state(HarvestState.HARVEST_AND_PLANT, prog)
        harvested = 0
        planted = 0
        notes: List[str] = []

        max_pots = max(1, int(self.config.max_pots))
        pot_tpl_path = self._tpl_path("icon_seed_pot")
        pot_threshold = max(0.72, self.config.match_threshold - 0.05)
        skipped_pots: List[Tuple[int, int]] = []
        out_of_money = False
        hud_nudges_used = 0
        max_hud_nudges = 6

        # Giới hạn vòng lặp an toàn (đủ cho tối đa max_pots lần thu hoạch + max_pots lần trồng + vài lần nhích né nút Nhảy)
        max_total_actions = max_pots * 4 + 8
        max_harvest_actions = max_pots + 3

        for action_idx in range(max_total_actions):
            self._check_stop()
            # Nếu đã trồng đủ max_pots, vẫn quét thêm 1 lần nữa phòng còn sót Tick xanh mới lộ ra
            can_plant_more = (planted < max_pots) and (not out_of_money)
            can_harvest_more = harvested < max_harvest_actions

            # Quét khung hình mới (chờ tối đa 3.5s phòng bong bóng Tick / gieo hạt vừa hiện lại sau animation)
            ticks: List[vision.MatchResult] = []
            pot_candidates: List[Tuple[int, int]] = []
            using_fallback = False
            rescan_window = 3.0 if action_idx == 0 else (3.5 if can_plant_more else 1.2)
            rescan_deadline = time.monotonic() + rescan_window

            while time.monotonic() < rescan_deadline:
                frame = self._capture_bgr()
                if can_harvest_more:
                    ticks = self._find_ticks(frame)
                    if ticks:
                        # Ưu tiên Tick không bị nút Nhảy/Joystick đè lên trước
                        ticks.sort(key=lambda tm: (1 if self._hud_overlap_zone(tm.x, tm.y) else 0, tm.x))
                        break
                if can_plant_more and os.path.isfile(pot_tpl_path):
                    all_pots = vision.find_all_templates(frame, pot_tpl_path, threshold=pot_threshold)
                    pot_candidates = [
                        (pm.x, pm.y)
                        for pm in all_pots
                        if not any((pm.x - sx) ** 2 + (pm.y - sy) ** 2 < 32 * 32 for sx, sy in skipped_pots)
                    ]
                    if pot_candidates:
                        # Ưu tiên chậu KHÔNG bị nút Nhảy/Joystick đè lên trước!
                        pot_candidates.sort(key=lambda pt: (1 if self._hud_overlap_zone(pt[0], pt[1]) else 0, pt[0]))
                        break
                self._wait(0.4)

            # Ưu tiên 1: THU HOẠCH NGAY bất kỳ Tick xanh nào vừa thấy (kể cả Tick bị khuất vừa mới lộ ra!)
            if ticks:
                m = ticks[0]
                overlap = self._hud_overlap_zone(m.x, m.y)
                if overlap and hud_nudges_used < max_hud_nudges:
                    self._dodge_hud_overlap(overlap, hud_nudges_used)
                    hud_nudges_used += 1
                    skipped_pots.clear()
                    continue

                self._tap(m.x, m.y)
                harvested += 1
                skipped_pots.clear()  # Nhân vật sắp chạy tới chậu mới -> camera dịch chuyển -> reset skipped_pots
                prog.harvested = harvested
                self._emit_progress()
                self._log(f"Thu hoạch Tick xanh #{harvested} tại ({m.x}, {m.y}) [score={m.score}]", level="ok")
                self._wait(max(0.5, float(self.config.harvest_delay_sec)))
                continue

            if not can_plant_more:
                break

            # Fallback tọa độ chậu thủ công (nếu người dùng cấu hình pot_coords và không thấy icon_seed_pot)
            if not pot_candidates and self.config.pot_coords:
                for coord in self.config.pot_coords:
                    if len(coord) == 2:
                        cx, cy = int(coord[0]), int(coord[1])
                        if not any((cx - sx) ** 2 + (cy - sy) ** 2 < 32 * 32 for sx, sy in skipped_pots):
                            pot_candidates.append((cx, cy))
                            using_fallback = True

            if not pot_candidates:
                if action_idx == 0 and harvested == 0 and planted == 0:
                    self._log("Quét 3s không thấy Tick xanh lẫn chậu trống -> Chưa đến giờ thu hoạch", level="info")
                    return 0, 0, "Chưa đến giờ thu hoạch"
                break

            # Ưu tiên 2: TRỒNG 1 CHẬU TRỐNG -> nếu chậu nằm dưới nút Nhảy/Joystick thì nhích vài bước cho tách ra trước!
            px, py = pot_candidates[0]
            if not using_fallback:
                overlap = self._hud_overlap_zone(px, py)
                if overlap and hud_nudges_used < max_hud_nudges:
                    self._dodge_hud_overlap(overlap, hud_nudges_used)
                    hud_nudges_used += 1
                    skipped_pots.clear()
                    continue

            seed_match = None
            for tap_try in range(1, 3):
                if tap_try > 1 and os.path.isfile(pot_tpl_path):
                    # Nếu lần 1 tap gần mép nút Nhảy/Joystick mà không mở được popup -> nhích nhẹ 1 bước rồi quét lại!
                    near_hud = self._hud_overlap_zone(px, py, extra_margin=24)
                    if near_hud and hud_nudges_used < max_hud_nudges:
                        self._dodge_hud_overlap(near_hud, hud_nudges_used)
                        hud_nudges_used += 1
                    fresh = self._capture_bgr()
                    fresh_pots = vision.find_all_templates(fresh, pot_tpl_path, threshold=pot_threshold)
                    fresh_pots = [
                        pm
                        for pm in fresh_pots
                        if not any((pm.x - sx) ** 2 + (pm.y - sy) ** 2 < 32 * 32 for sx, sy in skipped_pots)
                    ]
                    if fresh_pots:
                        fresh_pots.sort(key=lambda pm: (1 if self._hud_overlap_zone(pm.x, pm.y) else 0, pm.x))
                        px, py = fresh_pots[0].x, fresh_pots[0].y

                self._tap(px, py)
                self._log(
                    f"Mở chậu trống #{planted + 1} tại ({px}, {py})"
                    + (f" (quét lại & thử lần {tap_try})" if tap_try > 1 else ""),
                    level="info",
                )
                self._wait(0.8)
                seed_match = self._wait_for_template("seed_purple_sunflower", timeout_sec=4.0)
                if seed_match:
                    break

            if not seed_match:
                skipped_pots.append((px, py))
                if not using_fallback:
                    self._log(f"Không mở được popup gieo hạt tại ({px}, {py}) -> quét chậu khác", level="warn")
                continue

            self._tap(seed_match.x, seed_match.y)
            self._wait(0.6)

            plant_btn = self._wait_for_template("btn_plant_50", timeout_sec=3.0)
            if not plant_btn:
                msg = "Không đủ tiền gieo hạt"
                self._log(msg, level="warn")
                notes.append(msg)
                out_of_money = True
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.6)
                continue  # Không break ngay để vẫn thu hoạch nốt Tick xanh nếu có!

            self._tap(plant_btn.x, plant_btn.y)
            planted += 1
            skipped_pots.clear()  # Camera vừa dịch theo nhân vật -> xóa danh sách bỏ qua cũ để quét lại cả Tick xanh mới lộ!
            prog.planted = planted
            self._emit_progress()
            self._log(
                f"Đã trồng Hoa hướng dương tím chậu #{planted}/{max_pots} (chờ {self.config.plant_delay_sec:.1f}s rồi quét lại cả Tick xanh & chậu trống)",
                level="ok",
            )
            self._wait(max(1.0, float(self.config.plant_delay_sec)))

        if harvested == 0 and planted == 0 and not notes:
            notes.append("Chưa đến giờ thu hoạch")
            self._log("Chưa đến giờ thu hoạch", level="info")

        return harvested, planted, "; ".join(notes)

    # --- State 8: LOGOUT ---
    def _is_at_login_screen(self, frame: np.ndarray) -> bool:
        """Kiểm tra màn hình hiện tại đã ở khu vực Đăng nhập (Login / chọn phương thức / form ZingID)."""
        return bool(
            self._find(frame, "btn_login_account")
            or self._find(frame, "btn_zing")
            or self._find(frame, "zing_user_field")
            or self._find(frame, "zing_pass_field")
            or self._find(frame, "btn_zing_submit")
        )

    def _recover_to_login_for_next_account(self, prog: AccountProgress) -> Tuple[bool, str]:
        """
        Cố gắng đưa game về màn Login sạch trước khi chuyển sang acc kế tiếp:
        1) Thử `_state_logout(prog)` trực tiếp (nhận diện cả màn Login / form ZingID).
        2) Nếu vẫn không đăng xuất được -> thoát game, XÓA SẠCH DỮ LIỆU GAME (`pm clear` qua
           `wipe_and_redownload_game`), mở lại và chờ tải về màn Login (bật `_intro_expected = True`).
        Không bao giờ ném lỗi làm dừng chuỗi CSV (trừ `_StoppedByUser`).
        """
        try:
            emg_ok, emg_note = self._state_logout(prog)
        except _StoppedByUser:
            raise
        except Exception as emg_exc:
            emg_ok, emg_note = False, str(emg_exc)
        if emg_ok:
            return True, ""

        if not (hasattr(self.adb, "clear_app_data") and hasattr(self.adb, "launch_app")):
            return False, emg_note

        try:
            wipe_and_redownload_game(
                self,
                reason=f"Acc '{self.current_username}' lỗi không đăng xuất được ({emg_note})",
            )
            self._intro_expected = True
            return True, ""
        except _StoppedByUser:
            raise
        except Exception as wipe_exc:
            return False, f"{emg_note}; xóa data & tải lại game lỗi: {wipe_exc}"

    def _state_logout(self, prog: AccountProgress) -> Tuple[bool, str]:
        self._set_state(HarvestState.LOGOUT, prog)

        # Nếu vốn đã ở sẵn màn hình Login / form ZingID -> thoát form nhẹ (nếu cần) rồi trả về True ngay
        init_frame = self._capture_bgr()
        if self._is_at_login_screen(init_frame):
            if not (self._find(init_frame, "btn_login_account") or self._find(init_frame, "btn_zing")):
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.6)
            self._log("Đã ở sẵn màn hình đăng nhập (LOGIN_PROMPT)", level="ok")
            return True, ""

        # Thử tối đa 3 vòng sạch sẽ (tự đóng popup/bảng gieo hạt đang mở bằng nút X hoặc Back nếu cần)
        last_reason = "Không thể đăng xuất về màn hình Login"
        for attempt in range(1, 4):
            frame = self._capture_bgr()
            if self._is_at_login_screen(frame):
                self._log("Đã quay về màn hình đăng nhập (LOGIN_PROMPT)", level="ok")
                return True, ""

            # Đóng sạch popup/bảng đang che (VD: bảng gieo hạt, bảng thưởng...) trước khi mở Điện thoại
            m_phone, phone_dimmed = self._find_clear_phone(frame)
            if not m_phone or phone_dimmed:
                for _ in range(3):
                    m_close = self._find(frame, "btn_close_x")
                    if m_close and self._template_brightness_ratio(frame, m_close, "btn_close_x") >= 0.72:
                        self._tap(m_close.x, m_close.y)
                        self._wait(0.6)
                    else:
                        self.adb.keyevent(self.serial, "KEYCODE_BACK")
                        self._wait(0.75)
                    frame = self._capture_bgr()
                    if self._is_at_login_screen(frame):
                        return True, ""
                    m_phone, phone_dimmed = self._find_clear_phone(frame)
                    if m_phone and not phone_dimmed:
                        break

            if not m_phone:
                m_phone = self._wait_for_template("icon_phone", timeout_sec=5.0)
            if not m_phone:
                last_reason = "Không thấy icon Điện thoại để đăng xuất"
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.8)
                continue

            self._tap(m_phone.x, m_phone.y)
            self._wait(0.8)

            m_settings = self._wait_for_template("btn_settings", timeout_sec=6.0)
            if not m_settings:
                last_reason = "Không thấy icon Cài đặt (btn_settings.png)"
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.8)
                continue
            self._tap(m_settings.x, m_settings.y)
            self._wait(0.8)

            m_logout = self._wait_for_template("btn_logout", timeout_sec=6.0)
            if not m_logout:
                last_reason = "Không thấy nút Đăng xuất (btn_logout.png)"
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.8)
                continue
            self._tap(m_logout.x, m_logout.y)
            self._wait(0.8)

            m_confirm = self._wait_for_template("btn_logout_confirm", timeout_sec=6.0)
            if not m_confirm:
                last_reason = "Không thấy nút xác nhận Đăng xuất (btn_logout_confirm.png)"
                self.adb.keyevent(self.serial, "KEYCODE_BACK")
                self._wait(0.8)
                continue
            self._tap(m_confirm.x, m_confirm.y)
            self._log(f"Đã bấm xác nhận Đăng xuất (lần {attempt}/3) -> chờ về màn hình Login", level="info")

            deadline = time.monotonic() + self.config.logout_timeout_sec
            while time.monotonic() < deadline:
                self._wait(self.config.poll_interval_sec)
                f_wait = self._capture_bgr()
                if self._find(f_wait, "btn_login_account") or self._find(f_wait, "btn_zing"):
                    self._log("Đã quay về màn hình đăng nhập (LOGIN_PROMPT)", level="ok")
                    return True, ""

            last_reason = f"Quá {self.config.logout_timeout_sec:.0f}s không quay lại màn hình đăng nhập sau khi đăng xuất"

        return False, last_reason
