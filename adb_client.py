"""
Module giao tiếp nền với giả lập LDPlayer thông qua ADB (Android Debug Bridge).
Toàn bộ thao tác (Tap, Swipe, Joystick ảo, Gõ chữ, Phím cứng, Chụp màn hình)
đều gửi thẳng vào nhân Android qua socket TCP — KHÔNG chiếm chuột hay bàn phím PC.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as _wintypes
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


def get_windows_memory_percent() -> Optional[float]:
    """Đọc % RAM vật lý Windows đang sử dụng (GlobalMemoryStatusEx, siêu nhẹ không cần psutil)."""
    if os.name != "nt":
        return None
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        if st.ullTotalPhys > 0:
            used = st.ullTotalPhys - st.ullAvailPhys
            return round((used / st.ullTotalPhys) * 100.0, 1)
        return float(st.dwMemoryLoad)
    except Exception:
        return None


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Khóa tuần tự toàn cục cho mọi thao tác quit/launch tab LDPlayer qua ldconsole.exe.
# Tất cả các tab LDPlayer dùng chung 1 dịch vụ VirtualBox COM (LdVBoxSVC.exe); nếu 2 tab
# cùng quit/launch song song sẽ xung đột lock file ổ ảo (.vmdk) gây lỗi 'InvalidMedium'
# hoặc treo 'system loading'!
_LD_REBOOT_LOCK = threading.Lock()

# Các ký tự cần escape khi truyền qua `adb shell input text`
_ADB_TEXT_ESCAPE = {
    " ": "%s",
    "&": r"\&",
    "|": r"\|",
    ";": r"\;",
    "(": r"\(",
    ")": r"\)",
    "<": r"\<",
    ">": r"\>",
    "'": r"\'",
    '"': r"\"",
    "$": r"\$",
    "`": r"\`",
    "!": r"\!",
    "*": r"\*",
    "?": r"\?",
    "~": r"\~",
    "#": r"\#",
}


@dataclass
class AdbDevice:
    serial: str
    state: str

    @property
    def label(self) -> str:
        return f"{self.serial} ({self.state})"


def _iter_fixed_drive_roots() -> List[str]:
    """Liệt kê tất cả ổ đĩa cố định (C:\\, D:\\, E:\\...) trên Windows mà không chạm ổ mạng/CD."""
    if os.name != "nt":
        return []
    roots: List[str] = []
    try:
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
        for idx in range(26):
            if bitmask & (1 << idx):
                root = f"{chr(65 + idx)}:\\"
                # DRIVE_FIXED = 3
                if ctypes.windll.kernel32.GetDriveTypeW(root) == 3:
                    roots.append(root)
    except Exception:
        roots = ["C:\\", "D:\\"]
    return roots or ["C:\\", "D:\\"]


def _find_adb_from_running_ldplayer() -> Optional[str]:
    """
    Lớp 1: Dò thư mục cài đặt LDPlayer từ tiến trình đang chạy (dnplayer.exe, dnmultiplayer.exe...)
    bằng Win32 Toolhelp32 + QueryFullProcessImageNameW (không spawn subprocess, chạy <5ms).
    """
    if os.name != "nt":
        return None
    try:
        TH32CS_SNAPPROCESS = 0x00000002
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", _wintypes.DWORD),
                ("cntUsage", _wintypes.DWORD),
                ("th32ProcessID", _wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", _wintypes.DWORD),
                ("cntThreads", _wintypes.DWORD),
                ("th32ParentProcessID", _wintypes.DWORD),
                ("pcPriClassBase", _wintypes.LONG),
                ("dwFlags", _wintypes.DWORD),
                ("szExeFile", _wintypes.WCHAR * 260),
            ]

        kernel32 = ctypes.windll.kernel32
        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snap == INVALID_HANDLE_VALUE:
            return None

        # Ưu tiên tiến trình của LDPlayer trước (để lấy đúng adb.exe đi kèm ldconsole.exe)
        priority_names = ("dnplayer.exe", "dnmultiplayer.exe", "ldconsole.exe", "ld.exe", "adb.exe")
        found_by_priority: Dict[str, str] = {}
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                exe_name = (entry.szExeFile or "").lower()
                if exe_name in priority_names and exe_name not in found_by_priority:
                    h_proc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, entry.th32ProcessID)
                    if h_proc:
                        try:
                            buf = ctypes.create_unicode_buffer(1024)
                            size = _wintypes.DWORD(len(buf))
                            if kernel32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(size)):
                                full_path = buf.value
                                candidate = (
                                    full_path
                                    if exe_name == "adb.exe"
                                    else os.path.join(os.path.dirname(full_path), "adb.exe")
                                )
                                if os.path.isfile(candidate):
                                    found_by_priority[exe_name] = candidate
                        finally:
                            kernel32.CloseHandle(h_proc)
                ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snap)

        for name in priority_names:
            if name in found_by_priority:
                return found_by_priority[name]
    except Exception:
        return None
    return None


def _find_adb_from_registry() -> Optional[str]:
    """Lớp 2: Đọc Windows Registry tìm thư mục cài đặt LDPlayer (leidian / XuanZhi / Uninstall)."""
    if os.name != "nt":
        return None
    try:
        import winreg
    except ImportError:
        return None

    candidate_dirs: List[str] = []

    # 2a. Khóa cấu hình trực tiếp của LDPlayer (HKCU/HKLM Software\leidian, XuanZhi)
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for vendor_sub in (r"Software\leidian", r"Software\XuanZhi", r"Software\WOW6432Node\leidian"):
            try:
                with winreg.OpenKey(hive, vendor_sub) as vkey:
                    sub_idx = 0
                    while True:
                        try:
                            sub_name = winreg.EnumKey(vkey, sub_idx)
                            sub_idx += 1
                        except OSError:
                            break
                        try:
                            with winreg.OpenKey(vkey, sub_name) as skey:
                                for val_name in ("InstallDir", "InstallPath", "Path"):
                                    try:
                                        val, _ = winreg.QueryValueEx(skey, val_name)
                                        if isinstance(val, str) and val.strip():
                                            candidate_dirs.append(val.strip().strip('"'))
                                    except OSError:
                                        pass
                        except OSError:
                            pass
            except OSError:
                pass

    # 2b. Khóa Uninstall của Windows
    uninstall_paths = (
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, sub in uninstall_paths:
        try:
            with winreg.OpenKey(hive, sub) as ukey:
                idx = 0
                while True:
                    try:
                        app_key_name = winreg.EnumKey(ukey, idx)
                        idx += 1
                    except OSError:
                        break
                    try:
                        with winreg.OpenKey(ukey, app_key_name) as akey:
                            try:
                                disp, _ = winreg.QueryValueEx(akey, "DisplayName")
                            except OSError:
                                disp = ""
                            if "ldplayer" not in str(disp).lower() and "ldplayer" not in app_key_name.lower():
                                continue
                            for val_name in ("InstallLocation", "DisplayIcon", "UninstallString"):
                                try:
                                    raw_val, _ = winreg.QueryValueEx(akey, val_name)
                                    if isinstance(raw_val, str) and raw_val.strip():
                                        cleaned = raw_val.strip().split(",")[0].strip().strip('"')
                                        if os.path.isdir(cleaned):
                                            candidate_dirs.append(cleaned)
                                        else:
                                            candidate_dirs.append(os.path.dirname(cleaned))
                                except OSError:
                                    pass
                    except OSError:
                        pass
        except OSError:
            pass

    for d in candidate_dirs:
        if not d:
            continue
        candidate = os.path.join(d, "adb.exe")
        if os.path.isfile(candidate):
            return candidate
    return None


def find_adb_executable(extra_roots: Optional[List[str]] = None) -> Optional[str]:
    """
    Tự động dò tìm file adb.exe thông minh 4 lớp (Portable đa máy):
    1. Tiến trình LDPlayer đang chạy (dnplayer.exe / dnmultiplayer.exe...) — chuẩn 100% bất kể thư mục cài.
    2. Windows Registry (leidian / XuanZhi / Uninstall).
    3. Quét tất cả ổ đĩa cố định (C:\\..Z:\\) với các thư mục LDPlayer phổ biến.
    4. Thư mục cục bộ cạnh app (extra_roots) và biến môi trường PATH.
    """
    # Lớp 1: Từ tiến trình LDPlayer đang chạy
    from_proc = _find_adb_from_running_ldplayer()
    if from_proc and os.path.isfile(from_proc):
        return from_proc

    # Lớp 2: Từ Windows Registry
    from_reg = _find_adb_from_registry()
    if from_reg and os.path.isfile(from_reg):
        return from_reg

    # Lớp 3: Quét toàn bộ ổ đĩa cố định
    drives = _iter_fixed_drive_roots()
    rel_dirs = (
        os.path.join("LDPlayer", "LDPlayer14"),
        os.path.join("LDPlayer", "LDPlayer9"),
        os.path.join("LDPlayer", "LDPlayer4.0"),
        os.path.join("LDPlayer", "LDPlayer4"),
        "LDPlayer",
        os.path.join("Program Files", "LDPlayer", "LDPlayer14"),
        os.path.join("Program Files", "LDPlayer", "LDPlayer9"),
        os.path.join("Program Files (x86)", "LDPlayer", "LDPlayer14"),
        os.path.join("Program Files (x86)", "LDPlayer", "LDPlayer9"),
    )
    for drive in drives:
        for rel in rel_dirs:
            candidate = os.path.join(drive, rel, "adb.exe")
            if os.path.isfile(candidate):
                return candidate

    parent_rel_dirs = (
        "LDPlayer",
        os.path.join("Program Files", "LDPlayer"),
        os.path.join("Program Files (x86)", "LDPlayer"),
        os.path.join("Games", "LDPlayer"),
        os.path.join("Emulator", "LDPlayer"),
    )
    for drive in drives:
        for parent_rel in parent_rel_dirs:
            root_dir = os.path.join(drive, parent_rel)
            if os.path.isdir(root_dir):
                try:
                    for entry in os.listdir(root_dir):
                        candidate = os.path.join(root_dir, entry, "adb.exe")
                        if os.path.isfile(candidate):
                            return candidate
                except OSError:
                    pass

    # Lớp 4: Thư mục cục bộ cạnh app (extra_roots) hoặc PATH
    if extra_roots:
        for root in extra_roots:
            if not root:
                continue
            for sub in ("", "adb", "platform-tools"):
                candidate = os.path.join(root, sub, "adb.exe") if sub else os.path.join(root, "adb.exe")
                if os.path.isfile(candidate):
                    return candidate

    return shutil.which("adb")


def escape_adb_text(raw: str) -> str:
    """Escape chuỗi trước khi truyền cho `adb shell input text`."""
    out = []
    for ch in raw:
        if ch == "\\":
            out.append(r"\\")
        else:
            out.append(_ADB_TEXT_ESCAPE.get(ch, ch))
    return "".join(out)


def parse_ldplayer_index(serial: str) -> Optional[int]:
    """
    Suy ra chỉ số tab LDPlayer (0, 1, 2...) từ ADB serial:
    - emulator-5554 -> 0, emulator-5556 -> 1, emulator-5558 -> 2 ...
    - 127.0.0.1:5555 -> 0, 127.0.0.1:5557 -> 1, 127.0.0.1:5559 -> 2 ...
    """
    s = (serial or "").strip()
    if s.startswith("emulator-"):
        try:
            port = int(s.split("-", 1)[1])
            if port >= 5554 and (port - 5554) % 2 == 0:
                return (port - 5554) // 2
        except ValueError:
            return None
    elif ":" in s:
        try:
            port = int(s.rsplit(":", 1)[1])
            if port >= 5555 and (port - 5555) % 2 == 1:
                return (port - 5555) // 2
        except ValueError:
            return None
    return None


class _PersistentShellSession:
    """
    Phiên `adb -s <serial> shell` giữ mở liên tục (Persistent Shell) trên Windows.
    Tránh phải spawn tiến trình `adb.exe` mới cho từng lệnh tap/swipe/motionevent/keyevent,
    giảm độ trễ thao tác từ ~250ms xuống ~15-35ms và giảm tải CPU khi chạy đa tab.
    Dùng reader thread + Queue để hỗ trợ timeout an toàn 100% trên Windows.
    """

    def __init__(self, adb_path: str, serial: str) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._line_queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._closed = False

    def _start_locked(self) -> None:
        self._close_locked()
        self._closed = False
        self._line_queue = queue.Queue()
        self._proc = subprocess.Popen(
            [self.adb_path, "-s", self.serial, "shell"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=CREATE_NO_WINDOW,
        )
        proc = self._proc
        q = self._line_queue

        def _reader() -> None:
            try:
                assert proc.stdout is not None
                for raw in iter(proc.stdout.readline, b""):
                    q.put(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
            except Exception:
                pass
            finally:
                q.put(None)

        self._reader_thread = threading.Thread(target=_reader, daemon=True)
        self._reader_thread.start()

    def _is_alive_locked(self) -> bool:
        return (
            not self._closed
            and self._proc is not None
            and self._proc.poll() is None
            and self._proc.stdin is not None
        )

    def _close_locked(self) -> None:
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def exec_cmd(self, cmd_line: str, timeout: float = 6.0) -> Tuple[int, str]:
        with self._lock:
            if not self._is_alive_locked():
                self._start_locked()
            proc = self._proc
            if proc is None or proc.stdin is None:
                raise RuntimeError("Persistent ADB shell chưa sẵn sàng")

            # Xả sạch dòng tồn đọng (nếu có) trước khi gửi lệnh mới
            while True:
                try:
                    item = self._line_queue.get_nowait()
                    if item is None:
                        self._start_locked()
                        proc = self._proc
                        break
                except queue.Empty:
                    break

            marker = f"__LDC_DONE_{uuid.uuid4().hex[:10]}__"
            payload = f"{cmd_line}\necho {marker}:$?\n".encode("utf-8")
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
            except Exception as exc:
                self._close_locked()
                raise RuntimeError(f"Persistent shell write failed: {exc}") from exc

            out_lines: List[str] = []
            deadline = time.monotonic() + max(1.0, float(timeout))
            prefix = f"{marker}:"
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._close_locked()
                    raise TimeoutError(f"Persistent ADB shell timeout sau {timeout:.1f}s")
                try:
                    line = self._line_queue.get(timeout=min(0.25, rem))
                except queue.Empty:
                    continue
                if line is None:
                    self._close_locked()
                    raise RuntimeError("Persistent ADB shell đã bị ngắt kết nối (EOF)")
                if prefix in line:
                    idx = line.rfind(prefix)
                    before = line[:idx].strip()
                    if before:
                        out_lines.append(before)
                    rc_str = line[idx + len(prefix):].strip().split()[0] if line[idx + len(prefix):].strip() else "0"
                    try:
                        rc = int(rc_str)
                    except ValueError:
                        rc = 0
                    return rc, "\n".join(out_lines)
                out_lines.append(line)


class _WGCWindowStream:
    """
    Luồng chụp nền Windows Graphics Capture (WGC — công nghệ của OBS Studio) cho 1 tab LDPlayer:
    - Đọc thẳng texture D3D11 của cửa sổ `top_hwnd` với `draw_border=False, cursor_capture=False`
      (~2-4ms/frame, ZERO GPU stall, chạy nền 100% kể cả khi bị cửa sổ khác che khuất!).
    - Tự cắt chính xác vùng nội dung game (`bind_hwnd` TheRender) theo offset thực tế & resize về (target_w, target_h).
    - `get_latest()` trả về frame mới nhất từ RAM trong <0.5ms (hoặc None nếu tab bị minimize / frame cũ).
    """

    def __init__(self, top_hwnd: int, bind_hwnd: int, target_w: int, target_h: int) -> None:
        self.top_hwnd = int(top_hwnd)
        self.bind_hwnd = int(bind_hwnd)
        self.target_w = max(200, int(target_w))
        self.target_h = max(120, int(target_h))
        self._lock = threading.Lock()
        self._latest_bgr = None
        self._latest_ts: float = 0.0
        self._closed = False
        self._ctrl = None
        self._start()

    def _compute_crop_rect(self, frame_w: int, frame_h: int) -> Optional[Tuple[int, int, int, int]]:
        """Tính offset (dx, dy, cw, ch) của vùng client `bind_hwnd` bên trong ảnh WGC của `top_hwnd`."""
        try:
            user32 = ctypes.windll.user32
            user32.GetWindowRect.argtypes = [_wintypes.HWND, ctypes.POINTER(_wintypes.RECT)]
            user32.GetWindowRect.restype = _wintypes.BOOL
            user32.GetClientRect.argtypes = [_wintypes.HWND, ctypes.POINTER(_wintypes.RECT)]
            user32.GetClientRect.restype = _wintypes.BOOL
            user32.ClientToScreen.argtypes = [_wintypes.HWND, ctypes.POINTER(_wintypes.POINT)]
            user32.ClientToScreen.restype = _wintypes.BOOL

            top_rc = _wintypes.RECT()
            bind_cli = _wintypes.RECT()
            pt = _wintypes.POINT(0, 0)
            if not user32.GetWindowRect(self.top_hwnd, ctypes.byref(top_rc)):
                return None
            if not user32.GetClientRect(self.bind_hwnd, ctypes.byref(bind_cli)):
                return None
            if not user32.ClientToScreen(self.bind_hwnd, ctypes.byref(pt)):
                return None

            cw = int(bind_cli.right - bind_cli.left)
            ch = int(bind_cli.bottom - bind_cli.top)
            dx = int(pt.x - top_rc.left)
            dy = int(pt.y - top_rc.top)
            # Đề phòng Windows DPI/drop-shadow làm lệch nhẹ tọa độ top_rc so với buffer WGC
            win_w = int(top_rc.right - top_rc.left)
            win_h = int(top_rc.bottom - top_rc.top)
            if win_w > frame_w:
                dx -= (win_w - frame_w) // 2
            if win_h > frame_h and dy > (win_h - frame_h):
                dy -= (win_h - frame_h) // 2

            dx = max(0, min(frame_w - 1, dx))
            dy = max(0, min(frame_h - 1, dy))
            cw = min(cw, frame_w - dx)
            ch = min(ch, frame_h - dy)
            if cw < 200 or ch < 120:
                return None
            return dx, dy, cw, ch
        except Exception:
            return None

    def _start(self) -> None:
        import cv2
        import numpy as np
        from windows_capture import WindowsCapture

        cap = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=33,  # ~30 FPS, siêu nhẹ GPU
            window_hwnd=self.top_hwnd,
        )

        @cap.event
        def on_frame_arrived(frame, control):
            if self._closed:
                try:
                    control.stop()
                except Exception:
                    pass
                return
            try:
                buf = frame.frame_buffer
                if buf is None or buf.ndim != 3 or buf.shape[2] < 3:
                    return
                fh, fw = int(buf.shape[0]), int(buf.shape[1])
                crop = self._compute_crop_rect(fw, fh)
                if crop is None:
                    return
                dx, dy, cw, ch = crop
                bgr = np.ascontiguousarray(buf[dy : dy + ch, dx : dx + cw, :3])
                if (cw, ch) != (self.target_w, self.target_h):
                    bgr = cv2.resize(bgr, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA)
                if float(np.mean(bgr)) < 2.0:
                    return
                with self._lock:
                    self._latest_bgr = bgr
                    self._latest_ts = time.monotonic()
            except Exception:
                pass

        @cap.event
        def on_closed():
            self._closed = True

        self._ctrl = cap.start_free_threaded()

    def is_alive(self) -> bool:
        return (not self._closed) and (self._ctrl is not None)

    def get_latest(self, max_age_sec: float = 1.5):
        if self._closed:
            return None
        with self._lock:
            if self._latest_bgr is None:
                return None
            if (time.monotonic() - self._latest_ts) > max_age_sec:
                return None
            return self._latest_bgr.copy()

    def stop(self) -> None:
        self._closed = True
        ctrl = self._ctrl
        self._ctrl = None
        if ctrl is not None:
            try:
                ctrl.stop()
            except Exception:
                pass
        with self._lock:
            self._latest_bgr = None


class ADBClient:
    prefer_fast_capture: bool = True
    use_wgc_capture: bool = True
    use_win32_touch: bool = True

    def __init__(self, adb_path: str, use_persistent_shell: bool = True):
        self.adb_path = adb_path
        self.use_persistent_shell = bool(use_persistent_shell)
        self._shell_pool: Dict[str, _PersistentShellSession] = {}
        self._shell_pool_lock = threading.Lock()
        self._hwnd_cache: Dict[str, Tuple[int, int, int, int]] = {}
        self._hwnd_cache_ts: float = 0.0
        self._hwnd_cache_lock = threading.Lock()
        self._wgc_streams: Dict[str, _WGCWindowStream] = {}
        self._wgc_failed_until: Dict[str, float] = {}
        self._wgc_lock = threading.Lock()
        self._win_touch_active: Dict[str, int] = {}
        self._win_touch_lock = threading.Lock()

    def close_shells(self, serial: Optional[str] = None) -> None:
        """Đóng sạch phiên persistent shell & luồng chụp WGC (1 tab hoặc toàn bộ) để giải phóng tài nguyên."""
        with self._shell_pool_lock:
            if serial is not None:
                sess = self._shell_pool.pop(serial, None)
                sessions = [sess] if sess is not None else []
            else:
                sessions = list(self._shell_pool.values())
                self._shell_pool.clear()
        with self._hwnd_cache_lock:
            if serial is not None:
                self._hwnd_cache.pop(serial, None)
            else:
                self._hwnd_cache.clear()
        with self._wgc_lock:
            if serial is not None:
                st = self._wgc_streams.pop(serial, None)
                streams = [st] if st is not None else []
                self._wgc_failed_until.pop(serial, None)
            else:
                streams = list(self._wgc_streams.values())
                self._wgc_streams.clear()
                self._wgc_failed_until.clear()
        with self._win_touch_lock:
            if serial is not None:
                self._win_touch_active.pop(serial, None)
            else:
                self._win_touch_active.clear()
        for st in streams:
            try:
                st.stop()
            except Exception:
                pass
        for sess in sessions:
            try:
                sess.close()
            except Exception:
                pass

    def _get_shell_session(self, serial: str) -> _PersistentShellSession:
        with self._shell_pool_lock:
            sess = self._shell_pool.get(serial)
            if sess is None:
                sess = _PersistentShellSession(self.adb_path, serial)
                self._shell_pool[serial] = sess
            return sess

    def _can_use_persistent_shell(self, serial: Optional[str]) -> bool:
        return (
            self.use_persistent_shell
            and bool(serial)
            and type(self)._run is ADBClient._run
            and bool(self.adb_path)
            and os.path.isfile(self.adb_path)
        )

    def _shell_fast(
        self,
        serial: str,
        shell_cmd: str,
        fallback_args: List[str],
        timeout: float = 6.0,
    ) -> Tuple[int, str]:
        """Thực thi lệnh Android shell qua Persistent Shell; tự fallback về `_run` nếu gặp sự cố."""
        if self._can_use_persistent_shell(serial):
            try:
                return self._get_shell_session(serial).exec_cmd(shell_cmd, timeout=timeout)
            except Exception:
                self.close_shells(serial)
        res = self._run(["shell", *fallback_args], serial=serial, timeout=timeout)
        out = (res.stderr or res.stdout or "").strip()
        return res.returncode, out

    def _run(
        self,
        args: List[str],
        serial: Optional[str] = None,
        timeout: float = 12.0,
        binary: bool = False,
    ) -> subprocess.CompletedProcess:
        if not self.adb_path or not os.path.isfile(self.adb_path):
            raise FileNotFoundError(f"Không tìm thấy adb.exe tại: {self.adb_path!r}")

        cmd = [self.adb_path]
        if serial:
            cmd.extend(["-s", serial])
        cmd.extend(args)

        return subprocess.run(
            cmd,
            capture_output=True,
            text=not binary,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )

    def list_devices(self) -> List[AdbDevice]:
        """Liệt kê tất cả các tab LDPlayer / thiết bị Android đang bật ADB."""
        res = self._run(["devices"], timeout=8.0)
        devices: List[AdbDevice] = []
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line or line.startswith("List of devices") or line.startswith("*"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                devices.append(AdbDevice(serial=parts[0], state=parts[1]))
        return devices

    def _find_ldconsole(self) -> Optional[str]:
        if not self.adb_path:
            return None
        base_dir = os.path.dirname(os.path.abspath(self.adb_path))
        for exe_name in ("ldconsole.exe", "dnconsole.exe"):
            cand = os.path.join(base_dir, exe_name)
            if os.path.isfile(cand):
                return cand
        return None

    def is_device_boot_completed(self, serial: str) -> bool:
        """Kiểm tra tab LDPlayer đã khởi động xong Android và sẵn sàng nhận lệnh ADB hay chưa."""
        try:
            res = self._run(["shell", "getprop", "sys.boot_completed"], serial=serial, timeout=4.0)
            return res.returncode == 0 and (res.stdout or "").strip() == "1"
        except Exception:
            return False

    def _is_ldplayer_instance_running(self, ldconsole: str, idx: int) -> Optional[bool]:
        """Kiểm tra trạng thái thực của tab LDPlayer qua `ldconsole.exe isrunning --index <idx>`."""
        try:
            res = subprocess.run(
                [ldconsole, "isrunning", "--index", str(idx)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8.0,
                creationflags=CREATE_NO_WINDOW,
            )
            out = (res.stdout or "").strip().lower()
            if "running" in out:
                return True
            if "stop" in out:
                return False
        except Exception:
            pass
        return None

    def restart_ldplayer_instance(
        self,
        serial: str,
        wait_boot_sec: float = 110.0,
        stop_event=None,
    ) -> bool:
        """
        Tắt hẳn rồi khởi động lại ĐÚNG 1 tab LDPlayer một cách TUẦN TỰ AN TOÀN (`_LD_REBOOT_LOCK`):
        1. Xếp hàng chờ khóa toàn cục để không bao giờ có 2 tab quit/launch đụng nhau trên LdVBoxSVC.
        2. Gửi `ldconsole quit` và CHỜ XÁC THỰC `isrunning == stop` (tối đa 28s, không ngủ mù 6s!).
        3. Nghỉ thêm 5.0s sau khi đã stop hẳn để VirtualBox trả sạch RAM & nhả hoàn toàn khóa ổ ảo (.vmdk),
           trị dứt điểm lỗi 'Ổ ảo không hợp lệ (InvalidMedium)' và treo 'system loading'.
        4. Gửi `ldconsole launch` và đợi Android `sys.boot_completed = 1` + ổn định 5.0s.
        """
        ldconsole = self._find_ldconsole()
        idx = parse_ldplayer_index(serial)
        if not ldconsole or idx is None:
            return False

        def _sleep_interruptible(sec: float) -> bool:
            end_t = time.monotonic() + sec
            while time.monotonic() < end_t:
                if stop_event is not None and stop_event.is_set():
                    return False
                time.sleep(min(0.25, max(0.05, end_t - time.monotonic())))
            return True

        # Xếp hàng chờ khóa tuần tự toàn cục (có kiểm tra stop_event để vẫn dừng được tức thì!)
        acquired = False
        while not acquired:
            if stop_event is not None and stop_event.is_set():
                return False
            acquired = _LD_REBOOT_LOCK.acquire(timeout=0.35)

        try:
            if stop_event is not None and stop_event.is_set():
                return False

            # Đóng sạch persistent shell của tab này trước khi tắt giả lập
            self.close_shells(serial)

            try:
                subprocess.run(
                    [ldconsole, "quit", "--index", str(idx)],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    creationflags=CREATE_NO_WINDOW,
                )
            except Exception:
                return False

            # Chờ xác thực VirtualBox Headless Frontend của tab này ĐÃ STOP HẲN (tối đa 28s)
            stop_deadline = time.monotonic() + 28.0
            sent_retry_quit = False
            stopped_confirmed = False
            while time.monotonic() < stop_deadline:
                if not _sleep_interruptible(1.2):
                    return False
                running = self._is_ldplayer_instance_running(ldconsole, idx)
                if running is False:
                    stopped_confirmed = True
                    break
                if running is None:
                    # Nếu bản ldconsole không hỗ trợ isrunning -> đợi an toàn tối thiểu 12s
                    if (stop_deadline - time.monotonic()) <= 16.0:
                        stopped_confirmed = True
                        break
                elif not sent_retry_quit and (stop_deadline - time.monotonic()) <= 14.0:
                    # Sau 14s vẫn chưa tắt -> gửi lại quit 1 lần nữa
                    sent_retry_quit = True
                    try:
                        subprocess.run(
                            [ldconsole, "quit", "--index", str(idx)],
                            capture_output=True,
                            text=True,
                            timeout=15.0,
                            creationflags=CREATE_NO_WINDOW,
                        )
                    except Exception:
                        pass

            if not stopped_confirmed:
                return False

            # Nghỉ thêm 5.0s SAU KHI đã stop hẳn để Windows thu hồi RAM & VirtualBox nhả 100% khóa ổ ảo (.vmdk)
            if not _sleep_interruptible(5.0):
                return False

            try:
                subprocess.run(
                    [ldconsole, "launch", "--index", str(idx)],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    creationflags=CREATE_NO_WINDOW,
                )
            except Exception:
                return False

            deadline = time.monotonic() + max(35.0, float(wait_boot_sec))
            while time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    return False
                if self.is_device_boot_completed(serial):
                    if not _sleep_interruptible(5.0):
                        return False
                    return True
                if not _sleep_interruptible(2.0):
                    return False
            return False
        finally:
            _LD_REBOOT_LOCK.release()

    def list_ldplayer_instances(self) -> Dict[int, str]:
        """
        Đọc danh sách tên thật các tab từ ldconsole.exe list2 (cùng thư mục với adb.exe).
        Trả về dict {tab_index: title}, VD: {0: '(LT FISHING)', 1: '(2FISHING)'}.
        """
        ldconsole = self._find_ldconsole()
        if not ldconsole:
            return {}

        try:
            res = subprocess.run(
                [ldconsole, "list2"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                creationflags=CREATE_NO_WINDOW,
            )
            if res.returncode != 0 or not res.stdout:
                return {}
            mapping: Dict[int, str] = {}
            for line in res.stdout.splitlines():
                line = line.strip()
                if not line or "," not in line:
                    continue
                parts = line.split(",")
                try:
                    idx = int(parts[0].strip())
                except ValueError:
                    continue
                # Định dạng list2: index,title,top_hwnd,bind_hwnd,in_android,pid,vbox_pid,w,h,dpi
                title = ",".join(parts[1:-8]).strip() if len(parts) >= 10 else parts[1].strip()
                if title:
                    mapping[idx] = title
            return mapping
        except Exception:
            return {}

    def resolve_device_name(
        self,
        serial: str,
        fallback_idx: int = 0,
        instance_map: Optional[Dict[int, str]] = None,
    ) -> str:
        """Trả về tên hiển thị rõ ràng theo đúng tên tab trong LDMultiPlayer."""
        ld_idx = parse_ldplayer_index(serial)
        imap = instance_map if instance_map is not None else self.list_ldplayer_instances()
        if ld_idx is not None:
            title = imap.get(ld_idx, "").strip()
            if title:
                return f"{title} • Tab {ld_idx}"
            return f"LDPlayer-{ld_idx}"
        return f"LDPlayer-{fallback_idx}"

    def sort_ldplayer_windows(self) -> bool:
        """Tự động sắp xếp gọn các cửa sổ LDPlayer trên màn hình bằng `ldconsole.exe sortwnd`."""
        ldconsole = self._find_ldconsole()
        if not ldconsole:
            return False
        try:
            res = subprocess.run(
                [ldconsole, "sortwnd"],
                capture_output=True,
                text=True,
                timeout=8.0,
                creationflags=CREATE_NO_WINDOW,
            )
            return res.returncode == 0
        except Exception:
            return False

    def reconnect_device(self, serial: str) -> bool:
        """Thử nối lại kết nối ADB cho 1 serial (đặc biệt hữu ích khi tab bị `offline`)."""
        self.close_shells(serial)
        try:
            if ":" in (serial or ""):
                self._run(["disconnect", serial], timeout=4.0)
                res = self._run(["connect", serial], timeout=6.0)
                return res.returncode == 0 and "connected" in (res.stdout or "").lower()
            res = self._run(["reconnect"], serial=serial, timeout=6.0)
            return res.returncode == 0
        except Exception:
            return False

    def connect(self, address: str) -> str:
        res = self._run(["connect", address], timeout=5.0)
        return (res.stdout or res.stderr).strip()

    def get_screen_size(self, serial: str) -> Optional[Tuple[int, int]]:
        """Lấy độ phân giải thực bên trong Android (width, height)."""
        res = self._run(["shell", "wm", "size"], serial=serial, timeout=5.0)
        lines = [ln.strip() for ln in res.stdout.splitlines() if "size:" in ln]
        if not lines:
            return None
        size_part = lines[-1].split(":")[-1].strip()
        if "x" in size_part:
            w_str, h_str = size_part.split("x", 1)
            return int(w_str), int(h_str)
        return None

    def screencap_png(self, serial: str) -> bytes:
        """Chụp màn hình nền trả về trực tiếp bytes PNG trong RAM (không tạo file tạm)."""
        res = self._run(
            ["exec-out", "screencap", "-p"],
            serial=serial,
            timeout=10.0,
            binary=True,
        )
        if res.returncode != 0 or not res.stdout:
            err = res.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"Chụp màn hình thất bại: {err or 'Không có dữ liệu'}")

        data = res.stdout
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            fixed = data.replace(b"\r\n", b"\n")
            if fixed.startswith(b"\x89PNG\r\n\x1a\n"):
                return fixed
            raise RuntimeError("Dữ liệu ảnh trả về không đúng định dạng PNG.")
        return data

    def _refresh_ldplayer_hwnd_cache(self, force: bool = False) -> None:
        """Ánh xạ `emulator-XXXX` -> `(top_hwnd, bind_hwnd, width, height)` từ `ldconsole list2` (cache 15s)."""
        if os.name != "nt":
            return
        now = time.monotonic()
        with self._hwnd_cache_lock:
            if not force and self._hwnd_cache and (now - self._hwnd_cache_ts) < 15.0:
                return
        ldconsole = self._find_ldconsole()
        if not ldconsole:
            return
        try:
            res = subprocess.run(
                [ldconsole, "list2"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=3.0,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if res.returncode != 0 or not res.stdout:
                return
            mapping: Dict[str, Tuple[int, int, int, int]] = {}
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 5:
                    continue
                try:
                    idx = int(parts[0])
                    top_hwnd = int(parts[2])
                    bind_hwnd = int(parts[3])
                    running = parts[4] == "1"
                    tw = int(parts[7]) if len(parts) > 7 and parts[7].isdigit() else 960
                    th = int(parts[8]) if len(parts) > 8 and parts[8].isdigit() else 540
                except ValueError:
                    continue
                if running and top_hwnd > 0 and bind_hwnd > 0:
                    serial_key = f"emulator-{5554 + idx * 2}"
                    mapping[serial_key] = (top_hwnd, bind_hwnd, max(200, tw), max(200, th))
            with self._hwnd_cache_lock:
                self._hwnd_cache = mapping
                self._hwnd_cache_ts = time.monotonic()
        except Exception:
            pass

    def _capture_ldplayer_window_bgr(self, serial: str):
        """
        Chụp thẳng khung hình nền của cửa sổ LDPlayer `RenderWindow` (`bind_hwnd`) bằng
        Win32 `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)` thuần `ctypes`:
        - Tốc độ ~20-30ms/frame (nhanh gấp ~18-20 lần `adb exec-out screencap` 500ms!).
        - Chạy nền 100% kể cả khi cửa sổ LDPlayer bị cửa sổ khác che khuất (chỉ tự fallback
          sang ADB nếu tab đang bị thu nhỏ minimize xuống taskbar).
        - Giải phóng sạch toàn bộ GDI handles trong `finally` (ZERO leak 24/7).
        """
        if os.name != "nt" or type(self)._run is not ADBClient._run:
            return None
        if parse_ldplayer_index(serial) is None:
            return None

        self._refresh_ldplayer_hwnd_cache(force=False)
        with self._hwnd_cache_lock:
            entry = self._hwnd_cache.get(serial)
        if entry is None:
            self._refresh_ldplayer_hwnd_cache(force=True)
            with self._hwnd_cache_lock:
                entry = self._hwnd_cache.get(serial)
        if entry is None:
            return None

        top_hwnd, bind_hwnd, target_w, target_h = entry
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        # Khai báo kiểu 64-bit an toàn cho Win32 handles (tránh cắt 32-bit trên Windows x64)
        user32.IsWindow.argtypes = [_wintypes.HWND]
        user32.IsWindow.restype = _wintypes.BOOL
        user32.IsWindowVisible.argtypes = [_wintypes.HWND]
        user32.IsWindowVisible.restype = _wintypes.BOOL
        user32.IsIconic.argtypes = [_wintypes.HWND]
        user32.IsIconic.restype = _wintypes.BOOL
        user32.GetClientRect.argtypes = [_wintypes.HWND, ctypes.POINTER(_wintypes.RECT)]
        user32.GetClientRect.restype = _wintypes.BOOL
        user32.GetWindowDC.argtypes = [_wintypes.HWND]
        user32.GetWindowDC.restype = _wintypes.HDC
        user32.ReleaseDC.argtypes = [_wintypes.HWND, _wintypes.HDC]
        user32.ReleaseDC.restype = ctypes.c_int
        user32.PrintWindow.argtypes = [_wintypes.HWND, _wintypes.HDC, _wintypes.UINT]
        user32.PrintWindow.restype = _wintypes.BOOL

        gdi32.CreateCompatibleDC.argtypes = [_wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = _wintypes.HDC
        gdi32.CreateCompatibleBitmap.argtypes = [_wintypes.HDC, ctypes.c_int, ctypes.c_int]
        gdi32.CreateCompatibleBitmap.restype = _wintypes.HBITMAP
        gdi32.SelectObject.argtypes = [_wintypes.HDC, _wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = _wintypes.HGDIOBJ
        gdi32.DeleteObject.argtypes = [_wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = _wintypes.BOOL
        gdi32.DeleteDC.argtypes = [_wintypes.HDC]
        gdi32.DeleteDC.restype = _wintypes.BOOL
        gdi32.GetDIBits.argtypes = [
            _wintypes.HDC,
            _wintypes.HBITMAP,
            _wintypes.UINT,
            _wintypes.UINT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            _wintypes.UINT,
        ]
        gdi32.GetDIBits.restype = ctypes.c_int

        if not user32.IsWindow(bind_hwnd):
            # Tab có thể vừa reboot -> làm mới cache HWND một lần
            self._refresh_ldplayer_hwnd_cache(force=True)
            with self._hwnd_cache_lock:
                entry = self._hwnd_cache.get(serial)
            if entry is None:
                return None
            top_hwnd, bind_hwnd, target_w, target_h = entry
            if not user32.IsWindow(bind_hwnd):
                return None

        if user32.IsIconic(top_hwnd) or not user32.IsWindowVisible(top_hwnd):
            return None

        rect = _wintypes.RECT()
        if not user32.GetClientRect(bind_hwnd, ctypes.byref(rect)):
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w < 200 or h < 120:
            return None

        import cv2
        import numpy as np

        class _BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", _wintypes.DWORD),
                ("biWidth", _wintypes.LONG),
                ("biHeight", _wintypes.LONG),
                ("biPlanes", _wintypes.WORD),
                ("biBitCount", _wintypes.WORD),
                ("biCompression", _wintypes.DWORD),
                ("biSizeImage", _wintypes.DWORD),
                ("biXPelsPerMeter", _wintypes.LONG),
                ("biYPelsPerMeter", _wintypes.LONG),
                ("biClrUsed", _wintypes.DWORD),
                ("biClrImportant", _wintypes.DWORD),
            ]

        hwnd_dc = None
        mem_dc = None
        hbmp = None
        old_obj = None
        try:
            hwnd_dc = user32.GetWindowDC(bind_hwnd)
            if not hwnd_dc:
                return None
            mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
            if not mem_dc:
                return None
            hbmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
            if not hbmp:
                return None
            old_obj = gdi32.SelectObject(mem_dc, hbmp)
            # PW_CLIENTONLY (1) | PW_RENDERFULLCONTENT (2) = 3
            ok = user32.PrintWindow(bind_hwnd, mem_dc, 3)
            if not ok:
                return None

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h  # top-down DIB (không bị lật ngược dọc)
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf = np.empty((h, w, 4), dtype=np.uint8)
            lines = gdi32.GetDIBits(
                mem_dc,
                hbmp,
                0,
                h,
                buf.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(bmi),
                0,
            )
            if lines != h:
                return None
            bgr = buf[:, :, :3].copy()
            # Nếu cửa sổ bị đen hoàn toàn (GPU chưa vẽ / đang chuyển cảnh minimize) -> fallback ADB
            if float(np.mean(bgr)) < 2.0:
                return None
            if (w, h) != (target_w, target_h):
                bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return bgr
        except Exception:
            return None
        finally:
            if mem_dc and old_obj:
                try:
                    gdi32.SelectObject(mem_dc, old_obj)
                except Exception:
                    pass
            if hbmp:
                try:
                    gdi32.DeleteObject(hbmp)
                except Exception:
                    pass
            if mem_dc:
                try:
                    gdi32.DeleteDC(mem_dc)
                except Exception:
                    pass
            if hwnd_dc:
                try:
                    user32.ReleaseDC(bind_hwnd, hwnd_dc)
                except Exception:
                    pass

    def _adb_socket_exec_screencap(self, serial: str) -> bytes:
        """Gọi trực tiếp `exec:screencap` qua ADB Server TCP 127.0.0.1:5037 (không spawn `adb.exe`)."""
        def _send(sock: socket.socket, payload: str) -> None:
            b = payload.encode("utf-8")
            sock.sendall(f"{len(b):04x}".encode("ascii") + b)
            status = sock.recv(4)
            if status != b"OKAY":
                raise RuntimeError(f"ADB socket status {status!r}")

        with socket.create_connection(("127.0.0.1", 5037), timeout=4.0) as sock:
            sock.settimeout(5.0)
            _send(sock, f"host:transport:{serial}")
            _send(sock, "exec:screencap")
            chunks: List[bytes] = []
            while True:
                buf = sock.recv(262144)
                if not buf:
                    break
                chunks.append(buf)
            return b"".join(chunks)

    def _capture_ldplayer_wgc_bgr(self, serial: str):
        """
        Tầng 0 siêu tốc (~0.5ms đọc RAM từ luồng Windows Graphics Capture D3D11 ~30 FPS,
        ZERO GPU stall, chạy nền kể cả khi bị cửa sổ khác che khuất).
        Trả về None (tự fallback xuống PrintWindow/ADB) nếu tab đang minimize hoặc WGC chưa sẵn sàng.
        """
        if not self.use_wgc_capture or os.name != "nt" or type(self)._run is not ADBClient._run:
            return None
        if parse_ldplayer_index(serial) is None:
            return None

        now = time.monotonic()
        with self._wgc_lock:
            if now < self._wgc_failed_until.get(serial, 0.0):
                return None

        self._refresh_ldplayer_hwnd_cache(force=False)
        with self._hwnd_cache_lock:
            entry = self._hwnd_cache.get(serial)
        if entry is None:
            return None
        top_hwnd, bind_hwnd, target_w, target_h = entry

        try:
            user32 = ctypes.windll.user32
            user32.IsWindow.argtypes = [_wintypes.HWND]
            user32.IsWindow.restype = _wintypes.BOOL
            user32.IsWindowVisible.argtypes = [_wintypes.HWND]
            user32.IsWindowVisible.restype = _wintypes.BOOL
            user32.IsIconic.argtypes = [_wintypes.HWND]
            user32.IsIconic.restype = _wintypes.BOOL
            if (not user32.IsWindow(top_hwnd)) or (not user32.IsWindow(bind_hwnd)):
                return None
            if user32.IsIconic(top_hwnd) or (not user32.IsWindowVisible(top_hwnd)):
                return None
        except Exception:
            return None

        with self._wgc_lock:
            stream = self._wgc_streams.get(serial)
            if stream is not None and (
                (not stream.is_alive())
                or stream.top_hwnd != top_hwnd
                or stream.bind_hwnd != bind_hwnd
            ):
                try:
                    stream.stop()
                except Exception:
                    pass
                stream = None
                self._wgc_streams.pop(serial, None)

            if stream is None:
                try:
                    stream = _WGCWindowStream(top_hwnd, bind_hwnd, target_w, target_h)
                    self._wgc_streams[serial] = stream
                except Exception:
                    self._wgc_failed_until[serial] = time.monotonic() + 30.0
                    return None

        # Lần khởi tạo đầu tiên chờ tối đa 80ms cho frame WGC đầu tiên rơi xuống RAM
        bgr = stream.get_latest(max_age_sec=1.5)
        if bgr is not None:
            return bgr
        deadline = time.monotonic() + 0.08
        while time.monotonic() < deadline:
            time.sleep(0.015)
            bgr = stream.get_latest(max_age_sec=1.5)
            if bgr is not None:
                return bgr
        return None

    def screencap_bgr_fast(self, serial: str):
        """
        Chụp màn hình tốc độ cao Real-Time theo 5 tầng tự động fallback:
        1. Windows Graphics Capture (WGC D3D11, ~0.5ms đọc RAM, ZERO GPU stall, chạy nền!).
        2. Win32 PrintWindow trực tiếp cửa sổ `RenderWindow` LDPlayer (~25ms, chạy nền!).
        3. ADB TCP socket `exec:screencap` (không spawn `adb.exe`, dùng khi tab đang minimize).
        4. Subprocess `adb exec-out screencap` (RAW RGBA, không nén PNG).
        5. Fallback `screencap -p` (PNG chuẩn).
        """
        import cv2
        import numpy as np

        # Tầng 1: Windows Graphics Capture D3D11 (~0.5ms, ZERO stutter!)
        wgc_bgr = self._capture_ldplayer_wgc_bgr(serial)
        if wgc_bgr is not None:
            return wgc_bgr

        # Tầng 2: Chụp nền Win32 PrintWindow (~25ms/frame)
        win_bgr = self._capture_ldplayer_window_bgr(serial)
        if win_bgr is not None:
            return win_bgr

        def _decode_raw_rgba(raw: bytes):
            if raw and len(raw) > 64:
                w, h = struct.unpack_from("<II", raw, 0)
                if 200 <= w <= 4096 and 200 <= h <= 4096:
                    expected = int(w) * int(h) * 4
                    for hdr_len in (16, 12):
                        if len(raw) == expected + hdr_len:
                            arr = np.frombuffer(raw, dtype=np.uint8, offset=hdr_len).reshape((h, w, 4))
                            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                    if len(raw) >= expected + 16:
                        arr = np.frombuffer(raw, dtype=np.uint8, offset=len(raw) - expected).reshape((h, w, 4))
                        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            return None

        # Tầng 2: ADB Server TCP socket trực tiếp (tránh chi phí CreateProcess `adb.exe`)
        if type(self)._run is ADBClient._run and serial:
            try:
                img = _decode_raw_rgba(self._adb_socket_exec_screencap(serial))
                if img is not None:
                    return img
            except Exception:
                pass

        # Tầng 3: Subprocess `exec-out screencap`
        try:
            res = self._run(
                ["exec-out", "screencap"],
                serial=serial,
                timeout=8.0,
                binary=True,
            )
            raw = res.stdout if res.returncode == 0 else b""
            img = _decode_raw_rgba(raw)
            if img is not None:
                return img
        except Exception:
            pass

        # Tầng 4: Fallback PNG
        png = self.screencap_png(serial)
        arr = np.frombuffer(png, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Không thể giải mã khung hình screencap")
        return img

    def _resolve_win32_touch_target(self, serial: str, x: int, y: int) -> Optional[Tuple[int, int]]:
        """
        Ánh xạ tọa độ game `(x, y)` sang `(bind_hwnd, lparam)` cho Win32 `PostMessageW`
        vào cửa sổ con `RenderWindow` (TheRender) của LDPlayer:
        - Độ trễ < 0.1ms (LDPlayer pipe thẳng xuống kernel `/dev/input/event4`, ZERO tải ADB/Android!).
        - Tự co giãn tọa độ theo kích thước cửa sổ thực tế nếu người dùng kéo to/nhỏ cửa sổ LDPlayer.
        - Trả về None (tự fallback sang Persistent ADB Shell) nếu tab minimize hoặc đang chạy unit test mock.
        """
        if not self.use_win32_touch or os.name != "nt" or type(self)._run is not ADBClient._run:
            return None
        if parse_ldplayer_index(serial) is None:
            return None
        self._refresh_ldplayer_hwnd_cache(force=False)
        with self._hwnd_cache_lock:
            entry = self._hwnd_cache.get(serial)
        if entry is None:
            return None
        top_hwnd, bind_hwnd, target_w, target_h = entry
        try:
            user32 = ctypes.windll.user32
            user32.IsWindow.argtypes = [_wintypes.HWND]
            user32.IsWindow.restype = _wintypes.BOOL
            user32.IsWindowVisible.argtypes = [_wintypes.HWND]
            user32.IsWindowVisible.restype = _wintypes.BOOL
            user32.IsIconic.argtypes = [_wintypes.HWND]
            user32.IsIconic.restype = _wintypes.BOOL
            user32.GetClientRect.argtypes = [_wintypes.HWND, ctypes.POINTER(_wintypes.RECT)]
            user32.GetClientRect.restype = _wintypes.BOOL
            if (not user32.IsWindow(bind_hwnd)) or (not user32.IsWindowVisible(top_hwnd)) or user32.IsIconic(top_hwnd):
                return None
            rc = _wintypes.RECT()
            if not user32.GetClientRect(bind_hwnd, ctypes.byref(rc)):
                return None
            cw = int(rc.right - rc.left)
            ch = int(rc.bottom - rc.top)
            if cw < 200 or ch < 120:
                return None
            px = max(0, min(cw - 1, int(round(int(x) * float(cw) / float(max(1, target_w))))))
            py = max(0, min(ch - 1, int(round(int(y) * float(ch) / float(max(1, target_h))))))
            lparam = ((py & 0xFFFF) << 16) | (px & 0xFFFF)
            return int(bind_hwnd), int(lparam)
        except Exception:
            return None

    @staticmethod
    def _post_win32_mouse(hwnd: int, msg: int, wparam: int, lparam: int) -> bool:
        try:
            user32 = ctypes.windll.user32
            user32.PostMessageW.argtypes = [_wintypes.HWND, _wintypes.UINT, _wintypes.WPARAM, _wintypes.LPARAM]
            user32.PostMessageW.restype = _wintypes.BOOL
            return bool(user32.PostMessageW(hwnd, msg, wparam, lparam))
        except Exception:
            return False

    def tap(self, serial: str, x: int, y: int) -> None:
        """
        Gửi lệnh chạm nền vào tọa độ (x, y):
        - Tầng 1 (< 0.1ms): Win32 `PostMessageW(WM_LBUTTONDOWN/UP)` vào `RenderWindow` LDPlayer
          (chạy nền 100% không chiếm chuột thật, ZERO tải lên ADB/Android!).
        - Tầng 2 (~38ms fallback khi tab minimize): Persistent ADB Shell `input tap x y`.
        """
        ix, iy = int(x), int(y)
        tgt = self._resolve_win32_touch_target(serial, ix, iy)
        if tgt is not None:
            bind_hwnd, lparam = tgt
            if self._post_win32_mouse(bind_hwnd, 0x0201, 1, lparam):  # WM_LBUTTONDOWN (MK_LBUTTON=1)
                time.sleep(0.018)
                if self._post_win32_mouse(bind_hwnd, 0x0202, 0, lparam):  # WM_LBUTTONUP
                    return

        rc, out = self._shell_fast(
            serial,
            f"input tap {ix} {iy}",
            ["input", "tap", str(ix), str(iy)],
            timeout=6.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi lệnh tap")

    def swipe(
        self,
        serial: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> None:
        """Gửi lệnh vuốt/giữ nền từ (x1, y1) đến (x2, y2) trong duration_ms (qua Persistent ADB Shell)."""
        ix1, iy1, ix2, iy2, dur = int(x1), int(y1), int(x2), int(y2), int(duration_ms)
        timeout_sec = max(8.0, dur / 1000.0 + 4.0)
        rc, out = self._shell_fast(
            serial,
            f"input swipe {ix1} {iy1} {ix2} {iy2} {dur}",
            ["input", "swipe", str(ix1), str(iy1), str(ix2), str(iy2), str(dur)],
            timeout=timeout_sec,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi lệnh swipe")

    def hold_joystick(
        self,
        serial: str,
        center_x: int,
        center_y: int,
        dx: int,
        dy: int,
        duration_ms: int = 2500,
    ) -> None:
        """
        Giả lập giữ Joystick ảo chạy nền bằng lệnh swipe kéo dài.
        VD: dy = -120 là kéo thẳng lên phía trước để nhân vật chạy thẳng vào cửa nhà.
        """
        self.swipe(
            serial=serial,
            x1=center_x,
            y1=center_y,
            x2=center_x + dx,
            y2=center_y + dy,
            duration_ms=duration_ms,
        )

    def touch_down(self, serial: str, x: int, y: int) -> None:
        """Nhấn giữ ngón tay ảo xuống tọa độ (x, y) — ưu tiên Win32 PostMessageW (<0.1ms), fallback ADB motionevent."""
        ix, iy = int(x), int(y)
        tgt = self._resolve_win32_touch_target(serial, ix, iy)
        if tgt is not None:
            bind_hwnd, lparam = tgt
            if self._post_win32_mouse(bind_hwnd, 0x0201, 1, lparam):  # WM_LBUTTONDOWN
                with self._win_touch_lock:
                    self._win_touch_active[serial] = bind_hwnd
                return
        rc, out = self._shell_fast(
            serial,
            f"input touchscreen motionevent DOWN {ix} {iy}",
            ["input", "touchscreen", "motionevent", "DOWN", str(ix), str(iy)],
            timeout=5.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi motionevent DOWN")

    def touch_move(self, serial: str, x: int, y: int) -> None:
        """Di chuyển / giữ ngón tay ảo tại tọa độ (x, y) — xoay Joystick siêu mịn <0.1ms qua PostMessageW."""
        ix, iy = int(x), int(y)
        with self._win_touch_lock:
            active_hwnd = self._win_touch_active.get(serial)
        if active_hwnd is not None:
            tgt = self._resolve_win32_touch_target(serial, ix, iy)
            if tgt is not None and tgt[0] == active_hwnd:
                if self._post_win32_mouse(active_hwnd, 0x0200, 1, tgt[1]):  # WM_MOUSEMOVE (MK_LBUTTON=1)
                    return
        rc, out = self._shell_fast(
            serial,
            f"input touchscreen motionevent MOVE {ix} {iy}",
            ["input", "touchscreen", "motionevent", "MOVE", str(ix), str(iy)],
            timeout=5.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi motionevent MOVE")

    def touch_up(self, serial: str, x: int, y: int) -> None:
        """Nhả ngón tay ảo tại tọa độ (x, y) — khớp đúng kênh với touch_down để không bao giờ kẹt Joystick."""
        ix, iy = int(x), int(y)
        with self._win_touch_lock:
            active_hwnd = self._win_touch_active.pop(serial, None)
        if active_hwnd is not None:
            tgt = self._resolve_win32_touch_target(serial, ix, iy)
            lparam = tgt[1] if tgt is not None else (((iy & 0xFFFF) << 16) | (ix & 0xFFFF))
            if self._post_win32_mouse(active_hwnd, 0x0202, 0, lparam):  # WM_LBUTTONUP
                return
        rc, out = self._shell_fast(
            serial,
            f"input touchscreen motionevent UP {ix} {iy}",
            ["input", "touchscreen", "motionevent", "UP", str(ix), str(iy)],
            timeout=5.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi motionevent UP")

    def keyevent(self, serial: str, keycode: str) -> None:
        """Gửi sự kiện phím Android (VD: KEYCODE_BACK, KEYCODE_HOME, KEYCODE_ENTER)."""
        kc = str(keycode)
        rc, out = self._shell_fast(
            serial,
            f"input keyevent {kc}",
            ["input", "keyevent", kc],
            timeout=6.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi lệnh keyevent")

    def input_text(self, serial: str, text: str) -> None:
        """Nhập chuỗi văn bản vào ô đang focus trong Android mà không chiếm bàn phím PC."""
        escaped = escape_adb_text(text)
        rc, out = self._shell_fast(
            serial,
            f"input text {escaped}",
            ["input", "text", escaped],
            timeout=8.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi lệnh input text")

    def clear_text_field(self, serial: str, max_chars: int = 32) -> None:
        """Xóa sạch nội dung ô nhập liệu đang focus (di chuyển về cuối + xóa lùi)."""
        self.keyevent(serial, "KEYCODE_MOVE_END")
        del_codes = ["67"] * max(1, min(max_chars, 60))
        rc, out = self._shell_fast(
            serial,
            "input keyevent " + " ".join(del_codes),
            ["input", "keyevent", *del_codes],
            timeout=8.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi xóa ô nhập liệu")

    def get_foreground_package(self, serial: str) -> str:
        """Lấy tên package ứng dụng đang hiển thị trên cùng (VD: com.vng.playtogether hoặc com.ldmnq.launcher3)."""
        try:
            res = self._run(
                ["shell", "dumpsys", "activity", "activities"],
                serial=serial,
                timeout=5.0,
            )
            if res.returncode != 0 or not res.stdout:
                return ""
            for line in res.stdout.splitlines():
                if "topResumedActivity=" in line or "mResumedActivity:" in line:
                    m = re.search(r"\s([a-zA-Z0-9._]+)/", line)
                    if m:
                        return m.group(1).strip()
            return ""
        except Exception:
            return ""

    def force_stop_app(self, serial: str, package_name: str = "com.vng.playtogether") -> None:
        """Tắt hẳn tiến trình ứng dụng game bằng `am force-stop` (dùng khi game bị treo > 3 phút)."""
        res = self._run(
            ["shell", "am", "force-stop", package_name],
            serial=serial,
            timeout=6.0,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"Không thể tắt hẳn ứng dụng {package_name}")

    def clear_app_data(self, serial: str, package_name: str = "com.vng.playtogether") -> None:
        """Xóa toàn bộ dữ liệu game (`pm clear`) -> game như cài mới, phải tải lại tài nguyên."""
        res = self._run(
            ["shell", "pm", "clear", package_name],
            serial=serial,
            timeout=30.0,
        )
        out = f"{res.stdout or ''} {res.stderr or ''}"
        if res.returncode != 0 or "Success" not in out:
            raise RuntimeError(out.strip() or f"Không thể xóa dữ liệu {package_name}")

    def launch_app(self, serial: str, package_name: str = "com.vng.playtogether") -> None:
        """
        Tự động mở lại ứng dụng game trong nền bằng `am start` (không cần `monkey` hay cắt ảnh icon).
        1. Tra Main Activity bằng `cmd package resolve-activity --brief <pkg>`
        2. Chạy `am start -n <pkg>/<activity>`
        """
        component = ""
        try:
            r_act = self._run(
                ["shell", "cmd", "package", "resolve-activity", "--brief", package_name],
                serial=serial,
                timeout=6.0,
            )
            if r_act.returncode == 0 and r_act.stdout:
                lines = [ln.strip() for ln in r_act.stdout.splitlines() if "/" in ln]
                if lines:
                    component = lines[-1]
        except Exception:
            component = ""

        if component:
            res = self._run(["shell", "am", "start", "-n", component], serial=serial, timeout=8.0)
            if res.returncode == 0:
                return

        # Fallback: gọi intent LAUNCHER trực tiếp qua am start
        res2 = self._run(
            [
                "shell",
                "am",
                "start",
                "-a",
                "android.intent.action.MAIN",
                "-c",
                "android.intent.category.LAUNCHER",
                "-p",
                package_name,
            ],
            serial=serial,
            timeout=8.0,
        )
        if res2.returncode == 0:
            return

        # Fallback cuối (các bản Android cũ có monkey)
        res3 = self._run(
            ["shell", "monkey", "-p", package_name, "-c", "android.intent.category.LAUNCHER", "1"],
            serial=serial,
            timeout=8.0,
        )
        if res3.returncode != 0:
            err = (res2.stderr or res3.stderr or res2.stdout or "").strip()
            raise RuntimeError(err or f"Không thể mở ứng dụng {package_name}")
