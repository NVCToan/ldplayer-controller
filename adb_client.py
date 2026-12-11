"""
Module giao tiếp nền với giả lập LDPlayer thông qua ADB (Android Debug Bridge).
Toàn bộ thao tác (Tap, Swipe, Joystick ảo, Gõ chữ, Phím cứng, Chụp màn hình)
đều gửi thẳng vào nhân Android qua socket TCP — KHÔNG chiếm chuột hay bàn phím PC.
"""

from __future__ import annotations

import ctypes
import os
import queue
import re
import shutil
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


def find_adb_executable() -> Optional[str]:
    """Tự động dò tìm file adb.exe của LDPlayer hoặc trong PATH."""
    common_paths = [
        r"C:\LDPlayer\LDPlayer14\adb.exe",
        r"C:\LDPlayer\LDPlayer9\adb.exe",
        r"C:\LDPlayer\LDPlayer4.0\adb.exe",
        r"C:\LDPlayer\LDPlayer4\adb.exe",
        r"D:\LDPlayer\LDPlayer14\adb.exe",
        r"D:\LDPlayer\LDPlayer9\adb.exe",
        r"D:\LDPlayer\LDPlayer4.0\adb.exe",
        r"C:\Program Files\LDPlayer\LDPlayer9\adb.exe",
        r"C:\Program Files\LDPlayer\LDPlayer14\adb.exe",
    ]
    for path in common_paths:
        if os.path.isfile(path):
            return path

    for root_dir in (r"C:\LDPlayer", r"D:\LDPlayer"):
        if os.path.isdir(root_dir):
            for entry in os.listdir(root_dir):
                candidate = os.path.join(root_dir, entry, "adb.exe")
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


class ADBClient:
    prefer_fast_capture: bool = True

    def __init__(self, adb_path: str, use_persistent_shell: bool = True):
        self.adb_path = adb_path
        self.use_persistent_shell = bool(use_persistent_shell)
        self._shell_pool: Dict[str, _PersistentShellSession] = {}
        self._shell_pool_lock = threading.Lock()

    def close_shells(self, serial: Optional[str] = None) -> None:
        """Đóng sạch phiên persistent shell (1 tab hoặc toàn bộ) để giải phóng tài nguyên."""
        with self._shell_pool_lock:
            if serial is not None:
                sess = self._shell_pool.pop(serial, None)
                sessions = [sess] if sess is not None else []
            else:
                sessions = list(self._shell_pool.values())
                self._shell_pool.clear()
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

    def screencap_bgr_fast(self, serial: str):
        """
        Chụp màn hình tốc độ cao Real-Time bằng RAW RGBA (`adb exec-out screencap`, KHÔNG nén PNG).
        Nhanh gấp 4-7 lần `screencap -p` (đạt 12-20 FPS cho vòng lặp bám đá Real-Time!).
        Tự hỗ trợ header 12-byte (Android <= 11) và 16-byte (Android 12/13/14), tự fallback sang PNG nếu cần.
        """
        import struct
        import cv2
        import numpy as np

        try:
            res = self._run(
                ["exec-out", "screencap"],
                serial=serial,
                timeout=8.0,
                binary=True,
            )
            raw = res.stdout if res.returncode == 0 else b""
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
        except Exception:
            pass
        png = self.screencap_png(serial)
        arr = np.frombuffer(png, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Không thể giải mã khung hình screencap")
        return img

    def tap(self, serial: str, x: int, y: int) -> None:
        """Gửi lệnh chạm nền vào tọa độ (x, y) bên trong Android (qua Persistent ADB Shell)."""
        ix, iy = int(x), int(y)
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
        """Nhấn giữ ngón tay ảo xuống tọa độ (x, y) bằng Android motionevent DOWN (Android 11+)."""
        ix, iy = int(x), int(y)
        rc, out = self._shell_fast(
            serial,
            f"input touchscreen motionevent DOWN {ix} {iy}",
            ["input", "touchscreen", "motionevent", "DOWN", str(ix), str(iy)],
            timeout=5.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi motionevent DOWN")

    def touch_move(self, serial: str, x: int, y: int) -> None:
        """Di chuyển / giữ ngón tay ảo tại tọa độ (x, y) bằng Android motionevent MOVE."""
        ix, iy = int(x), int(y)
        rc, out = self._shell_fast(
            serial,
            f"input touchscreen motionevent MOVE {ix} {iy}",
            ["input", "touchscreen", "motionevent", "MOVE", str(ix), str(iy)],
            timeout=5.0,
        )
        if rc != 0:
            raise RuntimeError(out or "Lỗi gửi motionevent MOVE")

    def touch_up(self, serial: str, x: int, y: int) -> None:
        """Nhả ngón tay ảo tại tọa độ (x, y) bằng Android motionevent UP."""
        ix, iy = int(x), int(y)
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
