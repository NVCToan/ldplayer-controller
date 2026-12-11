"""
LDPlayer Background Controller - Giao diện điều khiển tab game LDPlayer qua ADB.
Tính năng:
- Tự dò adb.exe của LDPlayer và quét danh sách tab đang mở.
- Chụp màn hình nền trực tiếp vào giao diện (không cần active cửa sổ LDPlayer).
- Click lên ảnh xem trước để lấy tọa độ chuẩn hoặc chạm nền ngay lập tức.
- Tạo kịch bản Tap / Phím lặp tự động, lưu/tải file JSON, chạy nền không chiếm chuột PC.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import tkinter as tk
from dataclasses import asdict, dataclass
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional, Tuple

from PIL import Image, ImageTk

from adb_client import ADBClient, AdbDevice, find_adb_executable


# Bảng màu Dark Mode hiện đại
BG_MAIN = "#12151c"
BG_PANEL = "#1b202b"
BG_CARD = "#232a38"
BG_INPUT = "#151922"
FG_TEXT = "#e6edf3"
FG_MUTED = "#8b949e"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS = "#22c55e"
DANGER = "#ef4444"
WARN = "#f59e0b"
BORDER = "#2d3648"


ANDROID_KEYS = {
    "Back (Quay lại)": "KEYCODE_BACK",
    "Home": "KEYCODE_HOME",
    "Enter": "KEYCODE_ENTER",
    "Space": "KEYCODE_SPACE",
    "ESC": "KEYCODE_ESCAPE",
    "Lên (DPAD_UP)": "KEYCODE_DPAD_UP",
    "Xuống (DPAD_DOWN)": "KEYCODE_DPAD_DOWN",
    "Trái (DPAD_LEFT)": "KEYCODE_DPAD_LEFT",
    "Phải (DPAD_RIGHT)": "KEYCODE_DPAD_RIGHT",
}


@dataclass
class ScriptStep:
    action: str  # "tap" | "key"
    x: int = 0
    y: int = 0
    keycode: str = ""
    delay_ms: int = 1000
    note: str = ""

    def summary(self) -> str:
        if self.action == "tap":
            return f"Tap ({self.x}, {self.y})"
        return f"Phím {self.keycode}"


class LDPlayerControllerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("LDPlayer Background Controller (ADB - Không chiếm chuột)")
        self.geometry("1180x740")
        self.minsize(980, 640)
        self.configure(bg=BG_MAIN)

        self.adb_path_var = tk.StringVar(value=find_adb_executable() or "")
        self.device_var = tk.StringVar(value="")
        self.tap_on_click_var = tk.BooleanVar(value=False)
        self.auto_refresh_var = tk.BooleanVar(value=False)
        self.loop_count_var = tk.StringVar(value="0")

        self.x_var = tk.StringVar(value="640")
        self.y_var = tk.StringVar(value="360")
        self.delay_var = tk.StringVar(value="1000")
        self.note_var = tk.StringVar(value="")
        self.key_choice_var = tk.StringVar(value="Back (Quay lại)")

        self.devices: List[AdbDevice] = []
        self.steps: List[ScriptStep] = []

        # Trạng thái ảnh preview & tỷ lệ quy đổi tọa độ
        self._raw_image: Optional[Image.Image] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._img_offset: Tuple[int, int] = (0, 0)
        self._img_display_size: Tuple[int, int] = (1, 1)
        self._capture_busy = False

        # Trạng thái luồng chạy kịch bản
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False

        self._setup_styles()
        self._build_ui()

        # Quét tab LDPlayer ngay khi mở app
        self.after(200, self.refresh_devices)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Giao diện & Style
    # ------------------------------------------------------------------
    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=BG_PANEL, foreground=FG_TEXT, font=("Segoe UI", 9))
        style.configure("Main.TFrame", background=BG_MAIN)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("Card.TFrame", background=BG_CARD)

        style.configure(
            "Title.TLabel",
            background=BG_PANEL,
            foreground=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "Muted.TLabel",
            background=BG_PANEL,
            foreground=FG_MUTED,
            font=("Segoe UI", 9),
        )
        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_CARD,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
            bordercolor=BORDER,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_TEXT)],
        )
        style.configure(
            "Treeview",
            background=BG_INPUT,
            foreground=FG_TEXT,
            fieldbackground=BG_INPUT,
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background=BG_CARD,
            foreground=FG_TEXT,
            borderwidth=0,
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", ACCENT)])

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str,
        command,
        bg: str = BG_CARD,
        fg: str = FG_TEXT,
        active_bg: str = BORDER,
        width: Optional[int] = None,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=fg,
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=5,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if bg in (ACCENT, SUCCESS, DANGER) else "normal"),
        )
        if width:
            btn.configure(width=width)
        return btn

    def _make_entry(
        self, parent: tk.Widget, textvariable: tk.StringVar, width: int = 10
    ) -> tk.Entry:
        return tk.Entry(
            parent,
            textvariable=textvariable,
            width=width,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT,
            font=("Consolas", 10),
        )

    def _build_ui(self) -> None:
        # 1. Thanh Topbar kết nối ADB & Chọn Tab LDPlayer
        top = tk.Frame(self, bg=BG_PANEL, padx=12, pady=10)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(
            top, text="ADB:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT)
        adb_entry = self._make_entry(top, self.adb_path_var, width=34)
        adb_entry.pack(side=tk.LEFT, padx=(6, 4), ipady=3)
        self._make_btn(top, "Chọn...", self.browse_adb).pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(
            top, text="Tab LDPlayer:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT)
        self.device_combo = ttk.Combobox(
            top, textvariable=self.device_var, state="readonly", width=26
        )
        self.device_combo.pack(side=tk.LEFT, padx=(6, 6), ipady=2)

        self._make_btn(
            top, "Quét Tab", self.refresh_devices, bg=ACCENT, active_bg=ACCENT_HOVER
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.status_badge = tk.Label(
            top,
            text="● Chưa kết nối",
            bg=BG_PANEL,
            fg=WARN,
            font=("Segoe UI", 9, "bold"),
        )
        self.status_badge.pack(side=tk.RIGHT)

        # 2. Phần thân chính chia 2 cột (Trái: Preview | Phải: Kịch bản)
        body = tk.Frame(self, bg=BG_MAIN)
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))
        body.columnconfigure(0, weight=12)
        body.columnconfigure(1, weight=10)
        body.rowconfigure(0, weight=1)

        # --- CỘT TRÁI: XEM MÀN HÌNH NỀN & LẤY TỌA ĐỘ ---
        left = tk.Frame(body, bg=BG_PANEL, padx=12, pady=10)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        left_header = tk.Frame(left, bg=BG_PANEL)
        left_header.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            left_header,
            text="Màn hình Tab LDPlayer (Click lên ảnh để lấy tọa độ)",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)

        self.res_label = tk.Label(
            left_header, text="Độ phân giải: --", bg=BG_PANEL, fg=FG_MUTED, font=("Consolas", 9)
        )
        self.res_label.pack(side=tk.RIGHT)

        # Canvas hiển thị ảnh game
        self.canvas = tk.Canvas(
            left,
            bg="#0b0e14",
            highlightthickness=1,
            highlightbackground=BORDER,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self._draw_placeholder()

        # Thanh công cụ dưới Canvas
        preview_ctrl = tk.Frame(left, bg=BG_PANEL)
        preview_ctrl.pack(fill=tk.X, pady=(8, 0))

        self._make_btn(
            preview_ctrl,
            "📷 Chụp màn hình Tab",
            self.capture_screen,
            bg=ACCENT,
            active_bg=ACCENT_HOVER,
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            preview_ctrl,
            text="Chạm nền ngay khi click ảnh",
            variable=self.tap_on_click_var,
            bg=BG_PANEL,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(12, 0))

        tk.Checkbutton(
            preview_ctrl,
            text="Tự chụp mỗi 2s",
            variable=self.auto_refresh_var,
            command=self._toggle_auto_refresh,
            bg=BG_PANEL,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        # --- CỘT PHẢI: TẠO KỊCH BẢN & CHẠY NỀN ---
        right = tk.Frame(body, bg=BG_PANEL, padx=12, pady=10)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right,
            text="Kịch bản thao tác nền (Không chiếm chuột PC)",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        # Card thêm bước Tap
        tap_card = tk.Frame(right, bg=BG_CARD, padx=10, pady=8)
        tap_card.pack(fill=tk.X, pady=(0, 6))

        row1 = tk.Frame(tap_card, bg=BG_CARD)
        row1.pack(fill=tk.X, pady=(0, 6))
        tk.Label(row1, text="X:", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        self._make_entry(row1, self.x_var, width=7).pack(side=tk.LEFT, padx=(4, 10), ipady=2)
        tk.Label(row1, text="Y:", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        self._make_entry(row1, self.y_var, width=7).pack(side=tk.LEFT, padx=(4, 10), ipady=2)
        tk.Label(row1, text="Chờ (ms):", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        self._make_entry(row1, self.delay_var, width=7).pack(side=tk.LEFT, padx=(4, 0), ipady=2)

        row2 = tk.Frame(tap_card, bg=BG_CARD)
        row2.pack(fill=tk.X)
        tk.Label(row2, text="Ghi chú:", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        self._make_entry(row2, self.note_var, width=18).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 8), ipady=2
        )
        self._make_btn(row2, "Test Tap", self.test_single_tap).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(
            row2, "+ Thêm Tap", self.add_tap_step, bg=ACCENT, active_bg=ACCENT_HOVER
        ).pack(side=tk.LEFT)

        # Card thêm phím Android
        key_card = tk.Frame(right, bg=BG_CARD, padx=10, pady=6)
        key_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(key_card, text="Phím Android:", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        ttk.Combobox(
            key_card,
            textvariable=self.key_choice_var,
            values=list(ANDROID_KEYS.keys()),
            state="readonly",
            width=20,
        ).pack(side=tk.LEFT, padx=(6, 8))
        self._make_btn(key_card, "+ Thêm Phím", self.add_key_step).pack(side=tk.LEFT)

        # Bảng danh sách bước
        tree_frame = tk.Frame(right, bg=BG_PANEL)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("idx", "action", "delay", "note")
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("idx", text="#")
        self.tree.heading("action", text="Thao tác")
        self.tree.heading("delay", text="Chờ (ms)")
        self.tree.heading("note", text="Ghi chú")
        self.tree.column("idx", width=34, anchor="center", stretch=False)
        self.tree.column("action", width=155, anchor="w")
        self.tree.column("delay", width=72, anchor="center", stretch=False)
        self.tree.column("note", width=120, anchor="w")

        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Nút quản lý danh sách bước
        list_ctrl = tk.Frame(right, bg=BG_PANEL)
        list_ctrl.pack(fill=tk.X, pady=(6, 8))
        self._make_btn(list_ctrl, "↑ Lên", lambda: self.move_step(-1)).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(list_ctrl, "↓ Xuống", lambda: self.move_step(1)).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(list_ctrl, "Xóa bước", self.delete_step).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(list_ctrl, "Xóa hết", self.clear_steps).pack(side=tk.LEFT)

        self._make_btn(list_ctrl, "Mở JSON", self.load_script).pack(side=tk.RIGHT)
        self._make_btn(list_ctrl, "Lưu JSON", self.save_script).pack(side=tk.RIGHT, padx=(0, 4))

        # Thanh chạy / dừng kịch bản
        run_bar = tk.Frame(right, bg=BG_CARD, padx=10, pady=8)
        run_bar.pack(fill=tk.X)

        tk.Label(run_bar, text="Số vòng (0 = vô hạn):", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        self._make_entry(run_bar, self.loop_count_var, width=5).pack(
            side=tk.LEFT, padx=(6, 12), ipady=2
        )

        self.stop_btn = self._make_btn(
            run_bar, "⏹ Dừng", self.stop_script, bg=DANGER, active_bg="#dc2626"
        )
        self.stop_btn.configure(state=tk.DISABLED)
        self.stop_btn.pack(side=tk.RIGHT)

        self.start_btn = self._make_btn(
            run_bar, "▶ Chạy nền", self.start_script, bg=SUCCESS, active_bg="#16a34a"
        )
        self.start_btn.pack(side=tk.RIGHT, padx=(0, 6))

        # 3. Nhật ký hoạt động (Log)
        log_frame = tk.Frame(self, bg=BG_PANEL, padx=12, pady=8)
        log_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.log_text = tk.Text(
            log_frame,
            height=6,
            bg=BG_INPUT,
            fg=FG_TEXT,
            relief=tk.FLAT,
            font=("Consolas", 9),
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.X)
        self.log("Khởi động xong. Bật 'Gỡ lỗi ADB -> Mở kết nối cục bộ' trong LDPlayer rồi bấm 'Quét Tab'.")

    # ------------------------------------------------------------------
    # Tiện ích Log & ADB
    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")

        def _append() -> None:
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, f"[{ts}] {message}\n")
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)

        self.after(0, _append)

    def _get_client(self) -> ADBClient:
        return ADBClient(self.adb_path_var.get().strip())

    def _get_selected_serial(self) -> Optional[str]:
        selected = self.device_var.get().strip()
        if not selected:
            return None
        return selected.split()[0]

    def browse_adb(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn file adb.exe trong thư mục LDPlayer",
            filetypes=[("ADB Executable", "adb.exe"), ("All Files", "*.*")],
        )
        if path:
            self.adb_path_var.set(path)
            self.log(f"Đã chọn ADB: {path}")
            self.refresh_devices()

    def refresh_devices(self) -> None:
        def _worker() -> None:
            try:
                client = self._get_client()
                devices = client.list_devices()
                online = [d for d in devices if d.state == "device"]
                self.after(0, lambda: self._update_device_list(devices, online))
            except Exception as exc:
                self.log(f"Lỗi quét ADB: {exc}")
                self.after(
                    0,
                    lambda: self.status_badge.configure(text="● Lỗi ADB", fg=DANGER),
                )

        threading.Thread(target=_worker, daemon=True).start()

    def _update_device_list(
        self, devices: List[AdbDevice], online: List[AdbDevice]
    ) -> None:
        self.devices = devices
        labels = [d.label for d in devices]
        self.device_combo["values"] = labels

        if online:
            current = self._get_selected_serial()
            if not current or all(d.serial != current for d in online):
                self.device_var.set(online[0].label)
            self.status_badge.configure(
                text=f"● Đã tìm thấy {len(online)} tab LDPlayer", fg=SUCCESS
            )
            self.log(f"Đã phát hiện tab: {', '.join(d.serial for d in online)}")
            self.capture_screen()
        else:
            self.device_var.set("")
            self.status_badge.configure(text="● Không thấy tab nào", fg=WARN)
            self.log(
                "Chưa thấy tab LDPlayer nào. Hãy mở LDPlayer -> Cài đặt -> Khác -> "
                "Gỡ lỗi ADB -> chọn 'Mở kết nối cục bộ' rồi khởi động lại tab."
            )

    # ------------------------------------------------------------------
    # Xem màn hình nền & Click lấy tọa độ
    # ------------------------------------------------------------------
    def _draw_placeholder(self) -> None:
        self.canvas.delete("all")
        w = max(self.canvas.winfo_width(), 400)
        h = max(self.canvas.winfo_height(), 300)
        self.canvas.create_text(
            w // 2,
            h // 2,
            text="Bấm 'Chụp màn hình Tab' để xem game nền\nvà click trực tiếp vào ảnh để lấy tọa độ (X, Y)",
            fill=FG_MUTED,
            font=("Segoe UI", 10),
            justify=tk.CENTER,
        )

    def capture_screen(self) -> None:
        serial = self._get_selected_serial()
        if not serial:
            self.log("Chưa chọn tab LDPlayer để chụp màn hình.")
            return
        if self._capture_busy:
            return
        self._capture_busy = True

        def _worker() -> None:
            try:
                client = self._get_client()
                png_bytes = client.screencap_png(serial)
                img = Image.open(io.BytesIO(png_bytes))
                img.load()
                self.after(0, lambda: self._set_preview_image(img))
            except Exception as exc:
                self.log(f"Lỗi chụp màn hình ({serial}): {exc}")
            finally:
                self._capture_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def _set_preview_image(self, img: Image.Image) -> None:
        self._raw_image = img
        self.res_label.configure(text=f"Độ phân giải: {img.width}x{img.height}")
        self._render_preview()

    def _on_canvas_resize(self, _event) -> None:
        if self._raw_image is not None:
            self._render_preview()
        else:
            self._draw_placeholder()

    def _render_preview(self) -> None:
        if self._raw_image is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return

        iw, ih = self._raw_image.size
        scale = min((cw - 8) / iw, (ch - 8) / ih)
        dw = max(1, int(iw * scale))
        dh = max(1, int(ih * scale))

        resized = self._raw_image.resize((dw, dh), Image.Resampling.LANCZOS)
        self._photo_image = ImageTk.PhotoImage(resized)

        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self._img_offset = (ox, oy)
        self._img_display_size = (dw, dh)

        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=self._photo_image)

    def _on_canvas_click(self, event) -> None:
        if self._raw_image is None:
            return
        ox, oy = self._img_offset
        dw, dh = self._img_display_size
        rel_x = event.x - ox
        rel_y = event.y - oy
        if not (0 <= rel_x <= dw and 0 <= rel_y <= dh):
            return

        # Quy đổi chính xác về tọa độ gốc bên trong Android
        real_x = int(rel_x * self._raw_image.width / dw)
        real_y = int(rel_y * self._raw_image.height / dh)

        self.x_var.set(str(real_x))
        self.y_var.set(str(real_y))

        # Vẽ dấu tròn đánh dấu vị trí vừa chọn
        self.canvas.delete("marker")
        r = 7
        self.canvas.create_oval(
            event.x - r,
            event.y - r,
            event.x + r,
            event.y + r,
            outline=SUCCESS,
            width=2,
            tags="marker",
        )
        self.canvas.create_text(
            event.x + 12,
            event.y - 10,
            text=f"({real_x}, {real_y})",
            fill=SUCCESS,
            anchor="w",
            font=("Consolas", 9, "bold"),
            tags="marker",
        )
        self.log(f"Đã lấy tọa độ Android: ({real_x}, {real_y})")

        if self.tap_on_click_var.get():
            self._send_tap_async(real_x, real_y, refresh_after=True)

    def _toggle_auto_refresh(self) -> None:
        if self.auto_refresh_var.get():
            self._schedule_auto_refresh()

    def _schedule_auto_refresh(self) -> None:
        if not self.auto_refresh_var.get():
            return
        if self._get_selected_serial():
            self.capture_screen()
        self.after(2000, self._schedule_auto_refresh)

    # ------------------------------------------------------------------
    # Quản lý kịch bản (Steps)
    # ------------------------------------------------------------------
    def _parse_int(self, raw: str, field_name: str, minimum: int = 0) -> Optional[int]:
        try:
            val = int(raw.strip())
            if val < minimum:
                raise ValueError
            return val
        except ValueError:
            messagebox.showwarning("Giá trị không hợp lệ", f"Trường '{field_name}' phải là số nguyên >= {minimum}.")
            return None

    def _refresh_tree(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for idx, step in enumerate(self.steps, start=1):
            self.tree.insert(
                "",
                tk.END,
                iid=str(idx - 1),
                values=(idx, step.summary(), step.delay_ms, step.note),
            )

    def add_tap_step(self) -> None:
        x = self._parse_int(self.x_var.get(), "X", 0)
        y = self._parse_int(self.y_var.get(), "Y", 0)
        delay = self._parse_int(self.delay_var.get(), "Chờ (ms)", 50)
        if x is None or y is None or delay is None:
            return
        step = ScriptStep(
            action="tap",
            x=x,
            y=y,
            delay_ms=delay,
            note=self.note_var.get().strip(),
        )
        self.steps.append(step)
        self._refresh_tree()
        self.log(f"Đã thêm bước: {step.summary()} (chờ {delay}ms)")

    def add_key_step(self) -> None:
        delay = self._parse_int(self.delay_var.get(), "Chờ (ms)", 50)
        if delay is None:
            return
        label = self.key_choice_var.get()
        keycode = ANDROID_KEYS.get(label, "KEYCODE_BACK")
        step = ScriptStep(
            action="key",
            keycode=keycode,
            delay_ms=delay,
            note=self.note_var.get().strip() or label,
        )
        self.steps.append(step)
        self._refresh_tree()
        self.log(f"Đã thêm bước: {step.summary()} (chờ {delay}ms)")

    def test_single_tap(self) -> None:
        x = self._parse_int(self.x_var.get(), "X", 0)
        y = self._parse_int(self.y_var.get(), "Y", 0)
        if x is None or y is None:
            return
        self._send_tap_async(x, y, refresh_after=True)

    def _send_tap_async(self, x: int, y: int, refresh_after: bool = False) -> None:
        serial = self._get_selected_serial()
        if not serial:
            messagebox.showwarning("Chưa chọn Tab", "Hãy bấm 'Quét Tab' và chọn một tab LDPlayer trước.")
            return

        def _worker() -> None:
            try:
                self._get_client().tap(serial, x, y)
                self.log(f"[{serial}] Đã Tap nền tại ({x}, {y})")
                if refresh_after:
                    time.sleep(0.35)
                    self.after(0, self.capture_screen)
            except Exception as exc:
                self.log(f"Lỗi Tap: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    def delete_step(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        self.steps.pop(idx)
        self._refresh_tree()

    def clear_steps(self) -> None:
        if not self.steps:
            return
        self.steps.clear()
        self._refresh_tree()
        self.log("Đã xóa toàn bộ kịch bản.")

    def move_step(self, delta: int) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        new_idx = idx + delta
        if 0 <= new_idx < len(self.steps):
            self.steps[idx], self.steps[new_idx] = self.steps[new_idx], self.steps[idx]
            self._refresh_tree()
            self.tree.selection_set(str(new_idx))

    def save_script(self) -> None:
        if not self.steps:
            messagebox.showinfo("Trống", "Chưa có bước nào để lưu.")
            return
        path = filedialog.asksaveasfilename(
            title="Lưu kịch bản JSON",
            defaultextension=".json",
            filetypes=[("JSON Script", "*.json")],
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(s) for s in self.steps], f, ensure_ascii=False, indent=2)
        self.log(f"Đã lưu kịch bản: {os.path.basename(path)}")

    def load_script(self) -> None:
        path = filedialog.askopenfilename(
            title="Mở kịch bản JSON",
            filetypes=[("JSON Script", "*.json")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.steps = [ScriptStep(**item) for item in data]
            self._refresh_tree()
            self.log(f"Đã tải {len(self.steps)} bước từ {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror("Lỗi đọc file", str(exc))

    # ------------------------------------------------------------------
    # Thực thi kịch bản nền
    # ------------------------------------------------------------------
    def start_script(self) -> None:
        if self._running:
            return
        serial = self._get_selected_serial()
        if not serial:
            messagebox.showwarning("Chưa chọn Tab", "Hãy chọn một tab LDPlayer đang chạy trước.")
            return
        if not self.steps:
            messagebox.showwarning("Kịch bản trống", "Hãy thêm ít nhất 1 bước Tap hoặc Phím trước khi chạy.")
            return
        loops = self._parse_int(self.loop_count_var.get(), "Số vòng lặp", 0)
        if loops is None:
            return

        self._running = True
        self._stop_event.clear()
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)

        steps_snapshot = list(self.steps)
        client = self._get_client()

        def _runner() -> None:
            cycle = 0
            self.log(
                f"▶ Bắt đầu chạy nền trên [{serial}] "
                f"({'lặp vô hạn' if loops == 0 else f'{loops} vòng'})..."
            )
            try:
                while not self._stop_event.is_set():
                    cycle += 1
                    for idx, step in enumerate(steps_snapshot, start=1):
                        if self._stop_event.is_set():
                            break
                        if step.action == "tap":
                            client.tap(serial, step.x, step.y)
                        else:
                            client.keyevent(serial, step.keycode)
                        self.log(
                            f"Vòng {cycle} | Bước {idx}/{len(steps_snapshot)}: "
                            f"{step.summary()} (chờ {step.delay_ms}ms)"
                        )
                        # Đợi nhưng vẫn phản hồi ngay khi bấm Stop
                        if self._stop_event.wait(step.delay_ms / 1000.0):
                            break

                    if loops > 0 and cycle >= loops:
                        break
            except Exception as exc:
                self.log(f"Lỗi khi chạy kịch bản: {exc}")
            finally:
                self._running = False
                self.after(0, self._on_script_finished)

        self._worker_thread = threading.Thread(target=_runner, daemon=True)
        self._worker_thread.start()

    def stop_script(self) -> None:
        if self._running:
            self._stop_event.set()
            self.log("Đang dừng kịch bản...")

    def _on_script_finished(self) -> None:
        self.start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self.log("⏹ Đã dừng kịch bản.")

    def _on_close(self) -> None:
        self._stop_event.set()
        self.auto_refresh_var.set(False)
        self.destroy()


if __name__ == "__main__":
    app = LDPlayerControllerApp()
    app.mainloop()
