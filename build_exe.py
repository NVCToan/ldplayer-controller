"""
Script đóng gói LDController thành ứng dụng Desktop độc lập (.exe) bằng PyInstaller + pywebview.
Cách chạy:
    python build_exe.py
Kết quả:
    - dist/LDController.exe
    - Copy thêm 1 bản ra thư mục gốc dự án (LDController.exe) để nhấp đúp chạy ngay cùng data/ và templates/.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    os.chdir(ROOT)
    ui_file = os.path.join(ROOT, "web_ui", "index.html")
    if not os.path.isfile(ui_file):
        raise FileNotFoundError(f"Không tìm thấy {ui_file}")

    onnx_model = os.path.join(ROOT, "models", "mining_rock.onnx")
    extra_data = ["--add-data", f"{onnx_model};models"] if os.path.isfile(onnx_model) else []

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        "LDController",
        "--add-data",
        f"{ui_file};web_ui",
        *extra_data,
        "--collect-all",
        "webview",
        "--collect-all",
        "clr_loader",
        "--collect-all",
        "pythonnet",
        "--hidden-import",
        "workflows.harvest_flow",
        "--hidden-import",
        "workflows.checkin_flow",
        "--hidden-import",
        "workflows.mining_flow",
        "--hidden-import",
        "workflows.runtime_guard",
        "--hidden-import",
        "adb_client",
        "--hidden-import",
        "blackbox",
        "--hidden-import",
        "mining_planner",
        "--hidden-import",
        "mining_collector",
        "--hidden-import",
        "pytesseract",
        "--hidden-import",
        "PIL",
        "--hidden-import",
        "vision",
        "web_server.py",
    ]

    print("Dang dong goi LDController.exe (PyInstaller --onefile --windowed)...")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    dist_exe = os.path.join(ROOT, "dist", "LDController.exe")
    root_exe = os.path.join(ROOT, "LDController.exe")
    if os.path.isfile(dist_exe):
        size_mb = os.path.getsize(dist_exe) / (1024 * 1024)
        try:
            shutil.copy2(dist_exe, root_exe)
            print(f"THANH CONG! Da tao: {root_exe} ({size_mb:.1f} MB)")
        except PermissionError:
            print(f"DA BUILD MOI TAI: {dist_exe} ({size_mb:.1f} MB)")
            print("LUU Y: LDController.exe o thu muc goc dang mo nen chua ghi de duoc — hay dong app cu roi copy de len.")


if __name__ == "__main__":
    main()
