"""
Script đóng gói LDController thành ứng dụng Desktop độc lập (.exe) bằng PyInstaller + pywebview,
và tùy chọn gom gói Portable hoàn chỉnh (.zip) để mang sang máy khác chạy ngay.

Cách chạy:
    python build_exe.py
    python build_exe.py --release
    python build_exe.py --release --include-fishing-models

Kết quả:
    - dist/LDController.exe & LDController.exe (tại thư mục gốc)
    - Khi dùng --release: tạo thêm release/LDController_Portable/ và release/LDController_Portable.zip
      (chỉ gồm LDController.exe + templates/ + accounts.sample.csv + hướng dẫn chạy,
       tuyệt đối KHÔNG kèm data/config.json hay tài khoản cá nhân).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))

PORTABLE_README = """LDController Portable — Hướng dẫn chạy trên máy mới
====================================================

1. Yêu cầu môi trường trên máy Windows 10/11 (64-bit):
   - Đã cài LDPlayer (khuyến nghị LDPlayer 9 hoặc LDPlayer 14, màn hình 960x540 DPI 160).
   - Bật ADB debugging (Local connection) trong cài đặt từng tab LDPlayer.
   - Đã có Microsoft Edge WebView2 Runtime (Win 11 có sẵn) và VC++ Redistributable 2015-2022 (x64).

2. Cách chạy:
   - Giải nén toàn bộ thư mục này vào một vị trí cố định (tránh chạy trực tiếp bên trong file .zip).
   - Mở ít nhất 1 tab LDPlayer (hoặc để LDPlayer đã cài sẵn), sau đó nhấp đúp LDController.exe.
   - App sẽ tự động dò tìm adb.exe 4 lớp (tiến trình LDPlayer đang chạy -> Registry -> quét toàn bộ ổ đĩa -> PATH).
   - Nếu cần chỉ định thủ công, dán đường dẫn thư mục cài LDPlayer hoặc file adb.exe vào ô ADB Path trên giao diện.

3. Cấu trúc thư mục:
   - LDController.exe          : Ứng dụng chính (đã nhúng sẵn UI, DirectML GPU, WGC, Đọc RAM Read-Only, model Đập đá & Fallback).
   - templates/                : Bộ ảnh mẫu OpenCV bắt buộc đi kèm cạnh file .exe.
   - data/fishing_offsets.json : Cấu hình pattern & offset RAM cho Chức năng C (Câu cá không cần dấu '!').
   - models/fishing/           : (Tùy chọn) Các model ONNX lọc bóng cá theo bản đồ.
   - data/                     : Tự động lưu config, CSV tài khoản, ảnh cá hiếm (`data/captures/`) và nhật ký trên máy này.
"""


def package_portable_release(exe_path: str, include_fishing_models: bool = False) -> str:
    """Gom bản Portable sạch vào release/LDController_Portable/ và nén thành .zip."""
    release_root = os.path.join(ROOT, "release")
    stage_dir = os.path.join(release_root, "LDController_Portable")
    zip_name = (
        "LDController_Portable_Full.zip"
        if include_fishing_models
        else "LDController_Portable.zip"
    )
    zip_path = os.path.join(release_root, zip_name)

    if os.path.isdir(stage_dir):
        shutil.rmtree(stage_dir)
    os.makedirs(stage_dir, exist_ok=True)

    # 1. File .exe chính
    shutil.copy2(exe_path, os.path.join(stage_dir, "LDController.exe"))

    # 2. Bộ ảnh mẫu OpenCV bắt buộc (templates/)
    tpl_src = os.path.join(ROOT, "templates")
    if os.path.isdir(tpl_src):
        shutil.copytree(tpl_src, os.path.join(stage_dir, "templates"))

    # 2.5. File cấu hình offset RAM cho Câu cá (data/fishing_offsets.json)
    offsets_src = os.path.join(ROOT, "data", "fishing_offsets.json")
    if os.path.isfile(offsets_src):
        os.makedirs(os.path.join(stage_dir, "data"), exist_ok=True)
        shutil.copy2(offsets_src, os.path.join(stage_dir, "data", "fishing_offsets.json"))

    # 3. Model lọc bóng cá (tùy chọn — khá nặng ~368 MB)
    if include_fishing_models:
        fish_src = os.path.join(ROOT, "models", "fishing")
        if os.path.isdir(fish_src):
            shutil.copytree(fish_src, os.path.join(stage_dir, "models", "fishing"))

    # 4. File CSV mẫu + hướng dẫn chạy
    sample_csv = os.path.join(ROOT, "accounts.sample.csv")
    if os.path.isfile(sample_csv):
        shutil.copy2(sample_csv, os.path.join(stage_dir, "accounts.sample.csv"))

    with open(os.path.join(stage_dir, "README_PORTABLE.txt"), "w", encoding="utf-8") as f:
        f.write(PORTABLE_README)

    # 5. Nén .zip (ZIP_DEFLATED)
    if os.path.isfile(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, _, filenames in os.walk(stage_dir):
            for fname in filenames:
                abs_file = os.path.join(dirpath, fname)
                rel_path = os.path.relpath(abs_file, release_root)
                zf.write(abs_file, rel_path)

    zip_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"DA DONG GOI BAN PORTABLE: {zip_path} ({zip_mb:.1f} MB)")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Đóng gói LDController.exe và bản Portable Release.")
    parser.add_argument(
        "--release",
        action="store_true",
        help="Tự động gom bản Portable sạch vào release/LDController_Portable.zip sau khi build.",
    )
    parser.add_argument(
        "--include-fishing-models",
        action="store_true",
        help="Kèm thêm models/fishing/*.onnx (~368 MB) vào gói Portable Release.",
    )
    parser.add_argument(
        "--pack-only",
        action="store_true",
        help="Bỏ qua bước PyInstaller, chỉ gom release từ LDController.exe hiện có.",
    )
    args = parser.parse_args()

    os.chdir(ROOT)
    root_exe = os.path.join(ROOT, "LDController.exe")
    dist_exe = os.path.join(ROOT, "dist", "LDController.exe")

    if not args.pack_only:
        ui_file = os.path.join(ROOT, "web_ui", "index.html")
        if not os.path.isfile(ui_file):
            raise FileNotFoundError(f"Không tìm thấy {ui_file}")

        extra_data = []
        for model_name in ("mining_rock.onnx", "fishing_bite.onnx"):
            model_file = os.path.join(ROOT, "models", model_name)
            if os.path.isfile(model_file):
                extra_data.extend(["--add-data", f"{model_file};models"])

        # Tự động đóng gói GPU DirectML (onnxruntime) và WGC (windows_capture) nếu môi trường đã cài
        extra_pkgs = []
        try:
            import importlib.util

            if importlib.util.find_spec("onnxruntime") is not None:
                extra_pkgs.extend(["--collect-all", "onnxruntime", "--hidden-import", "onnxruntime"])
            if importlib.util.find_spec("windows_capture") is not None:
                extra_pkgs.extend(["--collect-all", "windows_capture", "--hidden-import", "windows_capture"])
        except Exception:
            pass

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
            *extra_pkgs,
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
            "workflows.fishing_flow",
            "--hidden-import",
            "workflows.runtime_guard",
            "--hidden-import",
            "adb_client",
            "--hidden-import",
            "fishing_memory",
            "--hidden-import",
            "blackbox",
            "--hidden-import",
            "disk_cleaner",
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

        if os.path.isfile(dist_exe):
            size_mb = os.path.getsize(dist_exe) / (1024 * 1024)
            try:
                shutil.copy2(dist_exe, root_exe)
                print(f"THANH CONG! Da tao: {root_exe} ({size_mb:.1f} MB)")
            except PermissionError:
                print(f"DA BUILD MOI TAI: {dist_exe} ({size_mb:.1f} MB)")
                print("LUU Y: LDController.exe o thu muc goc dang mo nen chua ghi de duoc — hay dong app cu roi copy de len.")

    if args.release or args.pack_only:
        exe_source = root_exe if os.path.isfile(root_exe) else dist_exe
        if not os.path.isfile(exe_source):
            raise FileNotFoundError("Không tìm thấy LDController.exe để đóng gói bản Portable.")
        package_portable_release(exe_source, include_fishing_models=args.include_fishing_models)


if __name__ == "__main__":
    main()
