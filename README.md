# LDPlayer Background Controller (Obsidian Command • ADB • OpenCV • FSM)

Ứng dụng điều khiển tab game trên **LDPlayer** chạy nền qua **ADB + OpenCV + Finite State Machine (FSM 8 trạng thái)** mà **không chiếm chuột / bàn phím PC**, sử dụng giao diện Dark Mode **Obsidian Command** từ Google Stitch.

## 1. Chuẩn bị trên LDPlayer (chỉ làm 1 lần)
1. Mở tab LDPlayer cần điều khiển → vào **Cài đặt (bánh răng)**:
   - Tab **Hiển thị**: khóa độ phân giải chuẩn **`960×540` (DPI `160`)** đồng nhất cho mọi tab.
   - Tab **Khác** → **Gỡ lỗi ADB (ADB debugging)** → chọn **Mở kết nối cục bộ**.
2. Bấm **Lưu cài đặt** và **Khởi động lại** tab LDPlayer.

## 2. Khởi chạy ứng dụng
- **Cách nhanh nhất (App Desktop riêng, không cần mở Chrome):** Nhấp đúp trực tiếp vào file **`LDController.exe`** ngay trong thư mục dự án (đóng dấu `X` cửa sổ là tự dừng toàn bộ luồng ADB).
- **Hoặc chạy từ mã nguồn Python (cũng mở cửa sổ Desktop native):**
  ```powershell
  python C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller\web_server.py
  ```
  *(Thêm `--browser` nếu muốn mở trên trình duyệt web)*.
- **Đóng gói lại `.exe` sau khi sửa code:**
  ```powershell
  python C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller\build_exe.py
  ```
Trình duyệt sẽ tự mở giao diện **Obsidian Command** tại `http://127.0.0.1:8765`:
- **Quản lý đa tab LDPlayer:** Chạy song song độc lập nhiều tab theo `serial`, mỗi tab có công tắc BẬT/TẮT A, B, C, D và tiến độ riêng.
- **Chức năng A (FSM 8 trạng thái):** Đọc `data/accounts.csv` (hỗ trợ Import đè từ giao diện, ẩn hoàn toàn mật khẩu), hiển thị trực tiếp **State hiện tại** + **Acc `i/N`**, dừng tức thì qua `threading.Event`, xuất báo cáo `data/results.csv`.
- **Công cụ Cắt 16 ảnh mẫu (Template Cropper):** Chuyển sang chế độ **Cắt mẫu**, kéo chọn vùng trực tiếp trên ảnh Preview nền để lưu thẳng vào `templates/<key>.png`.
- **Portable (sẵn sàng đóng gói PyInstaller `.exe`):** Toàn bộ đường dẫn `data/` và `templates/` tính tương đối theo `APP_ROOT`.

## 3. Chạy kiểm thử tự động (Unit Test)
```powershell
python -m unittest discover -s tests -v
```

## 4. Quy trình Git, Đóng gói & Dev trên máy khác

### A. Quy ước nhánh Git (dùng chung 1 repo Private)
Không cần tách 2 repository. Toàn bộ mã nguồn dùng chung repo `NVCToan/ldplayer-controller` và tách theo nhánh:
- **`main`**: Source chính (bản ổn định / production). Bản build `LDController.exe` nên đính kèm ở **GitHub Releases**, không commit vào Git.
- **`develop`**: Source phát triển / thử nghiệm tính năng mới. Tạo nhánh từ `main`:
  ```powershell
  git checkout -b develop
  git push -u origin develop
  ```

### B. Đóng gói mang đi (nhẹ gọn, tránh mang theo 12GB rác/venv)
- **Gói 1 — Chỉ để CHẠY trên máy khác (~100MB):**
  - Copy `LDController.exe`, `models/mining_rock.onnx` và các file cần thiết trong `data/` (`accounts*.csv`, `config.json`, `tab_checkpoints.json`, `mining_robot_map.json`).
  - Bỏ `data/debug_snapshots/`, `*.png`, `*.log`.
- **Gói 2 — Để DEV tiếp trên máy khác (<50MB, đồng bộ qua Git):**
  - Git chỉ lưu source code (`*.py`, `workflows/`, `web_ui/`, `templates/`, `tests/`, `tools/`, `models/mining_rock.onnx`, `.agents/`, tài liệu).
  - **Không commit** `.venv/`, `.venv_train/`, `mining_dataset/`, `runs/`, `*.pt`, `*.exe`, và toàn bộ `data/` (tránh phình repo và giữ bí mật tài khoản theo nguyên tắc *Secret Hygiene*).
  - Nếu máy mới cần train lại model YOLO, nén riêng `mining_dataset/images` và `mining_dataset/labels` (bỏ `yolo_split*`, `runs/`) để chép qua Google Drive / USB.

### C. Dựng lại môi trường Dev trên máy mới
1. Clone mã nguồn và chuyển nhánh:
   ```powershell
   git clone https://github.com/NVCToan/ldplayer-controller.git
   cd ldplayer-controller
   git checkout develop
   ```
2. Tạo môi trường ảo Python mới và cài thư viện:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install opencv-python numpy pillow pywebview onnxruntime pyinstaller
   ```
   *(Chỉ cài thêm `ultralytics` + PyTorch trong `.venv_train` riêng nếu máy mới có GPU và cần train lại model).*
3. Khôi phục dữ liệu chạy thật (chép riêng qua USB / kho lưu trữ bảo mật):
   - Tạo thư mục `data/` và copy `accounts*.csv`, `config.json`, `mining_robot_map.json` vào (có thể tham khảo định dạng từ `accounts.sample.csv`).
4. Build lại `LDController.exe` khi cần:
   ```powershell
   python build_exe.py
   ```

