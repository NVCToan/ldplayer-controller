# Đặc tả Kỹ thuật (Technical Specification) — LDPlayer Background Controller

> **Mục đích:** Xây dựng ứng dụng điều khiển thao tác nền trên giả lập **LDPlayer** qua **ADB + OpenCV + Finite State Machine (FSM)** để học tập và rèn luyện chuyên sâu kỹ thuật tự động hóa giao diện Android **không chiếm chuột / bàn phím PC**.

---

## 1. Tài nguyên & Nền tảng có sẵn trong thư mục dự án

Thư mục gốc: `C:\Users\ACER\.gemini\antigravity\scratch\ldplayer-controller`

| Thành phần | Đường dẫn | Mô tả |
|---|---|---|
| **Stitch UI gốc (HTML)** | `.stitch/designs/dashboard.html` | Giao diện Dark Mode **Obsidian Command** thiết kế từ Google Stitch (Project ID: `11646936035768326862`, Screen ID: `904bea9e635e463d99311ceb71ebc01b`). |
| **Stitch UI Preview** | `.stitch/designs/dashboard.png` | Ảnh bố cục chuẩn tham chiếu. |
| **Module ADB nền** | `adb_client.py` | Đã có sẵn `list_devices`, `get_screen_size`, `screencap_png`, `tap`, `swipe`, `hold_joystick`, `keyevent`, `input_text` (có escape ký tự), `clear_text_field`, tự dò `adb.exe` của LDPlayer và ẩn cửa sổ CMD (`CREATE_NO_WINDOW`). |
| **Module OpenCV Vision** | `vision.py` | Đã có sẵn `decode_png`, `find_template`, `find_all_templates` (có Non-Maximum Suppression lọc điểm trùng), `find_green_checkmarks_hsv` (lọc màu HSV tìm bong bóng Tick xanh), `compute_frame_diff`, `crop_and_save_template`, `list_template_status`. |
| **File CSV mẫu** | `accounts.sample.csv` | Định dạng `username,password` với tài khoản giả lập minh họa. |

---

## 2. Yêu cầu Giao diện (UI — dựa trên Stitch `Obsidian Command`)

Giữ nguyên ngôn ngữ thiết kế tối **Obsidian Command** (Tailwind CSS, font `Inter` + `JetBrains Mono`, tiếng Việt 100%) chạy qua Web Server Python nội bộ (`http://127.0.0.1:8765`), gồm các khu vực:

1. **Thanh Header trên cùng (Active Target Bar):**
   - Hiển thị rõ tab LDPlayer đang được target: `Đang target: LDPlayer-0 (emulator-5554) • 960×540 • Đã kết nối`.
   - Nút **Quét Tab**, nút tổng **Chạy tất cả** và **Tạm dừng toàn bộ**, nút mở modal **Cấu hình đường dẫn `adb.exe`**.
2. **Cột trái — Quản lý Tab & Màn hình nền:**
   - **Danh sách Tab LDPlayer:** Liệt kê tất cả thiết bị ADB online/offline, tab đang chọn nổi bật với nhãn **ĐANG TARGET**; bấm để chuyển target.
   - **Khung Xem trước màn hình nền (Live Preview):** Chụp từ `adb exec-out screencap -p`. Hỗ trợ 2 chế độ:
     - *Chế độ Lấy tọa độ / Tap thử:* Click lên ảnh lấy tọa độ `(X, Y)` chuẩn theo độ phân giải gốc Android (tùy chọn *Chạm nền khi click ảnh*).
     - *Chế độ Cắt ảnh mẫu (Template Cropper):* Chọn tên template từ danh sách (vd `tick_xanh`, `icon_phone`...) rồi kéo hình chữ nhật trên ảnh preview để lưu thẳng vào `templates/<key>.png`, kèm bảng trạng thái mẫu nào đã cắt / chưa cắt.
3. **Khu vực chính — Bảng điều khiển Chức năng A, B, C, D & Danh sách CSV:**
   - **Quản lý danh sách tài khoản CSV:** Nút Import file `.csv` (`username,password`), hiển thị bảng tiến độ (`username`, trạng thái `Chờ / Đang chạy / Xong / Bỏ qua / Lỗi`, số chậu thu hoạch/trồng) — **ẩn hoàn toàn mật khẩu trên UI và log**.
   - **Lưới các thẻ Chức năng (A, B, C, D):** Mỗi chức năng có công tắc **BẬT / TẮT độc lập** (chạy trên thread nền riêng, dừng tức thì qua `threading.Event`), trạng thái trực tiếp (`Đang chạy` / `Đã tắt`), thông số cấu hình nhanh và nút **Cấu hình**:
     - **Chức năng A:** *Thu hoạch Tick xanh & Trồng Hoa hướng dương nhỏ (tím) theo danh sách CSV* — hiển thị rõ **State hiện tại** (vd `HARVEST_AND_PLANT`) và **Acc `i/N`**.
     - **Chức năng B / C / D:** Các tác vụ nền mô-đun có thể bật/tắt tùy ý (Tap chu kỳ, phím Android, chống treo kết nối ADB...).
   - **Thanh Thao tác nhanh:** `Tap thử tọa độ`, `Phím Back`, `Phím Home`, `Chụp màn hình`, `Xuất báo cáo results.csv`.
4. **Khung đáy — Nhật ký lệnh nền (ADB Log):**
   - Dạng terminal monospace cập nhật thời gian thực theo từng sự kiện FSM/ADB, có nút **Tự cuộn** và **Xóa log**.

---

## 3. Đặc tả Luồng Nghiệp vụ — Chức năng A (Finite State Machine 5 giai đoạn)

> **Nguyên tắc thiết kế cốt lõi:** Không dùng `time.sleep` cứng để đoán thời gian tải game. Toàn bộ luồng vận hành theo **Máy trạng thái hữu hạn (FSM)** — chụp màn hình nền định kỳ (`0.5s – 1.0s`) để nhận diện trạng thái hiện tại qua OpenCV rồi mới thực thi hành động tiếp theo.

### Sơ đồ chuyển trạng thái
```text
INIT_ACCOUNT
  └─► LOGIN_PROMPT ─► LOGIN_METHODS ─► ZING_FORM
        └─► WAIT_AND_CLEAR_POPUPS (tới khi thấy icon Điện thoại)
              └─► GO_HOME (Điện thoại → Vào nhà [→ Nhà ta])
                    └─► WALK_INTO_HOUSE (giữ swipe Joystick ảo hướng lên)
                          └─► HARVEST_AND_PLANT (quét Tick xanh → trồng Hoa hướng dương nhỏ tím)
                                └─► LOGOUT (Điện thoại → Cài đặt → Đăng xuất → Xác nhận)
                                      └─► NEXT_ACCOUNT (chuyển dòng tiếp theo trong CSV)
```

### Chi tiết từng State

| State | Dấu hiệu nhận diện (Vision) | Hành động nền (ADB) | Điều kiện thoát / Ngoại lệ |
|---|---|---|---|
| **1. `LOGIN_PROMPT`** | Thấy `btn_login_account.png` (nút cam *Đăng nhập tài khoản*) | `tap` vào tâm nút | Nếu đã ở `LOGIN_METHODS` hoặc `ZING_FORM` thì nhảy thẳng sang state tương ứng. |
| **2. `LOGIN_METHODS`** | Thấy `btn_zing.png` (nút chữ **Z**) | `tap` vào nút **Z** | Timeout 20s → thử chụp lại. |
| **3. `ZING_FORM`** | Thấy `zing_user_field.png` / `btn_zing_submit.png` | Tap ô tài khoản → `clear_text_field` → `input_text(username)` → tap ô mật khẩu → `clear_text_field` → `input_text(password)` → tap `btn_zing_submit.png` | Nếu xuất hiện CAPTCHA / xác minh bất thường hoặc báo sai mật khẩu: **dừng ngay tài khoản đó**, ghi trạng thái `CAN_XU_LY_THU_CONG` vào báo cáo và báo trên log (không viết code vượt CAPTCHA). |
| **4. `WAIT_AND_CLEAR_POPUPS`** | Chưa thấy `icon_phone.png` (cạnh phải màn hình) | Nếu thấy `btn_close_x.png` → `tap` nút **X**; ngược lại gửi `keyevent("KEYCODE_BACK")` cách nhịp `1.5s` (tùy chọn tap vào vùng trống an toàn nếu popup yêu cầu chạm để đóng) | Thoát sang `GO_HOME` ngay khi nhận diện được `icon_phone.png` (mốc Sảnh chính). Timeout 60s. |
| **5. `GO_HOME`** | Thấy `icon_phone.png` | Tap `icon_phone.png` → chờ `0.8s` → tap `btn_go_home.png` (*Vào nhà*). Nếu sau `1s` xuất hiện thêm `btn_my_house.png` (*Nhà ta*) → tap vào *Nhà ta*. | Chờ màn hình chuyển cảnh loading xong rồi sang `WALK_INTO_HOUSE`. |
| **6. `WALK_INTO_HOUSE`** | Nhân vật đứng ngoài sân quay thẳng mặt về cửa nhà | Chụp ảnh mốc `before`. Gọi `hold_joystick` kéo thẳng lên trên theo từng nhịp `2500ms` (tối đa ~4–5 nhịp, tọa độ tâm Joystick cấu hình được theo độ phân giải). | Sau mỗi nhịp kiểm tra `compute_frame_diff` (hoặc nhận diện loading vào nhà / mất cảnh sân) → chờ ổn định `2s` → sang `HARVEST_AND_PLANT`. |
| **7. `HARVEST_AND_PLANT`** | Đã ở bên trong nhà (3 chậu cây xếp sẵn trước mặt) | **Bước 7a (Thu hoạch):** Gọi `find_all_templates("tick_xanh.png")` (nếu chưa cắt mẫu thì fallback `find_green_checkmarks_hsv`). Tap lần lượt từng tọa độ Tick xanh tìm được (nghỉ `1.0s` giữa mỗi tap) cho tới khi quét lại không còn Tick xanh.<br>**Bước 7b (Trồng lại):** Tìm `icon_seed_pot.png` (hoặc danh sách tọa độ 3 chậu cố định người dùng cấu hình) → tap mở popup *Gieo hạt* → tap `seed_purple_sunflower.png` (ô thứ 3: *Hoa hướng dương nhỏ màu tím*) → tap `btn_plant_50.png` (nút xanh **50**). Lặp tối đa `max_pots` (mặc định 3) cho tới khi không còn chậu trống. | Nếu vào nhà quét `3s` không thấy Tick xanh lẫn chậu trống (cây chưa chín) → ghi log *"Chưa đến giờ thu hoạch"* và chuyển ngay sang `LOGOUT`. Nếu nút **50** bị mờ / không đủ tiền sao → ghi log *"Không đủ tiền gieo hạt"* và chuyển `LOGOUT`. |
| **8. `LOGOUT`** | Đang ở trong nhà / sảnh chính | Tap `icon_phone.png` → tap `btn_settings.png` (bánh răng) → tap `btn_logout.png` (nút cam) → tap `btn_logout_confirm.png` (nút xanh xác nhận). | Chờ quay lại màn hình `LOGIN_PROMPT` (timeout 45s) → ghi 1 dòng kết quả vào `results.csv` → chuyển sang dòng tài khoản kế tiếp trong CSV. |

---

## 4. Danh sách 16 ảnh mẫu (`templates/*.png`) cần hỗ trợ

1. `btn_login_account.png` — Nút cam *Đăng nhập tài khoản*
2. `btn_zing.png` — Nút *Z (ZingID)*
3. `zing_user_field.png` — Ô nhập tài khoản ZingID
4. `zing_pass_field.png` — Ô nhập mật khẩu ZingID
5. `btn_zing_submit.png` — Nút cam *Đăng nhập* ZingID
6. `icon_phone.png` — Icon *Điện thoại* cạnh phải (mốc Sảnh chính)
7. `btn_close_x.png` — Nút **X** đóng popup sự kiện
8. `btn_go_home.png` — Nút *Vào nhà* trong điện thoại
9. `btn_my_house.png` — Nút *Nhà ta* (nhánh phụ nếu có)
10. `tick_xanh.png` — Bong bóng *Tick xanh* (`✔`) trên chậu cây chín
11. `icon_seed_pot.png` — Bong bóng *gieo hạt* trên chậu trống
12. `seed_purple_sunflower.png` — Ô *Hoa hướng dương nhỏ màu tím* (ô số 3)
13. `btn_plant_50.png` — Nút xanh dương **50** xác nhận gieo hạt
14. `btn_settings.png` — Icon *Cài đặt* (bánh răng) trong điện thoại
15. `btn_logout.png` — Nút cam *Đăng xuất* trong Cài đặt
16. `btn_logout_confirm.png` — Nút xanh *Đăng xuất* ở popup xác nhận

---

## 5. Cấu trúc thư mục Portable & Yêu cầu An toàn

### Cấu trúc thư mục tự chứa (dễ đóng gói `.exe` / copy sang máy khác)
Mọi đường dẫn file dữ liệu và ảnh mẫu phải tính **tương đối theo thư mục gốc ứng dụng (`APP_ROOT`)** — hỗ trợ cả lúc chạy script (`__file__`) lẫn lúc đóng gói PyInstaller (`sys.frozen` → `os.path.dirname(sys.executable)`), **tuyệt đối không hardcode đường dẫn cố định kiểu `C:\Users\...`**:

```text
ldplayer-controller/
├── data/
│   ├── accounts.csv          # File danh sách account (username,password); tự đọc khi khởi động & cho phép Import đè từ UI
│   ├── results.csv           # Báo cáo kết quả từng lần chạy (tuyệt đối không ghi mật khẩu)
│   └── config.json           # Lưu cấu hình ADB path, tọa độ Joystick, độ trễ, danh sách chậu
├── templates/                # 16 ảnh mẫu 960×540 cắt trực tiếp từ giao diện
├── web_ui/                   # Giao diện Stitch HTML/JS (tự bật khi chạy web_server.py)
├── workflows/                # Module Finite State Machine (harvest_flow.py...)
├── adb_client.py
├── vision.py
└── web_server.py             # Entry-point: chạy lên tự mở giao diện (hỗ trợ mở cửa sổ app gọn gàng)
```

### Yêu cầu Phi chức năng & An toàn
- **Khởi chạy có giao diện ngay:** Chạy `python web_server.py` tự khởi động server local (`127.0.0.1:8765`) và tự mở giao diện Obsidian Command.
- **Không chiếm chuột/bàn phím PC:** 100% thao tác gửi qua `adb -s <serial> shell input ...`.
- **An toàn luồng (Thread-safe):** Mọi tác vụ nền đều kiểm tra `stop_event` liên tục để dừng ngay lập tức khi người dùng gạt công tắc TẮT hoặc bấm *Tạm dừng toàn bộ*.
- **Bảo mật dữ liệu:** Thêm `data/accounts.csv` và `data/results.csv` vào `.gitignore`; không in mật khẩu ra UI, console hay file log.
- **Chính sách an toàn:** Không tích hợp code tự động giải hoặc vượt CAPTCHA/anti-bot; nếu gặp xác minh bất thường thì tạm dừng an toàn để người dùng tự xử lý.
- **Độ phân giải chuẩn (khóa đồng nhất cho mọi tab):** **`960×540` (tỷ lệ 16:9, DPI `160`)** — tối ưu CPU/RAM khi chạy song song 2+ tab LDPlayer và tăng tốc độ chụp màn hình ADB / quét OpenCV. *(Lưu ý: hỗ trợ chạy độc lập nhiều tab LDPlayer cùng lúc, mỗi tab giữ worker & trạng thái riêng theo `serial`).*
