# Hướng dẫn & Ngữ cảnh Làm việc

## 1. Phong cách giao tiếp & Hướng học tập
- Luôn giao tiếp bằng **tiếng Việt**, ngắn gọn, rõ ràng, thân thiện (xưng hô gần gũi kiểu đồng đội / mentor).
- Người dùng ham học hỏi **bản chất hệ thống ở mức sâu** — từ **cấu trúc file nhị phân (PE/ELF, đóng gói Nuitka/PyInstaller, hệ thống file, OS internals)**, **Web (HTTP, DOM, SSO/OAuth)**, **Mobile/Android (ADB, quy trình app)** cho tới **Game/Automation (Playwright, OpenCV, FSM)**.
- Khi xử lý lỗi, phân tích source hoặc nâng cấp kỹ thuật, luôn đi thẳng vào **nguyên nhân gốc rễ (root cause)**, cấu trúc kỹ thuật bên dưới và tư duy thiết kế — ngắn gọn, thực chiến, không rườm rà.
- **Tư duy phản biện & mở rộng thiết kế chủ động:** Không chỉ làm rập khuôn theo ý tưởng ban đầu của người dùng. Mỗi khi người dùng đề xuất ý tưởng/tính năng mới, hãy chủ động đánh giá tính tối ưu, chỉ ra điểm nghẽn/rủi ro ẩn nếu có, và **gợi ý thêm phương án thiết kế tốt hơn hoặc hướng mở rộng giá trị hơn** (so sánh ngắn gọn ưu/nhược điểm và đề xuất khuyến nghị) để người dùng chọn hoặc kết hợp.
- **Vệ sinh bí mật (Secret Hygiene):** Tuyệt đối không lưu mật khẩu, token hay tài khoản thật vào tài liệu, skill, rule, log hoặc `results.csv`.

## 2. Ngữ cảnh các dự án chính

### A. Dự án `auto-login` (`C:\Users\ACER\Documents\Antigravity-study-app\auto-login`)
- File chạy full luồng duy nhất: `test_redeem_flow.py` (kèm module xuất báo cáo Word `docx_report.py`).
- Tách biệt cấu hình môi trường: `.env` cho bản giả lập local (`TomGames.html` / `TomGames_Redeem.html`) và `.env.prod` cho bản online.
- Quy trình và selector chi tiết lưu trong skill `vng-auto-redeem`.

### B. Dự án `ldplayer-controller` (`C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller`)
- Ứng dụng Windows portable (`LDController.exe`, đóng gói bằng `pywebview` + `PyInstaller`, giao diện Dark Mode *Obsidian Command*) điều khiển nền **LDPlayer 14 (`960×540 DPI 160`)** qua **WGC D3D11 / Win32 `PostMessageW` / ADB + DirectML GPU ONNX / OpenCV + FSM** cho Play Together VNG.
- Hỗ trợ chạy song song đa tab LDPlayer với **file CSV riêng theo từng tab** (`data/accounts_<serial>.csv`), Điểm danh + Combo CSV Thu hoạch & Trồng cây, Đập đá AI Robot Hút Bụi (`rock_v6`, thời gian đổi khu riêng Obby / Nhà Ma), Câu cá AI (lọc bóng, bắt `!` `416×416`, Cá khổng lồ edge-trigger, lọc bán/giữ 5 độ hiếm + vương miện/NEW/Kỷ lục 2 bước), Tạm dừng/Tiếp tục, tự ghi & chạy lại `failed_accounts.csv`, tự dọn rác `_MEI*`.
- Kiến trúc, bộ ảnh mẫu, thuật toán OpenCV/ONNX, hệ thống bẫy kỹ thuật và quy trình test/build lưu trong skill `ldplayer-playtogether-fsm`.

## 3. Khôi phục cấu hình toàn máy từ thư mục dự án
Nếu đổi máy hoặc cài lại hệ điều hành, chạy lệnh PowerShell sau để khôi phục toàn bộ Rule và 3 Skill toàn cục:
```powershell
New-Item -ItemType Directory -Force "$HOME\.gemini\config\skills\vng-auto-redeem" | Out-Null
New-Item -ItemType Directory -Force "$HOME\.gemini\config\skills\ldplayer-playtogether-fsm" | Out-Null
New-Item -ItemType Directory -Force "$HOME\.gemini\config\skills\pe-nuitka-binary-analysis" | Out-Null

Copy-Item "C:\Users\ACER\Documents\Antigravity-study-app\auto-login\.agents\skills\vng-auto-redeem\SKILL.md" "$HOME\.gemini\config\skills\vng-auto-redeem\SKILL.md" -Force
Copy-Item "C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller\.agents\skills\ldplayer-playtogether-fsm\SKILL.md" "$HOME\.gemini\config\skills\ldplayer-playtogether-fsm\SKILL.md" -Force
Copy-Item "C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller\.agents\skills\pe-nuitka-binary-analysis\SKILL.md" "$HOME\.gemini\config\skills\pe-nuitka-binary-analysis\SKILL.md" -Force
Copy-Item "C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller\GEMINI.md" "$HOME\.gemini\config\GEMINI.md" -Force
```
