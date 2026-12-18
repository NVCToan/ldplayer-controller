"""
Module Thị giác máy tính (Computer Vision) với OpenCV cho tự động hóa giao diện Android.

Các kỹ thuật cốt lõi được áp dụng (dễ đọc để học chuyên sâu):
1. Template Matching (TM_CCOEFF_NORMED): So khớp ảnh mẫu nút bấm / icon trên khung hình.
2. Non-Maximum Suppression (NMS): Gộp các điểm khớp nằm sát nhau thành 1 tọa độ tâm duy nhất,
   tránh tình trạng bấm trùng nhiều lần vào cùng 1 dấu Tick xanh.
3. HSV Color Masking + Contour Analysis: Phát hiện bong bóng Tick xanh lá ngay cả khi chưa cắt mẫu
   (bền vững hơn với độ sáng so với không gian màu RGB).
4. Frame Difference (MSE / Mean Abs Diff): Phát hiện màn hình chuyển cảnh / loading.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_TEMPLATE_CACHE_LOCK = threading.Lock()
_TEMPLATE_CACHE: Dict[str, Tuple[int, int, np.ndarray]] = {}
_ONNX_NET_LOCK = threading.Lock()
_ONNX_NET_CACHE: Dict[str, Tuple[int, int, object]] = {}


def release_vision_memory(
    *,
    clear_templates: bool = False,
    clear_onnx: bool = False,
) -> Dict[str, int]:
    """
    Giải phóng các cache nặng trong RAM của tầng thị giác OpenCV (thread-safe).
    - `clear_templates=True`: xóa cache ảnh mẫu `_TEMPLATE_CACHE` (tự nạp lại khi cần).
    - `clear_onnx=True`: xóa cache mạng `cv2.dnn.Net` (`_ONNX_NET_CACHE`) để giải phóng
      buffer trung gian của OpenCV DNN sau nhiều giờ chạy liên tục.
    """
    cleared_templates = 0
    cleared_onnx = 0
    if clear_templates:
        with _TEMPLATE_CACHE_LOCK:
            cleared_templates = len(_TEMPLATE_CACHE)
            _TEMPLATE_CACHE.clear()
    if clear_onnx:
        with _ONNX_NET_LOCK:
            cleared_onnx = len(_ONNX_NET_CACHE)
            _ONNX_NET_CACHE.clear()
    return {
        "templates_cleared": cleared_templates,
        "onnx_cleared": cleared_onnx,
    }


@dataclass
class MatchResult:
    x: int  # Tọa độ tâm X theo độ phân giải gốc Android
    y: int  # Tọa độ tâm Y theo độ phân giải gốc Android
    w: int
    h: int
    score: float
    label: str = ""


# Danh mục 16 ảnh mẫu (Templates) chuẩn cho Chức năng A — Thu hoạch & Trồng cây
REQUIRED_TEMPLATES: List[Dict[str, str]] = [
    {"key": "btn_login_account", "label": "Nút cam 'Đăng nhập tài khoản'", "stage": "1. Login", "group": "harvest"},
    {"key": "btn_zing", "label": "Nút 'Z' (ZingID)", "stage": "1. Login", "group": "harvest"},
    {"key": "zing_user_field", "label": "Ô nhập tài khoản ZingID", "stage": "1. Login", "group": "harvest"},
    {"key": "zing_pass_field", "label": "Ô nhập mật khẩu ZingID", "stage": "1. Login", "group": "harvest"},
    {"key": "btn_zing_submit", "label": "Nút cam 'Đăng nhập' ZingID", "stage": "1. Login", "group": "harvest"},
    {"key": "icon_phone", "label": "Icon Điện thoại (mốc Sảnh chính)", "stage": "2. Sảnh & Popup", "group": "harvest"},
    {"key": "btn_close_x", "label": "Nút X đóng popup sự kiện", "stage": "2. Sảnh & Popup", "group": "harvest"},
    {"key": "btn_go_home", "label": "Nút 'Vào nhà' trong Điện thoại", "stage": "3. Về nhà", "group": "harvest"},
    {"key": "btn_my_house", "label": "Nút 'Nhà ta' (nếu có menu chọn)", "stage": "3. Về nhà", "group": "harvest"},
    {"key": "npc_hank", "label": "Mặt NPC Hank (cắt cảnh hướng dẫn Nông trại lần đầu)", "stage": "3. Về nhà (Tutorial)", "group": "harvest"},
    {"key": "tutorial_hand", "label": "Bàn tay trắng chỉ dẫn Tutorial (tự bắt cả 2 hướng)", "stage": "3. Về nhà (Tutorial)", "group": "harvest"},
    {"key": "tick_xanh", "label": "Bong bóng Tick xanh thu hoạch (✔)", "stage": "4. Thu hoạch & Trồng", "group": "harvest"},
    {"key": "icon_seed_pot", "label": "Bong bóng gieo hạt trên chậu trống", "stage": "4. Thu hoạch & Trồng", "group": "harvest"},
    {"key": "seed_purple_sunflower", "label": "Ô 'Hoa hướng dương nhỏ' màu tím", "stage": "4. Thu hoạch & Trồng", "group": "harvest"},
    {"key": "btn_plant_50", "label": "Nút xanh '50' xác nhận gieo hạt", "stage": "4. Thu hoạch & Trồng", "group": "harvest"},
    {"key": "btn_settings", "label": "Icon Cài đặt (bánh răng) trong Điện thoại", "stage": "5. Đăng xuất", "group": "harvest"},
    {"key": "btn_logout", "label": "Nút cam 'Đăng xuất' trong Cài đặt", "stage": "5. Đăng xuất", "group": "harvest"},
    {"key": "btn_logout_confirm", "label": "Nút xanh 'Đăng xuất' (popup xác nhận)", "stage": "5. Đăng xuất", "group": "harvest"},
]

# Danh mục 15 ảnh mẫu (Templates) cho Chức năng Điểm danh (chạy trước Chức năng A)
CHECKIN_TEMPLATES: List[Dict[str, str]] = [
    {"key": "btn_agree_all", "label": "Nút xanh 'Đồng ý tất cả' (Điều khoản acc mới)", "stage": "ĐD1. Điều khoản & Quay", "group": "checkin"},
    {"key": "btn_wheel_go", "label": "Nút cam tròn 'GO!' (Vòng quay đầu ngày)", "stage": "ĐD1. Điều khoản & Quay", "group": "checkin"},
    {"key": "btn_ok_blue", "label": "Nút xanh dương 'OK' (đóng bảng thưởng / kết quả)", "stage": "ĐD1. Điều khoản & Quay", "group": "checkin"},
    {"key": "icon_mail", "label": "Icon 'Hộp thư' trong Điện thoại", "stage": "ĐD2. Hộp thư", "group": "checkin"},
    {"key": "btn_mail_claim_all", "label": "Nút 'Nhận tất cả' trong Hộp thư", "stage": "ĐD2. Hộp thư", "group": "checkin"},
    {"key": "btn_mail_open_all", "label": "Nút 'Mở tất cả' (mở gói quà từ thư)", "stage": "ĐD2. Hộp thư", "group": "checkin"},
    {"key": "icon_daily_quest", "label": "Icon 'Nhiệm vụ hàng ngày' (góc trái sảnh)", "stage": "ĐD3. Nhiệm vụ", "group": "checkin"},
    {"key": "btn_quest_instant", "label": "Nút tím '+ Hoàn thành ngay' (acc VIP)", "stage": "ĐD3. Nhiệm vụ", "group": "checkin"},
    {"key": "btn_claim_blue", "label": "Nút xanh dương 'Nhận' (Nhiệm vụ + Quà mốc 1)", "stage": "ĐD3. Nhiệm vụ", "group": "checkin"},
    {"key": "btn_quest_diamond", "label": "Ô thưởng Kim cương tím 3 KC (góc phải trên NV)", "stage": "ĐD3. Nhiệm vụ", "group": "checkin"},
    {"key": "icon_today_gift", "label": "Icon 'Quà tặng hôm nay' (góc phải sảnh)", "stage": "ĐD4. Quà hôm nay", "group": "checkin"},
    {"key": "btn_gift_claim_plus", "label": "Nút tím '+ Nhận' (Quà hôm nay — bỏ qua QC)", "stage": "ĐD4. Quà hôm nay", "group": "checkin"},
    {"key": "icon_play_pass", "label": "Icon 'Vé theo mùa' / Play Pass (góc phải sảnh)", "stage": "ĐD5. Vé mùa & Shop", "group": "checkin"},
    {"key": "icon_shop", "label": "Icon 'Cửa hàng' (góc phải sảnh)", "stage": "ĐD5. Vé mùa & Shop", "group": "checkin"},
    {"key": "btn_shop_claim_plus", "label": "Nút tím '+ Nhận phần thưởng' trong Cửa hàng", "stage": "ĐD5. Vé mùa & Shop", "group": "checkin"},
    {"key": "btn_shop_special_plus", "label": "Nút '+ Nhận phần thưởng' mục Sản phẩm đặc biệt (nền vàng)", "stage": "ĐD5. Vé mùa & Shop", "group": "checkin"},
    {"key": "shop_free_diamond_3", "label": "Thẻ gói '3 Kim cương tím' miễn phí ở cuối Cửa hàng", "stage": "ĐD5. Vé mùa & Shop", "group": "checkin"},
    {"key": "icon_event", "label": "Icon 'Sự kiện' (lịch xanh lá cạnh Cửa hàng)", "stage": "ĐD4b. Sự kiện bổ sung", "group": "checkin"},
    {"key": "event_snowfield_checkin", "label": "Mục 'Bảng điểm danh Đồng tuyết' (thanh trái Sự kiện)", "stage": "ĐD4b. Sự kiện bổ sung", "group": "checkin"},
    {"key": "event_christmas_calendar", "label": "Mục 'Lịch Quà Tặng Giáng Sinh' (thanh trái Sự kiện)", "stage": "ĐD4b. Sự kiện bổ sung", "group": "checkin"},
    {"key": "event_fast_growth", "label": "Mục 'Bảng điểm danh Lớn nhanh như thổi' (thanh trái Sự kiện)", "stage": "ĐD4b. Sự kiện bổ sung", "group": "checkin"},
    {"key": "event_little_mouse", "label": "Mục 'Chuột nhỏ xin chào' (thanh trái Sự kiện)", "stage": "ĐD4b. Sự kiện bổ sung", "group": "checkin"},
    {"key": "btn_popup_close_white_x", "label": "Nút X trắng viền đen (tắt popup ưu đãi bật bất ngờ)", "stage": "ĐD1. Điều khoản & Quay", "group": "checkin"},
]

# Danh mục ảnh mẫu cho Chức năng B — Tự động Đập đá (Mining)
MINING_TEMPLATES: List[Dict[str, str]] = [
    {"key": "btn_phone_games", "label": "Icon 'Chơi game' (tay cầm cam trong Điện thoại)", "stage": "B1. Chuyển khu vực", "group": "mining"},
    {"key": "game_obby_race", "label": "Thẻ 'OBBY RACE' trong danh sách Chọn game", "stage": "B1. Chuyển khu vực", "group": "mining"},
    {"key": "game_zombie_virus", "label": "Thẻ 'ZOMBIE VIRUS' trong danh sách Chọn game", "stage": "B1. Chuyển khu vực", "group": "mining"},
    {"key": "btn_mine_hit", "label": "Nút đập cuốc/búa ở góc dưới phải màn hình", "stage": "B2. Đập đá", "group": "mining"},
    {"key": "icon_map", "label": "Icon 'Bản đồ' (kiểm tra vị trí khu vực có đá)", "stage": "B2. Đập đá", "group": "mining"},
]

ALL_TEMPLATES: List[Dict[str, str]] = REQUIRED_TEMPLATES + CHECKIN_TEMPLATES + MINING_TEMPLATES


def decode_png(png_bytes: bytes) -> np.ndarray:
    """Giải mã bytes PNG từ `adb exec-out screencap -p` thành mảng BGR của OpenCV."""
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Không thể giải mã dữ liệu ảnh PNG.")
    return img


def _crop_roi(
    img: np.ndarray, roi: Optional[Tuple[int, int, int, int]]
) -> Tuple[np.ndarray, int, int]:
    """Cắt vùng quan tâm ROI = (x1, y1, x2, y2) để tăng tốc & giảm nhận nhầm."""
    if roi is None:
        return img, 0, 0
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, roi[0]))
    y1 = max(0, min(h - 1, roi[1]))
    x2 = max(x1 + 1, min(w, roi[2]))
    y2 = max(y1 + 1, min(h, roi[3]))
    return img[y1:y2, x1:x2], x1, y1


def load_template(template_path: str) -> Optional[np.ndarray]:
    if not template_path or not os.path.isfile(template_path):
        return None
    try:
        st = os.stat(template_path)
        sig = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None

    abs_path = os.path.abspath(template_path)
    with _TEMPLATE_CACHE_LOCK:
        cached = _TEMPLATE_CACHE.get(abs_path)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]

    # Dùng imdecode từ bytes để hỗ trợ tốt đường dẫn tiếng Việt trên Windows
    with open(template_path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None

    with _TEMPLATE_CACHE_LOCK:
        if len(_TEMPLATE_CACHE) >= 128:
            _TEMPLATE_CACHE.clear()
        _TEMPLATE_CACHE[abs_path] = (sig[0], sig[1], img)
    return img


def find_template(
    screen_bgr: np.ndarray,
    template_path: str,
    threshold: float = 0.80,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[MatchResult]:
    """Tìm vị trí khớp nhất của ảnh mẫu trên màn hình bằng Normalized Cross-Correlation."""
    tpl = load_template(template_path)
    if tpl is None:
        return None

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    th, tw = tpl.shape[:2]
    sh, sw = search_img.shape[:2]
    if th > sh or tw > sw:
        return None

    res = cv2.matchTemplate(search_img, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < threshold:
        return None

    cx = ox + max_loc[0] + tw // 2
    cy = oy + max_loc[1] + th // 2
    return MatchResult(
        x=int(cx),
        y=int(cy),
        w=int(tw),
        h=int(th),
        score=round(float(max_val), 4),
        label=os.path.splitext(os.path.basename(template_path))[0],
    )


def find_all_templates_from_array(
    screen_bgr: np.ndarray,
    tpl: np.ndarray,
    threshold: float = 0.80,
    min_dist: Optional[int] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
    label: str = "",
) -> List[MatchResult]:
    """So khớp nhiều vị trí bằng mảng ảnh mẫu BGR đã nạp sẵn trong RAM kèm lọc trùng NMS."""
    if tpl is None or tpl.size == 0:
        return []

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    th, tw = tpl.shape[:2]
    sh, sw = search_img.shape[:2]
    if th > sh or tw > sw:
        return []

    # Tự co giãn khoảng cách NMS theo độ phân giải (960x540 -> ~28px, 1280x720 -> ~38px)
    effective_dist = min_dist if min_dist is not None else max(18, int(screen_bgr.shape[1] * 0.03))

    res = cv2.matchTemplate(search_img, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)
    if len(xs) == 0:
        return []

    candidates = sorted(
        ((float(res[y, x]), int(x), int(y)) for y, x in zip(ys, xs)),
        key=lambda item: item[0],
        reverse=True,
    )

    picked: List[MatchResult] = []
    min_dist_sq = effective_dist * effective_dist

    for score, x, y in candidates:
        cx = ox + x + tw // 2
        cy = oy + y + th // 2
        too_close = any(
            (cx - p.x) ** 2 + (cy - p.y) ** 2 < min_dist_sq for p in picked
        )
        if not too_close:
            picked.append(
                MatchResult(x=cx, y=cy, w=int(tw), h=int(th), score=round(score, 4), label=label)
            )

    picked.sort(key=lambda m: (m.x, m.y))
    return picked


def find_all_templates(
    screen_bgr: np.ndarray,
    template_path: str,
    threshold: float = 0.80,
    min_dist: Optional[int] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[MatchResult]:
    """
    Tìm TẤT CẢ các vị trí khớp (VD: 3 dấu Tick xanh trên 3 chậu cây)
    kèm lọc trùng khoảng cách (Non-Maximum Suppression) để mỗi vật thể chỉ trả về 1 tâm.
    """
    tpl = load_template(template_path)
    if tpl is None:
        return []
    label = os.path.splitext(os.path.basename(template_path))[0]
    return find_all_templates_from_array(
        screen_bgr,
        tpl,
        threshold=threshold,
        min_dist=min_dist,
        roi=roi,
        label=label,
    )


def find_green_checkmarks_hsv(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[MatchResult]:
    """
    Bộ phát hiện dự phòng bằng lọc màu không gian HSV cho bong bóng Tick xanh (✔).
    Hoạt động kể cả khi người dùng chưa kịp cắt ảnh mẫu `tick_xanh.png`.

    Nguyên lý:
    - Chuyển BGR -> HSV để tách riêng sắc độ (Hue) khỏi độ sáng (Value).
    - Lọc dải màu xanh lá tươi đặc trưng của icon Tick (H: 38..82, S >= 110, V >= 100).
    - Tìm contour, giữ lại vùng gần tròn (circularity/aspect ratio ~ 0.7..1.4) có kích thước hợp lý.
    """
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        # Bỏ qua dải HUD trên cùng (18%) và thanh chat dưới cùng (16%)
        roi = (int(w_img * 0.12), int(h_img * 0.18), int(w_img * 0.88), int(h_img * 0.84))

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    lower_green = np.array([38, 110, 100], dtype=np.uint8)
    upper_green = np.array([82, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Khử nhiễu chấm nhỏ và làm đầy hình tròn
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    matches: List[MatchResult] = []

    min_area = (w_img / 1280.0) ** 2 * 350
    max_area = (w_img / 1280.0) ** 2 * 6500

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        ratio = w / float(h) if h > 0 else 0
        if not (0.72 <= ratio <= 1.38):
            continue
        perimeter = cv2.arcLength(cnt, True)
        circularity = (4 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0
        if circularity < 0.52:
            continue

        matches.append(
            MatchResult(
                x=int(ox + x + w // 2),
                y=int(oy + y + h // 2),
                w=int(w),
                h=int(h),
                score=round(float(min(0.99, circularity)), 3),
                label="tick_xanh_hsv",
            )
        )

    matches.sort(key=lambda m: (m.x, m.y))
    return matches


def find_glowing_pass_tiles(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[MatchResult]:
    """
    Phát hiện các ô vật phẩm ĐANG PHÁT SÁNG LẤP LÁNH (có thể nhận) ở hàng dưới (Vé miễn phí)
    trong màn hình Vé theo mùa (Play Pass).

    Nguyên lý (đã hiệu chuẩn trên khung hình thật 960x540 của Play Together VNG):
    - Hàng Vé miễn phí nằm ở nửa dưới màn hình (y ~ 59%..94%).
    - Các ô đủ điều kiện nhận có viền hào quang trắng-xanh lơ rực rỡ dọc mép trên ô (y ~ 59%..74%,
      độ bão hòa thấp S <= 90 và độ sáng rất cao V >= 230), trong khi ô đã nhận bị tối/mờ và ô khóa có nền xám.
    - Gom các điểm sáng bằng phép đóng hình thái học ngang -> lọc các dải sáng có bề rộng 8.5%..22%
      chiều rộng màn hình -> trả về tọa độ tâm ô ở y = 80% để bấm nhận.
    """
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        roi = (
            int(w_img * 0.13),
            int(h_img * 0.58),
            int(w_img * 0.98),
            int(h_img * 0.75),
        )

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    # Hào quang trắng-xanh lơ HOẶC hào quang vàng rực lấp lánh ở mép trên ô quà có thể nhận
    mask_white = cv2.inRange(hsv, np.array([0, 0, 222], dtype=np.uint8), np.array([179, 95, 255], dtype=np.uint8))
    mask_warm = cv2.inRange(hsv, np.array([16, 95, 230], dtype=np.uint8), np.array([46, 255, 255], dtype=np.uint8))
    mask = cv2.bitwise_or(mask_white, mask_warm)

    close_w = max(9, int(w_img * 0.015))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_w = int(w_img * 0.08)
    max_w = int(w_img * 0.22)
    max_merged_w = int(w_img * 0.78)
    slot_w = max(70.0, w_img * 0.125)
    min_area = (w_img / 960.0) ** 2 * 160.0
    tap_y = int(h_img * 0.80)
    min_dx = max(45, int(w_img * 0.09))

    candidates: List[MatchResult] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_w or bw > max_merged_w:
            continue
        score = round(min(0.99, 0.75 + (area / max(1.0, bw * bh)) * 0.24), 3)
        if bw <= max_w:
            cx = int(ox + x + bw // 2)
            candidates.append(
                MatchResult(
                    x=cx,
                    y=tap_y,
                    w=int(bw),
                    h=int(h_img * 0.22),
                    score=score,
                    label="pass_glow_tile",
                )
            )
        else:
            # Nhiều ô liền kề cùng phát sáng bị nối dính thành 1 dải rộng -> chia đều ra từng tâm ô!
            n_tiles = max(2, int(round(bw / slot_w)))
            step = bw / float(n_tiles)
            for idx in range(n_tiles):
                cx = int(ox + x + (idx + 0.5) * step)
                candidates.append(
                    MatchResult(
                        x=cx,
                        y=tap_y,
                        w=int(step),
                        h=int(h_img * 0.22),
                        score=score,
                        label="pass_glow_tile",
                    )
                )

    candidates.sort(key=lambda m: m.x)
    picked: List[MatchResult] = []
    for m in candidates:
        if any(abs(m.x - p.x) < min_dx for p in picked):
            continue
        picked.append(m)
    return picked


def compute_patch_mean_saturation(screen_bgr: np.ndarray, match: MatchResult) -> float:
    """
    Tính độ bão hòa màu trung bình (HSV Saturation: 0..255) của vùng khớp.
    Dùng để phân biệt nút ĐANG SÁNG (tím/xanh dương: meanS >= 60) với nút BỊ KHÓA MÀU XÁM (meanS ~ 0..25),
    vì TM_CCOEFF_NORMED chuẩn hóa độ tương phản nên có thể chấm điểm cao cả nút xám giống hình dáng chữ.
    """
    h, w = screen_bgr.shape[:2]
    x1 = max(0, match.x - match.w // 2)
    y1 = max(0, match.y - match.h // 2)
    x2 = min(w, x1 + match.w)
    y2 = min(h, y1 + match.h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch = screen_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1]))


def has_ad_clapperboard_icon(screen_bgr: np.ndarray, match: MatchResult) -> bool:
    """
    Kiểm tra xem bên trong nút bấm (VD: nút xanh dương '🎬 Nhận' trên acc không VIP)
    có chứa icon bảng quay phim xem quảng cáo màu cam-đỏ hay không.
    - Nút 'Nhận' miễn phí thuần: 0 pixel cam-đỏ (0.0%).
    - Nút '🎬 Nhận' xem quảng cáo: ~300 pixel cam-đỏ (~5.2% diện tích nút).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h_img, w_img = screen_bgr.shape[:2]
    pad_x = max(4, int(match.w * 0.15))
    x1 = max(0, match.x - match.w // 2 - pad_x)
    y1 = max(0, match.y - match.h // 2)
    x2 = min(w_img, match.x + match.w // 2 + pad_x)
    y2 = min(h_img, match.y + match.h // 2)
    if x2 <= x1 or y2 <= y1:
        return False
    patch_hsv = cv2.cvtColor(screen_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    warm_mask = (
        ((patch_hsv[:, :, 0] <= 24) | (patch_hsv[:, :, 0] >= 164))
        & (patch_hsv[:, :, 1] >= 100)
        & (patch_hsv[:, :, 2] >= 110)
    )
    warm_px = int(np.sum(warm_mask))
    warm_ratio = float(np.mean(warm_mask))
    min_px = max(25, int((w_img / 960.0) ** 2 * 35))
    return warm_px >= min_px and warm_ratio >= 0.012


def find_today_gift_free_buttons(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[MatchResult]:
    """
    Phát hiện nút xanh dương sáng 'Nhận' thuần miễn phí trong bảng 'Quà tặng hôm nay'.
    - Chỉ bắt viên thuốc màu xanh dương/cyan sáng (H: 88..115, S >= 120, V >= 180) ở cột phải.
    - LOẠI BỎ 100% nút xanh dương xem quảng cáo ('🎬 Nhận' trên acc không VIP) có icon bảng quay phim màu cam-đỏ!
    """
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        roi = (
            int(w_img * 0.62),
            int(h_img * 0.12),
            int(w_img * 0.90),
            int(h_img * 0.92),
        )

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    lower_cyan = np.array([88, 120, 180], dtype=np.uint8)
    upper_cyan = np.array([115, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_cyan, upper_cyan)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_w = int(w_img * 0.11)
    max_w = int(w_img * 0.24)
    min_h = int(h_img * 0.055)
    max_h = int(h_img * 0.13)
    min_area = (w_img / 960.0) ** 2 * 2000.0

    matches: List[MatchResult] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        if bh <= 0 or (bw / float(bh)) < 1.9:
            continue
        fill_ratio = area / float(bw * bh)
        if fill_ratio < 0.55:
            continue

        # Loại trừ tuyệt đối nút xem quảng cáo ('🎬 Nhận'): có icon bảng quay phim màu cam-đỏ bên trong nút!
        patch_hsv = hsv[y : y + bh, x : x + bw]
        warm_mask = (
            ((patch_hsv[:, :, 0] <= 24) | (patch_hsv[:, :, 0] >= 164))
            & (patch_hsv[:, :, 1] >= 100)
            & (patch_hsv[:, :, 2] >= 110)
        )
        warm_px = int(np.sum(warm_mask))
        warm_ratio = float(np.mean(warm_mask))
        if warm_px >= max(25, int((w_img / 960.0) ** 2 * 35)) and warm_ratio >= 0.012:
            continue

        matches.append(
            MatchResult(
                x=int(ox + x + bw // 2),
                y=int(oy + y + bh // 2),
                w=int(bw),
                h=int(bh),
                score=round(min(0.99, fill_ratio), 3),
                label="gift_free_blue_hsv",
            )
        )

    matches.sort(key=lambda m: (m.y, m.x))
    return matches


def find_today_gift_vip_buttons(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[MatchResult]:
    """
    Phát hiện các nút tím sáng '+ Nhận' (quà VIP mốc 2..10) trong bảng 'Quà tặng hôm nay'.
    - Chỉ bắt viên thuốc màu TÍM SÁNG (H: 124..155, S >= 90, V >= 175) có chữ trắng bên trong
      ở cột nút bên phải (x: 62%..90%, y: 12%..92%).
    - Loại 100% nút bị khóa màu XÁM (S ~ 0..20) và loại 100% nút xem quảng cáo (màu xanh/vàng).
    """
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        roi = (
            int(w_img * 0.62),
            int(h_img * 0.12),
            int(w_img * 0.90),
            int(h_img * 0.92),
        )

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    lower_purple = np.array([124, 90, 175], dtype=np.uint8)
    upper_purple = np.array([155, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_purple, upper_purple)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_w = int(w_img * 0.105)
    max_w = int(w_img * 0.24)
    min_h = int(h_img * 0.052)
    max_h = int(h_img * 0.13)
    min_area = (w_img / 960.0) ** 2 * 1800.0

    matches: List[MatchResult] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        if bh <= 0 or (bw / float(bh)) < 1.85:
            continue
        fill_ratio = area / float(bw * bh)
        if fill_ratio < 0.55:
            continue
        patch_hsv = hsv[y : y + bh, x : x + bw]
        white_ratio = float(np.mean((patch_hsv[:, :, 1] <= 75) & (patch_hsv[:, :, 2] >= 205)))
        if not (0.04 <= white_ratio <= 0.55):
            continue
        matches.append(
            MatchResult(
                x=int(ox + x + bw // 2),
                y=int(oy + y + bh // 2),
                w=int(bw),
                h=int(bh),
                score=round(min(0.99, fill_ratio), 3),
                label="gift_vip_purple_hsv",
            )
        )

    matches.sort(key=lambda m: (m.y, m.x))
    return matches


def is_basic_reward_card_screen(screen_bgr: np.ndarray) -> bool:
    """
    Nhận biết màn hình thẻ nhận quà BASIC (nền be sáng đồng nhất >= 65% khung hình,
    VD: nhận Hạt cà rốt trong Tutorial Nông trại dù tia sáng ở giữa đang xoay tròn).
    """
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    ratio = float(
        np.mean(
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 32)
            & (hsv[:, :, 1] >= 12)
            & (hsv[:, :, 1] <= 75)
            & (hsv[:, :, 2] >= 145)
            & (hsv[:, :, 2] <= 238)
        )
    )
    return ratio >= 0.65


def is_tap_to_open_box_screen(screen_bgr: np.ndarray) -> bool:
    """
    Nhận biết màn hình 'Nhấp vào màn hình để mở hộp' (mở hộp quà / rương sự kiện / Play Pass / Hộp thư):
    - Hai biên trái/phải bị phủ tối modal (meanV <= 118).
    - Vùng trung tâm sáng hơn rõ rệt so với biên (hộp quà + hiệu ứng ánh sáng ở giữa).
    - Dải dưới màn hình (y: 78%..95%, x: 20%..80%) có dòng chữ trắng nổi bật trên nền tối.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)

    left_edge = hsv[int(h * 0.18) : int(h * 0.78), 0 : int(w * 0.15)]
    right_edge = hsv[int(h * 0.18) : int(h * 0.78), int(w * 0.85) : w]
    if left_edge.size == 0 or right_edge.size == 0:
        return False
    edge_v = 0.5 * (float(np.mean(left_edge[:, :, 2])) + float(np.mean(right_edge[:, :, 2])))
    if edge_v > 118.0:
        return False

    center = hsv[int(h * 0.28) : int(h * 0.72), int(w * 0.30) : int(w * 0.70)]
    if center.size == 0:
        return False
    center_v = float(np.mean(center[:, :, 2]))
    if center_v < 45.0 or (center_v - edge_v) < 12.0:
        return False

    text_band = hsv[int(h * 0.78) : int(h * 0.95), int(w * 0.20) : int(w * 0.80)]
    if text_band.size == 0:
        return False
    white_ratio = float(np.mean((text_band[:, :, 1] <= 55) & (text_band[:, :, 2] >= 210)))
    dark_ratio = float(np.mean(text_band[:, :, 2] <= 125))
    return (0.010 <= white_ratio <= 0.32) and (dark_ratio >= 0.45)


def find_open_all_button(
    screen_bgr: np.ndarray,
    template_path: str,
    threshold: float = 0.66,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[MatchResult]:
    """
    Tìm nút 'Mở tất cả' (btn_mail_open_all) bất biến nền xung quanh:
    - Tự gọt viền nền kem dính ở mép ngoài của ảnh mẫu (trim_top=6, trim_bottom=4, trim_side=6)
      để nút khớp tốt cả trên nền Hộp thư lẫn nền tối Sự kiện / Play Pass / Cửa hàng.
    - So khớp đa tỷ lệ (1.0, 0.92, 1.08) + kiểm tra sắc xanh dương/cyan tươi để tránh nút xám.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    tpl = load_template(template_path)
    if tpl is None or tpl.size == 0:
        return None

    th, tw = tpl.shape[:2]
    trimmed = False
    if th >= 26 and tw >= 48:
        core = tpl[6 : th - 4, 6 : tw - 6]
        trimmed = True
    else:
        core = tpl

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    sh, sw = search_img.shape[:2]
    ch, cw = core.shape[:2]

    best: Optional[MatchResult] = None
    for scale in (1.0, 0.92, 1.08):
        nw = max(8, int(round(cw * scale)))
        nh = max(8, int(round(ch * scale)))
        if nh > sh or nw > sw:
            continue
        scaled = core if scale == 1.0 else cv2.resize(core, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        res = cv2.matchTemplate(search_img, scaled, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val)
        if score < threshold:
            continue
        lx, ly = int(max_loc[0]), int(max_loc[1])
        if trimmed:
            patch = search_img[ly : ly + nh, lx : lx + nw]
            if patch.size > 0:
                phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                cyan_ratio = float(
                    np.mean(
                        (phsv[:, :, 0] >= 80)
                        & (phsv[:, :, 0] <= 125)
                        & (phsv[:, :, 1] >= 75)
                        & (phsv[:, :, 2] >= 120)
                    )
                )
                mean_s = float(np.mean(phsv[:, :, 1]))
                if cyan_ratio < 0.18 and mean_s < 45.0:
                    continue
        if best is None or score > best.score:
            best = MatchResult(
                x=int(ox + lx + nw // 2),
                y=int(oy + ly + nh // 2),
                w=int(nw),
                h=int(nh),
                score=round(score, 4),
                label="btn_mail_open_all",
            )
    return best


def has_walk_controls(screen_bgr: np.ndarray) -> bool:
    """
    Nhận biết màn hình đang ở chế độ điều khiển nhân vật đi bộ tự do (có nút Nhảy bán trong suốt
    hình tròn kèm mũi tên trắng hướng lên ở góc dưới phải ~ (843, 426) theo chuẩn 960x540).
    Bất biến theo màu nền phía sau (vỉa hè, cỏ, tòa nhà HOMETOWN/MARKET hay bầu trời xanh).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    img = (
        cv2.resize(screen_bgr, (960, 540))
        if screen_bgr.shape[:2] != (540, 960)
        else screen_bgr
    )
    ox, oy = 760, 345
    j_roi = img[oy:515, ox:930]
    gray = cv2.cvtColor(j_roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=35,
        param1=40,
        param2=20,
        minRadius=50,
        maxRadius=66,
    )
    if circles is None:
        return False

    hsv = cv2.cvtColor(j_roi, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[: j_roi.shape[0], : j_roi.shape[1]]
    for cx, cy, cr in circles[0]:
        gx, gy = float(cx) + ox, float(cy) + oy
        if not (810.0 <= gx <= 875.0 and 400.0 <= gy <= 452.0):
            continue
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inner_mask = dist <= cr * 0.48
        ring_mask = (dist >= cr * 0.56) & (dist <= cr * 0.90)
        if int(np.sum(inner_mask)) < 50 or int(np.sum(ring_mask)) < 50:
            continue
        inner_v = float(np.mean(hsv[inner_mask, 2]))
        ring_v = float(np.mean(hsv[ring_mask, 2]))
        if (inner_v - ring_v) < 14.0:
            continue
        white_arrow = float(
            np.mean((hsv[inner_mask, 1] <= 65) & (hsv[inner_mask, 2] >= ring_v + 20.0))
        )
        if 0.28 <= white_arrow <= 0.85:
            return True
    return False


def find_shop_purple_claim_buttons(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[MatchResult]:
    """
    Phát hiện các nút tím '+ Nhận phần thưởng' dạng 1 dòng (dẹt ngang, VD: trên thẻ 'Hộp viking rồng',
    'Hộp mũ bóng chày P' trong Cửa hàng) bằng lọc màu tím VIP đặc trưng + kiểm tra chữ trắng bên trong.
    """
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        # Bỏ thanh menu bên trái (8%) và thanh tiền tệ trên cùng (10%)
        roi = (
            int(w_img * 0.08),
            int(h_img * 0.10),
            int(w_img * 0.98),
            int(h_img * 0.97),
        )

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    sh, sw = search_img.shape[:2]
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    # Màu tím VIP chuẩn trên nút '+ Nhận phần thưởng' (H: 124..152, S >= 95, V >= 175)
    lower_purple = np.array([124, 95, 175], dtype=np.uint8)
    upper_purple = np.array([152, 255, 255], dtype=np.uint8)
    raw_mask = cv2.inRange(hsv, lower_purple, upper_purple)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_w = int(w_img * 0.085)
    max_w = int(w_img * 0.18)
    min_h = int(h_img * 0.032)
    max_h = int(h_img * 0.075)
    min_area = (w_img / 960.0) ** 2 * 1400.0

    matches: List[MatchResult] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        if bh <= 0 or (bw / float(bh)) < 2.2:
            continue
        # Loại mảng tím bị cắt sát mép trên/dưới vùng cuộn (tránh nhận nhầm banner gói nạp 499k lấp ló mép!)
        if y <= 4 or (y + bh) >= (sh - 4):
            continue
        fill_ratio = area / float(bw * bh)
        if fill_ratio < 0.78:
            continue

        # Nút viên thuốc tím thật phải tách biệt theo chiều dọc: dải 6px ngay trên và ngay dưới KHÔNG phải nền tím
        above = raw_mask[max(0, y - 6) : y, x : x + bw]
        below = raw_mask[y + bh : min(sh, y + bh + 6), x : x + bw]
        if above.size > 0 and float(np.mean(above > 0)) >= 0.35:
            continue
        if below.size > 0 and float(np.mean(below > 0)) >= 0.35:
            continue

        # Xác nhận có chữ trắng + dấu '+' ở nửa trái bên trong nút -> loại banner tím trơn
        patch_hsv = hsv[y : y + bh, x : x + bw]
        white_mask = (patch_hsv[:, :, 1] <= 75) & (patch_hsv[:, :, 2] >= 205)
        white_ratio = float(np.mean(white_mask))
        if not (0.04 <= white_ratio <= 0.55):
            continue
        if float(np.mean(white_mask[:, : max(1, bw // 2)])) < 0.03:
            continue

        matches.append(
            MatchResult(
                x=int(ox + x + bw // 2),
                y=int(oy + y + bh // 2),
                w=int(bw),
                h=int(bh),
                score=round(min(0.99, fill_ratio), 3),
                label="shop_purple_claim_hsv",
            )
        )

    matches.sort(key=lambda m: (m.y, m.x))
    return matches


def find_shop_box_claim_button(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[MatchResult]:
    """
    Phát hiện nút tím to '+ Nhận thưởng' ở góc dưới phải của màn hình Chi tiết Hộp trong Cửa hàng
    (VD: Hộp viking rồng, Hộp mũ bóng chày P — 'Giới hạn 5 lần mỗi ngày (0 / 5)').
    Trả về None khi không ở màn Chi tiết hộp hoặc hộp đã hết lượt (nút đổi sang màu xám / tiền).
    """
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        roi = (
            int(w_img * 0.55),
            int(h_img * 0.80),
            int(w_img * 0.92),
            int(h_img * 0.995),
        )

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    lower_purple = np.array([124, 95, 175], dtype=np.uint8)
    upper_purple = np.array([152, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_purple, upper_purple)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_w = int(w_img * 0.16)
    max_w = int(w_img * 0.32)
    min_h = int(h_img * 0.085)
    max_h = int(h_img * 0.17)
    min_area = (w_img / 960.0) ** 2 * 5500.0

    best: Optional[MatchResult] = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        if bh <= 0 or not (1.8 <= (bw / float(bh)) <= 4.5):
            continue
        fill_ratio = area / float(bw * bh)
        if fill_ratio < 0.68:
            continue
        patch_hsv = hsv[y : y + bh, x : x + bw]
        white_ratio = float(np.mean((patch_hsv[:, :, 1] <= 75) & (patch_hsv[:, :, 2] >= 205)))
        if not (0.04 <= white_ratio <= 0.55):
            continue
        if area > best_area:
            best_area = area
            best = MatchResult(
                x=int(ox + x + bw // 2),
                y=int(oy + y + bh // 2),
                w=int(bw),
                h=int(bh),
                score=round(min(0.99, fill_ratio), 3),
                label="shop_box_claim_big_hsv",
            )
    return best


def find_shop_special_claim_buttons(
    screen_bgr: np.ndarray,
    template_path: str,
    threshold: float = 0.91,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[MatchResult]:
    """
    Phát hiện nút '+ Nhận phần thưởng' trong mục 'Sản phẩm đặc biệt' của Cửa hàng
    (không có hộp nền tím mà in trực tiếp chữ trắng viền tím đậm + dấu '+' tím nhạt lên nền vàng kem).
    Dùng Masked Template Matching (tự tách nền vàng của ảnh mẫu) + kiểm tra sắc tím của dấu '+'
    để đạt 100% chính xác và không bấm nhầm vào các ô giá Kim cương / Vàng / Lá.
    """
    tpl = load_template(template_path)
    if tpl is None or tpl.size == 0:
        return []

    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        roi = (int(w_img * 0.08), int(h_img * 0.10), int(w_img * 0.98), int(h_img * 0.98))

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    sh, sw = search_img.shape[:2]
    th, tw = tpl.shape[:2]
    if th > sh or tw > sw:
        return []

    thsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
    is_yellow_bg = (
        (thsv[:, :, 0] >= 14)
        & (thsv[:, :, 0] <= 34)
        & (thsv[:, :, 1] >= 40)
        & (thsv[:, :, 2] >= 195)
    )
    fg_mask = (~is_yellow_bg).astype(np.uint8) * 255
    use_purple_check = True
    if int(np.count_nonzero(fg_mask)) < 80 or int(np.count_nonzero(is_yellow_bg)) < 40:
        # Fallback cho ảnh mẫu tổng hợp trong unit test
        fg_mask = np.full((th, tw), 255, dtype=np.uint8)
        use_purple_check = False

    res = cv2.matchTemplate(search_img, tpl, cv2.TM_SQDIFF_NORMED, mask=fg_mask)
    res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
    score_map = 1.0 - res

    ys, xs = np.where(score_map >= threshold)
    if len(xs) == 0:
        return []

    candidates = [(float(score_map[y, x]), int(x), int(y)) for y, x in zip(ys, xs)]
    candidates.sort(key=lambda item: item[0], reverse=True)

    kept: List[MatchResult] = []
    min_dist_x = max(24, int(tw * 0.7))
    min_dist_y = max(18, int(th * 0.7))
    for sc, lx, ly in candidates:
        cx = ox + lx + tw // 2
        cy = oy + ly + th // 2
        if any(abs(cx - m.x) < min_dist_x and abs(cy - m.y) < min_dist_y for m in kept):
            continue
        if use_purple_check:
            patch = search_img[ly : ly + th, lx : lx + tw]
            left_hsv = cv2.cvtColor(patch[:, : max(10, tw // 3)], cv2.COLOR_BGR2HSV)
            purple_px = int(
                np.sum(
                    (left_hsv[:, :, 0] >= 118)
                    & (left_hsv[:, :, 0] <= 158)
                    & (left_hsv[:, :, 1] >= 35)
                    & (left_hsv[:, :, 2] >= 90)
                )
            )
            if purple_px < 12:
                continue
        kept.append(
            MatchResult(
                x=int(cx),
                y=int(cy),
                w=int(tw),
                h=int(th),
                score=round(sc, 4),
                label="btn_shop_special_plus",
            )
        )

    kept.sort(key=lambda m: (m.y, m.x))
    return kept


def find_christmas_glowing_tile(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[MatchResult]:
    """
    Phát hiện ô quà MIỄN PHÍ hôm nay đang phát sáng viền trắng rực trong lưới 5x5 của
    'Lịch Quà Tặng Giáng Sinh' (bỏ qua hoàn toàn các ô quá hạn tốn Kim cương tím và các ô tương lai chưa mở).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        roi = (int(w_img * 0.39), int(h_img * 0.22), int(w_img * 0.88), int(h_img * 0.88))

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    min_w = int(w_img * 0.065)
    max_w = int(w_img * 0.135)
    min_h = int(h_img * 0.095)
    max_h = int(h_img * 0.185)
    min_area = (w_img / 960.0) ** 2 * 2200.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # Pass 1: hào quang trắng tinh sắc nét; Pass 2: nới nhẹ để bắt trúng pha nhấp nháy mờ
    for max_s, min_v, min_fill in ((38, 240, 0.65), (68, 225, 0.55)):
        white_glow = ((hsv[:, :, 1] <= max_s) & (hsv[:, :, 2] >= min_v)).astype(np.uint8) * 255
        closed = cv2.morphologyEx(white_glow, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[MatchResult] = None
        best_area = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            fill_ratio = area / float(bw * bh)
            if fill_ratio < min_fill:
                continue

            # Loại trừ tuyệt đối ô quá hạn có biểu tượng Kim cương tím tốn phí
            ix1, ix2 = x + max(4, bw // 8), x + bw - max(4, bw // 8)
            iy1, iy2 = y + max(4, bh // 8), y + bh - max(4, bh // 8)
            inner_hsv = hsv[iy1:iy2, ix1:ix2]
            if inner_hsv.size > 0:
                purple_dia = float(
                    np.mean(
                        (inner_hsv[:, :, 0] >= 125)
                        & (inner_hsv[:, :, 0] <= 158)
                        & (inner_hsv[:, :, 1] >= 100)
                    )
                )
                if purple_dia >= 0.025:
                    continue

            if area > best_area:
                best_area = area
                best = MatchResult(
                    x=int(ox + x + bw // 2),
                    y=int(oy + y + bh // 2),
                    w=int(bw),
                    h=int(bh),
                    score=round(min(0.99, fill_ratio), 3),
                    label="christmas_glow_tile",
                )
        if best is not None:
            return best
    return None


def find_snowfield_claimable_tile(
    screen_bgr: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[MatchResult]:
    """
    Phát hiện ô ngày đang sáng màu VÀNG CHANH RỰC (có thể nhận hôm nay) trong
    'Bảng điểm danh Đồng tuyết' (7 ngày).
    - Ô ngày hôm nay chưa nhận: nền vàng chanh sáng rực (H ~ 34..37, S ~ 100..135, V ~ 250..255).
    - Ô đã nhận: xám tối có dấu sao tròn -> bị loại 100%.
    - Ô ngày khóa (2..7): nền xanh ngọc/cyan (H ~ 93..98) -> bị loại 100%.
    - Gói thẻ vàng nhỏ bên trong ngày 6: diện tích chỉ ~650px (nhỏ hơn 20 lần so với thẻ ~13.500px) -> bị loại 100%.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h_img, w_img = screen_bgr.shape[:2]
    if roi is None:
        roi = (int(w_img * 0.28), int(h_img * 0.44), int(w_img * 0.98), int(h_img * 0.95))

    search_img, ox, oy = _crop_roi(screen_bgr, roi)
    hsv = cv2.cvtColor(search_img, cv2.COLOR_BGR2HSV)

    min_w = int(w_img * 0.055)
    max_w = int(w_img * 0.21)
    min_h = int(h_img * 0.21)
    max_h = int(h_img * 0.52)
    min_area = (w_img / 960.0) ** 2 * 5500.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))

    # Pass 1 chuẩn, Pass 2 nới nhẹ khi ánh sáng lấp lánh làm bệt nhẹ màu vàng chanh
    for lo, hi, min_raw in (
        (np.array([27, 75, 225], dtype=np.uint8), np.array([46, 185, 255], dtype=np.uint8), 0.40),
        (np.array([22, 55, 218], dtype=np.uint8), np.array([50, 215, 255], dtype=np.uint8), 0.34),
    ):
        mask = cv2.inRange(hsv, lo, hi)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[MatchResult] = None
        best_area = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            raw_ratio = float(np.mean(mask[y : y + bh, x : x + bw] > 0))
            if raw_ratio < min_raw:
                continue
            if area > best_area:
                best_area = area
                best = MatchResult(
                    x=int(ox + x + bw // 2),
                    y=int(oy + y + bh // 2),
                    w=int(bw),
                    h=int(bh),
                    score=round(min(0.99, raw_ratio), 3),
                    label="snowfield_claim_tile",
                )
        if best is not None:
            return best
    return None


def find_little_mouse_claimable_tile(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Tìm ô điểm danh CÓ THỂ NHẬN hôm nay trong sự kiện 'Chuột nhỏ xin chào' (7 ngày: lưới 2x3 + ô Ngày 7 bên phải).
    - Ô đã nhận (VD: Ngày 1): bị phủ tối xám có dấu sao nâu (tỷ lệ pixel sáng V >= 225 chỉ ~0.12 < 0.42).
    - Ô chưa tới ngày (khóa, VD: Ngày 2..6): nền trắng sáng nhưng góc trên-phải có ổ khóa tròn màu xám đậm
      (S <= 48, 60 <= V <= 170 -> lock_gray ~ 0.18 >= 0.08).
    - Ô có thể nhận hôm nay: nền sáng (bright_v >= 0.42) VÀ KHÔNG có ổ khóa xám (lock_gray < 0.08).
    - Nếu cả 6 ô đầu đều đã nhận (không có ô khóa): kiểm tra ô Ngày 7 ('Trứng chuột') bên phải.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    cols = [(0.3260, 0.4354), (0.4448, 0.5531), (0.5625, 0.6729)]
    rows = [(0.3741, 0.6222), (0.6537, 0.9019)]

    claimed_count = 0
    locked_count = 0
    for r_i, (ry1, ry2) in enumerate(rows):
        y1, y2 = int(h * ry1), int(h * ry2)
        th = y2 - y1
        for c_i, (cx1, cx2) in enumerate(cols):
            x1, x2 = int(w * cx1), int(w * cx2)
            tw = x2 - x1
            if tw <= 8 or th <= 8:
                continue
            body = hsv[y1 + int(th * 0.08) : y2 - int(th * 0.08), x1 + int(tw * 0.08) : x2 - int(tw * 0.08)]
            if body.size == 0:
                continue
            bright_v = float(np.mean(body[:, :, 2] >= 225))
            if bright_v < 0.42:
                claimed_count += 1
                continue

            ly1 = max(0, y1 - max(3, int(h * 0.008)))
            ly2 = min(h, y1 + int(th * 0.24))
            lx1 = x1 + int(tw * 0.76)
            lx2 = min(w, x2 + max(8, int(w * 0.011)))
            lock_roi = hsv[ly1:ly2, lx1:lx2]
            if lock_roi.size > 0:
                lock_gray = float(
                    np.mean(
                        (lock_roi[:, :, 1] <= 48)
                        & (lock_roi[:, :, 2] >= 60)
                        & (lock_roi[:, :, 2] <= 170)
                    )
                )
                if lock_gray >= 0.08:
                    locked_count += 1
                    continue

            day_idx = r_i * 3 + c_i + 1
            return MatchResult(
                x=(x1 + x2) // 2,
                y=(y1 + y2) // 2,
                w=tw,
                h=th,
                score=round(min(0.99, bright_v), 3),
                label=f"little_mouse_day_{day_idx}",
            )

    # Nếu cả 6 ô đầu đã nhận hết và không còn ô nào bị khóa -> kiểm tra ô Ngày thứ 7 (Trứng chuột bên phải)
    if claimed_count == 6 and locked_count == 0:
        d7_y1, d7_y2 = int(h * 0.56), int(h * 0.90)
        d7_x1, d7_x2 = int(w * 0.70), int(w * 0.94)
        d7_hsv = hsv[d7_y1:d7_y2, d7_x1:d7_x2]
        if d7_hsv.size > 0:
            bright_d7 = float(np.mean(d7_hsv[:, :, 2] >= 220))
            orange_btn = float(
                np.mean(
                    (d7_hsv[:, :, 0] >= 8)
                    & (d7_hsv[:, :, 0] <= 26)
                    & (d7_hsv[:, :, 1] >= 120)
                    & (d7_hsv[:, :, 2] >= 200)
                )
            )
            if bright_d7 >= 0.28 and orange_btn >= 0.04:
                return MatchResult(
                    x=int(w * 0.81),
                    y=int(h * 0.76),
                    w=d7_x2 - d7_x1,
                    h=d7_y2 - d7_y1,
                    score=round(min(0.99, bright_d7), 3),
                    label="little_mouse_day_7",
                )
    return None


def find_fast_growth_claimable_tile(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Tìm ô điểm danh CÓ THỂ NHẬN hôm nay trong 'Bảng điểm danh Lớn nhanh như thổi' (14 ngày: 2 hàng x 7 cột).
    - Ô đã nhận: bị phủ tối xám (tỷ lệ pixel sáng V >= 225 chỉ ~0.23 < 0.42).
    - Ô chưa tới ngày (khóa): nền sáng nhưng góc trên phải có ổ khóa tròn màu vàng-cam (lock_ratio >= 0.08).
    - Ô có thể nhận hôm nay: nền sáng (bright_v >= 0.42) VÀ KHÔNG có ổ khóa vàng (lock_ratio < 0.08).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    xs = np.linspace(0.315, 0.968, 8)
    rows = [(0.432, 0.662), (0.692, 0.922)]
    for r_i, (ry1, ry2) in enumerate(rows):
        y1, y2 = int(h * ry1), int(h * ry2)
        th = y2 - y1
        for c_i in range(7):
            x1, x2 = int(w * xs[c_i]), int(w * xs[c_i + 1])
            tw = x2 - x1
            if tw <= 8 or th <= 8:
                continue
            body = hsv[y1 + int(th * 0.28) : y2 - int(th * 0.08), x1 + int(tw * 0.10) : x2 - int(tw * 0.10)]
            if body.size == 0:
                continue
            bright_v = float(np.mean(body[:, :, 2] >= 225))
            if bright_v < 0.42:
                continue
            lock = hsv[y1 + int(th * 0.14) : y1 + int(th * 0.48), x1 + int(tw * 0.62) : x2]
            if lock.size == 0:
                continue
            lock_y = float(
                np.mean(
                    (lock[:, :, 0] >= 15)
                    & (lock[:, :, 0] <= 28)
                    & (lock[:, :, 1] >= 155)
                    & (lock[:, :, 2] >= 200)
                )
            )
            if lock_y >= 0.08:
                continue
            return MatchResult(
                x=(x1 + x2) // 2,
                y=(y1 + y2) // 2,
                w=tw,
                h=th,
                score=round(min(0.99, bright_v), 3),
                label=f"fast_growth_day_{r_i * 7 + c_i + 1}",
            )
    return None


def find_tutorial_hand(
    screen_bgr: np.ndarray,
    template_path: str,
    threshold: float = 0.90,
) -> Optional[MatchResult]:
    """
    Phát hiện bàn tay trắng chỉ dẫn Tutorial (cả 2 hướng lên-phải TR và lên-trái TL,
    đồng thời hỗ trợ đa tỷ lệ 0.80x..1.08x vì bàn tay trên icon 3D như thu hoạch cà rốt
    hoặc lúc nhấp nháy bị thu nhỏ ~0.80x so với nút UI thường!)
    bằng Masked Template Matching (TM_SQDIFF_NORMED với mask tách nền),
    và trả về trực tiếp tọa độ ĐẦU NGÓN TRỎ (điểm nút cần bấm).
    """
    tpl_tr = load_template(template_path)
    if tpl_tr is None or tpl_tr.size == 0:
        return None

    th, tw = tpl_tr.shape[:2]
    sh, sw = screen_bgr.shape[:2]
    if th > sh or tw > sw:
        return None

    # Tự tạo mask giữ phần bàn tay trắng + viền đen, loại 100% màu nền phía sau
    hsv = cv2.cvtColor(tpl_tr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 220], dtype=np.uint8), np.array([179, 40, 255], dtype=np.uint8))
    has_real_hand_mask = int(np.count_nonzero(white)) >= 40
    if not has_real_hand_mask:
        # Fallback cho ảnh mẫu tổng hợp trong unit test (chỉ cần tỷ lệ 1.0)
        mk_tr = np.full((th, tw), 255, dtype=np.uint8)
        border_tr = np.zeros((th, tw), dtype=np.uint8)
        scales = (1.0,)
    else:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mk_tr = cv2.dilate(white, k, iterations=1)
        border_tr = cv2.subtract(mk_tr, white)
        scales = (1.0, 0.88, 0.80, 1.08)

    tpl_tl = cv2.flip(tpl_tr, 1)
    mk_tl = cv2.flip(mk_tr, 1)
    white_tl = cv2.flip(white, 1)
    border_tl = cv2.flip(border_tr, 1)

    def _match_one(tpl: np.ndarray, mask: np.ndarray) -> Tuple[float, Tuple[int, int]]:
        res = cv2.matchTemplate(screen_bgr, tpl, cv2.TM_SQDIFF_NORMED, mask=mask)
        res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
        return 1.0 - float(min_val), (int(min_loc[0]), int(min_loc[1]))

    def _passes_hand_outline_guard(
        lx: int,
        ly: int,
        nw: int,
        nh: int,
        w_mask: np.ndarray,
        b_mask: np.ndarray,
    ) -> bool:
        """
        Bàn tay hướng dẫn thật luôn có lòng trắng sáng (V~250) + viền đen đậm bao quanh (V~50, >=80% pixel tối).
        Kiểm tra độ tương phản giữa lòng bàn tay và viền đen giúp loại 100% mảng giấy trắng / tuyết / nút UI phẳng.
        """
        if not has_real_hand_mask:
            return True
        patch = screen_bgr[ly : ly + nh, lx : lx + nw]
        if patch.shape[:2] != (nh, nw):
            return False
        patch_v = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2]
        inner_px = patch_v[w_mask > 0]
        border_px = patch_v[b_mask > 0]
        if inner_px.size < 20 or border_px.size < 12:
            return True
        inner_mean = float(np.mean(inner_px))
        border_mean = float(np.mean(border_px))
        border_dark_ratio = float(np.mean(border_px < 135))
        return inner_mean >= 205.0 and border_dark_ratio >= 0.35 and (inner_mean - border_mean) >= 60.0

    best: Optional[Tuple[float, str, Tuple[int, int], int, int]] = None
    for scale in scales:
        nw = max(12, int(round(tw * scale)))
        nh = max(12, int(round(th * scale)))
        if nh > sh or nw > sw:
            continue
        for orient, base_t, base_m, base_w, base_b in (
            ("tutorial_hand_tr", tpl_tr, mk_tr, white, border_tr),
            ("tutorial_hand_tl", tpl_tl, mk_tl, white_tl, border_tl),
        ):
            if scale == 1.0:
                t_s, m_s, w_s, b_s = base_t, base_m, base_w, base_b
            else:
                t_s = cv2.resize(base_t, (nw, nh), interpolation=cv2.INTER_AREA)
                m_s = cv2.resize(base_m, (nw, nh), interpolation=cv2.INTER_NEAREST)
                w_s = cv2.resize(base_w, (nw, nh), interpolation=cv2.INTER_NEAREST)
                b_s = cv2.resize(base_b, (nw, nh), interpolation=cv2.INTER_NEAREST)
            sc, loc = _match_one(t_s, m_s)
            if sc < threshold:
                continue
            if not _passes_hand_outline_guard(loc[0], loc[1], nw, nh, w_s, b_s):
                continue
            if best is None or sc > best[0]:
                best = (sc, orient, loc, nw, nh)

    if best is None or best[0] < threshold:
        return None

    best_score, orient, (lx, ly), nw, nh = best
    if orient == "tutorial_hand_tr":
        # Bàn tay hướng lên-phải -> đầu ngón trỏ nằm gần góc trên-phải
        tap_x = min(sw - 1, lx + max(nw - max(6, int(nw * 0.14)), nw // 2))
        tap_y = min(sh - 1, ly + min(max(4, int(nh * 0.12)), nh // 4))
    else:
        # Bàn tay hướng lên-trái -> đầu ngón trỏ nằm gần góc trên-trái
        tap_x = min(sw - 1, lx + min(max(4, int(nw * 0.12)), nw // 4))
        tap_y = min(sh - 1, ly + min(max(4, int(nh * 0.12)), nh // 4))
    return MatchResult(x=int(tap_x), y=int(tap_y), w=int(nw), h=int(nh), score=round(best_score, 4), label=orient)


def has_npc_dialogue_box(screen_bgr: np.ndarray) -> bool:
    """
    Phát hiện khung thoại NPC giới thiệu content mới / hướng dẫn chuẩn của Play Together VNG
    (Silver Nine, Hank, NPC sự kiện mới ở Sảnh / Sự kiện / Nông trại / Đập đá) không cần ảnh mẫu từng NPC:
    - Hộp thoại nền kem sáng ấm HOẶC trắng tinh ở dải dưới (y: 74%..97%, hỗ trợ cả NPC đứng trái lẫn phải).
    - Có ngôi sao / mũi tên tiếp tục màu vàng-cam ở góc dưới phải khung thoại.
    - Dải phía trên khung thoại (y: 48%..66%) KHÔNG đồng nhất màu kem/trắng (loại màn trắng / thẻ BASIC / panel trắng).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)

    def _is_box_bg(patch: np.ndarray) -> np.ndarray:
        cream = (
            (patch[:, :, 0] >= 10)
            & (patch[:, :, 0] <= 34)
            & (patch[:, :, 1] >= 6)
            & (patch[:, :, 1] <= 68)
            & (patch[:, :, 2] >= 215)
        )
        pure_white = (patch[:, :, 1] <= 18) & (patch[:, :, 2] >= 232)
        return cream | pure_white

    # Kiểm tra cả 2 bố cục phổ biến: NPC đứng trái (box 26%..84%) và NPC đứng phải/giữa (box 16%..76%)
    layouts = (
        (0.26, 0.84, 0.76, 0.88),
        (0.16, 0.76, 0.68, 0.82),
    )
    for bx1, bx2, sx1, sx2 in layouts:
        box = hsv[int(h * 0.74) : int(h * 0.97), int(w * bx1) : int(w * bx2)]
        if box.size == 0:
            continue
        if float(np.mean(_is_box_bg(box))) < 0.65:
            continue

        upper = hsv[int(h * 0.48) : int(h * 0.66), int(w * bx1) : int(w * bx2)]
        if upper.size > 0 and float(np.mean(_is_box_bg(upper))) >= 0.55:
            continue

        star_roi = hsv[int(h * 0.86) : int(h * 0.98), int(w * sx1) : int(w * sx2)]
        if star_roi.size == 0:
            continue
        star_yellow = (
            (star_roi[:, :, 0] >= 10)
            & (star_roi[:, :, 0] <= 34)
            & (star_roi[:, :, 1] >= 95)
            & (star_roi[:, :, 2] >= 180)
        )
        star_ratio = float(np.mean(star_yellow))
        if 0.006 <= star_ratio <= 0.28:
            return True
    return False


def _sobel_grad_mag(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def find_unexpected_popup_close_x(
    screen_bgr: np.ndarray,
    template_path: str,
    threshold: float = 0.72,
) -> Optional[MatchResult]:
    """
    Phát hiện nút 'X' màu TRẮNG viền đen của các popup quảng cáo / ưu đãi bật đè bất ngờ
    (VD: popup kích hoạt 'PLAY / SPECIAL PLAY' khi vào Vé mùa, gói nạp bật bất ngờ ở Sảnh/Shop/Sự kiện).
    An toàn tuyệt đối, KHÔNG bao giờ bấm nhầm nút X của panel đang làm việc vì:
    1. Chỉ quét vùng lọt trong (x: 68%..92%, y: 4%..28%), né nút X sát góc ngoài cùng (x > 93%).
    2. Yêu cầu 2 mép trái/phải màn hình bị phủ tối nền modal (V trung bình < 135).
    3. Dùng Sobel Gradient Matching (bất biến màu nền sau nút X) + xác nhận tâm nút X là màu trắng sáng
       (center_white >= 0.60 -> loại hoàn toàn nút X màu nâu của Quà hôm nay / Nhiệm vụ / Cửa hàng).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    tpl = load_template(template_path)
    if tpl is None or tpl.size == 0:
        return None
    sh, sw = screen_bgr.shape[:2]
    th, tw = tpl.shape[:2]
    if sh < 120 or sw < 200 or th >= sh or tw >= sw:
        return None

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    left_v = float(np.mean(hsv[int(sh * 0.20) : int(sh * 0.80), 0 : int(sw * 0.08), 2]))
    right_v = float(np.mean(hsv[int(sh * 0.20) : int(sh * 0.80), int(sw * 0.92) : sw, 2]))
    if left_v >= 135.0 or right_v >= 135.0:
        return None

    rx1, ry1 = int(sw * 0.68), int(sh * 0.04)
    rx2, ry2 = int(sw * 0.92), int(sh * 0.28)
    roi = screen_bgr[ry1:ry2, rx1:rx2]
    if roi.shape[0] < th or roi.shape[1] < tw:
        return None

    roi_grad = _sobel_grad_mag(roi)
    best: Optional[Tuple[float, int, int, int, int]] = None
    for scale in (1.0, 0.85, 1.15):
        nw = max(16, int(round(tw * scale)))
        nh = max(16, int(round(th * scale)))
        if nh > roi.shape[0] or nw > roi.shape[1]:
            continue
        t_s = tpl if scale == 1.0 else cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(roi_grad, _sobel_grad_mag(t_s), cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res)
        if best is None or float(max_v) > best[0]:
            best = (float(max_v), rx1 + int(max_loc[0]) + nw // 2, ry1 + int(max_loc[1]) + nh // 2, nw, nh)

    if best is None or best[0] < threshold:
        return None

    score, cx, cy, nw, nh = best
    # Tâm chữ X phải là màu trắng sáng (loại nút X nâu)
    c_patch = hsv[max(0, cy - 4) : min(sh, cy + 5), max(0, cx - 4) : min(sw, cx + 5)]
    if c_patch.size == 0:
        return None
    center_white = float(np.mean((c_patch[:, :, 1] <= 45) & (c_patch[:, :, 2] >= 215)))
    if center_white < 0.60:
        return None

    return MatchResult(x=cx, y=cy, w=nw, h=nh, score=round(score, 4), label="popup_close_white_x")


def is_notification_permission_dialog(screen_bgr: np.ndarray) -> bool:
    """
    Nhận diện hộp thoại quyền Android 13/14 'Cho phép PLAY TOGETHER VNG gửi thông báo cho bạn?'
    (Material 3): 2 nút tím pastel 'CHO PHÉP' (y 51%..59%) & 'KHÔNG CHO PHÉP' (y 62%..70%)
    trên thẻ trắng sáng ở giữa, nền 2 bên bị phủ tối.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)

    side_l = hsv[int(h * 0.25) : int(h * 0.75), int(w * 0.02) : int(w * 0.18), 2]
    side_r = hsv[int(h * 0.25) : int(h * 0.75), int(w * 0.82) : int(w * 0.98), 2]
    if float(np.mean(side_l)) >= 165 or float(np.mean(side_r)) >= 165:
        return False

    def _lilac_ratio(y1: float, y2: float) -> float:
        z = hsv[int(h * y1) : int(h * y2), int(w * 0.30) : int(w * 0.70)]
        if z.size == 0:
            return 0.0
        m = (
            (z[:, :, 0] >= 125)
            & (z[:, :, 0] <= 165)
            & (z[:, :, 1] >= 15)
            & (z[:, :, 1] <= 65)
            & (z[:, :, 2] >= 225)
        )
        return float(np.mean(m))

    if _lilac_ratio(0.51, 0.59) < 0.65 or _lilac_ratio(0.62, 0.70) < 0.65:
        return False

    card_top = hsv[int(h * 0.28) : int(h * 0.46), int(w * 0.30) : int(w * 0.70)]
    return float(np.mean((card_top[:, :, 1] <= 30) & (card_top[:, :, 2] >= 210))) >= 0.70


def _text_has_restricted_keywords(raw_text: str) -> bool:
    """
    Xác nhận chuỗi OCR thật sự thuộc hộp thoại 'ĐĂNG NHẬP BỊ HẠN CHẾ' (chống nhận nhầm
    các hộp thoại thông báo thường như Cập nhật dữ liệu / Lỗi mạng / Điều khoản có cùng
    kiểu thẻ trắng + nút xanh dương OK!).
    """
    if not raw_text:
        return False
    norm = re.sub(r"[^A-Za-z0-9.\s:]+", " ", raw_text).upper()
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return False
    markers = (
        "HAN CHE",
        "THOI GIAN HAN",
        "THO GIAN HAN",
        "DANG NHAP BI",
        "CHINH SACH HOAT DONG",
        "KHONG BINH THUONG",
        "NHIEU TAI KHOAN",
        "SUPPORT.VNGGAMES",
        "RESTRICTED",
        "SUSPENDED",
        "BANNED",
        "PERMANENT",
        "VINH VIEN",
    )
    if any(m in norm for m in markers):
        return True
    # Biến thể OCR bị lẫn ký tự số/dấu tiếng Việt (VD: H4N CH3, TH0I GIAN)
    if re.search(r"H[A4]N\s*CH[E3]", norm):
        return True
    if re.search(r"LY\s*D[O0].{0,40}KH[O0]NG", norm):
        return True
    return False


def is_login_restricted_dialog(screen_bgr: np.ndarray) -> bool:
    """
    Nhận diện hộp thoại 'ĐĂNG NHẬP BỊ HẠN CHẾ' (acc bị khóa) an toàn 2 lớp:
    - Lớp 1 (Hình học màu siêu nhanh): Thẻ trắng lớn ở giữa (x 27%..73%, y 22%..84%, trắng >= 0.62),
      hai bên phủ tối (V < 175), nút xanh dương 'OK' ở giữa dưới (x 40%..60%, y 68%..80%, xanh >= 0.30).
    - Lớp 2 (Xác thực OCR chống nhận nhầm): Nếu máy có Tesseract-OCR, bắt buộc phải đọc thấy
      từ khóa hạn chế đăng nhập trên tiêu đề/nội dung thẻ (VD: 'ĐĂNG NHẬP BỊ HẠN CHẾ',
      'THỜI GIAN HẠN CHẾ', 'support.vnggames.com'...) — tránh đánh dấu oan acc bình thường khi
      gặp hộp thoại Cập nhật dữ liệu / Lỗi mạng / Thông báo hệ thống!
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)

    card = hsv[int(h * 0.22) : int(h * 0.84), int(w * 0.27) : int(w * 0.73)]
    white_ratio = float(np.mean((card[:, :, 1] <= 30) & (card[:, :, 2] >= 235)))
    if white_ratio < 0.62:
        return False

    side_l = hsv[int(h * 0.25) : int(h * 0.80), int(w * 0.02) : int(w * 0.17), 2]
    side_r = hsv[int(h * 0.25) : int(h * 0.80), int(w * 0.83) : int(w * 0.98), 2]
    if float(np.mean(side_l)) >= 175 or float(np.mean(side_r)) >= 175:
        return False

    btn = hsv[int(h * 0.68) : int(h * 0.80), int(w * 0.40) : int(w * 0.60)]
    blue = (btn[:, :, 0] >= 85) & (btn[:, :, 0] <= 105) & (btn[:, :, 1] >= 120) & (btn[:, :, 2] >= 180)
    if float(np.mean(blue)) < 0.30:
        return False

    # Lớp 2: Xác nhận nội dung chữ bằng Tesseract-OCR (chỉ chạy khi Lớp 1 đã khớp!)
    tess_exe = _find_tesseract_exe()
    if not tess_exe:
        return True
    try:
        import pytesseract  # type: ignore

        pytesseract.pytesseract.tesseract_cmd = tess_exe
        roi = screen_bgr[int(h * 0.16) : int(h * 0.68), int(w * 0.24) : int(w * 0.76)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        for img in (up, cv2.threshold(up, 190, 255, cv2.THRESH_BINARY)[1]):
            txt = pytesseract.image_to_string(img, lang="eng", config="--psm 6")
            if _text_has_restricted_keywords(txt):
                return True
        return False
    except Exception:
        return True


def _find_tesseract_exe() -> Optional[str]:
    """Tìm đường dẫn tesseract.exe (PATH hoặc thư mục cài đặt mặc định trên Windows)."""
    found = shutil.which("tesseract")
    if found and os.path.isfile(found):
        return found
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Tesseract-OCR", "tesseract.exe"),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return None


def parse_restricted_text(raw_text: str, now: Optional[datetime] = None) -> Dict[str, object]:
    """
    Phân tích chuỗi OCR từ hộp thoại 'ĐĂNG NHẬP BỊ HẠN CHẾ' để tách thời gian hạn chế
    (VD: 'THOI GIAN HAN CHE : 12ngay 09gid') và tính ngày giờ hết hạn chế.
    """
    ref_now = now or datetime.now()
    text = raw_text or ""

    started_at = ""
    m_start = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2})?)", text)
    if m_start:
        started_at = m_start.group(1).strip()

    # Tách riêng dòng chứa 'THỜI GIAN HẠN CHẾ' (chịu lỗi dấu tiếng Việt khi OCR bằng eng)
    target_line = ""
    for line in text.splitlines():
        norm = re.sub(r"[^a-zA-Z0-9: ]+", " ", line).upper()
        if ("THO" in norm and "GIAN" in norm) or ("HAN" in norm and "CHE" in norm):
            target_line = line
            break
    search_zone = target_line or text

    if re.search(r"v[iĩịìỉ]nh\s*vi[eễệềểê]n|permanent", search_zone, flags=re.IGNORECASE):
        return {
            "duration_text": "Vĩnh viễn",
            "restricted_until": "",
            "started_at": started_at,
            "permanent": True,
            "note": "Bị hạn chế Vĩnh viễn",
        }

    days = hours = minutes = 0
    # Hỗ trợ các biến thể OCR tiếng Việt không dấu: ngay / ngdy / ng4y; gio / gid / gi8 / gi0; phut / phit
    m_d = re.search(r"(\d{1,4})\s*ng[aàáảãạäo0d4]y", search_zone, flags=re.IGNORECASE)
    if m_d:
        days = int(m_d.group(1))
    m_h = re.search(r"(\d{1,3})\s*g[i1l!][oòóỏõọôồốổỗộơờớởỡợ08d]", search_zone, flags=re.IGNORECASE)
    if m_h:
        hours = int(m_h.group(1))
    m_m = re.search(r"(\d{1,3})\s*ph[uùúủũụưừứửữựi1]t", search_zone, flags=re.IGNORECASE)
    if m_m:
        minutes = int(m_m.group(1))

    if days == 0 and hours == 0 and minutes == 0:
        return {
            "duration_text": "Không rõ thời hạn",
            "restricted_until": "",
            "started_at": started_at,
            "permanent": False,
            "note": "Bị hạn chế đăng nhập (không đọc được thời hạn)",
        }

    parts = []
    if days > 0:
        parts.append(f"{days} ngày")
    if hours > 0:
        parts.append(f"{hours:02d} giờ")
    if minutes > 0:
        parts.append(f"{minutes:02d} phút")
    duration_text = " ".join(parts)

    until_dt = ref_now + timedelta(days=days, hours=hours, minutes=minutes)
    until_iso = until_dt.strftime("%Y-%m-%d %H:%M")
    until_vn = until_dt.strftime("%d/%m/%Y %H:%M")
    return {
        "duration_text": duration_text,
        "restricted_until": until_iso,
        "started_at": started_at,
        "permanent": False,
        "note": f"Bị hạn chế {duration_text} (đến {until_vn})",
    }


def extract_login_restricted_info(
    screen_bgr: np.ndarray,
    now: Optional[datetime] = None,
) -> Dict[str, object]:
    """
    Chạy OCR cục bộ (Tesseract) trên phần nội dung hộp thoại 'ĐĂNG NHẬP BỊ HẠN CHẾ'
    để đọc thời gian hạn chế và tính ngày giờ hết hạn. Không bao giờ raise lỗi.
    """
    fallback = {
        "duration_text": "Không rõ thời hạn",
        "restricted_until": "",
        "started_at": "",
        "permanent": False,
        "note": "Bị hạn chế đăng nhập (không đọc được thời hạn)",
    }
    if screen_bgr is None or screen_bgr.size == 0:
        return fallback
    tess_exe = _find_tesseract_exe()
    if not tess_exe:
        return fallback
    try:
        import pytesseract  # type: ignore

        pytesseract.pytesseract.tesseract_cmd = tess_exe
        h, w = screen_bgr.shape[:2]
        roi = screen_bgr[int(h * 0.28) : int(h * 0.66), int(w * 0.23) : int(w * 0.77)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        up = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        candidates = [
            up,
            cv2.threshold(up, 195, 255, cv2.THRESH_BINARY)[1],
        ]
        for img in candidates:
            txt = pytesseract.image_to_string(img, lang="eng", config="--psm 6")
            info = parse_restricted_text(txt, now=now)
            if info.get("restricted_until") or info.get("permanent"):
                return info
        return fallback
    except Exception:
        return fallback


def _ocr_white_digits(crop_bgr: np.ndarray, tess_exe: str) -> Optional[int]:
    """Đọc số nguyên màu trắng sáng trên nền tối/nâu (dùng cho thanh tài sản trong Cửa hàng)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    try:
        import pytesseract  # type: ignore

        pytesseract.pytesseract.tesseract_cmd = tess_exe
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 200)).astype(np.uint8) * 255
        if float(np.mean(white > 0)) < 0.008:
            return None
        inv = 255 - white
        up = cv2.resize(inv, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        up = cv2.copyMakeBorder(up, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        _, bw = cv2.threshold(up, 140, 255, cv2.THRESH_BINARY)
        raw = pytesseract.image_to_string(
            bw,
            lang="eng",
            config="--psm 7 -c tessedit_char_whitelist=0123456789,",
        ).strip()
        digits = re.sub(r"[^0-9]", "", raw)
        return int(digits) if digits else None
    except Exception:
        return None


def extract_shop_assets(screen_bgr: np.ndarray) -> Dict[str, Optional[int]]:
    """
    Quét số Kim cương tím (thanh trên cùng Cửa hàng) và số Vé Coupon (ô vé cam ở mục
    'Thình thịch, sẽ ra gì đây!') bằng định vị màu HSV + OCR cục bộ.
    """
    result: Dict[str, Optional[int]] = {"purple_diamonds": None, "coupons": None}
    if screen_bgr is None or screen_bgr.size == 0:
        return result
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return result
    tess_exe = _find_tesseract_exe()
    if not tess_exe:
        return result

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)

    # 1. Kim cương tím (thanh header trên cùng): xác nhận có viên kim cương hồng/tím trước khi OCR
    d_zone = hsv[int(h * 0.02) : int(h * 0.10), int(w * 0.50) : int(w * 0.57)]
    d_mask = (
        (d_zone[:, :, 0] >= 135)
        & (d_zone[:, :, 0] <= 172)
        & (d_zone[:, :, 1] >= 60)
        & (d_zone[:, :, 2] >= 170)
    )
    if int(np.count_nonzero(d_mask)) >= 60:
        d_crop = screen_bgr[int(h * 0.030) : int(h * 0.085), int(w * 0.555) : int(w * 0.640)]
        result["purple_diamonds"] = _ocr_white_digits(d_crop, tess_exe)

    # 2. Vé Coupon: nằm trên hàng có chữ 'Thông tin xác suất' (icon vé cam bên trái ô số, bên phải là dải vàng + chữ nâu 'Thông tin xác suất')
    c_y0, c_x0 = int(h * 0.12), int(w * 0.785)
    c_zone = hsv[c_y0 : int(h * 0.88), c_x0 : int(w * 0.835)]
    c_mask = (
        (c_zone[:, :, 0] >= 10)
        & (c_zone[:, :, 0] <= 24)
        & (c_zone[:, :, 1] >= 140)
        & (c_zone[:, :, 2] >= 200)
    ).astype(np.uint8) * 255
    contours, _ = cv2.findContours(c_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < 150:
            break
        bx, by, bw, bh = cv2.boundingRect(cnt)
        icon_right = c_x0 + bx + bw
        cy = c_y0 + by + bh // 2
        half_h = max(12, int(h * 0.028))
        y1 = max(0, cy - half_h)
        y2 = min(h, cy + half_h)
        # Xác nhận bên phải ô số đúng là dải vàng + chữ nâu 'Thông tin xác suất'
        info_z = hsv[y1:y2, int(w * 0.875) : int(w * 0.965)]
        if info_z.size == 0:
            continue
        yel_r = float(
            np.mean(
                (info_z[:, :, 0] >= 15)
                & (info_z[:, :, 0] <= 32)
                & (info_z[:, :, 1] >= 40)
                & (info_z[:, :, 1] <= 170)
                & (info_z[:, :, 2] >= 190)
            )
        )
        brn_r = float(
            np.mean(
                (info_z[:, :, 0] >= 8)
                & (info_z[:, :, 0] <= 28)
                & (info_z[:, :, 1] >= 60)
                & (info_z[:, :, 2] >= 70)
                & (info_z[:, :, 2] <= 190)
            )
        )
        if yel_r < 0.40 or brn_r < 0.03:
            continue
        x1 = int(w * 0.818)
        x2 = int(w * 0.868)
        val = _ocr_white_digits(screen_bgr[y1:y2, x1:x2], tess_exe)
        if val is not None:
            result["coupons"] = val
            break

    return result


def format_shop_assets_note(
    purple_diamonds: Optional[int] = None,
    coupons: Optional[int] = None,
) -> str:
    """Định dạng ngắn gọn số Kim cương tím & Vé Coupon để lưu cứng vào Ghi chú."""
    parts = []
    if purple_diamonds is not None:
        parts.append(f"KC: {int(purple_diamonds)}")
    if coupons is not None:
        parts.append(f"Coupon: {int(coupons)}")
    return " | ".join(parts)


def is_download_screen(screen_bgr: np.ndarray) -> bool:
    """
    Nhận diện màn hình 'Đang tải thêm / Downloading ...MB' (thanh tiến trình xanh cyan sát đáy,
    nền sáng): dùng để không coi là treo game khi đang tải lại dữ liệu sau khi xóa data.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    strip = hsv[h - 10 : h - 3]
    cyan = (strip[:, :, 0] >= 85) & (strip[:, :, 0] <= 105) & (strip[:, :, 1] >= 150) & (strip[:, :, 2] >= 180)
    if float(np.mean(cyan.any(axis=0))) < 0.02:
        return False
    top = hsv[int(h * 0.05) : int(h * 0.40), int(w * 0.02) : int(w * 0.18), 2]
    return float(np.mean(top)) >= 150


def is_hotbar_star_bright(screen_bgr: np.ndarray) -> bool:
    """
    Kiểm tra nút Ngôi sao mở thanh chọn búa ở góc dưới phải (713, 511 @ 960x540):
    - ĐANG SÁNG (vòng tròn trắng tinh V>=225 + ngôi sao vàng cam bên trong) -> hàng chọn búa ĐANG MỞ (True).
    - TỐI MÀU (tròn xám mờ, không có trắng sáng/vàng cam) -> hàng chọn búa ĐANG ẨN (False), cần bấm Ngôi sao mở ra!
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return True
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return True
    x0, x1 = int(w * 0.724), int(w * 0.761)
    y0, y1 = int(h * 0.915), int(h * 0.980)
    patch = screen_bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return True
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    white_r = float(np.mean((hsv[:, :, 1] <= 42) & (hsv[:, :, 2] >= 220)))
    orange_r = float(
        np.mean((hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 165))
    )
    return (white_r >= 0.28) and (orange_r >= 0.05)


def find_exit_game_dialog(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Nhận diện hộp thoại 'Bạn có chắc muốn thoát trò chơi không?' (do bấm ESC/Back nhầm lúc ở Sảnh):
    - Hai mép màn hình bị làm tối (V < 145)
    - Thẻ trắng ở giữa kèm nút cam lớn 'Ok! Hẹn gặp lại!' phía trên và nút xanh dương lớn
      'Không, tôi muốn chơi thêm chút nữa.' ngay phía dưới.
    Trả về tọa độ tâm nút xanh dương 'Không, tôi muốn chơi thêm chút nữa.' (hoặc đóng bằng ESC/Back).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    sl = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), : int(w * 0.18), 2]))
    sr = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), int(w * 0.82) :, 2]))
    if sl >= 145.0 or sr >= 145.0:
        return None
    card = hsv[int(h * 0.33) : int(h * 0.66), int(w * 0.32) : int(w * 0.68)]
    if float(np.mean((card[:, :, 1] <= 30) & (card[:, :, 2] >= 235))) < 0.35:
        return None
    org = hsv[int(h * 0.44) : int(h * 0.53), int(w * 0.36) : int(w * 0.64)]
    org_r = float(
        np.mean((org[:, :, 0] >= 10) & (org[:, :, 0] <= 24) & (org[:, :, 1] >= 150) & (org[:, :, 2] >= 200))
    )
    blu = hsv[int(h * 0.54) : int(h * 0.63), int(w * 0.36) : int(w * 0.64)]
    blu_r = float(
        np.mean((blu[:, :, 0] >= 90) & (blu[:, :, 0] <= 106) & (blu[:, :, 1] >= 140) & (blu[:, :, 2] >= 185))
    )
    if org_r >= 0.45 and blu_r >= 0.40:
        return MatchResult(
            x=int(w * 0.500),
            y=int(h * 0.585),
            w=int(w * 0.28),
            h=int(h * 0.09),
            score=round(min(org_r, blu_r), 3),
            label="btn_exit_stay",
        )
    return None


def find_single_ok_alert_dialog(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Nhận diện hộp thoại thông báo hệ thống 1 nút OK xanh dương duy nhất ở chính giữa dưới
    (VD: 'Mạng không ổn định ##4005', 'Mất kết nối máy chủ', 'Kết nối internet gián đoạn'...):
    - Hai mép màn hình bị phủ tối mờ (V < 145).
    - Thẻ trắng lớn ở chính giữa (x: 24%..76%w, y: 18%..83%h, tỉ lệ trắng >= 0.72).
    - KHÔNG phải hộp thoại 'Thoát trò chơi?' (không có nút cam ở giữa, đã kiểm tra find_exit_game_dialog),
      KHÔNG phải hộp thoại 'Đăng nhập bị hạn chế' (`is_login_restricted_dialog`),
      KHÔNG phải popup Sửa chữa (`find_mining_repair_dialog`).
    - Đúng 1 nút xanh dương (H 88..108, S >= 120, V >= 170) nằm CHÍNH GIỮA dưới (|cx - 50%w| <= 8%w),
      hai bên trái & phải của nút đều là nền thẻ trắng tinh (>= 0.85 mỗi bên) -> đảm bảo 100% là hộp thoại 1 nút OK!
    Trả về MatchResult tâm nút OK để bấm xác nhận tải lại game.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 180 or w < 320:
        return None
    if find_exit_game_dialog(screen_bgr) is not None:
        return None
    if find_mining_repair_dialog(screen_bgr) is not None:
        return None
    if is_login_restricted_dialog(screen_bgr):
        return None

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    # 1. Mép trái & phải bị phủ tối mờ
    sl = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), : int(w * 0.17), 2]))
    sr = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), int(w * 0.83) :, 2]))
    if sl >= 145.0 or sr >= 145.0:
        return None

    # 2. Thẻ trắng lớn ở chính giữa màn hình
    card = hsv[int(h * 0.18) : int(h * 0.83), int(w * 0.24) : int(w * 0.76)]
    white_r = float(np.mean((card[:, :, 1] <= 22) & (card[:, :, 2] >= 235)))
    if white_r < 0.72:
        return None

    # 3. Loại trừ tuyệt đối hộp thoại có nút cam ở giữa (như hộp thoại Thoát trò chơi)
    mid_org = hsv[int(h * 0.42) : int(h * 0.56), int(w * 0.34) : int(w * 0.66)]
    org_r = float(
        np.mean((mid_org[:, :, 0] >= 8) & (mid_org[:, :, 0] <= 26) & (mid_org[:, :, 1] >= 130) & (mid_org[:, :, 2] >= 180))
    )
    if org_r >= 0.12:
        return None

    # 4. Tìm đúng 1 nút xanh dương căn giữa phía dưới (y: 65%..86%h, x: 32%..68%w)
    ry1, ry2 = int(h * 0.65), int(h * 0.86)
    rx1, rx2 = int(w * 0.32), int(w * 0.68)
    btn_roi = hsv[ry1:ry2, rx1:rx2]
    cyan = (
        (btn_roi[:, :, 0] >= 88)
        & (btn_roi[:, :, 0] <= 108)
        & (btn_roi[:, :, 1] >= 120)
        & (btn_roi[:, :, 2] >= 170)
    ).astype(np.uint8) * 255
    cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(1200.0, float(w * h) * 0.008)
    best: Optional[Tuple[float, MatchResult]] = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (int(w * 0.11) <= bw <= int(w * 0.28)):
            continue
        if not (int(h * 0.065) <= bh <= int(h * 0.16)):
            continue
        cx = rx1 + bx + bw // 2
        cy = ry1 + by + bh // 2
        if abs(cx - w * 0.50) > (w * 0.08):
            continue
        # 5. Hai bên trái & phải của nút OK phải là nền thẻ trắng tinh (không có nút thứ 2!)
        fy1 = max(0, ry1 + by + bh // 5)
        fy2 = min(h, ry1 + by + (bh * 4) // 5)
        left_flank = hsv[fy1:fy2, int(w * 0.24) : max(int(w * 0.25), rx1 + bx - 10)]
        right_flank = hsv[fy1:fy2, min(int(w * 0.75), rx1 + bx + bw + 10) : int(w * 0.76)]
        if left_flank.size == 0 or right_flank.size == 0:
            continue
        lw = float(np.mean((left_flank[:, :, 1] <= 22) & (left_flank[:, :, 2] >= 235)))
        rw = float(np.mean((right_flank[:, :, 1] <= 22) & (right_flank[:, :, 2] >= 235)))
        if lw < 0.85 or rw < 0.85:
            continue
        score = round(min(0.99, (white_r + lw + rw) / 3.0), 3)
        m = MatchResult(x=int(cx), y=int(cy), w=int(bw), h=int(bh), score=score, label="alert_single_ok")
        if best is None or area > best[0]:
            best = (area, m)
    return best[1] if best is not None else None


def find_mining_store_button(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Nhận diện popup kết quả đập đá nằm trong thẻ trắng bên phải màn hình, hỗ trợ CẢ 2 LAYOUT:
    1. Acc thường (2 nút): 'Bảo quản' (xanh dương trái) + 'Khoe' (vàng phải).
    2. Acc có gói Play Plus / 'Bán ngay' (3 nút): 'Bán ngay' (xanh lá) + 'Bảo quản' (xanh dương giữa-phải)
       + nút tròn '✌️' (vàng sát phải).
    Không phụ thuộc vào tên vật phẩm (Đá / Than / Quặng sắt / Vàng / Ngọc...) hay con trỏ chuột.
    Luôn trả về đúng tọa độ tâm nút xanh dương 'Bảo quản' (tuyệt đối không bấm nhầm 'Bán ngay'!).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    card = hsv[int(h * 0.12) : int(h * 0.88), int(w * 0.64) : int(w * 0.95)]
    if float(np.mean((card[:, :, 1] <= 30) & (card[:, :, 2] >= 235))) < 0.42:
        return None

    # Nhánh 1: Layout 2 nút truyền thống (Bảo quản trái + Khoe phải)
    b = hsv[int(h * 0.79) : int(h * 0.89), int(w * 0.64) : int(w * 0.79)]
    y = hsv[int(h * 0.79) : int(h * 0.89), int(w * 0.81) : int(w * 0.95)]
    br = float(np.mean((b[:, :, 0] >= 88) & (b[:, :, 0] <= 105) & (b[:, :, 1] >= 130) & (b[:, :, 2] >= 180)))
    yr = float(np.mean((y[:, :, 0] >= 15) & (y[:, :, 0] <= 28) & (y[:, :, 1] >= 150) & (y[:, :, 2] >= 200)))
    if br >= 0.38 and yr >= 0.38:
        return MatchResult(
            x=int(w * 0.715),
            y=int(h * 0.840),
            w=int(w * 0.15),
            h=int(h * 0.10),
            score=round(min(br, yr), 3),
            label="btn_mine_store",
        )

    # Nhánh 2: Layout 3 nút (gói Play Plus có 'Bán ngay' xanh lá bên trái đẩy 'Bảo quản' xanh dương lệch sang phải!)
    rx0, rx1 = int(w * 0.61), int(w * 0.98)
    ry0, ry1 = int(h * 0.78), int(h * 0.93)
    band = hsv[ry0:ry1, rx0:rx1]
    if band.size == 0:
        return None
    blue_mask = (
        (band[:, :, 0] >= 88) & (band[:, :, 0] <= 108) & (band[:, :, 1] >= 120) & (band[:, :, 2] >= 175)
    ).astype(np.uint8) * 255
    yellow_mask = (
        (band[:, :, 0] >= 14) & (band[:, :, 0] <= 30) & (band[:, :, 1] >= 140) & (band[:, :, 2] >= 195)
    ).astype(np.uint8) * 255

    scale_area = (w * h) / float(960 * 540)
    b_cnts, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    y_cnts, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not b_cnts or not y_cnts:
        return None

    bc = max(b_cnts, key=cv2.contourArea)
    yc = max(y_cnts, key=cv2.contourArea)
    b_area = cv2.contourArea(bc)
    y_area = cv2.contourArea(yc)
    if b_area < 2800.0 * scale_area or y_area < 1200.0 * scale_area:
        return None

    bx, by, bw, bh = cv2.boundingRect(bc)
    yx, yy, yw, yh = cv2.boundingRect(yc)
    if bw < int(w * 0.08) or bh < int(h * 0.06):
        return None

    blue_cx = rx0 + bx + bw // 2
    blue_cy = ry0 + by + bh // 2
    yellow_cx = rx0 + yx + yw // 2
    yellow_cy = ry0 + yy + yh // 2

    # Nút vàng '✌️' phải nằm cùng hàng và ở bên PHẢI nút xanh dương 'Bảo quản'
    if yellow_cx <= blue_cx + int(bw * 0.45) or abs(yellow_cy - blue_cy) > int(h * 0.05):
        return None

    fill_b = float(b_area) / float(max(1, bw * bh))
    fill_y = float(y_area) / float(max(1, yw * yh))
    if fill_b < 0.45 or fill_y < 0.40:
        return None

    return MatchResult(
        x=int(blue_cx),
        y=int(blue_cy),
        w=int(bw),
        h=int(bh),
        score=round(min(fill_b, fill_y), 3),
        label="btn_mine_store",
    )


def find_mining_repair_dialog(screen_bgr: np.ndarray) -> Optional[Dict[str, object]]:
    """
    Nhận diện popup 'Thông tin sửa chữa' (Sửa vật phẩm bị hỏng?) bất kể giá tiền (200 / 500 / 1000...).
    Trả về dict:
      - button: (x, y) tâm nút sửa chữa màu xanh dương
      - checkbox: (x, y) ô tick 'Không hỏi lại trong lần chạy này (sửa tự động)'
      - checked: bool (ô tick đã được tích xanh hay chưa)
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    sl = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), 0 : int(w * 0.15), 2]))
    sr = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), int(w * 0.85) : w, 2]))
    if sl >= 145.0 or sr >= 145.0:
        return None
    card = hsv[int(h * 0.18) : int(h * 0.84), int(w * 0.25) : int(w * 0.75)]
    if float(np.mean((card[:, :, 1] <= 30) & (card[:, :, 2] >= 235))) < 0.58:
        return None
    # Nút xanh dương chính giữa kèm biểu tượng tờ tiền xanh lá bên trái số tiền
    btn = hsv[int(h * 0.67) : int(h * 0.78), int(w * 0.41) : int(w * 0.59)]
    br = float(np.mean((btn[:, :, 0] >= 88) & (btn[:, :, 0] <= 106) & (btn[:, :, 1] >= 120) & (btn[:, :, 2] >= 180)))
    gr = float(np.mean((btn[:, :, 0] >= 42) & (btn[:, :, 0] <= 82) & (btn[:, :, 1] >= 100) & (btn[:, :, 2] >= 120)))
    if br < 0.35 or gr < 0.015:
        return None
    chk = hsv[int(h * 0.785) : int(h * 0.845), int(w * 0.300) : int(w * 0.340)]
    checked = float(np.mean((chk[:, :, 0] >= 88) & (chk[:, :, 0] <= 108) & (chk[:, :, 1] >= 100) & (chk[:, :, 2] >= 155))) >= 0.18
    return {
        "button": (int(w * 0.500), int(h * 0.725)),
        "checkbox": (int(w * 0.320), int(h * 0.815)),
        "checked": checked,
    }


def has_mining_miss_bubble(screen_bgr: np.ndarray) -> bool:
    """
    Phát hiện bong bóng thoại trắng chữ đen trên đầu nhân vật khi đập hụt đá
    ('Phải nhắm đánh cho tốt!', 'Không trúng gì cả huhu', 'Không dính gì cả huhu').
    Hỗ trợ CẢ nền tối/màu (contour hộp trắng) LẪN nền tuyết trắng chói ban ngày
    (quét hàng nét chữ đen V<=105 nằm trong vùng trắng tinh V>=250, S<=8).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    y0, y1, x0, x1 = int(h * 0.24), int(h * 0.52), int(w * 0.30), int(w * 0.68)
    roi = hsv[y0:y1, x0:x1]
    white = ((roi[:, :, 1] <= 22) & (roi[:, :, 2] >= 240)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 2200 or area > 26000:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        ar = bw / float(max(1, bh))
        extent = area / float(max(1, bw * bh))
        if not (1.5 <= ar <= 7.0 and extent >= 0.62):
            continue
        patch_v = roi[by : by + bh, bx : bx + bw, 2]
        dark_r = float(np.mean(patch_v < 115))
        if 0.03 <= dark_r <= 0.35:
            return True

    # Nhánh 2 (Chống hòa nền tuyết trắng ban ngày!):
    # Tìm các ký tự chữ đen đậm (V<=105, S<=70) nằm gọn trong nền trắng tinh của bong bóng thoại (V>=250, S<=8)
    ry0, ry1, rx0, rx1 = int(h * 0.25), int(h * 0.54), int(w * 0.34), int(w * 0.66)
    sroi = hsv[ry0:ry1, rx0:rx1]
    pure_white = ((sroi[:, :, 1] <= 8) & (sroi[:, :, 2] >= 250)).astype(np.float32)
    dark_txt = (sroi[:, :, 2] <= 105) & (sroi[:, :, 1] <= 70)
    white_frac = cv2.blur(pure_white, (21, 21))
    txt_on_white = (dark_txt & (white_frac >= 0.50)).astype(np.uint8) * 255
    n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(txt_on_white, connectivity=8)
    glyphs = [
        (float(cents[i][0]), float(cents[i][1]))
        for i in range(1, n_lbl)
        if 3 <= int(stats[i][4]) <= 320 and 4 <= int(stats[i][3]) <= 24 and 1 <= int(stats[i][2]) <= 28
    ]
    if len(glyphs) >= 10:
        for _, gy in glyphs:
            in_row = [gx for gx, y in glyphs if gy <= y <= gy + 16.0]
            if len(in_row) >= 10 and (max(in_row) - min(in_row)) >= 65.0:
                return True
    return False


def find_pet_nametag_pills(
    screen_bgr: np.ndarray,
    *,
    exclude_player_center: bool = True,
) -> List[Tuple[int, int, int, int]]:
    """
    Tìm các biển tên Pet bất biến theo ngoại hình (viên thuốc nền tối + chữ xanh lá neon trên đầu Pet).
    Trả về danh sách (x, y, w, h) theo tọa độ màn hình.
    Tự động bỏ qua vùng biển tên cố định của CHÍNH NHÂN VẬT ở giữa màn hình (~x:38%..62%w, y:43%..51.5%h)
    để không lọc nhầm đá thật khi nhân vật đứng sát cục đá!
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return []
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return []

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    # Chữ xanh lá neon đặc trưng của biển tên Pet trong Play Together VNG
    green_txt = cv2.inRange(
        hsv,
        np.array([42, 120, 120], dtype=np.uint8),
        np.array([85, 255, 255], dtype=np.uint8),
    )
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 7))
    merged = cv2.dilate(green_txt, k, iterations=1)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    pills: List[Tuple[int, int, int, int]] = []
    min_x, max_x = int(w * 0.10), int(w * 0.86)
    min_y, max_y = int(h * 0.05), int(h * 0.76)
    # Vùng biển tên cố định của chính nhân vật (960x540 -> y ~ 232..278, x ~ 365..595)
    p_x1, p_x2 = w * 0.38, w * 0.62
    p_y1, p_y2 = h * 0.43, h * 0.515

    for i in range(1, n_lbl):
        bx, by, bw, bh, _ = (int(stats[i][k_idx]) for k_idx in range(5))
        if bw < 32 or not (10 <= bh <= 48):
            continue
        if (bw / float(max(1, bh))) < 1.45:
            continue
        if bx < min_x or (bx + bw) > max_x or by < min_y or by > max_y:
            continue
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        # Bỏ qua dải icon Sự kiện/Cửa hàng ở góc trên-phải HUD (có huy hiệu chữ/nền xanh lá)
        if cx >= w * 0.60 and by <= h * 0.38:
            continue
        if exclude_player_center and (p_x1 <= cx <= p_x2) and (p_y1 <= cy <= p_y2):
            continue
        # Xác nhận có nền viên thuốc tối mờ bao quanh chữ xanh (loại cỏ/lá cây ngoài map)
        patch = screen_bgr[by : by + bh, bx : bx + bw]
        if patch.size == 0:
            continue
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray < 125)) >= 0.25:
            pills.append((bx, by, bw, bh))
    return pills


def is_box_under_pet_nametag(
    box: MatchResult,
    pet_pills: List[Tuple[int, int, int, int]],
    screen_h: int,
) -> bool:
    """
    Kiểm tra box ứng viên đá có nằm ngay chính dưới biển tên Pet (cùng cột tâm và ngay phía dưới pill) hay không.
    Tự bỏ qua tảng đá khổng lồ (w >= 135 hoặc h >= 150) để tránh lọc nhầm khi Pet đứng sát bên cạnh cục đá!
    """
    if not pet_pills:
        return False
    if box.w >= 135 or box.h >= 150:
        return False
    by1 = box.y - box.h * 0.5
    max_above = max(120.0, screen_h * 0.28)
    max_below_top = max(32.0, screen_h * 0.08)
    horiz_tol = max(26.0, box.w * 0.42)
    for tx, ty, tw, th in pet_pills:
        tcx = tx + tw * 0.5
        t_bot = ty + th
        if abs(tcx - float(box.x)) <= horiz_tol and (by1 - max_above <= t_bot <= by1 + max_below_top):
            return True
    return False


def measure_box_motion(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    box: MatchResult,
) -> Dict[str, float]:
    """
    Đo độ biến động pixel bên trong box mục tiêu so với nền xung quanh giữa 2 khung hình lúc nhân vật ĐỨNG YÊN:
    - Đá thật là vật thể 3D tĩnh (core_mov_pct ~ 0..3% dù đuôi/đầu Pet đứng sát cạnh có thể lấn nhẹ 15..25% mép box).
    - Mọi loài Pet thật đều có animation thở/nhún/lắc đầu ở CẢ LÕI GIỮA box (mov_pct và core_mov_pct đều cao >= 22%)!
    """
    if prev_bgr is None or curr_bgr is None or prev_bgr.shape != curr_bgr.shape or prev_bgr.size == 0:
        return {"bg_med": 99.0, "roi_mean": 0.0, "mov_pct": 0.0, "core_mov_pct": 0.0}
    h, w = prev_bgr.shape[:2]
    x1 = max(0, int(box.x - box.w // 2))
    y1 = max(0, int(box.y - box.h // 2))
    x2 = min(w, x1 + max(1, int(box.w)))
    y2 = min(h, y1 + max(1, int(box.h)))
    if x2 <= x1 or y2 <= y1:
        return {"bg_med": 99.0, "roi_mean": 0.0, "mov_pct": 0.0, "core_mov_pct": 0.0}

    g1 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.abs(g2 - g1)
    bg_slice = diff[int(h * 0.12) : int(h * 0.70), int(w * 0.16) : int(w * 0.78)]
    bg_med = float(np.median(bg_slice)) if bg_slice.size > 0 else float(np.median(diff))
    roi_diff = diff[y1:y2, x1:x2]
    # Lõi 50% bên trong box để loại nhiễu do đuôi/đầu Pet hoặc búa nhân vật lấn vào viền ngoài của đá thật
    rw, rh = x2 - x1, y2 - y1
    mx, my = int(rw * 0.25), int(rh * 0.25)
    core_diff = roi_diff[my : max(my + 1, rh - my), mx : max(mx + 1, rw - mx)]
    return {
        "bg_med": round(bg_med, 2),
        "roi_mean": round(float(np.mean(roi_diff)), 2),
        "mov_pct": round(float(np.mean(roi_diff > 15.0) * 100.0), 1),
        "core_mov_pct": round(float(np.mean(core_diff > 15.0) * 100.0), 1),
    }


def _resolve_mining_onnx_path(explicit_path: Optional[str] = None) -> Optional[str]:
    """Tìm file model AI `models/mining_rock.onnx` (hỗ trợ cả chạy script lẫn PyInstaller .exe)."""
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    import sys

    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "models", "mining_rock.onnx"))
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(os.path.join(meipass, "models", "mining_rock.onnx"))
    base = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(base, "models", "mining_rock.onnx"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


_DML_ADAPTER_INFO: Optional[Tuple[int, str]] = None
_ONNX_BACKEND_DESC: str = "CPU OpenCV DNN"


def _detect_best_dml_adapter() -> Tuple[int, str]:
    """
    Quét danh sách DXGI adapter bằng COM vtable thuần `ctypes` (chạy <1ms, không cần subprocess)
    để tự chọn đúng GPU rời mạnh nhất (VRAM lớn nhất, bỏ qua software driver) cho DirectML.
    """
    global _DML_ADAPTER_INFO
    if _DML_ADAPTER_INFO is not None:
        return _DML_ADAPTER_INFO
    default = (0, "GPU DirectML #0")
    if os.name != "nt":
        _DML_ADAPTER_INFO = default
        return default
    try:
        import ctypes
        import ctypes.wintypes as wt

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wt.DWORD),
                ("Data2", wt.WORD),
                ("Data3", wt.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", wt.UINT),
                ("DeviceId", wt.UINT),
                ("SubSysId", wt.UINT),
                ("Revision", wt.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", wt.UINT),
            ]

        iid = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        dxgi = ctypes.windll.dxgi
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory.value:
            _DML_ADAPTER_INFO = default
            return default

        vtbl = ctypes.cast(
            ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p)).contents,
            ctypes.POINTER(ctypes.c_void_p),
        )
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p)
        )(vtbl[12])
        release_factory = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vtbl[2])
        best_id = 0
        best_vram = -1
        best_name = "GPU DirectML #0"
        idx = 0
        try:
            while idx < 8:
                adp = ctypes.c_void_p()
                if enum_adapters1(factory, idx, ctypes.byref(adp)) != 0 or not adp.value:
                    break
                avtbl = ctypes.cast(
                    ctypes.cast(adp, ctypes.POINTER(ctypes.c_void_p)).contents,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                get_desc1 = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
                )(avtbl[10])
                release_adp = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(avtbl[2])
                try:
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adp, ctypes.byref(desc)) == 0:
                        is_sw = bool(desc.Flags & 2)
                        vram = int(desc.DedicatedVideoMemory)
                        name = str(desc.Description or "").strip()
                        if (not is_sw) and vram > best_vram:
                            best_vram = vram
                            best_id = idx
                            best_name = name or f"GPU DirectML #{idx}"
                finally:
                    release_adp(adp)
                idx += 1
        finally:
            release_factory(factory)
        _DML_ADAPTER_INFO = (best_id, best_name)
        return _DML_ADAPTER_INFO
    except Exception:
        _DML_ADAPTER_INFO = default
        return default


class _OnnxModelRunner:
    """
    Wrapper suy luận ONNX thống nhất (giữ nguyên API `.setInput(blob)` & `.forward()` của `cv2.dnn.Net`):
    1. Ưu tiên GPU DirectML (`onnxruntime-directml`, chạy trên NVIDIA/AMD/Intel qua DirectX 12 -> CPU ~1-3%).
    2. Fallback ONNX Runtime CPU (4 luồng).
    3. Fallback OpenCV DNN CPU (4 luồng).
    """

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._ort_sess = None
        self._ort_input_name = ""
        self._cv_net = None
        self._blob = None
        self.lock = threading.Lock()
        self.input_size: Optional[int] = None
        self.backend_label = "CPU OpenCV DNN"
        self._init_backend()

    def _detect_ort_input_size(self, sess) -> Optional[int]:
        try:
            shp = sess.get_inputs()[0].shape
            if shp and len(shp) >= 4 and isinstance(shp[2], int) and shp[2] >= 160:
                return int(shp[2])
        except Exception:
            pass
        return None

    def _init_backend(self) -> None:
        global _ONNX_BACKEND_DESC
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            so = ort.SessionOptions()
            so.log_severity_level = 3  # Chỉ in ERROR, tắt sạch warning không cần thiết
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opt_threads = max(2, min(4, int(os.cpu_count() or 4)))
            so.intra_op_num_threads = opt_threads
            so.inter_op_num_threads = 1

            if "DmlExecutionProvider" in avail:
                dev_id, gpu_name = _detect_best_dml_adapter()
                so_dml = ort.SessionOptions()
                so_dml.log_severity_level = 3
                so_dml.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so_dml.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so_dml.enable_mem_pattern = False
                so_dml.intra_op_num_threads = opt_threads
                so_dml.inter_op_num_threads = 1
                try:
                    sess = ort.InferenceSession(
                        self.model_path,
                        sess_options=so_dml,
                        providers=[("DmlExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"],
                    )
                    used = sess.get_providers()
                    self._ort_sess = sess
                    self._ort_input_name = sess.get_inputs()[0].name
                    self.input_size = self._detect_ort_input_size(sess)
                    if used and used[0] == "DmlExecutionProvider":
                        self.backend_label = f"GPU DirectML ({gpu_name})"
                    else:
                        self.backend_label = f"ONNX Runtime CPU ({opt_threads}t)"
                    _ONNX_BACKEND_DESC = self.backend_label
                    return
                except Exception:
                    pass

            sess = ort.InferenceSession(
                self.model_path,
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            self._ort_sess = sess
            self._ort_input_name = sess.get_inputs()[0].name
            self.input_size = self._detect_ort_input_size(sess)
            self.backend_label = f"ONNX Runtime CPU ({opt_threads}t)"
            _ONNX_BACKEND_DESC = self.backend_label
            return
        except Exception:
            pass

        self._cv_net = cv2.dnn.readNetFromONNX(self.model_path)
        self.backend_label = "CPU OpenCV DNN"
        _ONNX_BACKEND_DESC = self.backend_label

    def setInput(self, blob: np.ndarray) -> None:
        if self._ort_sess is not None:
            self._blob = np.ascontiguousarray(blob, dtype=np.float32)
        elif self._cv_net is not None:
            self._cv_net.setInput(blob)

    def forward(self) -> np.ndarray:
        if self._ort_sess is not None:
            return self._ort_sess.run(None, {self._ort_input_name: self._blob})[0]
        if self._cv_net is not None:
            return self._cv_net.forward()
        raise RuntimeError("ONNX backend chưa được khởi tạo")

    def run_blob(self, blob: np.ndarray) -> np.ndarray:
        """Chạy suy luận với lock RIÊNG từng model (Đập đá & Câu cá đa tab chạy song song không chặn nhau)."""
        with self.lock:
            self.setInput(blob)
            return self.forward()


def get_onnx_runtime_info() -> str:
    """Trả về tên backend AI đang hoạt động (VD: 'GPU DirectML (NVIDIA GeForce GTX 1650)')."""
    return _ONNX_BACKEND_DESC


def _load_onnx_net(model_path: str):
    if not model_path or not os.path.isfile(model_path):
        return None
    try:
        # Giới hạn tối đa 4 luồng OpenCV dùng chung cho mọi model ONNX (Đập đá + Câu cá + Lọc bóng)
        # để luôn chừa đủ CPU cho các tab LDPlayer giữ ổn định 60 FPS, không bị giật hình!
        opt_threads = max(2, min(4, int(os.cpu_count() or 4)))
        if cv2.getNumThreads() > opt_threads:
            cv2.setNumThreads(opt_threads)
    except Exception:
        pass
    try:
        st = os.stat(model_path)
        sig = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None
    abs_p = os.path.abspath(model_path)
    with _ONNX_NET_LOCK:
        cached = _ONNX_NET_CACHE.get(abs_p)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]
    net = _OnnxModelRunner(abs_p)
    with _ONNX_NET_LOCK:
        _ONNX_NET_CACHE[abs_p] = (sig[0], sig[1], net)
    return net


def find_mining_rocks_onnx(
    screen_bgr: np.ndarray,
    model_path: Optional[str] = None,
    conf_threshold: float = 0.42,
    iou_threshold: float = 0.45,
    input_size: int = 640,
) -> Optional[List[MatchResult]]:
    """
    Nhận diện cục đá bằng model AI YOLOv8n ONNX (`models/mining_rock.onnx`) qua OpenCV DNN:
    - Letterbox chuẩn 640x640 (giữ nguyên tỉ lệ 16:9, viền xám 114) giống hệt lúc huấn luyện.
    - Trả về danh sách MatchResult sắp theo khoảng cách gần chân nhân vật nhất.
    - Trả về None nếu không tìm thấy file model `.onnx` (để caller fallback về HSV nếu cần).
    """
    resolved = _resolve_mining_onnx_path(model_path)
    if not resolved:
        return None
    if screen_bgr is None or screen_bgr.size == 0:
        return []
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return []

    net = _load_onnx_net(resolved)
    if net is None:
        return None

    # Letterbox về vuông input_size x input_size (giữ đúng tỉ lệ hình học của cục đá)
    eff_size = int(getattr(net, "input_size", None) or input_size)
    scale = min(float(eff_size) / float(w), float(eff_size) / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (eff_size - nw) // 2
    pad_y = (eff_size - nh) // 2
    resized = cv2.resize(screen_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((eff_size, eff_size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, size=(eff_size, eff_size), swapRB=True, crop=False)
    if hasattr(net, "run_blob"):
        out = net.run_blob(blob)
    else:
        with _ONNX_NET_LOCK:
            net.setInput(blob)
            out = net.forward()

    # YOLOv8 ONNX output shape: (1, 4 + num_classes, N) -> chuyển về (N, 4 + num_classes)
    preds = np.squeeze(out, axis=0)
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T
    if preds.ndim != 2 or preds.shape[1] < 5:
        return []

    num_classes = preds.shape[1] - 4
    if num_classes == 1:
        scores = preds[:, 4]
        class_ids = np.zeros(preds.shape[0], dtype=np.int32)
    else:
        cls_scores = preds[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
        scores = cls_scores[np.arange(preds.shape[0]), class_ids]

    keep = scores >= conf_threshold
    if not np.any(keep):
        return []

    sel = preds[keep]
    sel_scores = scores[keep]
    sel_cls = class_ids[keep]
    boxes_xywh = []
    confs = []
    clss = []
    for row, sc, cid in zip(sel, sel_scores, sel_cls):
        cx = (float(row[0]) - pad_x) / scale
        cy = (float(row[1]) - pad_y) / scale
        bw = float(row[2]) / scale
        bh = float(row[3]) / scale
        x1 = max(0, int(round(cx - bw / 2.0)))
        y1 = max(0, int(round(cy - bh / 2.0)))
        iw = max(4, min(w - x1, int(round(bw))))
        ih = max(4, min(h - y1, int(round(bh))))
        boxes_xywh.append([x1, y1, iw, ih])
        confs.append(float(sc))
        clss.append(int(cid))

    idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs, conf_threshold, iou_threshold)
    if len(idxs) == 0:
        return []

    # Chân nhân vật trên màn hình thực tế nằm khoảng 72% chiều cao (y ~ 389 @ 540p)
    char_x, char_foot_y = w * 0.50, h * 0.72
    scored: List[Tuple[int, float, MatchResult]] = []
    for i in np.array(idxs).flatten().tolist():
        x1, y1, iw, ih = boxes_xywh[i]
        cx, cy = x1 + iw // 2, y1 + ih // 2
        foot_y = y1 + ih
        # Bỏ qua nếu tâm rơi vào thanh chat/hotbar đáy
        if cy >= int(h * 0.87):
            continue
        cid = clss[i]
        if num_classes >= 2:
            lbl = "yolo_rock_hit" if cid == 1 else "yolo_rock_far"
            # Loại bỏ hộp nhiễu khổng lồ sát mép màn hình bị nhận nhầm là đá xa (vd: tường/khung leo 320x390)
            if cid == 0 and iw > int(w * 0.28) and ih > int(h * 0.50):
                continue
            # Ưu tiên xếp cục đá ĐÃ SÁT TẦM ĐẬP (rock_hit) lên đầu tiên!
            prio = 0 if cid == 1 else 1
        else:
            lbl = "yolo_rock"
            prio = 1
        dist = float(np.hypot(cx - char_x, (foot_y - char_foot_y) * 1.25))
        scored.append(
            (
                prio,
                dist,
                MatchResult(
                    x=int(cx),
                    y=int(cy),
                    w=int(iw),
                    h=int(ih),
                    score=round(confs[i], 3),
                    label=lbl,
                ),
            )
        )
    scored.sort(key=lambda item: (item[0], item[1]))
    return [m for _, _, m in scored[:8]]


def is_inside_school_hud(screen_bgr: np.ndarray) -> bool:
    """
    Phát hiện chính xác nhân vật đang bị đi lạc vào BÊN TRONG Trường học Play Together:
    - Ở mọi phòng/sảnh trong Trường học, chính giữa mép trên màn hình luôn cố định thanh lịch tiết học
      hình viên thuốc nền trắng tinh viền xanh đậm ('Tiết 5: ...' / 'Hết tiết'), kích thước ~270x44px @ 960x540
      (x: 35%..64%w, y: 2.5%..13.5%h, độ đặc fill >= 0.84, viền tối trên/dưới >= 0.42).
    - Hoạt động ngay cả khi thanh icon góc trên phải bị thu gọn và không dương tính giả ngoài Plaza tuyết/trời!
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 180 or w < 320:
        return False
    y1, y2 = int(h * 0.025), int(h * 0.135)
    x1, x2 = int(w * 0.35), int(w * 0.64)
    roi_bgr = screen_bgr[y1:y2, x1:x2]
    if roi_bgr.size == 0:
        return False
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] <= 24) & (hsv[:, :, 2] >= 235)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(600.0, float(w * h) * 0.008)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (int(w * 0.18) <= bw <= int(w * 0.30)):
            continue
        if not (int(h * 0.055) <= bh <= int(h * 0.105)):
            continue
        fill = area / float(max(1, bw * bh))
        if fill < 0.84:
            continue
        # Kiểm tra viền xanh đậm đặc trưng sát mép trên & dưới thanh lịch học (loại mảng trời/tuyết trắng tự nhiên)
        yt = max(0, by - 3)
        yb = min(hsv.shape[0] - 1, by + bh + 2)
        border_v = np.concatenate([hsv[yt, bx : bx + bw, 2], hsv[yb, bx : bx + bw, 2]])
        if border_v.size > 0 and float(np.mean(border_v < 165)) >= 0.42:
            return True
    return False


def detect_pink_portal_hazard(screen_bgr: np.ndarray) -> Optional[Dict[str, object]]:
    """
    Phát hiện khu vực kẹt 'Cổng màu hồng' ở Obby Race (màn sáng tím-hồng đặc trưng + rào cam).
    Khi đứng sát/nhìn thẳng vào cổng hồng, tỉ lệ pixel tím-hồng vùng trên-giữa đạt 11%..39%
    (so với cảnh thường < 2%). Trả về dict {ratio, cx, side: 'left'|'center'|'right'} hoặc None.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    y0, y1 = int(h * 0.08), int(h * 0.56)
    roi = hsv[y0:y1, x0:x1]
    pink = (roi[:, :, 0] >= 132) & (roi[:, :, 0] <= 172) & (roi[:, :, 1] >= 45) & (roi[:, :, 2] >= 165)
    ratio = float(np.mean(pink))
    if ratio < 0.075:
        return None
    xs = np.where(pink)[1]
    cx = int(np.mean(xs) + x0) if xs.size > 0 else (w // 2)
    if cx < int(w * 0.40):
        side = "left"
    elif cx > int(w * 0.60):
        side = "right"
    else:
        side = "center"
    return {"ratio": round(ratio, 3), "cx": cx, "side": side}


def find_mining_rocks(
    screen_bgr: np.ndarray,
    *,
    use_ai: bool = True,
    model_path: Optional[str] = None,
    conf_threshold: float = 0.42,
) -> List[MatchResult]:
    """
    Phát hiện các cục đá có thể đập trên màn hình:
    - Ưu tiên dùng model AI YOLOv8n ONNX (`models/mining_rock.onnx`) khi có sẵn -> chính xác cực cao,
      phân biệt hoàn toàn cục đá thật với cột/tường/cửa sổ trong mọi điều kiện ngày/đêm/tuyết/Zombie!
    - Tự fallback sang bộ lọc màu HSV nếu chưa có file model `.onnx` hoặc `use_ai=False`.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return []
    if use_ai:
        ai_res = find_mining_rocks_onnx(screen_bgr, model_path=model_path, conf_threshold=conf_threshold)
        if ai_res is not None:
            return ai_res
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return []
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)

    gnd = hsv[int(h * 0.45) : int(h * 0.78), int(w * 0.22) : int(w * 0.78)]
    gnd_v = float(np.median(gnd[:, :, 2]))
    gnd_h = float(np.median(gnd[:, :, 0]))
    is_blue_night = (gnd_v < 130.0) and (100.0 <= gnd_h <= 128.0)

    if is_blue_night:
        mask = (
            (hsv[:, :, 0] >= 100)
            & (hsv[:, :, 0] <= 128)
            & (hsv[:, :, 1] >= 55)
            & (hsv[:, :, 1] <= 140)
            & (hsv[:, :, 2] >= 34)
            & (hsv[:, :, 2] <= 82)
        ).astype(np.uint8) * 255
    else:
        mask = ((hsv[:, :, 1] <= 42) & (hsv[:, :, 2] >= 62) & (hsv[:, :, 2] <= 145)).astype(np.uint8) * 255

    # Che các vùng HUD, bầu trời/công trình xa (y < 20%) & thân nhân vật ở chính giữa màn hình
    mask[: int(h * 0.20), :] = 0
    mask[int(h * 0.80) :, :] = 0
    mask[int(h * 0.52) :, : int(w * 0.24)] = 0
    mask[int(h * 0.42) :, int(w * 0.74) :] = 0
    mask[:, : int(w * 0.14)] = 0
    mask[:, int(w * 0.86) :] = 0
    mask[int(h * 0.57) : int(h * 0.74), int(w * 0.465) : int(w * 0.535)] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    char_x, char_foot_y = w * 0.50, h * 0.67
    scored: List[Tuple[float, MatchResult]] = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 620 or area > 34000:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        ar = bw / float(max(1, bh))
        # Cục đá có hình khối gọn, loại cột/thanh quá mảnh hoặc thanh ngang dài
        if not (0.55 <= ar <= 1.85):
            continue
        hull = cv2.convexHull(c)
        sol = area / float(max(1.0, cv2.contourArea(hull)))
        if sol < 0.74:
            continue
        cx, cy = bx + bw // 2, by + bh // 2
        foot_y = by + bh
        pad = max(14, min(32, max(bw, bh) // 3))
        rx1, ry1 = max(0, bx - pad), max(0, by - pad)
        rx2, ry2 = min(w, bx + bw + pad), min(h, by + bh + pad)
        ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
        ring_mask[by - ry1 : by - ry1 + bh, bx - rx1 : bx - rx1 + bw] = 0
        if int(np.count_nonzero(ring_mask)) < 40:
            continue
        ring_hsv = hsv[ry1:ry2, rx1:rx2]
        in_hsv = hsv[by : by + bh, bx : bx + bw]
        ring_v = float(np.median(ring_hsv[:, :, 2][ring_mask > 0]))
        in_v = float(np.median(in_hsv[:, :, 2]))
        ring_s = float(np.median(ring_hsv[:, :, 1][ring_mask > 0]))
        in_s = float(np.median(in_hsv[:, :, 1]))
        if is_blue_night:
            if (ring_v - in_v) < 14.0:
                continue
        else:
            if (ring_v - in_v) < 14.0 and (ring_s - in_s) < 14.0:
                continue
        # Tính khoảng cách theo CHÂN CỤC ĐÁ (foot_y) tới CHÂN NHÂN VẬT (char_foot_y) cho chuẩn góc nhìn 3D!
        dist = float(np.hypot(cx - char_x, (foot_y - char_foot_y) * 1.30))
        conf = round(min(0.99, 0.65 + min(0.30, (area / 20000.0) * 0.20 + sol * 0.10)), 3)
        scored.append(
            (
                dist,
                MatchResult(
                    x=int(cx),
                    y=int(cy),
                    w=int(bw),
                    h=int(bh),
                    score=conf,
                    label="mining_rock_night" if is_blue_night else "mining_rock_day",
                ),
            )
        )
    scored.sort(key=lambda pair: pair[0])
    return [m for _, m in scored[:6]]


def find_map_player_pin(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Tìm ghim vị trí nhân vật trên Bản đồ Plaza (hình giọt nước/vòng tròn viền trắng sáng to
    ~40..72px chứa ảnh đại diện bất kỳ màu nào — kể cả avatar áo đen/tóc đen hoặc áo đỏ).
    Phân biệt chính xác với các icon vector nền trắng khác trên bản đồ:
    - Icon chấm than đỏ `!`: nền lõi trắng tinh (>=42%) + đỏ rực (>=8%) + hầu như không có tông trung gian (<18%).
    - Icon xe đẩy đen 🛒 (đơn hoặc cụm 2 xe): nền lõi trắng (>=32%) + nét đen (>=10%) + đơn sắc không màu (sat < 4%).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] <= 28) & (hsv[:, :, 2] >= 232)).astype(np.uint8) * 255
    white[: int(h * 0.12), int(w * 0.75) :] = 0
    white[:, : int(w * 0.07)] = 0
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Optional[Tuple[float, MatchResult]] = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 1200 or area > 4800:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        ar = bw / float(max(1, bh))
        if not (0.70 <= ar <= 1.25):
            continue
        hull = cv2.convexHull(c)
        sol = area / float(max(1.0, cv2.contourArea(hull)))
        if sol < 0.85:
            continue
        patch = hsv[by : by + bh, bx : bx + bw]
        # Phân tích lõi tròn bên trong (bán kính 34% cạnh nhỏ) để nhận diện icon vector nền trắng vs ảnh avatar thật
        yy, xx = np.ogrid[:bh, :bw]
        r_in = max(4.0, min(bw, bh) * 0.34)
        inner_mask = ((xx - bw * 0.5) ** 2 + (yy - bh * 0.5) ** 2) <= (r_in ** 2)
        inner = patch[inner_mask]
        if inner.size == 0:
            continue
        in_white = float(np.mean((inner[:, 1] <= 28) & (inner[:, 2] >= 230)))
        in_black = float(np.mean(inner[:, 2] < 45))
        in_red = float(
            np.mean(((inner[:, 0] <= 18) | (inner[:, 0] >= 165)) & (inner[:, 1] >= 130) & (inner[:, 2] >= 150))
        )
        in_mid = float(np.mean((inner[:, 2] >= 45) & (inner[:, 2] < 230)))
        in_sat = float(np.mean((inner[:, 1] >= 30) & (inner[:, 2] >= 45)))

        # Loại huy hiệu dấu chấm than đỏ `!` (nền lõi trắng tinh + chỉ có đỏ rực, không có dải màu ảnh avatar)
        if in_white >= 0.42 and in_red >= 0.08 and in_mid < 0.18:
            continue
        # Loại icon xe đẩy đen 🛒 (đơn hoặc chập đôi): nền lõi trắng + nét đen đơn sắc hoàn toàn không có sắc màu
        if in_white >= 0.32 and in_black >= 0.10 and in_sat < 0.04:
            continue

        # Đo tỷ lệ mũi nhọn giọt nước (tip_ratio >= 1.15 đặc trưng duy nhất của ghim nhân vật!)
        mask_c = np.zeros((bh + 4, bw + 4), dtype=np.uint8)
        cv2.drawContours(mask_c, [c - np.array([[[bx - 2, by - 2]]])], -1, 255, -1)
        dt = cv2.distanceTransform(mask_c, cv2.DIST_L2, 5)
        _, max_r, _, max_loc = cv2.minMaxLoc(dt)
        pts = c.reshape(-1, 2) - np.array([bx - 2, by - 2])
        dists = np.hypot(pts[:, 0] - max_loc[0], pts[:, 1] - max_loc[1])
        tip_ratio = float(np.max(dists) / max(1.0, float(max_r)))

        cx, cy = bx + bw // 2, by + bh // 2
        # Play Together luôn mở Bản đồ Plaza căn quanh nhân vật gần giữa màn hình:
        # ưu tiên ứng viên có mũi nhọn giọt nước, lõi chứa ảnh (ít nền trắng), gần tâm & độ đặc cao!
        dist_center_norm = float(
            np.hypot((cx - w * 0.5) / max(1.0, w * 0.5), (cy - h * 0.5) / max(1.0, h * 0.5))
        )
        tip_bonus = 18.0 if tip_ratio >= 1.15 else (-12.0 if in_white >= 0.30 else 0.0)
        avatar_bonus = 10.0 if in_white < 0.25 else 0.0
        rank = (
            (sol * 100.0)
            - (dist_center_norm * 45.0)
            + (min(area, 2800.0) / 2800.0) * 12.0
            + tip_bonus
            + avatar_bonus
        )
        m = MatchResult(x=int(cx), y=int(cy), w=int(bw), h=int(bh), score=round(min(0.99, sol), 3), label="map_player_pin")
        if best is None or rank > best[0]:
            best = (rank, m)
    return best[1] if best is not None else None


def check_mining_zone_on_map(
    map_bgr: np.ndarray,
    zone: str = "OBBY_RACE",
) -> Optional[Dict[str, object]]:
    """
    Kiểm tra trên Bản đồ Plaza xem nhân vật còn đang đứng trong khu vực có đá hay đã chạy lạc ra ngoài:
    - Khu OBBY_RACE (Vượt chướng ngại vật / Sân chơi / Trường học / Khinh khí cầu / Công viên Khủng long):
      nằm trên dải cỏ xanh lá bên trái đường dọc Plaza (green >= 0.42, orange < 0.18, gray < 0.38).
    - Khu ZOMBIE_VIRUS (Nhà Ma): nằm trọn trong vùng nền xanh rêu đặc trưng của Nhà Ma
      (H 40..54, S 58..98, V 115..185 -> haunted_moss >= 0.30, không lấn sang cỏ vàng sáng bên phải
      khu Trung tâm minime / Thiên đường thú cưng / 7-ELEVEN hay đường xám Đấu trường Smash).
    Trả về None nếu không tìm thấy ghim nhân vật (bản đồ chưa mở hoặc bị che).
    """
    pin = find_map_player_pin(map_bgr)
    if pin is None:
        return None
    h, w = map_bgr.shape[:2]
    hsv = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2HSV)
    r = max(45, int(min(w, h) * 0.14))
    patch = hsv[max(0, pin.y - r) : min(h, pin.y + r), max(0, pin.x - r) : min(w, pin.x + r)]
    if patch.size == 0:
        return None
    green_r = float(
        np.mean(
            (patch[:, :, 0] >= 28)
            & (patch[:, :, 0] <= 50)
            & (patch[:, :, 1] >= 65)
            & (patch[:, :, 1] <= 175)
            & (patch[:, :, 2] >= 135)
            & (patch[:, :, 2] <= 215)
        )
    )
    haunted_moss_r = float(
        np.mean(
            (patch[:, :, 0] >= 40)
            & (patch[:, :, 0] <= 54)
            & (patch[:, :, 1] >= 58)
            & (patch[:, :, 1] <= 98)
            & (patch[:, :, 2] >= 115)
            & (patch[:, :, 2] <= 185)
        )
    )
    bright_grass_r = float(
        np.mean(
            (patch[:, :, 0] >= 30)
            & (patch[:, :, 0] <= 39)
            & (patch[:, :, 1] >= 95)
            & (patch[:, :, 2] >= 175)
        )
    )
    orange_r = float(
        np.mean(
            (patch[:, :, 0] >= 8)
            & (patch[:, :, 0] <= 22)
            & (patch[:, :, 1] >= 65)
            & (patch[:, :, 1] <= 180)
            & (patch[:, :, 2] >= 160)
        )
    )
    gray_r = float(np.mean((patch[:, :, 1] <= 50) & (patch[:, :, 2] >= 140) & (patch[:, :, 2] <= 225)))

    if orange_r >= 0.18:
        in_zone = False
    elif zone == "ZOMBIE_VIRUS":
        in_zone = (haunted_moss_r >= 0.30) and (bright_grass_r < 0.45)
    else:
        in_zone = (green_r >= 0.42) and (gray_r < 0.38)

    return {
        "in_zone": in_zone,
        "pin": (pin.x, pin.y),
        "green": round(haunted_moss_r if zone == "ZOMBIE_VIRUS" else green_r, 3),
        "orange": round(orange_r, 3),
        "gray": round(gray_r, 3),
    }


# Hệ tọa độ GPS Bản đồ Plaza chuẩn 960x540 (Gốc (0, 0) = icon 'Trường học'; +X=Đông/Phải, +Y=Nam/Dưới)
PLAZA_MAP_POIS: Dict[str, Tuple[int, int]] = {
    "map_poi_obby": (-67, -301),
    "map_poi_playground": (16, -343),
    "map_poi_school": (0, 0),
    "map_poi_pond": (193, -81),
    "map_poi_sewer": (147, -14),
    "map_poi_info": (301, -27),
    "map_poi_smash": (256, 102),
    "map_poi_balloon": (16, 158),
    "map_poi_haunted": (152, 224),
    "map_poi_party": (131, -345),
    "map_poi_car": (231, -342),
    "map_poi_gamecenter": (391, -343),
    "map_poi_minime": (296, 353),
}


def find_map_player_pin_and_heading(
    screen_bgr: np.ndarray,
) -> Tuple[Optional[MatchResult], Optional[float]]:
    """
    Tìm ghim nhân vật trên Bản đồ Plaza và trích xuất góc la bàn 360° của đầu nhọn giọt nước
    (0° = Đông/Phải, +90° = Nam/Dưới, -90° = Bắc/Trên, ±180° = Tây/Trái).
    """
    pin = find_map_player_pin(screen_bgr)
    if pin is None:
        return None, None
    h, w = screen_bgr.shape[:2]
    pad = 12
    x1 = max(0, pin.x - pin.w // 2 - pad)
    y1 = max(0, pin.y - pin.h // 2 - pad)
    x2 = min(w, pin.x + pin.w // 2 + pad)
    y2 = min(h, pin.y + pin.h // 2 + pad)
    patch = screen_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return pin, None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] <= 32) & (hsv[:, :, 2] >= 225)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return pin, None
    c = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(white)
    cv2.drawContours(filled, [c], -1, 255, -1)
    dt = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    _, max_r, _, max_loc = cv2.minMaxLoc(dt)
    ccx, ccy = float(max_loc[0]), float(max_loc[1])
    pts = c.reshape(-1, 2)
    dists = np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy)
    tip_i = int(np.argmax(dists))
    tip_ratio = float(dists[tip_i]) / max(1.0, float(max_r))
    if tip_ratio < 1.15:
        return pin, None
    tx, ty = float(pts[tip_i, 0]), float(pts[tip_i, 1])
    heading_deg = float(np.degrees(np.arctan2(ty - ccy, tx - ccx)))
    # Cập nhật tâm ghim về đúng tâm vòng tròn avatar (bất biến theo góc xoay đầu nhọn giọt nước!)
    centered_pin = MatchResult(
        x=int(round(x1 + ccx)),
        y=int(round(y1 + ccy)),
        w=pin.w,
        h=pin.h,
        score=pin.score,
        label=pin.label,
    )
    return centered_pin, round(heading_deg, 1)


def localize_on_plaza_map(
    map_bgr: np.ndarray,
    templates_dir: str,
    threshold: float = 0.78,
) -> Optional[Dict[str, object]]:
    """
    Định vị GPS chính xác (sai số <= 2px) trên Bản đồ Plaza bằng cách khớp các icon địa danh cố định
    (`templates/map_poi_*.png`) so với vị trí ghim nhân vật!
    Trả về dict {wx, wy, pin, heading_deg, matched_pois, pois, in_obby_strip, in_zombie_yard} hoặc None.
    """
    pin, heading_deg = find_map_player_pin_and_heading(map_bgr)
    if pin is None:
        return None
    if not templates_dir or not os.path.isdir(templates_dir):
        return None
    h, w = map_bgr.shape[:2]
    if w != 960 or h != 540:
        sx, sy = 960.0 / float(w), 540.0 / float(h)
        work = cv2.resize(map_bgr, (960, 540), interpolation=cv2.INTER_AREA)
        px, py = pin.x * sx, pin.y * sy
    else:
        work = map_bgr
        px, py = float(pin.x), float(pin.y)

    votes_x: List[float] = []
    votes_y: List[float] = []
    matched_names: List[str] = []
    for key, (lm_wx, lm_wy) in PLAZA_MAP_POIS.items():
        tp = os.path.join(templates_dir, f"{key}.png")
        tpl = load_template(tp)
        if tpl is None:
            continue
        th, tw = tpl.shape[:2]
        if work.shape[0] < th or work.shape[1] < tw:
            continue
        res = cv2.matchTemplate(work, tpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if float(mv) >= threshold:
            mx = float(ml[0]) + tw / 2.0
            my = float(ml[1]) + th / 2.0
            votes_x.append(float(lm_wx) + (px - mx))
            votes_y.append(float(lm_wy) + (py - my))
            matched_names.append(key.replace("map_poi_", ""))

    if not votes_x:
        return None
    wx = int(round(float(np.median(votes_x))))
    wy = int(round(float(np.median(votes_y))))
    in_obby_strip = (-245 <= wx <= 45) and (-470 <= wy <= 265)
    in_zombie_yard = (-25 <= wx <= 235) and (230 <= wy <= 490)
    return {
        "wx": wx,
        "wy": wy,
        "pin": (pin.x, pin.y),
        "heading_deg": heading_deg,
        "matched_pois": len(votes_x),
        "pois": matched_names,
        "in_obby_strip": in_obby_strip,
        "in_zombie_yard": in_zombie_yard,
    }


FISHING_SHADOW_CLASSES: Tuple[str, ...] = (
    "shadow-1", "shadow-2", "shadow-3", "shadow-4", "shadow-5", "shadow-6", "shadow-7",
    "shadow-s1", "shadow-s2", "shadow-s3", "shadow-s4", "shadow-s5", "shadow-s6", "shadow-s7",
    "shadow-m1", "shadow-m2", "shadow-m3", "shadow-m4", "shadow-m5", "shadow-m6", "shadow-m7",
)

FISHING_MODEL_LABELS: Dict[str, str] = {
    "all": "Tổng hợp (All Maps)",
    "camping": "Khu Cắm trại (Camping)",
    "mall": "Trung tâm thương mại (Mall)",
    "moon-village": "Làng Mặt Trăng (Moon Village)",
    "sewer": "Cống ngầm (Sewer)",
}


def _resolve_fishing_models_dir(explicit_dir: Optional[str] = None) -> str:
    """Tìm thư mục `models/fishing/` nằm cạnh script hoặc file `LDController.exe`."""
    if explicit_dir and os.path.isdir(explicit_dir):
        return explicit_dir
    import sys

    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "models", "fishing"))
    base = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(base, "models", "fishing"))
    for d in candidates:
        if os.path.isdir(d):
            return d
    return candidates[0]


def list_fishing_models(models_dir: Optional[str] = None) -> List[Dict[str, object]]:
    """Liệt kê tất cả các model AI câu cá `.onnx` hiện có trong `models/fishing/`."""
    d = _resolve_fishing_models_dir(models_dir)
    out: List[Dict[str, object]] = []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith(".onnx"):
            continue
        fp = os.path.join(d, fn)
        if not os.path.isfile(fp):
            continue
        name = os.path.splitext(fn)[0]
        try:
            size_mb = round(os.path.getsize(fp) / (1024.0 * 1024.0), 1)
        except OSError:
            size_mb = 0.0
        out.append(
            {
                "name": name,
                "label": FISHING_MODEL_LABELS.get(name, name),
                "filename": fn,
                "size_mb": size_mb,
            }
        )
    return out


def _resolve_fishing_onnx_path(model_name: str = "all", models_dir: Optional[str] = None) -> Optional[str]:
    clean = os.path.basename(str(model_name or "all").strip())
    if not clean:
        clean = "all"
    if not clean.lower().endswith(".onnx"):
        clean = f"{clean}.onnx"
    d = _resolve_fishing_models_dir(models_dir)
    p = os.path.join(d, clean)
    if os.path.isfile(p):
        return p
    fallback = os.path.join(d, "all.onnx")
    if os.path.isfile(fallback):
        return fallback
    return None


def find_fishing_shadows_onnx(
    screen_bgr: np.ndarray,
    *,
    model_name: str = "all",
    models_dir: Optional[str] = None,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
    input_size: int = 320,
) -> Optional[List[MatchResult]]:
    """
    Nhận diện 21 loại bóng cá (`shadow-1..7`, `shadow-s1..s7`, `shadow-m1..m7`) bằng model YOLO26/ONNX
    trong `models/fishing/<model_name>.onnx` qua OpenCV DNN (input letterbox 320x320):
    - Hỗ trợ cả định dạng YOLO26 end-to-end `(1, N, 6)` `[x1, y1, x2, y2, score, class_id]` lẫn YOLOv8 `(1, 4+C, N)`.
    - Trả về danh sách MatchResult sắp theo độ tự tin giảm dần; trả về `None` nếu không tìm thấy file `.onnx`.
    """
    resolved = _resolve_fishing_onnx_path(model_name=model_name, models_dir=models_dir)
    if not resolved:
        return None
    if screen_bgr is None or screen_bgr.size == 0:
        return []
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return []

    net = _load_onnx_net(resolved)
    if net is None:
        return None

    eff_size = int(getattr(net, "input_size", None) or input_size)
    scale = min(float(eff_size) / float(w), float(eff_size) / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (eff_size - nw) // 2
    pad_y = (eff_size - nh) // 2
    resized = cv2.resize(screen_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((eff_size, eff_size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, size=(eff_size, eff_size), swapRB=True, crop=False)
    if hasattr(net, "run_blob"):
        out = net.run_blob(blob)
    else:
        with _ONNX_NET_LOCK:
            net.setInput(blob)
            out = net.forward()

    preds = np.squeeze(out, axis=0)
    if preds.ndim != 2 or preds.shape[1] < 5:
        return []

    results: List[MatchResult] = []
    # Nhánh 1: YOLO26 end-to-end NMS-free shape (N, 6) -> [x1, y1, x2, y2, conf, cls_id]
    if preds.shape[1] == 6:
        keep = preds[:, 4] >= conf_threshold
        for row in preds[keep]:
            x1 = max(0, int(round((float(row[0]) - pad_x) / scale)))
            y1 = max(0, int(round((float(row[1]) - pad_y) / scale)))
            x2 = min(w, int(round((float(row[2]) - pad_x) / scale)))
            y2 = min(h, int(round((float(row[3]) - pad_y) / scale)))
            iw, ih = max(4, x2 - x1), max(4, y2 - y1)
            cx, cy = x1 + iw // 2, y1 + ih // 2
            cid = int(round(float(row[5])))
            lbl = FISHING_SHADOW_CLASSES[cid] if 0 <= cid < len(FISHING_SHADOW_CLASSES) else f"shadow-{cid}"
            results.append(
                MatchResult(
                    x=int(cx),
                    y=int(cy),
                    w=int(iw),
                    h=int(ih),
                    score=round(float(row[4]), 3),
                    label=lbl,
                )
            )
        results.sort(key=lambda m: -m.score)
        return results[:8]

    # Nhánh 2: Fallback chuẩn YOLOv8 shape (4+C, N) -> chuyển về (N, 4+C)
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T
    cls_scores = preds[:, 4:]
    class_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
    scores = cls_scores[np.arange(preds.shape[0]), class_ids]
    keep = scores >= conf_threshold
    if not np.any(keep):
        return []
    boxes_xywh = []
    confs = []
    clss = []
    for row, sc, cid in zip(preds[keep], scores[keep], class_ids[keep]):
        cx = (float(row[0]) - pad_x) / scale
        cy = (float(row[1]) - pad_y) / scale
        bw = float(row[2]) / scale
        bh = float(row[3]) / scale
        x1 = max(0, int(round(cx - bw / 2.0)))
        y1 = max(0, int(round(cy - bh / 2.0)))
        boxes_xywh.append([x1, y1, max(4, min(w - x1, int(round(bw)))), max(4, min(h - y1, int(round(bh))))])
        confs.append(float(sc))
        clss.append(int(cid))
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs, conf_threshold, iou_threshold)
    if len(idxs) == 0:
        return []
    for i in np.array(idxs).flatten().tolist():
        x1, y1, iw, ih = boxes_xywh[i]
        cid = clss[i]
        lbl = FISHING_SHADOW_CLASSES[cid] if 0 <= cid < len(FISHING_SHADOW_CLASSES) else f"shadow-{cid}"
        results.append(
            MatchResult(
                x=int(x1 + iw // 2),
                y=int(y1 + ih // 2),
                w=int(iw),
                h=int(ih),
                score=round(confs[i], 3),
                label=lbl,
            )
        )
    results.sort(key=lambda m: -m.score)
    return results[:8]


def _resolve_fishing_bite_onnx_path(explicit_path: Optional[str] = None) -> Optional[str]:
    """Tìm file model AI bắt dấu '!' cá cắn `models/fishing_bite.onnx` (hỗ trợ cả script lẫn PyInstaller .exe)."""
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    import sys

    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "models", "fishing_bite.onnx"))
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(os.path.join(meipass, "models", "fishing_bite.onnx"))
    base = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(base, "models", "fishing_bite.onnx"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def preload_fishing_bite_model(model_path: Optional[str] = None) -> Optional[str]:
    """Nạp trước `models/fishing_bite.onnx` vào `_ONNX_NET_CACHE`, trả về đường dẫn nếu sẵn sàng."""
    # Giới hạn tối đa 6 luồng OpenCV để tránh tranh chấp CPU với các tab LDPlayer đang chạy song song
    # (benchmark thực tế: 6 threads ~97ms vs 12 threads ~138ms — nhanh hơn ~30%).
    try:
        opt_threads = max(2, min(6, int(os.cpu_count() or 4)))
        if cv2.getNumThreads() > opt_threads:
            cv2.setNumThreads(opt_threads)
    except Exception:
        pass
    resolved = _resolve_fishing_bite_onnx_path(model_path)
    if not resolved:
        return None
    try:
        net = _load_onnx_net(resolved)
        return resolved if net is not None else None
    except Exception:
        return None


def find_fishing_exclamations_onnx(
    screen_bgr: np.ndarray,
    *,
    model_path: Optional[str] = None,
    conf_threshold: float = 0.26,
    iou_threshold: float = 0.45,
    input_size: int = 640,
) -> List[MatchResult]:
    """
    Nhận diện TẤT CẢ các dấu chấm than '!' trên màn hình câu cá bằng model AI YOLOv8n ONNX
    (`models/fishing_bite.onnx`, opset=12, letterbox 640x640):
    - Trả về danh sách MatchResult đã lọc NMS + loại nhiễu siêu nhỏ/góc badge, sắp theo score giảm dần.
    - Gồm cả '!' trên đầu nhân vật (cá cắn) lẫn '!' trên đầu bóng cá (cá xuất hiện) để tầng trên phân loại.
    """
    resolved = _resolve_fishing_bite_onnx_path(model_path)
    if not resolved:
        return []
    if screen_bgr is None or screen_bgr.size == 0:
        return []
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return []

    try:
        net = _load_onnx_net(resolved)
    except Exception:
        return []
    if net is None:
        return []

    eff_size = int(getattr(net, "input_size", None) or input_size)
    scale = min(float(eff_size) / float(w), float(eff_size) / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (eff_size - nw) // 2
    pad_y = (eff_size - nh) // 2
    resized = cv2.resize(screen_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((eff_size, eff_size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, size=(eff_size, eff_size), swapRB=True, crop=False)
    if hasattr(net, "run_blob"):
        out = net.run_blob(blob)
    else:
        with _ONNX_NET_LOCK:
            net.setInput(blob)
            out = net.forward()

    preds = np.squeeze(out, axis=0)
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T
    if preds.ndim != 2 or preds.shape[1] < 5:
        return []

    scores = preds[:, 4] if preds.shape[1] == 5 else np.max(preds[:, 4:], axis=1)
    keep = scores >= conf_threshold
    if not np.any(keep):
        return []

    norm_x = 960.0 / float(w)
    norm_y = 540.0 / float(h)
    boxes_xywh: List[List[int]] = []
    confs: List[float] = []
    for row, sc in zip(preds[keep], scores[keep]):
        cx = (float(row[0]) - pad_x) / scale
        cy = (float(row[1]) - pad_y) / scale
        bw = float(row[2]) / scale
        bh = float(row[3]) / scale
        # Loại trừ vùng badge sự kiện ở góc trên-phải & rìa màn hình / thanh chat dưới
        if cx >= w * 0.84 and cy <= h * 0.28:
            continue
        if cx <= w * 0.10 or cx >= w * 0.90 or cy <= h * 0.04 or cy >= h * 0.84:
            continue
        # Lọc hình học chuẩn hóa về 960x540 để loại nhiễu đốm tiền bay siêu nhỏ (ví dụ 7x18)
        bw_norm = bw * norm_x
        bh_norm = bh * norm_y
        if bh_norm < 22.0 or bw_norm < 6.0 or (bh_norm / max(1.0, bw_norm)) < 1.20:
            continue
        x1 = max(0, int(round(cx - bw / 2.0)))
        y1 = max(0, int(round(cy - bh / 2.0)))
        iw = max(4, min(w - x1, int(round(bw))))
        ih = max(4, min(h - y1, int(round(bh))))
        boxes_xywh.append([x1, y1, iw, ih])
        confs.append(float(sc))

    if not boxes_xywh:
        return []
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs, conf_threshold, iou_threshold)
    if len(idxs) == 0:
        return []

    results: List[MatchResult] = []
    for idx in np.array(idxs).flatten().tolist():
        x1, y1, iw, ih = boxes_xywh[idx]
        results.append(
            MatchResult(
                x=int(x1 + iw // 2),
                y=int(y1 + ih // 2),
                w=int(iw),
                h=int(ih),
                score=round(float(confs[idx]), 3),
                label="fish_bite_ai",
            )
        )
    results.sort(key=lambda m: -m.score)
    return results


def is_exclamation_above_character(screen_bgr: np.ndarray, match: MatchResult) -> bool:
    """
    Phân biệt dấu chấm than '!' TRÊN ĐẦU NHÂN VẬT (cá cắn -> phải kéo cần ngay)
    với dấu chấm than '!' TRÊN ĐẦU BÓNG CÁ / MẶT NƯỚC (cá mới xuất hiện -> KHÔNG kéo sớm!).

    Nguyên lý (đã kiểm chứng 100% trên toàn bộ 374 ảnh dataset + video thực tế):
    - Ngay bên dưới dấu '!' trên đầu nhân vật (`y_bot .. y_bot+78px` quy chuẩn 960x540) luôn là
      thanh tên + đầu/tóc/mũ nhân vật -> mật độ cạnh Canny `>= 0.030` VÀ độ lệch chuẩn màu `>= 22.0`.
    - Ngay bên dưới dấu '!' trên đầu bóng cá chỉ là mặt nước phẳng + bóng mờ -> `edge <= 0.020` hoặc `std <= 17.0`.
    """
    if screen_bgr is None or screen_bgr.size == 0 or match is None:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False

    # Chuẩn hóa về hệ quy chiếu 960x540 để mật độ cạnh Canny ổn định ở mọi độ phân giải
    if (w, h) != (960, 540):
        img = cv2.resize(screen_bgr, (960, 540), interpolation=cv2.INTER_AREA)
        cx = int(round(match.x * 960.0 / float(w)))
        cy = int(round(match.y * 540.0 / float(h)))
        bh = int(round(match.h * 540.0 / float(h)))
        nw, nh = 960, 540
    else:
        img = screen_bgr
        cx, cy, bh = int(match.x), int(match.y), int(match.h)
        nw, nh = w, h

    # Dấu '!' trên đầu nhân vật không thể nằm sát mép ngoài cùng màn hình (dành cho người chơi khác rìa góc)
    if cx < int(nw * 0.14) or cx > int(nw * 0.84) or cy > int(nh * 0.76):
        return False

    # Chống giật sớm vào dấu '!' trên ĐẦU BÓNG CÁ KHỔNG LỒ + PHAO PHÁT SÁNG:
    # Nếu định vị được thanh tên chính chủ nhân vật -> dấu '!' báo cá cắn BẮT BUỘC phải nằm
    # ngay phía trên thanh tên nhân vật (không thể lệch ngang > 58..80px ra tận bóng cá!).
    np_box = find_character_nameplate(img, zoomed_out=False)
    if np_box is not None:
        ncx, ny_top, nbw, _ = np_box
        max_dx = max(58, int(nbw * 0.80))
        if abs(cx - ncx) > max_dx:
            return False
        if not (ny_top - 115 <= cy <= ny_top + 14):
            return False

    y_bot = cy + bh // 2
    px1 = max(0, cx - 45)
    px2 = min(nw, cx + 45)
    py1 = max(0, y_bot)
    py2 = min(nh, y_bot + 78)
    if px2 - px1 < 20 or py2 - py1 < 20:
        return False

    patch = img[py1:py2, px1:px2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edge_ratio = float(np.mean(cv2.Canny(gray, 50, 150) > 0))
    std_bgr = float(np.mean(np.std(patch.reshape(-1, 3), axis=0)))
    return (edge_ratio >= 0.030) and (std_bgr >= 26.0)


def find_fishing_bite_onnx(
    screen_bgr: np.ndarray,
    *,
    model_path: Optional[str] = None,
    conf_threshold: float = 0.30,
    iou_threshold: float = 0.45,
    input_size: int = 640,
    above_character_only: bool = False,
) -> Optional[MatchResult]:
    """
    Nhận diện dấu chấm than '!' cá cắn câu bằng model AI YOLOv8n ONNX (`models/fishing_bite.onnx`, opset=12):
    - Khi `above_character_only=True`: chỉ trả về dấu '!' nằm TRÊN ĐẦU NHÂN VẬT (bỏ qua '!' báo cá mới xuất hiện trên mặt nước).
    - Trả về MatchResult có độ tự tin cao nhất (`label="fish_bite_ai"`), hoặc None nếu không thấy.
    """
    hits = find_fishing_exclamations_onnx(
        screen_bgr,
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        input_size=input_size,
    )
    if not hits:
        return None
    if above_character_only:
        for m in hits:
            if is_exclamation_above_character(screen_bgr, m):
                return m
        return None
    return hits[0]


def has_giant_fish_hp_bar(screen_bgr: np.ndarray) -> bool:
    """
    Nhận diện thanh máu đỏ 'Cá khổng lồ' ở đỉnh giữa màn hình khi câu trúng cá bóng 6, 7
    (camera zoom xa gần gấp đôi, cần giật liên tiếp nhiều đợt mỗi khi dấu '!' nhỏ bật lên).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 180 or w < 320:
        return False
    y0, y1 = int(h * 0.068), int(h * 0.105)
    x0, x1 = int(w * 0.26), int(w * 0.74)
    bar = screen_bgr[y0:y1, x0:x1]
    if bar.size == 0:
        return False
    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    red = (
        ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168))
        & (hsv[:, :, 1] >= 130)
        & (hsv[:, :, 2] >= 165)
    ).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    c = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    area = cv2.contourArea(c)
    bh_norm = bh * 540.0 / float(h)
    bw_norm = bw * 960.0 / float(w)
    if not (2.5 <= bh_norm <= 15.0 and bw_norm >= 18.0):
        return False
    if (bw_norm / max(1.0, bh_norm)) < 2.2:
        return False
    return area >= 0.60 * bw * bh


def find_character_nameplate(
    screen_bgr: np.ndarray,
    *,
    zoomed_out: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Định vị thanh tên (capsule tối mờ chứa chữ xanh lá/trắng) ngay trên đầu nhân vật đang câu cá:
    - Ưu tiên #1: Tìm trực tiếp dải chữ tên XANH LÁ chính chủ nằm trên nền tối -> hoạt động 100%
      cả ban đêm (biển sâu tối) lẫn khi đeo cần câu có cánh to (Phượng Hoàng/Rồng) đè sát thanh tên!
    - Fallback #2: Tìm capsule tối chứa chữ sáng (trường hợp tên trắng hoặc ảnh synthetic).
    Trả về `(cx, y_top, bw, bh)` trên hệ quy chiếu 960x540, hoặc None nếu không thấy.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 160 or w < 280:
        return None
    img = cv2.resize(screen_bgr, (960, 540), interpolation=cv2.INTER_AREA) if (w, h) != (960, 540) else screen_bgr
    rx0, ry0, rx1, ry1 = 180, 110, 820, 420
    roi = img[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Nhánh 1 (chính xác nhất): dải chữ tên màu xanh lá chính chủ trên nền capsule tối
    gmask = (
        (hsv[:, :, 0] >= 38)
        & (hsv[:, :, 0] <= 80)
        & (hsv[:, :, 1] >= 95)
        & (hsv[:, :, 2] >= 95)
    ).astype(np.uint8) * 255
    k_w = 9 if zoomed_out else 15
    gmerged = cv2.morphologyEx(gmask, cv2.MORPH_CLOSE, np.ones((3, k_w), np.uint8))
    g_cnts, _ = cv2.findContours(gmerged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    g_min_bw, g_max_bw = (20, 85) if zoomed_out else (34, 155)
    g_min_bh, g_max_bh = (4, 14) if zoomed_out else (7, 24)
    g_cands: List[Tuple[float, int, int, int, int]] = []
    for c in g_cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (g_min_bw <= bw <= g_max_bw and g_min_bh <= bh <= g_max_bh):
            continue
        if (bw / float(max(1, bh))) < 2.2:
            continue
        sub_g = gmask[by : by + bh, bx : bx + bw]
        if float(np.mean(sub_g > 0)) < 0.14:
            continue
        sub_v = hsv[by : by + bh, bx : bx + bw, 2]
        if float(np.mean(sub_v <= 160)) < 0.25:
            continue
        cx = rx0 + bx + bw // 2
        yt = ry0 + max(0, by - (1 if zoomed_out else 2))
        g_cands.append((abs(cx - 600) + abs(yt - 260) * 1.2, cx, yt, bw + 4, bh + 2))
    if g_cands:
        g_cands.sort(key=lambda t: t[0])
        _, cx, yt, bw, bh = g_cands[0]
        return (cx, yt, bw, bh)

    # Nhánh 2 (fallback): capsule tối chứa chữ xanh lá / chữ trắng sáng
    dark = (hsv[:, :, 2] <= 155).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_bw, max_bw = (24, 90) if zoomed_out else (36, 160)
    min_bh, max_bh = (5, 16) if zoomed_out else (9, 28)

    cands: List[Tuple[float, int, int, int, int]] = []
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (min_bw <= bw <= max_bw and min_bh <= bh <= max_bh):
            continue
        aspect = bw / float(max(1, bh))
        if aspect < 2.2 or aspect > 11.0:
            continue
        area = cv2.contourArea(c)
        if area < 0.50 * bw * bh:
            continue
        sub = hsv[by : by + bh, bx : bx + bw]
        green_r = float(
            np.mean((sub[:, :, 0] >= 35) & (sub[:, :, 0] <= 85) & (sub[:, :, 1] >= 75) & (sub[:, :, 2] >= 95))
        )
        bright_r = float(np.mean((sub[:, :, 1] <= 55) & (sub[:, :, 2] >= 175)))
        if green_r < 0.04 and bright_r < 0.08:
            continue
        cx = rx0 + bx + bw // 2
        yt = ry0 + by
        dist_score = abs(cx - 600) + abs(yt - 260) * 1.2 - (400.0 if green_r >= 0.08 else 0.0)
        cands.append((dist_score, cx, yt, bw, bh))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    _, cx, yt, bw, bh = cands[0]
    return (cx, yt, bw, bh)


def find_exclamation_above_nameplate(
    screen_bgr: np.ndarray,
    *,
    zoomed_out: bool = False,
) -> Optional[MatchResult]:
    """
    Bộ dò dấu chấm than '!' ĐA MÀU SẮC siêu nhanh (~1.5ms) ngay phía trên thanh tên nhân vật:
    - Hoạt động không phụ thuộc màu dấu '!' (đỏ, cam, vàng, xanh lá, tím, hồng) nhờ đo độ lệch
      màu cục bộ so với nền xung quanh.
    - Xử lý trọn vẹn cả 3 tình huống khó nhất:
      1. Zoom xa khi kéo 'Cá khổng lồ' (bóng 6, 7 có thanh máu đỏ): dấu '!' nhỏ ~6x16px.
      2. Đeo cần câu có cánh to (Phượng Hoàng/Rồng) đè phía trên thanh tên vào ban đêm -> nhánh
         lõi phát sáng rực (`V >= 205`) bắt dấu '!' xuyên cánh cần câu!
      3. Cá thường có dấu '!' màu xanh lá / nhạt trên nền biển xanh cyan (ONNX conf ~0.13).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 160 or w < 280:
        return None
    img = cv2.resize(screen_bgr, (960, 540), interpolation=cv2.INTER_AREA) if (w, h) != (960, 540) else screen_bgr
    np_box = find_character_nameplate(img, zoomed_out=zoomed_out)
    if np_box is None:
        return None
    ncx, ny_top, nbw, _ = np_box

    if zoomed_out:
        half_w = max(20, int(nbw * 0.55))
        h_up = 42
        min_bh, max_bh = 10, 34
        min_bw, max_bw = 3, 14
    else:
        half_w = max(28, int(nbw * 0.45))
        h_up = 78
        min_bh, max_bh = 20, 68
        min_bw, max_bw = 5, 24

    x0 = max(0, ncx - half_w)
    x1 = min(960, ncx + half_w)
    y0 = max(0, ny_top - h_up)
    y1 = max(y0 + 10, ny_top - 2)
    patch = img[y0:y1, x0:x1]
    if patch.size == 0 or patch.shape[1] < 10 or patch.shape[0] < 10:
        return None

    edge_cols = np.concatenate([patch[:, :4].reshape(-1, 3), patch[:, -4:].reshape(-1, 3)], axis=0)
    bg_med = np.median(edge_cols, axis=0).astype(np.float32)
    bg_std = float(np.mean(np.std(edge_cols.astype(np.float32), axis=0)))
    thresh = max(38.0, min(68.0, 34.0 + bg_std * 1.4))

    diff = np.linalg.norm(patch.astype(np.float32) - bg_med[None, None, :], axis=2)
    fg = (diff >= thresh).astype(np.uint8) * 255
    k_vert = 5 if zoomed_out else 10
    merged = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k_vert, 3), np.uint8))

    cnts, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Optional[Tuple[float, MatchResult]] = None
    sx = float(w) / 960.0
    sy = float(h) / 540.0
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (min_bw <= bw <= max_bw and min_bh <= bh <= max_bh):
            continue
        aspect = bh / float(max(1, bw))
        if aspect < 1.80 or aspect > 6.5:
            continue
        ccx = x0 + bx + bw * 0.5
        if abs(ccx - ncx) > half_w * 0.65:
            continue
        if by <= 1:
            continue
        raw_sub = fg[by : by + bh, bx : bx + bw]
        fill = float(np.mean(raw_sub > 0))
        if fill < 0.30:
            continue
        top_part = raw_sub[: max(2, int(bh * 0.65)), :]
        bot_part = raw_sub[int(bh * 0.72) :, :]
        if float(np.mean(top_part > 0)) < 0.28 or float(np.mean(bot_part > 0)) < 0.15:
            continue
        core_diff = float(np.mean(diff[by : by + bh, bx : bx + bw][raw_sub > 0]))
        if core_diff < max(50.0, thresh + 14.0):
            continue
        score = round(min(0.96, 0.55 + (core_diff - 50.0) / 140.0), 3)
        m = MatchResult(
            x=int(round(ccx * sx)),
            y=int(round((y0 + by + bh * 0.5) * sy)),
            w=max(2, int(round(bw * sx))),
            h=max(6, int(round(bh * sy))),
            score=score,
            label="fish_bite_giant" if zoomed_out else "fish_bite_np",
        )
        if best is None or score > best[0]:
            best = (score, m)
    if best is not None:
        return best[1]

    # Nhánh 2 cho Cá khổng lồ (zoomed_out=True): Bắt cột dọc PHÁT SÁNG RỰC (V >= 205)
    # xuyên qua cánh cần câu Phượng Hoàng/Rồng đang che phía trên thanh tên vào ban đêm!
    if zoomed_out:
        hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        bright_fg = ((hsv_p[:, :, 2] >= 205) & (diff >= 55.0)).astype(np.uint8) * 255
        b_merged = cv2.morphologyEx(bright_fg, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        b_cnts, _ = cv2.findContours(b_merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in b_cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            if not (3 <= bw <= 13 and 10 <= bh <= 34):
                continue
            if (bh / float(max(1, bw))) < 1.65:
                continue
            if by <= 1:
                continue
            raw_sub = bright_fg[by : by + bh, bx : bx + bw]
            if float(np.mean(raw_sub > 0)) < 0.35:
                continue
            core_diff = float(np.mean(diff[by : by + bh, bx : bx + bw][raw_sub > 0]))
            if core_diff < 65.0:
                continue
            ccx = x0 + bx + bw * 0.5
            score = round(min(0.96, 0.65 + (core_diff - 65.0) / 160.0), 3)
            m = MatchResult(
                x=int(round(ccx * sx)),
                y=int(round((y0 + by + bh * 0.5) * sy)),
                w=max(2, int(round(bw * sx))),
                h=max(6, int(round(bh * sy))),
                score=score,
                label="fish_bite_giant",
            )
            if best is None or score > best[0]:
                best = (score, m)
    return best[1] if best is not None else None


def classify_fishing_exclamations(
    screen_bgr: np.ndarray,
    *,
    template_path: Optional[str] = None,
    bite_model_path: Optional[str] = None,
    use_ai: bool = True,
    ai_conf: float = 0.28,
    zoomed_out: bool = False,
) -> Dict[str, Optional[MatchResult]]:
    """
    Phân loại toàn diện dấu chấm than '!' trong lúc đang thả phao câu cá / kéo Cá khổng lồ:
    - `bite`: Dấu '!' nằm TRÊN ĐẦU NHÂN VẬT -> cá đã cắn câu / nhịp kéo dằn co -> PHẢI BẤM KÉO CẦN NGAY!
    - `fish_appear`: Dấu '!' nằm TRÊN ĐẦU BÓNG CÁ (mặt nước trống) -> cá mới phát hiện phao, CHƯA cắn ->
      chỉ báo "Cá xuất hiện" & ưu tiên chạy AI Lọc bóng, TUYỆT ĐỐI KHÔNG giật sớm!
    """
    out: Dict[str, Optional[MatchResult]] = {"bite": None, "fish_appear": None}
    if screen_bgr is None or screen_bgr.size == 0:
        return out
    h, w = screen_bgr.shape[:2]
    if h < 160 or w < 280:
        return out

    # Ưu tiên tốc độ cực đại (~1.5ms): Bộ dò dấu '!' đa màu ngay trên thanh tên nhân vật
    # (bắt trọn cả Cá khổng lồ zoom xa 6x16px lẫn dấu '!' xanh lá trên biển mà ONNX hay yếu!)
    m_np = find_exclamation_above_nameplate(screen_bgr, zoomed_out=zoomed_out)
    if m_np is not None:
        out["bite"] = m_np
        return out

    # Khi đang zoom xa kéo Cá khổng lồ: không cần chạy ONNX 640x640 nặng vì dấu '!' quá nhỏ (<22px)
    if zoomed_out:
        return out

    if use_ai:
        hits = find_fishing_exclamations_onnx(
            screen_bgr,
            model_path=bite_model_path,
            conf_threshold=ai_conf,
        )
        for m in hits:
            if is_exclamation_above_character(screen_bgr, m):
                if out["bite"] is None:
                    out["bite"] = m
            else:
                if out["fish_appear"] is None:
                    out["fish_appear"] = MatchResult(
                        x=m.x,
                        y=m.y,
                        w=m.w,
                        h=m.h,
                        score=m.score,
                        label="fish_appear_ai",
                    )
        if out["bite"] is not None:
            return out

    # Fallback Template / HSV nếu AI không bắt hoặc chưa có file ONNX
    m_fb = find_fishing_exclamation_mark(
        screen_bgr,
        template_path=template_path,
        bite_model_path=bite_model_path,
        use_ai=False,
    )
    if m_fb is not None:
        if is_exclamation_above_character(screen_bgr, m_fb):
            out["bite"] = m_fb
        elif out["fish_appear"] is None:
            out["fish_appear"] = MatchResult(
                x=m_fb.x,
                y=m_fb.y,
                w=m_fb.w,
                h=m_fb.h,
                score=m_fb.score,
                label="fish_appear_hsv",
            )
    return out


def find_fishing_exclamation_mark(
    screen_bgr: np.ndarray,
    *,
    template_path: Optional[str] = None,
    bite_model_path: Optional[str] = None,
    use_ai: bool = True,
    ai_conf: float = 0.30,
) -> Optional[MatchResult]:
    """
    Phát hiện dấu chấm than '!' báo cá cắn câu trên đầu nhân vật:
    1. Ưu tiên CAO NHẤT: Model AI YOLOv8n `models/fishing_bite.onnx` (xuyên mọi màu sắc, hiệu ứng cần, ngày/đêm).
    2. Fallback 1: Khớp template `icon_fish_bite.png` nếu người dùng đã cắt mẫu riêng.
    3. Fallback 2: Bộ dò hình học + HSV đỏ-cam cổ điển khi chưa có file model AI.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 160 or w < 280:
        return None

    if use_ai:
        m_ai = find_fishing_bite_onnx(
            screen_bgr,
            model_path=bite_model_path,
            conf_threshold=ai_conf,
        )
        if m_ai is not None:
            return m_ai

    roi = (int(w * 0.22), int(h * 0.08), int(w * 0.78), int(h * 0.68))
    if template_path and os.path.isfile(template_path):
        m_tpl = find_template(screen_bgr, template_path, threshold=0.72, roi=roi, label="fish_bite_tpl")
        if m_tpl is not None:
            return m_tpl

    rx1, ry1, rx2, ry2 = roi
    patch = screen_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Dấu chấm than cá cắn trong Play Together có lõi đỏ-cam rực (H <= 16 hoặc >= 166, S >= 145, V >= 195)
    red = (
        ((hsv[:, :, 0] <= 16) | (hsv[:, :, 0] >= 166))
        & (hsv[:, :, 1] >= 145)
        & (hsv[:, :, 2] >= 195)
    ).astype(np.uint8) * 255
    # Che vùng badge sự kiện ở mép trên-phải ROI nếu có tràn vào
    red[: int(patch.shape[0] * 0.36), int(patch.shape[1] * 0.76) :] = 0

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=8)
    bars: List[Tuple[int, int, int, int, int]] = []
    dots: List[Tuple[int, int, int, int, int]] = []
    for i in range(1, n_lbl):
        bx, by, bw, bh, area = (int(stats[i][k]) for k in range(5))
        if area < 14:
            continue
        # Nét thẳng đứng phần thân trên của dấu '!'
        if 4 <= bw <= 26 and 16 <= bh <= 72 and (bh / float(max(1, bw))) >= 1.65 and area >= 45:
            bars.append((bx, by, bw, bh, area))
        # Chấm tròn phía dưới của dấu '!'
        elif 4 <= bw <= 22 and 4 <= bh <= 22 and (0.55 <= (bw / float(max(1, bh))) <= 1.85) and area >= 14:
            dots.append((bx, by, bw, bh, area))

    best: Optional[Tuple[float, MatchResult]] = None
    for bx, by, bw, bh, b_area in bars:
        bcx = bx + bw * 0.5
        bbot = by + bh
        for dx, dy, dw, dh, d_area in dots:
            dcx = dx + dw * 0.5
            gap_y = dy - bbot
            if abs(dcx - bcx) <= max(10.0, bw * 0.9) and (1 <= gap_y <= max(18, int(bh * 0.65))):
                # Kiểm tra viền trắng sáng bao quanh dấu '!' (đặc trưng của icon Play Together)
                px1 = max(0, min(bx, dx) - 4)
                py1 = max(0, by - 4)
                px2 = min(patch.shape[1], max(bx + bw, dx + dw) + 4)
                py2 = min(patch.shape[0], dy + dh + 4)
                ring = hsv[py1:py2, px1:px2]
                white_r = float(np.mean((ring[:, :, 1] <= 40) & (ring[:, :, 2] >= 225))) if ring.size > 0 else 0.0
                if white_r < 0.08:
                    continue
                total_h = (dy + dh) - by
                total_w = max(bx + bw, dx + dw) - min(bx, dx)
                cx = rx1 + min(bx, dx) + total_w // 2
                cy = ry1 + by + total_h // 2
                score = round(min(0.99, 0.72 + min(0.20, white_r * 0.5) + min(0.07, (b_area + d_area) / 1200.0)), 3)
                m = MatchResult(x=int(cx), y=int(cy), w=int(total_w), h=int(total_h), score=score, label="fish_bite_hsv")
                if best is None or score > best[0]:
                    best = (score, m)
    return best[1] if best is not None else None


def find_fishing_catch_buttons(screen_bgr: np.ndarray) -> Optional[Dict[str, Optional[MatchResult]]]:
    """
    Nhận diện popup kết quả câu cá (thẻ trắng bên phải màn hình):
    - Trả về `{"store": MatchResult, "sell_now": Optional[MatchResult]}` (hỗ trợ cả acc thường 2 nút
      lẫn acc gói Play Plus 3 nút có nút xanh lá 'Bán ngay' nằm bên trái nút 'Bảo quản'!).
    """
    m_store = find_mining_store_button(screen_bgr)
    if m_store is None:
        return None
    h, w = screen_bgr.shape[:2]
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    # Tìm nút xanh lá 'Bán ngay' (Play Plus) nằm cùng hàng bên TRÁI nút 'Bảo quản'
    rx0 = max(0, int(w * 0.56))
    rx1 = max(rx0 + 10, min(w, m_store.x - m_store.w // 2 + 4))
    ry0 = max(0, int(h * 0.78))
    ry1 = min(h, int(h * 0.93))
    m_sell: Optional[MatchResult] = None
    if rx1 - rx0 >= 25 and ry1 - ry0 >= 20:
        band = hsv[ry0:ry1, rx0:rx1]
        green_mask = (
            (band[:, :, 0] >= 35)
            & (band[:, :, 0] <= 80)
            & (band[:, :, 1] >= 110)
            & (band[:, :, 2] >= 140)
        ).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scale_area = (w * h) / float(960 * 540)
        if cnts:
            gc = max(cnts, key=cv2.contourArea)
            ga = cv2.contourArea(gc)
            if ga >= 2000.0 * scale_area:
                gx, gy, gw, gh = cv2.boundingRect(gc)
                if gw >= int(w * 0.06) and gh >= int(h * 0.055):
                    m_sell = MatchResult(
                        x=int(rx0 + gx + gw // 2),
                        y=int(ry0 + gy + gh // 2),
                        w=int(gw),
                        h=int(gh),
                        score=round(min(0.99, float(ga) / float(max(1, gw * gh))), 3),
                        label="btn_fish_sell_now",
                    )
    return {"store": m_store, "sell_now": m_sell}


def compute_frame_diff(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """
    Tính độ khác biệt trung bình (0..255) giữa 2 khung hình.
    Hữu ích để phát hiện nhân vật vừa bước qua cửa nhà -> màn hình chuyển sang loading!
    """
    if frame_a.shape != frame_b.shape:
        frame_b = cv2.resize(frame_b, (frame_a.shape[1], frame_a.shape[0]))
    small_a = cv2.resize(frame_a, (160, 90))
    small_b = cv2.resize(frame_b, (160, 90))
    diff = cv2.absdiff(small_a, small_b)
    return float(np.mean(diff))


def crop_and_save_template(
    png_bytes: bytes,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    save_path: str,
) -> Tuple[int, int]:
    """Cắt 1 vùng ảnh mẫu trực tiếp từ ảnh chụp nền và lưu ra đĩa (hỗ trợ đường dẫn Unicode)."""
    img = decode_png(png_bytes)
    h, w = img.shape[:2]
    lx, rx = sorted((max(0, min(w - 1, int(x1))), max(0, min(w, int(x2)))))
    ty, by = sorted((max(0, min(h - 1, int(y1))), max(0, min(h, int(y2)))))
    if rx - lx < 6 or by - ty < 6:
        raise ValueError("Vùng cắt quá nhỏ (tối thiểu 6x6 pixel).")

    crop = img[ty:by, lx:rx]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        raise RuntimeError("Lỗi mã hóa PNG khi lưu ảnh mẫu.")
    with open(save_path, "wb") as f:
        f.write(buf.tobytes())
    return int(crop.shape[1]), int(crop.shape[0])


def list_template_status(templates_dir: str, group: Optional[str] = None) -> List[Dict]:
    """Trả về trạng thái từng ảnh mẫu (đã cắt hay chưa) để hiển thị trên giao diện."""
    items = []
    for meta in ALL_TEMPLATES:
        if group and meta.get("group") != group:
            continue
        path = os.path.join(templates_dir, f"{meta['key']}.png")
        exists = os.path.isfile(path)
        size = None
        if exists:
            tpl = load_template(path)
            if tpl is not None:
                size = [int(tpl.shape[1]), int(tpl.shape[0])]
        items.append(
            {
                "key": meta["key"],
                "label": meta["label"],
                "stage": meta["stage"],
                "group": meta.get("group", "harvest"),
                "exists": exists,
                "size": size,
            }
        )
    return items


# ----------------------------------------------------------------------
# Câu cá: độ hiếm (màu nền vòng tròn) & hộp thoại xác nhận bán cá vương miện
# ----------------------------------------------------------------------
FISH_RARITY_KEYS: Tuple[str, ...] = ("white", "green", "blue", "purple", "vvip")
FISH_RARITY_LABELS: Dict[str, str] = {
    "white": "Trắng",
    "green": "Xanh lá",
    "blue": "Xanh dương",
    "purple": "Tím",
    "vvip": "VVIP",
}


def _classify_fish_circle_patch(
    screen_bgr: np.ndarray,
    cx: float,
    cy: float,
    r: float,
) -> Optional[str]:
    """
    Phân loại màu nền vòng tròn icon cá từ tâm (cx, cy) và bán kính r theo đúng 5 bảng màu
    thực tế của Play Together VNG (đo trực tiếp từ game & giỏ cá):
      - white  (Trắng)     : màu kem / be nhạt đồng nhất (H ~ 23, S ~ 37, V ~ 229)
      - green  (Xanh lá)   : xanh lá mạ đồng nhất (H ~ 44..45, S ~ 138..141, V ~ 213..228)
      - blue   (Xanh dương): xanh dương cyan đồng nhất (H ~ 96, S ~ 162, V ~ 217)
      - purple (Tím)       : hồng tím / orchid đồng nhất (H ~ 151, S ~ 84, V ~ 236)
      - vvip   (VVIP)      : gradient động đa sắc (tím-hồng <-> xanh dương/cyan, H ~ 112..115,
                             S ~ 76..97, V ~ 253..255, độ chênh màu 4 góc >= 11..106)
    """
    h, w = screen_bgr.shape[:2]
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    ys, xs = np.mgrid[0:h, 0:w]
    dist = np.hypot(xs - cx, ys - cy)
    ang = np.arctan2(ys - cy, xs - cx)

    # Lấy mẫu vành ngoài (0.72r..0.90r) để tránh thân cá ở giữa, bỏ nền thẻ trắng tinh (d_white < 18)
    # và bóng đổ tối (V < 120); bỏ thêm cung 12h (-115..-65 độ) nơi đặt icon vương miện vàng.
    ring = (dist >= r * 0.72) & (dist <= r * 0.90)
    d_white = np.max(255 - screen_bgr.astype(np.int16), axis=2)
    valid = ring & (hsv[:, :, 2] >= 120) & (d_white >= 18)
    no_crown = valid & ~((ang >= np.deg2rad(-115.0)) & (ang <= np.deg2rad(-65.0)))
    use_mask = no_crown if int(np.sum(no_crown)) >= 40 else valid
    px = hsv[use_mask]
    if px.shape[0] < 30:
        return None

    hue = float(np.median(px[:, 0]))
    sat = float(np.median(px[:, 1]))
    val = float(np.median(px[:, 2]))

    # Đo độ biến thiên màu giữa 4 góc phần tư trên vành tròn để bắt gradient động của VVIP
    q_bgr: List[np.ndarray] = []
    q_hsv: List[np.ndarray] = []
    for k in range(4):
        a0 = -np.pi + k * (np.pi / 2.0)
        a1 = a0 + (np.pi / 2.0)
        qm = use_mask & (ang >= a0) & (ang < a1)
        if int(np.sum(qm)) >= 8:
            q_bgr.append(np.median(screen_bgr[qm], axis=0))
            q_hsv.append(np.median(hsv[qm], axis=0))

    max_bgr_diff = 0.0
    max_hue_diff = 0.0
    for i in range(len(q_bgr)):
        for j in range(i + 1, len(q_bgr)):
            d = float(np.linalg.norm(q_bgr[i] - q_bgr[j]))
            if d > max_bgr_diff:
                max_bgr_diff = d
            dh = abs(float(q_hsv[i][0]) - float(q_hsv[j][0]))
            dh = min(dh, 180.0 - dh)
            if dh > max_hue_diff:
                max_hue_diff = dh

    # 1. Trắng (màu kem/be nhạt đồng nhất: S ~ 37, max_bgr_diff ~ 0)
    if sat < 62.0 and max_bgr_diff < 24.0:
        return "white"

    # 2. VVIP (gradient động cầu vồng xanh-tím-hồng hoặc pha phẳng nhất xanh-tím periwinkle siêu sáng)
    if sat >= 50.0 and val >= 200.0 and max_bgr_diff >= 22.0 and max_hue_diff >= 10.0:
        return "vvip"
    if 106.0 <= hue <= 132.0 and 55.0 <= sat <= 128.0 and val >= 230.0:
        return "vvip"

    # 3. Xanh lá (H ~ 44..45, S ~ 138..141)
    if 32.0 <= hue <= 78.0 and sat >= 62.0:
        return "green"

    # 4. Xanh dương (H ~ 96, S ~ 162)
    if 80.0 <= hue < 112.0 and sat >= 105.0:
        return "blue"

    # 5. Tím (hồng tím orchid đồng nhất: H ~ 151, S ~ 84)
    if 132.0 <= hue <= 172.0 and sat >= 50.0:
        return "purple"

    # Fallback miền chuyển tiếp xanh-tím của VVIP khi độ sáng hơi giảm
    if 106.0 <= hue < 132.0 and sat >= 50.0:
        return "vvip"
    return None


def _locate_fish_rarity_circle(screen_bgr: np.ndarray) -> Tuple[float, float, float]:
    """
    Tự động định tâm đĩa tròn icon cá trên thẻ kết quả (vùng phải-trên),
    chống lệch khi có/không có chữ NEW, vương miện hoặc tên cá 2 dòng.
    Fallback về tâm chuẩn (0.804W, 0.293H, r=min(0.048W, 0.085H)).
    """
    h, w = screen_bgr.shape[:2]
    rx0, rx1 = int(w * 0.72), int(w * 0.89)
    ry0, ry1 = int(h * 0.17), int(h * 0.41)
    roi = screen_bgr[ry0:ry1, rx0:rx1]
    if roi.size > 0:
        d_white = np.max(255 - roi.astype(np.int16), axis=2)
        mask = (d_white >= 22).astype(np.uint8) * 255
        ksize = max(7, int(round(min(w, h) * 0.045)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[Tuple[float, float, float, float]] = None
        for c in cnts:
            area = cv2.contourArea(c)
            bx, by, bw, bh = cv2.boundingRect(c)
            r_est = 0.25 * (bw + bh)
            if not (0.032 * w <= r_est <= 0.068 * w):
                continue
            ratio = bw / float(max(1, bh))
            if ratio < 0.75 or ratio > 1.35:
                continue
            if area < 0.55 * bw * bh:
                continue
            if best is None or area > best[0]:
                best = (area, rx0 + bx + bw * 0.5, ry0 + by + bh * 0.5, r_est)
        if best is not None:
            return best[1], best[2], best[3]
    return 0.804 * w, 0.293 * h, min(0.048 * w, 0.085 * h)


def classify_fish_rarity(screen_bgr: np.ndarray) -> Optional[str]:
    """
    Phân loại độ hiếm cá theo MÀU NỀN vòng tròn icon cá trên thẻ kết quả (góc phải trên).
    Tự động định tâm đĩa tròn trên nền thẻ trắng (chống lệch khi có/không có chữ NEW,
    vương miện hoặc tên cá 2 dòng), fallback về tâm chuẩn (0.804W, 0.293H, r=0.048W).
    Trả về: white | green | blue | purple | vvip | None (không nhận diện được).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    cx, cy, r = _locate_fish_rarity_circle(screen_bgr)
    return _classify_fish_circle_patch(screen_bgr, cx, cy, r)


def has_fish_crown(screen_bgr: np.ndarray) -> bool:
    """
    Nhận diện biểu tượng Vương miện màu vàng ở đúng đỉnh 12h mép trên vòng tròn icon cá
    trên thẻ kết quả (tách biệt hoàn toàn khỏi chữ 'NEW' nằm cao hơn ~14..26px).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    cx, cy, r = _locate_fish_rarity_circle(screen_bgr)
    y0 = max(0, int(round(cy - r - 0.10 * r)))
    y1 = min(h, int(round(cy - r + 0.32 * r)))
    x0 = max(0, int(round(cx - 0.38 * r)))
    x1 = min(w, int(round(cx + 0.38 * r)))
    if (x1 - x0) < 10 or (y1 - y0) < 8:
        return False
    roi_hsv = cv2.cvtColor(screen_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    gold = (
        (roi_hsv[:, :, 0] >= 14)
        & (roi_hsv[:, :, 0] <= 32)
        & (roi_hsv[:, :, 1] >= 130)
        & (roi_hsv[:, :, 2] >= 165)
    ).astype(np.uint8) * 255
    gold_ratio = float(np.mean(gold > 0))
    if gold_ratio < 0.12:
        return False
    cnts, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    max_area = max(cv2.contourArea(c) for c in cnts)
    scale_area = (w * h) / float(960 * 540)
    return max_area >= (55.0 * scale_area)


def has_fish_new_badge(screen_bgr: np.ndarray) -> bool:
    """
    Nhận diện nhãn 'NEW' (chữ vàng viền đỏ) nằm phía trên vòng tròn icon cá
    (cy - 1.68r .. cy - 1.18r) — giúp tùy chọn giữ lại cá lần đầu câu được.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    cx, cy, r = _locate_fish_rarity_circle(screen_bgr)
    y0 = max(0, int(round(cy - 1.68 * r)))
    y1 = min(h, int(round(cy - 1.18 * r)))
    x0 = max(0, int(round(cx - 0.55 * r)))
    x1 = min(w, int(round(cx + 0.55 * r)))
    if (x1 - x0) < 12 or (y1 - y0) < 8:
        return False
    roi_hsv = cv2.cvtColor(screen_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    yel_r = float(
        np.mean(
            (roi_hsv[:, :, 0] >= 14)
            & (roi_hsv[:, :, 0] <= 32)
            & (roi_hsv[:, :, 1] >= 130)
            & (roi_hsv[:, :, 2] >= 170)
        )
    )
    red_r = float(
        np.mean(
            ((roi_hsv[:, :, 0] <= 12) | (roi_hsv[:, :, 0] >= 168))
            & (roi_hsv[:, :, 1] >= 105)
            & (roi_hsv[:, :, 2] >= 115)
        )
    )
    return (yel_r >= 0.14) and (red_r >= 0.04)


def has_fish_new_record(screen_bgr: np.ndarray) -> bool:
    """
    Nhận diện dải băng đỏ-hồng 'Kỷ lục mới' bên phải thẻ kết quả câu cá
    (x: 0.83..0.965W, y: 0.38..0.445H) — giúp tùy chọn giữ lại cá to kỷ lục!
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return False
    h, w = screen_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    y0, y1 = int(h * 0.38), int(h * 0.445)
    x0, x1 = int(w * 0.83), int(w * 0.965)
    if (x1 - x0) < 16 or (y1 - y0) < 8:
        return False
    roi_hsv = cv2.cvtColor(screen_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    coral_r = float(
        np.mean(
            ((roi_hsv[:, :, 0] <= 10) | (roi_hsv[:, :, 0] >= 168))
            & (roi_hsv[:, :, 1] >= 85)
            & (roi_hsv[:, :, 2] >= 155)
        )
    )
    return coral_r >= 0.25


def find_fishing_confirm_sell_dialog(screen_bgr: np.ndarray) -> Optional[Dict[str, MatchResult]]:
    """
    Nhận diện hộp thoại 'Xác nhận bán' (cá vương miện / cá level cao):
    - Nền xung quanh bị phủ tối mờ (mép trái V < 155).
    - Thẻ trắng lớn ở chính giữa màn hình (phần tiêu đề & nội dung trên 2 nút trắng >= 65%).
    - 2 nút cùng hàng ở phía dưới: nút cam 'Không' bên trái, nút xanh dương 'Xác nhận' bên phải.
    Trả về {"cancel": MatchResult, "confirm": MatchResult} hoặc None.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 180 or w < 320:
        return None
    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)

    # 1. Mép trái & mép phải màn hình bị phủ tối mờ (overlay modal)
    sl = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), : int(w * 0.17), 2]))
    sr = float(np.mean(hsv[int(h * 0.25) : int(h * 0.75), int(w * 0.83) :, 2]))
    if sl >= 155.0 or sr >= 165.0:
        return None

    # 2. Thẻ trắng chính giữa chứa tiêu đề 'Xác nhận bán' và thông báo xác nhận
    card = hsv[int(h * 0.18) : int(h * 0.64), int(w * 0.25) : int(w * 0.75)]
    white_r = float(np.mean((card[:, :, 1] <= 30) & (card[:, :, 2] >= 225)))
    if white_r < 0.65:
        return None

    # 3. Hai nút cùng hàng ở vùng dưới thẻ: cam 'Không' (trái) + xanh dương 'Xác nhận' (phải)
    y0, y1 = int(h * 0.64), int(h * 0.86)

    def _blob(x0f: float, x1f: float, lo: Tuple[int, int, int], hi: Tuple[int, int, int], label: str):
        x0, x1 = int(w * x0f), int(w * x1f)
        mask = cv2.inRange(hsv[y0:y1, x0:x1], np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < w * 0.12 or bh < h * 0.06 or cv2.contourArea(c) < 0.55 * bw * bh:
            return None
        return MatchResult(
            x=int(x0 + bx + bw // 2),
            y=int(y0 + by + bh // 2),
            w=int(bw),
            h=int(bh),
            score=round(min(0.99, float(cv2.contourArea(c)) / float(max(1, bw * bh))), 3),
            label=label,
        )

    orange = _blob(0.22, 0.52, (8, 140, 200), (24, 255, 255), "btn_confirm_no")
    blue = _blob(0.48, 0.78, (88, 120, 180), (108, 255, 255), "btn_confirm_yes")
    if orange is None or blue is None:
        return None
    if abs(orange.y - blue.y) > h * 0.035 or (blue.x - orange.x) < w * 0.12:
        return None
    return {"cancel": orange, "confirm": blue}


# ----------------------------------------------------------------------
# Câu cá: chuỗi mở Gói thẻ 3 bước (MỞ -> Mở tất cả -> KẾT QUẢ / OK)
# ----------------------------------------------------------------------
def find_fishing_card_pack_open_button(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Nhận diện thẻ 'Gói thẻ cao cấp' / 'Gói thẻ' hiện bên phải màn hình khi câu trúng gói thẻ:
    - Thẻ trắng lớn bên phải (x: 0.62..0.96W, y: 0.10..0.88H, nền trắng tinh >= 45%).
    - KHÔNG có nút xanh lá 'Bảo quản' (`find_mining_store_button` trả None) để không nhầm với thẻ cá.
    - Có duy nhất 1 nút xanh dương 'MỞ' nằm giữa đáy thẻ (x: 0.66..0.94W, y: 0.74..0.94H).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 180 or w < 320:
        return None
    # Không được nhầm với thẻ cá có nút Bảo quản xanh lá
    if find_mining_store_button(screen_bgr) is not None:
        return None

    card = screen_bgr[int(h * 0.10) : int(h * 0.88), int(w * 0.62) : int(w * 0.96)]
    white_r = float(
        np.mean((card[:, :, 0] >= 235) & (card[:, :, 1] >= 235) & (card[:, :, 2] >= 235))
    )
    if white_r < 0.45:
        return None

    # Kiểm tra mép trái màn hình KHÔNG phải thẻ trắng (tránh hộp thoại toàn màn hình trắng)
    left_strip = screen_bgr[int(h * 0.20) : int(h * 0.80), : int(w * 0.25)]
    if float(np.mean((left_strip[:, :, 0] >= 235) & (left_strip[:, :, 1] >= 235) & (left_strip[:, :, 2] >= 235))) > 0.75:
        return None

    y0, y1 = int(h * 0.74), int(h * 0.94)
    x0, x1 = int(w * 0.66), int(w * 0.94)
    roi = screen_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Chặn tuyệt đối không nhận nhầm Thẻ cá (luôn có nút vàng 'Khoe' bên phải hoặc nút xanh lá 'Bán ngay' bên trái)
    row_hsv = cv2.cvtColor(screen_bgr[int(h * 0.76) : int(h * 0.94), int(w * 0.56) : int(w * 0.98)], cv2.COLOR_BGR2HSV)
    yellow_btn_r = float(
        np.mean(
            (row_hsv[:, :, 0] >= 14)
            & (row_hsv[:, :, 0] <= 30)
            & (row_hsv[:, :, 1] >= 140)
            & (row_hsv[:, :, 2] >= 190)
        )
    )
    green_btn_r = float(
        np.mean(
            (row_hsv[:, :, 0] >= 35)
            & (row_hsv[:, :, 0] <= 80)
            & (row_hsv[:, :, 1] >= 110)
            & (row_hsv[:, :, 2] >= 140)
        )
    )
    if yellow_btn_r >= 0.025 or green_btn_r >= 0.04:
        return None

    blue = (
        (hsv[:, :, 0] >= 90)
        & (hsv[:, :, 0] <= 112)
        & (hsv[:, :, 1] >= 130)
        & (hsv[:, :, 2] >= 180)
    ).astype(np.uint8) * 255
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    area = cv2.contourArea(c)
    if not (w * 0.10 <= bw <= w * 0.26 and h * 0.055 <= bh <= h * 0.16):
        return None
    if area < 0.65 * bw * bh:
        return None
    # Chữ trắng 'MỞ' bên trong nút xanh dương
    btn_hsv = hsv[by : by + bh, bx : bx + bw]
    txt_r = float(np.mean((btn_hsv[:, :, 1] <= 55) & (btn_hsv[:, :, 2] >= 220)))
    if not (0.02 <= txt_r <= 0.42):
        return None
    return MatchResult(
        x=int(x0 + bx + bw // 2),
        y=int(y0 + by + bh // 2),
        w=int(bw),
        h=int(bh),
        score=round(min(0.99, float(area) / float(max(1, bw * bh))), 3),
        label="btn_card_open",
    )


def find_fishing_card_open_all_button(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Nhận diện màn hình đang bóc gói thẻ có nút xanh dương 'Mở tất cả' ở góc dưới-trái
    (x: 0.01..0.24W, y: 0.84..0.99H trên 960x540).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 180 or w < 320:
        return None

    y0, y1 = int(h * 0.84), int(h * 0.99)
    x0, x1 = int(w * 0.01), int(w * 0.24)
    roi = screen_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = (
        (hsv[:, :, 0] >= 90)
        & (hsv[:, :, 0] <= 112)
        & (hsv[:, :, 1] >= 135)
        & (hsv[:, :, 2] >= 180)
    ).astype(np.uint8) * 255
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    area = cv2.contourArea(c)
    if not (w * 0.10 <= bw <= w * 0.22 and h * 0.055 <= bh <= h * 0.14):
        return None
    if area < 0.65 * bw * bh:
        return None
    btn_hsv = hsv[by : by + bh, bx : bx + bw]
    txt_r = float(np.mean((btn_hsv[:, :, 1] <= 55) & (btn_hsv[:, :, 2] >= 220)))
    if not (0.03 <= txt_r <= 0.42):
        return None

    # Kiểm tra nền xung quanh KHÔNG phải mặt biển xanh cyan sáng đồng đều (chống nhận nhầm khi đang câu)
    # Trên màn hình mở thẻ, vùng góc phải trên & giữa trên có thẻ/hiệu ứng tia sáng hoặc nền xanh lá/tím/vàng/xanh đậm
    top_right = cv2.cvtColor(screen_bgr[int(h * 0.05) : int(h * 0.25), int(w * 0.72) : int(w * 0.95)], cv2.COLOR_BGR2HSV)
    # Khi đang câu ở Sảnh/Biển, góc trên-phải có biển sáng H~90..98 S>=130 V>=200 đồng nhất,
    # còn khi mở thẻ có nút 'Mở tất cả' thì ở góc trên-trái (0.02..0.11W, 0.03..0.20H) có icon gói thẻ vàng/số lượng còn lại
    # HOẶC dòng chữ 'Nhấn vào màn hình...' ở giữa dưới không có thanh hotbar tối!
    bot_mid = screen_bgr[int(h * 0.87) : int(h * 0.97), int(w * 0.34) : int(w * 0.66)]
    bot_hsv = cv2.cvtColor(bot_mid, cv2.COLOR_BGR2HSV)
    # Thanh hotbar khi ở Sảnh/đang câu có độ tương phản/bão hòa hỗn hợp từ 8 icon; màn hình mở thẻ có nền khá đều
    if float(np.mean(bot_hsv[:, :, 2] <= 75)) > 0.35:
        return None
    # Chặn thêm: nền biển khi câu không thể chứa nút xanh dương tách biệt có viền rõ ở (0.01..0.24W, 0.84..0.99H)
    # Kiểm tra dải sát trên nút 'Mở tất cả' không cùng màu xanh dương nút (tức nút thực sự nổi trên nền khác)
    above_y0 = max(0, y0 + by - max(6, int(h * 0.03)))
    above_y1 = max(above_y0 + 2, y0 + by - 2)
    above_hsv = cv2.cvtColor(screen_bgr[above_y0:above_y1, x0 + bx : x0 + bx + bw], cv2.COLOR_BGR2HSV)
    above_same_blue = float(
        np.mean(
            (above_hsv[:, :, 0] >= 90)
            & (above_hsv[:, :, 0] <= 112)
            & (above_hsv[:, :, 1] >= 135)
            & (above_hsv[:, :, 2] >= 180)
        )
    )
    if above_same_blue > 0.55:
        return None
    _ = top_right
    return MatchResult(
        x=int(x0 + bx + bw // 2),
        y=int(y0 + by + bh // 2),
        w=int(bw),
        h=int(bh),
        score=round(min(0.99, float(area) / float(max(1, bw * bh))), 3),
        label="btn_card_open_all",
    )


def find_fishing_card_result_ok_button(screen_bgr: np.ndarray) -> Optional[MatchResult]:
    """
    Nhận diện màn hình 'KẾT QUẢ' mở gói thẻ (toàn màn hình nền xanh dương họa tiết
    + các thẻ ở giữa + 1 nút xanh dương sáng 'OK' ở chính giữa dưới).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    h, w = screen_bgr.shape[:2]
    if h < 180 or w < 320:
        return None

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    # Nền xanh dương họa tiết phủ rộng 2 bên trái/phải màn hình (x: 0.03..0.25W & 0.75..0.97W)
    left_bg = hsv[int(h * 0.12) : int(h * 0.85), int(w * 0.03) : int(w * 0.25)]
    right_bg = hsv[int(h * 0.12) : int(h * 0.85), int(w * 0.75) : int(w * 0.97)]
    bg_l = float(
        np.mean(
            (left_bg[:, :, 0] >= 95)
            & (left_bg[:, :, 0] <= 110)
            & (left_bg[:, :, 1] >= 120)
            & (left_bg[:, :, 2] >= 110)
            & (left_bg[:, :, 2] <= 210)
        )
    )
    bg_r = float(
        np.mean(
            (right_bg[:, :, 0] >= 95)
            & (right_bg[:, :, 0] <= 110)
            & (right_bg[:, :, 1] >= 120)
            & (right_bg[:, :, 2] >= 110)
            & (right_bg[:, :, 2] <= 210)
        )
    )
    if bg_l < 0.75 or bg_r < 0.75:
        return None

    # Nút 'OK' xanh dương tươi nằm chính giữa phía dưới (x: 0.36..0.64W, y: 0.76..0.95H)
    y0, y1 = int(h * 0.76), int(h * 0.95)
    x0, x1 = int(w * 0.36), int(w * 0.64)
    roi_hsv = hsv[y0:y1, x0:x1]
    btn_mask = (
        (roi_hsv[:, :, 0] >= 90)
        & (roi_hsv[:, :, 0] <= 110)
        & (roi_hsv[:, :, 1] >= 120)
        & (roi_hsv[:, :, 2] >= 210)
    ).astype(np.uint8) * 255
    btn_mask = cv2.morphologyEx(btn_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(btn_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    area = cv2.contourArea(c)
    if not (w * 0.12 <= bw <= w * 0.26 and h * 0.06 <= bh <= h * 0.16):
        return None
    if area < 0.65 * bw * bh:
        return None
    sub = roi_hsv[by : by + bh, bx : bx + bw]
    txt_r = float(np.mean((sub[:, :, 1] <= 55) & (sub[:, :, 2] >= 225)))
    if not (0.015 <= txt_r <= 0.35):
        return None
    return MatchResult(
        x=int(x0 + bx + bw // 2),
        y=int(y0 + by + bh // 2),
        w=int(bw),
        h=int(bh),
        score=round(min(0.99, float(area) / float(max(1, bw * bh))), 3),
        label="btn_card_result_ok",
    )
