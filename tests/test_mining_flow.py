"""Unit test toàn diện cho Chức năng B — Tự động Đập đá (Mining Vision + MiningWorkflow FSM)."""
from __future__ import annotations

import os
import threading
import unittest
from typing import List, Tuple

import cv2
import numpy as np

import vision
from workflows.mining_flow import (
    ZONE_OBBY,
    ZONE_ZOMBIE,
    MiningConfig,
    MiningState,
    MiningWorkflow,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES_DIR = os.path.join(ROOT, "templates")


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _paste_tpl(canvas: np.ndarray, key: str, x: int, y: int) -> None:
    tpl = cv2.imread(os.path.join(TEMPLATES_DIR, f"{key}.png"))
    if tpl is None:
        return
    h, w = tpl.shape[:2]
    sh, sw = canvas.shape[:2]
    x2, y2 = min(sw, x + w), min(sh, y + h)
    canvas[y:y2, x:x2] = tpl[: y2 - y, : x2 - x]


def _make_ground_frame(with_rock: bool = True, with_miss: bool = False) -> np.ndarray:
    """Tạo khung hình 960x540 mô phỏng sân tuyết sáng ban ngày + icon Điện thoại + nút Đập búa."""
    img = np.full((540, 960, 3), (205, 195, 190), dtype=np.uint8)
    _paste_tpl(img, "icon_phone", 895, 210)
    _paste_tpl(img, "btn_mine_hit", 732, 302)
    if with_rock:
        # Cục đá xám đặc nằm sát chân nhân vật (dx=60 <= 68, foot_y=404 >= 351, tránh vùng mask thân HSV)
        cv2.ellipse(img, (540, 372), (34, 32), 0, 0, 360, (95, 92, 90), -1)
    if with_miss:
        # Bong bóng thoại trắng chữ đen phía trên đầu nhân vật
        cv2.rectangle(img, (380, 165), (580, 230), (255, 255, 255), -1)
        cv2.putText(img, "Khong trung gi ca!", (395, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)
    return img


def _make_store_popup() -> np.ndarray:
    img = _make_ground_frame(with_rock=False)
    cv2.rectangle(img, (600, 45), (940, 505), (255, 255, 255), -1)
    # Nút xanh dương 'Bảo quản' (BGR: 245, 190, 40 -> H~95) & nút vàng 'Khoe' (BGR: 40, 190, 250 -> H~21)
    cv2.rectangle(img, (615, 425), (765, 485), (245, 190, 40), -1)
    cv2.rectangle(img, (775, 425), (925, 485), (30, 195, 250), -1)
    return img


def _make_repair_popup(checked: bool = False) -> np.ndarray:
    img = np.full((540, 960, 3), (55, 50, 50), dtype=np.uint8)
    cv2.rectangle(img, (215, 80), (745, 465), (255, 255, 255), -1)
    # Nút sửa chữa màu xanh dương có tờ tiền xanh lá bên trái
    cv2.rectangle(img, (388, 360), (572, 422), (245, 190, 40), -1)
    cv2.rectangle(img, (430, 375), (465, 408), (70, 200, 80), -1)
    # Ô checkbox ở (307, 440)
    chk_col = (240, 185, 40) if checked else (140, 165, 180)
    cv2.rectangle(img, (295, 428), (320, 453), chk_col, -1)
    return img


class FakeMiningADB:
    """ADB giả lập đầy đủ toàn bộ luồng Đập đá: Điện thoại -> Chọn game -> Đập -> Sửa chữa -> Bảo quản."""

    def __init__(self, scenario: str = "full_mine") -> None:
        self.scenario = scenario
        self.stage = "lobby"
        self.taps: List[Tuple[int, int]] = []
        self.swipes: List[Tuple[int, int, int, int]] = []
        self.hits = 0
        self.repair_checked = False
        self.repair_done = False

    def get_foreground_package(self, serial: str) -> str:
        return "com.vng.playtogether"

    def screencap_png(self, serial: str) -> bytes:
        if self.stage == "phone":
            img = np.full((540, 960, 3), (240, 235, 230), dtype=np.uint8)
            _paste_tpl(img, "btn_phone_games", 652, 62)
            return _encode_png(img)
        if self.stage == "games_obby":
            img = np.full((540, 960, 3), (210, 110, 120), dtype=np.uint8)
            _paste_tpl(img, "game_obby_race", 250, 132)
            return _encode_png(img)
        if self.stage == "games_zombie":
            img = np.full((540, 960, 3), (210, 110, 120), dtype=np.uint8)
            _paste_tpl(img, "game_zombie_virus", 490, 130)
            return _encode_png(img)
        if self.stage == "repair":
            return _encode_png(_make_repair_popup(checked=self.repair_checked))
        if self.stage == "store":
            return _encode_png(_make_store_popup())
        if self.stage == "miss":
            return _encode_png(_make_ground_frame(with_rock=True, with_miss=True))
        return _encode_png(_make_ground_frame(with_rock=(self.scenario != "no_rocks")))

    def tap(self, serial: str, x: int, y: int) -> None:
        self.taps.append((x, y))
        if self.stage == "lobby" and x >= 870 and 180 <= y <= 280:
            self.stage = "phone"
        elif self.stage == "phone" and 640 <= x <= 740 and 50 <= y <= 145:
            self.stage = "games_obby"
        elif self.stage in ("games_obby", "games_zombie"):
            self.stage = "lobby"
        elif self.stage == "repair":
            if 285 <= x <= 335 and 420 <= y <= 460:
                self.repair_checked = True
            elif 380 <= x <= 580 and 350 <= y <= 430:
                self.repair_done = True
                self.stage = "lobby"
        elif self.stage == "store":
            if 610 <= x <= 770 and 420 <= y <= 490:
                self.stage = "lobby"
        elif 710 <= x <= 820 and 290 <= y <= 380:
            self.hits += 1
            if self.scenario == "fake_rock":
                self.stage = "miss"
            elif self.scenario == "full_mine":
                if self.hits == 1 and not self.repair_done:
                    self.stage = "repair"
                elif self.hits >= 2:
                    self.stage = "store"

    def swipe(self, serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.swipes.append((x1, y1, x2, y2))
        if self.stage == "games_obby" and x1 > x2:
            self.stage = "games_zombie"

    def hold_joystick(self, serial: str, jx: int, jy: int, tx: int, ty: int, duration_ms: int = 400) -> None:
        self.swipes.append((jx, jy, tx, ty))
        if self.stage == "miss":
            self.stage = "lobby"

    def keyevent(self, serial: str, keycode: str) -> None:
        pass


class TestMiningVisionAndFSM(unittest.TestCase):
    def test_mining_detectors_on_synthetic_frames(self):
        self.assertIsNotNone(vision.find_mining_store_button(_make_store_popup()))
        self.assertIsNone(vision.find_mining_store_button(_make_ground_frame()))

        rep0 = vision.find_mining_repair_dialog(_make_repair_popup(checked=False))
        self.assertIsNotNone(rep0)
        self.assertFalse(rep0["checked"])
        rep1 = vision.find_mining_repair_dialog(_make_repair_popup(checked=True))
        self.assertIsNotNone(rep1)
        self.assertTrue(rep1["checked"])

        self.assertTrue(vision.has_mining_miss_bubble(_make_ground_frame(with_miss=True)))
        self.assertFalse(vision.has_mining_miss_bubble(_make_ground_frame(with_miss=False)))

        rocks = vision.find_mining_rocks(_make_ground_frame(with_rock=True), use_ai=False)
        self.assertTrue(len(rocks) >= 1)
        self.assertLess(abs(rocks[0].x - 540), 30)

    def test_full_mining_flow_repair_and_store(self):
        orig_res = vision._resolve_mining_onnx_path
        vision._resolve_mining_onnx_path = lambda explicit_path=None: None
        try:
            adb = FakeMiningADB(scenario="full_mine")
            stop = threading.Event()
            cfg = MiningConfig(
                start_zone=ZONE_OBBY,
                max_rocks=1,
                zone_switch_sec=30.0,
                poll_interval_sec=0.05,
                templates_dir=TEMPLATES_DIR,
            )
            wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=stop)
            wf._wait = lambda sec: wf._check_stop()
            summary = wf.run()
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(summary.rocks_mined, 1)
            self.assertEqual(summary.repairs_done, 1)
            self.assertTrue(adb.repair_checked)
            self.assertEqual(wf.state, MiningState.COMPLETED)
        finally:
            vision._resolve_mining_onnx_path = orig_res

    def test_fake_rock_skipped_after_consecutive_misses(self):
        orig_res = vision._resolve_mining_onnx_path
        vision._resolve_mining_onnx_path = lambda explicit_path=None: None
        try:
            adb = FakeMiningADB(scenario="fake_rock")
            stop = threading.Event()
            cfg = MiningConfig(
                start_zone=ZONE_OBBY,
                max_rocks=0,
                max_miss_retries=2,
                templates_dir=TEMPLATES_DIR,
            )
            wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=stop)
            wf._wait = lambda sec: wf._check_stop()
            rock = vision.find_mining_rocks(_make_ground_frame(with_rock=True), use_ai=False)[0]
            wf._state_approach_and_mine(rock)
            self.assertEqual(wf.summary.fake_rocks_skipped, 1)
            self.assertEqual(wf.summary.rocks_mined, 0)
        finally:
            vision._resolve_mining_onnx_path = orig_res

    def test_onnx_ai_model_loaded_and_runs_cleanly(self):
        model_p = os.path.join(ROOT, "models", "mining_rock.onnx")
        if not os.path.isfile(model_p):
            self.skipTest("Chưa có models/mining_rock.onnx")
        res = vision.find_mining_rocks_onnx(_make_store_popup(), model_path=model_p)
        self.assertIsInstance(res, list)

    def test_teleport_to_zombie_virus(self):
        adb = FakeMiningADB(scenario="full_mine")
        stop = threading.Event()
        cfg = MiningConfig(start_zone=ZONE_ZOMBIE, templates_dir=TEMPLATES_DIR)
        wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=stop)
        wf._wait = lambda sec: wf._check_stop()
        ok = wf._state_teleport_zone(ZONE_ZOMBIE)
        self.assertTrue(ok)
        self.assertEqual(wf.current_zone, ZONE_ZOMBIE)

    def test_joystick_moves_forward_and_steers_correctly(self):
        adb = FakeMiningADB(scenario="full_mine")
        stop = threading.Event()
        wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=stop)
        # Đá ở chính giữa -> kéo thẳng LÊN (off_x == 0, off_y < 0)
        sx, sy = wf._forward_steer_vector(480, 960)
        wf._move_joystick(sx, sy, duration_ms=300)
        jx, jy, off_x, off_y = adb.swipes[-1]
        self.assertEqual(off_x, 0)
        self.assertLess(off_y, -70)
        # Đá bên trái -> chếch TRÁI-LÊN (off_x < 0, off_y < 0)
        sx_l, sy_l = wf._forward_steer_vector(280, 960)
        wf._move_joystick(sx_l, sy_l, duration_ms=300)
        _, _, ox_l, oy_l = adb.swipes[-1]
        self.assertLess(ox_l, -20)
        self.assertLess(oy_l, -20)
        # Đá bên phải -> chếch PHẢI-LÊN (off_x > 0, off_y < 0)
        sx_r, sy_r = wf._forward_steer_vector(680, 960)
        wf._move_joystick(sx_r, sy_r, duration_ms=300)
        _, _, ox_r, oy_r = adb.swipes[-1]
        self.assertGreater(ox_r, 20)
        self.assertLess(oy_r, -20)

        # Kiểm chứng Real-Time Proportional Steering (luôn ty < jy, lái trái/phải chuẩn)
        r_mid = vision.MatchResult(x=480, y=180, w=50, h=50, score=0.9, label="rock")
        r_left = vision.MatchResult(x=320, y=180, w=50, h=50, score=0.9, label="rock")
        r_right = vision.MatchResult(x=640, y=180, w=50, h=50, score=0.9, label="rock")
        tx_m, ty_m = wf._realtime_steer_target(r_mid, 960, 540, 149, 403)
        tx_l, ty_l = wf._realtime_steer_target(r_left, 960, 540, 149, 403)
        tx_r, ty_r = wf._realtime_steer_target(r_right, 960, 540, 149, 403)
        self.assertEqual(tx_m, 149)
        self.assertLess(ty_m, 350)
        self.assertLess(tx_l, 130)
        self.assertLess(ty_l, 385)
        self.assertGreater(tx_r, 168)
        self.assertLess(ty_r, 385)

    def test_2class_3d_distance_and_pink_portal_and_circuit(self):
        adb = FakeMiningADB(scenario="no_rocks")
        stop = threading.Event()
        wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=stop)
        wf._wait = lambda sec: wf._check_stop()

        # 1. Đá xa (yolo_rock_far) ở foot_y=314 (bẫy chiếu 2D!) -> KHÔNG được phép đập!
        r_far_2d_trap = vision.MatchResult(x=520, y=284, w=90, h=60, score=0.72, label="yolo_rock_far")
        self.assertFalse(wf._is_close_enough_to_mine(r_far_2d_trap, 960, 540))

        # 2. Đá sát tầm đập 3D (yolo_rock_hit) -> ĐƯỢC phép phanh đập ngay!
        r_hit_3d = vision.MatchResult(x=510, y=340, w=110, h=85, score=0.78, label="yolo_rock_hit")
        self.assertTrue(wf._is_close_enough_to_mine(r_hit_3d, 960, 540))

        # 2b. Đá đã trôi ra sau lưng (overshoot foot_y=505 > 85%h) hoặc đá xa tí hon (36x30, foot_y=351) -> KHÔNG được đập!
        r_overshoot = vision.MatchResult(x=535, y=462, w=96, h=87, score=0.75, label="yolo_rock_far")
        self.assertFalse(wf._is_close_enough_to_mine(r_overshoot, 960, 540))
        r_tiny_far = vision.MatchResult(x=500, y=336, w=36, h=30, score=0.75, label="yolo_rock_far")
        self.assertFalse(wf._is_close_enough_to_mine(r_tiny_far, 960, 540))

        # 2b2. Kiểm chứng xoay mặt 360° hướng thẳng vào cục đá (kể cả khi đá nằm hơi lệch sau-phải!)
        r_back_right = vision.MatchResult(x=550, y=405, w=70, h=70, score=0.85, label="yolo_rock_hit")
        wf._face_rock_360(r_back_right, 960, 540, duration_ms=160)
        _, _, fx, fy = adb.swipes[-1]
        self.assertGreater(fx, 20)
        self.assertGreater(fy, 15)

        # 2c. Bong bóng đập hụt trên nền tuyết trắng chói ban ngày -> PHẢI nhận ra 100%!
        snow_miss = np.full((540, 960, 3), (255, 255, 255), dtype=np.uint8)
        cv2.putText(snow_miss, "Khong trung gi ca huhu", (375, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (10, 10, 10), 2)
        self.assertTrue(vision.has_mining_miss_bubble(snow_miss))
        snow_clean = np.full((540, 960, 3), (255, 252, 248), dtype=np.uint8)
        self.assertFalse(vision.has_mining_miss_bubble(snow_clean))

        # 3. Nhận diện vùng kẹt Cổng màu hồng (Pink Portal)
        normal_frame = _make_ground_frame(with_rock=False)
        self.assertIsNone(vision.detect_pink_portal_hazard(normal_frame))
        portal_frame = normal_frame.copy()
        # Tô mảng tím-hồng (BGR: 245, 165, 240 -> H~151, S~83, V~245) vùng cổng ở chính giữa
        cv2.rectangle(portal_frame, (260, 60), (700, 290), (245, 165, 240), -1)
        haz = vision.detect_pink_portal_hazard(portal_frame)
        self.assertIsNotNone(haz)
        self.assertEqual(haz["side"], "center")
        self.assertGreaterEqual(haz["ratio"], 0.15)

        # 4. Lộ trình Obby kiểu 1 (Khu 1 -> Khu 5 -> Khu 6 -> Khu 4 sau cổng & khán đài) -> tự chuyển sang Zombie Virus -> quay lại Obby
        from workflows.mining_flow import OBBY_GPS_WAYPOINTS
        wf.current_zone = ZONE_OBBY
        wf._obby_stage = 0
        self.assertEqual(
            [w[0] for w in OBBY_GPS_WAYPOINTS],
            [
                "Khu 5 (sau trường học 1)",
                "Khu 6 (sau trường học 2 / Khinh khí cầu)",
                "Khu 4 (sau cổng & khán đài)",
            ],
        )
        for expected_stage in range(1, len(OBBY_GPS_WAYPOINTS) + 1):
            wf._advance_mining_circuit()
            self.assertEqual(wf._obby_stage, expected_stage)
            self.assertEqual(wf.current_zone, ZONE_OBBY)
        # Hết Khu 4 -> tự chuyển sang Zombie Virus!
        wf._advance_mining_circuit()
        self.assertEqual(wf.current_zone, ZONE_ZOMBIE)
        # Quét sân Zombie -> xong tự quay lại Obby Race!
        wf._advance_mining_circuit()
        self.assertTrue(wf._zombie_sweep_done)
        wf._advance_mining_circuit()
        self.assertEqual(wf.current_zone, ZONE_OBBY)
        self.assertEqual(wf._obby_stage, 0)

    def test_plaza_map_gps_localization_and_closed_loop_navigation(self):
        # 1. Tạo bản đồ Plaza giả lập chứa mốc 'map_poi_school' tại (508, 207) & 'map_poi_pond' tại (701, 126)
        #    và ghim nhân vật giọt nước có mũi nhọn chỉ xuống dưới (+90°) tại (452, 180)
        #    -> GPS thật kỳ vọng: wx = 0 + (452 - 508) = -56, wy = 0 + (180 - 207) = -27
        canvas = np.full((540, 960, 3), (120, 180, 150), dtype=np.uint8)
        _paste_tpl(canvas, "map_poi_school", 508 - 18, 207 - 18)
        _paste_tpl(canvas, "map_poi_pond", 701 - 18, 126 - 18)
        # Vẽ ghim giọt nước trắng (vòng tròn tâm (452,180) bán kính 24 + đỉnh nhọn ở (452,216) chỉ hướng Nam +90°)
        cv2.circle(canvas, (452, 180), 24, (255, 255, 255), -1)
        pts = np.array([[434, 190], [470, 190], [452, 218]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, pts, (255, 255, 255))
        cv2.circle(canvas, (452, 180), 14, (195, 195, 195), -1)

        # Vẽ thêm cụm icon xe đẩy trắng to ở góc dưới-phải (880, 465) để đảm bảo KHÔNG bắt nhầm như lỗi (413, -106)!
        cv2.circle(canvas, (880, 465), 29, (255, 255, 255), -1)
        cv2.circle(canvas, (898, 465), 22, (255, 255, 255), -1)

        gps = vision.localize_on_plaza_map(canvas, TEMPLATES_DIR)
        self.assertIsNotNone(gps)
        self.assertEqual(gps["matched_pois"], 2)
        self.assertLessEqual(abs(gps["wx"] - (-56)), 2)
        self.assertLessEqual(abs(gps["wy"] - (-27)), 2)
        self.assertIsNotNone(gps["heading_deg"])
        self.assertLessEqual(abs(gps["heading_deg"] - 90.0), 12.0)
        self.assertTrue(gps["in_obby_strip"])

        # 2. Kiểm chứng vòng lặp tự hiệu chuẩn GPS: đang ở (-55, -265) -> đích Khu 4 (-125, -200) -> tới đích sau 1 chặng
        adb = FakeMiningADB(scenario="no_rocks")
        stop = threading.Event()
        wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=stop)
        wf._wait = lambda sec: wf._check_stop()
        gps_seq = iter([
            {"wx": -55, "wy": -265, "heading_deg": 90.0, "matched_pois": 5, "in_obby_strip": True},
            {"wx": -120, "wy": -205, "heading_deg": 135.0, "matched_pois": 5, "in_obby_strip": True},
        ])
        wf._read_map_gps = lambda: next(gps_seq, None)
        wf._move_scanning_for_rocks = lambda dx, dy, dur, **kw: None
        status, rock = wf._navigate_to_gps_waypoint("Khu 4", -125, -200, max_hops=3)
        self.assertEqual(status, "arrived")
        self.assertIsNone(rock)
        # Góc camera sau bước đi thẳng từ (-55,-265) -> (-120,-205) phải tự hiệu chuẩn về ~+137°!
        import math
        self.assertLessEqual(abs(math.degrees(wf._cam_heading_rad) - 137.3), 2.5)

        # 3. Kiểm chứng chạy từ phía Đông Khu 6 (-65, 135) ngược lên Khu 4 (-135, -200) bằng mũi giọt nước (+90°):
        #    Chặng 1 phải bẻ lệch Tây né góc sau-trái Trường học (0,0) về (-130, -35) [góc ~-111°], sau đó lên thẳng Khu 4!
        class RTMapADB(FakeMiningADB):
            def touch_down(self, serial, x, y):
                pass

            def touch_move(self, serial, x, y):
                pass

            def touch_up(self, serial, x, y):
                pass

        adb_k6 = RTMapADB(scenario="no_rocks")
        wf_k6 = MiningWorkflow(adb=adb_k6, serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=stop)
        wf_k6._wait = lambda sec: wf_k6._check_stop()
        wf_k6.current_zone = ZONE_OBBY
        rot_calls = []
        wf_k6._rotate_camera_by_rad = lambda rad: (rot_calls.append(math.degrees(rad)), setattr(wf_k6, "_cam_heading_rad", wf_k6._cam_heading_rad + rad))
        gps_k6 = iter([
            {"wx": -65, "wy": 135, "heading_deg": 90.0, "matched_pois": 5, "in_obby_strip": True},
            {"wx": -125, "wy": -30, "heading_deg": -110.0, "matched_pois": 5, "in_obby_strip": True},
            {"wx": -134, "wy": -195, "heading_deg": -93.0, "matched_pois": 5, "in_obby_strip": True},
        ])
        wf_k6._read_map_gps = lambda: next(gps_k6, None)
        wf_k6._move_scanning_for_rocks = lambda dx, dy, dur, **kw: None
        st6, rk6 = wf_k6._navigate_to_gps_waypoint("Khu 4 (sau cổng & khán đài)", -135, -200, max_hops=4)
        self.assertEqual(st6, "arrived")
        self.assertIsNone(rk6)
        # Từ heading +90° (Nam) sang hướng né Trường học ~-111° (Tây-Bắc) => xoay ngắn nhất theo chiều kim đồng hồ (~+159°)!
        self.assertTrue(len(rot_calls) >= 1)
        self.assertGreater(rot_calls[0], 140.0)
        self.assertLess(rot_calls[0], 175.0)

    def test_auto_reequip_hammer_via_star_button_when_hotbar_hidden(self):
        # Case 1: Ngôi sao TỐI MÀU (hàng búa đang ẩn) -> PHẢI bấm Ngôi sao rồi mới bấm ô #1!
        class StarHotbarADB(FakeMiningADB):
            def __init__(self, hotbar_open_init: bool = False):
                super().__init__(scenario="no_rocks")
                self.hotbar_open = hotbar_open_init
                self.hammer_equipped = False
                self.star_taps = 0

            def screencap_png(self, serial: str) -> bytes:
                img = np.full((540, 960, 3), (120, 120, 125), dtype=np.uint8)
                _paste_tpl(img, "icon_phone", 895, 210)
                if self.hotbar_open:
                    # Vẽ nút Ngôi sao SÁNG (vòng tròn trắng + ngôi sao vàng cam ở (713, 511))
                    cv2.circle(img, (713, 511), 16, (255, 255, 255), -1)
                    cv2.circle(img, (713, 511), 7, (30, 175, 250), -1)
                else:
                    # Vẽ nút Ngôi sao TỐI MÀU (vòng tròn xám tối)
                    cv2.circle(img, (713, 511), 16, (75, 75, 80), -1)
                if self.hammer_equipped:
                    _paste_tpl(img, "btn_mine_hit", 732, 302)
                return _encode_png(img)

            def tap(self, serial: str, x: int, y: int) -> None:
                self.taps.append((x, y))
                if 690 <= x <= 735 and 490 <= y <= 530:
                    self.star_taps += 1
                    self.hotbar_open = not self.hotbar_open
                elif 280 <= x <= 335 and 490 <= y <= 530 and self.hotbar_open:
                    self.hammer_equipped = True

        # Trường hợp 1: Ngôi sao TỐI -> bấm Ngôi sao (1 lần) mở ra rồi bấm búa (khi người dùng bật hammer_slot=1)
        adb1 = StarHotbarADB(hotbar_open_init=False)
        wf1 = MiningWorkflow(adb=adb1, serial="emulator-5554", config=MiningConfig(hammer_slot=1, templates_dir=TEMPLATES_DIR), stop_event=threading.Event())
        wf1._wait = lambda sec: wf1._check_stop()
        self.assertTrue(wf1._ensure_hammer_equipped())
        self.assertEqual(adb1.star_taps, 1)
        self.assertTrue(adb1.hotbar_open)
        self.assertTrue(adb1.hammer_equipped)

        # Trường hợp 2: Ngôi sao ĐANG SÁNG -> KHÔNG bấm Ngôi sao (0 lần), nhấn thẳng vào ô búa!
        adb2 = StarHotbarADB(hotbar_open_init=True)
        wf2 = MiningWorkflow(adb=adb2, serial="emulator-5554", config=MiningConfig(hammer_slot=1, templates_dir=TEMPLATES_DIR), stop_event=threading.Event())
        wf2._wait = lambda sec: wf2._check_stop()
        self.assertTrue(wf2._ensure_hammer_equipped())
        self.assertEqual(adb2.star_taps, 0)
        self.assertTrue(adb2.hotbar_open)
        self.assertTrue(adb2.hammer_equipped)

    def test_exit_game_dialog_auto_dismissed_with_back(self):
        # Giả lập hộp thoại 'Bạn có chắc muốn thoát trò chơi không?' -> phải nhận ra & bấm KEYCODE_BACK (ESC) đóng ngay!
        img = np.full((540, 960, 3), (65, 55, 60), dtype=np.uint8)
        cv2.rectangle(img, (295, 175), (665, 365), (255, 255, 255), -1)
        cv2.rectangle(img, (335, 238), (625, 286), (30, 155, 250), -1)  # Cam: Ok! Hẹn gặp lại!
        cv2.rectangle(img, (335, 294), (625, 342), (245, 195, 40), -1)  # Xanh dương: Không, tôi muốn chơi thêm
        m = vision.find_exit_game_dialog(img)
        self.assertIsNotNone(m)
        self.assertIsNone(vision.find_exit_game_dialog(_make_ground_frame(with_rock=False)))

        backs = []
        adb = FakeMiningADB(scenario="no_rocks")
        adb.keyevent = lambda serial, kc: backs.append(kc)
        wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=threading.Event())
        wf._wait = lambda sec: wf._check_stop()
        self.assertTrue(wf._dismiss_unexpected_popup_if_any(img))
        self.assertIn("KEYCODE_BACK", backs)

    def test_camera_tilt_up_gentle_compass_sign_and_anti_air_swing_guards(self):
        # 1. KHÔNG tự kéo/hạ góc camera (vuốt dọc) khi tele Obby Race hay Zombie Virus (tránh lệch góc khi Stop/Start lại)!
        adb_t = FakeMiningADB(scenario="no_rocks")
        wf_t = MiningWorkflow(
            adb=adb_t,
            serial="emulator-5554",
            config=MiningConfig(start_zone=ZONE_OBBY, templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf_t._wait = lambda sec: wf_t._check_stop()
        wf_t._state_teleport_zone(ZONE_OBBY)
        wf_t._state_teleport_zone(ZONE_ZOMBIE)
        v_swipes = [s for s in adb_t.swipes if s[0] == s[2] and abs(s[3] - s[1]) >= 12]
        self.assertEqual(len(v_swipes), 0, "Tele Obby/Zombie KHÔNG được tự vuốt dọc làm lệch góc camera người dùng!")

        # 1b. Kiểm chứng mẹo siêu tốc Khu 1 -> Khu 5: tele lại Obby (skip lùi, không tilt) + đè nút sang thẳng TRÁI (-90, 0)!
        adb_t.swipes.clear()
        wf_t.current_zone = ZONE_OBBY
        wf_t._obby_stage = 0
        wf_t._advance_mining_circuit()
        self.assertEqual(wf_t._obby_stage, 1)
        # Trong FakeMiningADB.hold_joystick lưu (jx, jy, off_x, off_y) -> phải có lệnh kéo thẳng TRÁI (off_x <= -70, off_y == 0)
        left_holds = [s for s in adb_t.swipes if s[2] <= -70 and abs(s[3]) <= 10]
        self.assertTrue(len(left_holds) >= 1, f"Mẹo sang Khu 5 phải đè nút sang thẳng TRÁI! swipes={adb_t.swipes}")

        # 2. Chốt cứng chiều xoay la bàn GPS & Camera-Center Lock theo bằng chứng log thực chiến Play Together:
        #    - Vuốt ngang phải đặt trên vùng trời trống (y <= 130px) tránh bấm nhầm vào đầu nhân vật!
        #    - Đá nằm bên PHẢI / cần quay +60° CW -> vuốt TRÁI->PHẢI (x2 > x1) và _cam_heading_rad tăng +60°!
        #    - Đá nằm bên TRÁI / cần quay -60° CCW -> vuốt PHẢI->TRÁI (x2 < x1) và _cam_heading_rad giảm -60°!
        import math
        adb_c = FakeMiningADB(scenario="no_rocks")
        wf_c = MiningWorkflow(adb=adb_c, serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=threading.Event())
        wf_c._wait = lambda sec: wf_c._check_stop()
        wf_c._cam_heading_rad = 0.0
        wf_c._rotate_camera_by_rad(math.radians(60.0))
        x1, y_rot, x2, _ = adb_c.swipes[-1]
        self.assertGreater(x2, x1, "Xoay +60° CW phải vuốt TRÁI->PHẢI (x2 > x1)!")
        self.assertLessEqual(y_rot, 130, f"Vị trí vuốt camera phải ở vùng trời cao (y<=130px), thực tế y={y_rot}!")
        self.assertAlmostEqual(math.degrees(wf_c._cam_heading_rad), 60.0, delta=4.0)

        # Kiểm chứng _center_rock_on_screen: đá bên PHẢI -> vuốt TRÁI->PHẢI; đá bên TRÁI -> vuốt PHẢI->TRÁI
        orig_res_c = vision._resolve_mining_onnx_path
        vision._resolve_mining_onnx_path = lambda explicit_path=None: None
        try:
            wf_c._capture_bgr_fast = lambda: _make_ground_frame(with_rock=True)
            r_right_edge = vision.MatchResult(x=780, y=260, w=50, h=45, score=0.85, label="yolo_rock_far")
            wf_c._center_rock_on_screen(r_right_edge, 960, 540, max_steps=1)
            rx1, _, rx2, _ = adb_c.swipes[-1]
            self.assertGreater(rx2, rx1, "Đá bên PHẢI phải vuốt TRÁI->PHẢI (x2 > x1) để đưa vào giữa!")
            self.assertLessEqual(rx2 - rx1, 110, "Hệ số gain căn giữa phải êm (<=110px với lệch 300px) tránh overshoot!")

            r_left_edge = vision.MatchResult(x=180, y=260, w=50, h=45, score=0.85, label="yolo_rock_far")
            wf_c._center_rock_on_screen(r_left_edge, 960, 540, max_steps=1)
            lx1, _, lx2, _ = adb_c.swipes[-1]
            self.assertLess(lx2, lx1, "Đá bên TRÁI phải vuốt PHẢI->TRÁI (x2 < x1) để đưa vào giữa!")
            self.assertLessEqual(lx1 - lx2, 110, "Hệ số gain căn giữa phải êm (<=110px với lệch 300px) tránh overshoot!")
        finally:
            vision._resolve_mining_onnx_path = orig_res_c

        # 3. Chặn đập vu vơ với đá xa nhỏ gắn nhầm yolo_rock_hit, box siêu khổng lồ lỗi (420x460), HSV tường lớn và conf thấp;
        #    nhưng CHO PHÉP tảng đá khổng lồ đập được (Mega Rock 201x260 từ AI conf >= 0.55) và đá thật sát chân (145x135)!
        wf_g = MiningWorkflow(
            adb=FakeMiningADB(scenario="no_rocks"),
            serial="emulator-5554",
            config=MiningConfig(templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        r_far_mislabeled = vision.MatchResult(x=434, y=311, w=36, h=43, score=0.68, label="yolo_rock_hit")
        self.assertFalse(wf_g._is_close_enough_to_mine(r_far_mislabeled, 960, 540))
        r_mega_rock = vision.MatchResult(x=527, y=271, w=201, h=260, score=0.85, label="yolo_rock_hit")
        r_mega_pillar = vision.MatchResult(x=509, y=242, w=110, h=151, score=0.90, label="yolo_rock_far")
        r_hsv_wall = vision.MatchResult(x=544, y=323, w=190, h=160, score=0.71, label="hsv_rock")
        r_giant_noise = vision.MatchResult(x=480, y=270, w=420, h=460, score=0.85, label="yolo_rock_hit")
        r_real_close = vision.MatchResult(x=460, y=320, w=145, h=135, score=0.88, label="yolo_rock_hit")
        self.assertTrue(wf_g._is_valid_mineable_rock(r_mega_rock, 960, 540))
        self.assertTrue(wf_g._is_close_enough_to_mine(r_mega_rock, 960, 540))
        self.assertTrue(wf_g._is_valid_mineable_rock(r_mega_pillar, 960, 540))
        self.assertFalse(wf_g._is_valid_mineable_rock(r_hsv_wall, 960, 540))
        self.assertFalse(wf_g._is_valid_mineable_rock(r_giant_noise, 960, 540))
        self.assertTrue(wf_g._is_valid_mineable_rock(r_real_close, 960, 540))
        # Kiểm tra rào biên tường đỏ chặn khu bên hông Trường học (-45, 100) & Khinh khí cầu (-39, 174)
        self.assertTrue(wf_g._is_out_of_obby_red_walls(-45, 100))
        self.assertTrue(wf_g._is_out_of_obby_red_walls(-39, 174))
        self.assertFalse(wf_g._is_out_of_obby_red_walls(-100, 50))
        r_low_conf = vision.MatchResult(x=480, y=365, w=85, h=75, score=0.45, label="yolo_rock_hit")
        self.assertFalse(wf_g._is_close_enough_to_mine(r_low_conf, 960, 540))

        # 4. Thoát kẹt khi hủy đập 4 lần liên tiếp vào cùng 1 tảng đá trang trí -> tự tăng _spot_fake_skips!
        wf_k = MiningWorkflow(adb=FakeMiningADB(scenario="no_rocks"), serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=threading.Event())
        wf_k._wait = lambda sec: wf_k._check_stop()
        wf_k._verify_and_face_rock_before_swing = lambda r, w, h: None
        rock_close = vision.MatchResult(x=480, y=380, w=80, h=75, score=0.88, label="yolo_rock_hit")
        for _ in range(4):
            wf_k._state_approach_and_mine(rock_close)
        self.assertEqual(wf_k._spot_fake_skips, 1)

        # 4b. Kiểm chứng tìm icon 'Bản đồ' ban đêm nền tối (cắt viền nền mẫu -> vẫn nhận >=0.85, không bấm đóng thanh icon!)
        night = np.full((540, 960, 3), (18, 18, 22), dtype=np.uint8)
        _paste_tpl(night, "icon_shop", 880, 95)
        tpl_map_img = cv2.imread(os.path.join(TEMPLATES_DIR, "icon_map.png"))
        if tpl_map_img is not None:
            mh, mw = tpl_map_img.shape[:2]
            # Dán phần lõi icon_map lên nền đen tuyền ban đêm (4 góc ngoài là nền đen, giống hệt vid3 ban đêm!)
            night[162 : 162 + mh - 8, 875 : 875 + mw - 10] = tpl_map_img[4 : mh - 4, 5 : mw - 5]
            adb_m = FakeMiningADB(scenario="no_rocks")
            wf_m = MiningWorkflow(adb=adb_m, serial="emulator-5554", config=MiningConfig(templates_dir=TEMPLATES_DIR), stop_event=threading.Event())
            pos = wf_m._find_map_tap_pos(night)
            self.assertIsNotNone(pos, "Phải nhận diện được nút 'Bản đồ' ngay cả trên nền đen ban đêm!")
            self.assertEqual(len(adb_m.taps), 0, "Thanh icon đang mở sẵn -> TUYỆT ĐỐI không được bấm nút '>' góc trên phải!")

        # 5. Active Rock Presence Guard: đang ở Pha 2 mà cục đá biến mất trước mặt -> DỪNG NGAY (<= 4 nhát), không đập vu vơ 28s!
        class RealtimeDisappearingRockADB(FakeMiningADB):
            def __init__(self):
                super().__init__(scenario="no_rocks")
                self.capture_idx = 0

            def touch_down(self, serial, x, y):
                pass

            def touch_move(self, serial, x, y):
                pass

            def touch_up(self, serial, x, y):
                pass

            def screencap_bgr_fast(self, serial):
                self.capture_idx += 1
                # 2 frame đầu lúc verify có đá -> vào Pha 2 -> sau đó đá biến mất!
                return _make_ground_frame(with_rock=(self.capture_idx <= 2))

            def screencap_png(self, serial):
                self.capture_idx += 1
                return _encode_png(_make_ground_frame(with_rock=False))

        orig_res = vision._resolve_mining_onnx_path
        vision._resolve_mining_onnx_path = lambda explicit_path=None: None
        try:
            rt_adb = RealtimeDisappearingRockADB()
            wf_rt = MiningWorkflow(
                adb=rt_adb,
                serial="emulator-5554",
                config=MiningConfig(max_mine_sec=28.0, templates_dir=TEMPLATES_DIR),
                stop_event=threading.Event(),
            )
            wf_rt._wait = lambda sec: wf_rt._check_stop()
            rock_near = vision.MatchResult(x=540, y=372, w=68, h=64, score=0.88, label="yolo_rock_hit")
            wf_rt._state_approach_and_mine(rock_near)
            self.assertLessEqual(rt_adb.hits, 4, f"Đá đã biến mất nhưng vẫn đập tới {rt_adb.hits} nhát vu vơ!")
        finally:
            vision._resolve_mining_onnx_path = orig_res

    def test_miss_bubble_waits_for_clear_before_skipping_or_running_away(self):
        """
        Khi nhận nhầm thông báo đập hụt (vd lúc đá sắp vỡ / bóng trắng thoáng qua):
        bot phải đứng đợi ~1.6s cho bảng thông báo tắt hẳn rồi kiểm tra lại (bắt ngay Bảo quản nếu hiện),
        KHÔNG quay lưng bỏ chạy sớm!
        """
        class FalseMissThenStoreADB(FakeMiningADB):
            def __init__(self):
                super().__init__(scenario="full_mine")
                self.hits_seen = 0
                self.after_miss_captures = 0
                self.touch_events = []

            def touch_down(self, serial, x, y):
                self.touch_events.append(("down", x, y))

            def touch_move(self, serial, x, y):
                self.touch_events.append(("move", x, y))

            def touch_up(self, serial, x, y):
                self.touch_events.append(("up", x, y))

            def tap(self, serial, x, y):
                super().tap(serial, x, y)
                if abs(x - 763) < 60 and abs(y - 336) < 60:
                    self.hits_seen += 1

            def screencap_png(self, serial):
                if self.hits_seen == 0:
                    return _encode_png(_make_ground_frame(with_rock=True))
                if self.after_miss_captures == 0:
                    self.after_miss_captures += 1
                    # Khung hình ngay sau nhát đập đầu: giả lập nhận nhầm bong bóng đập hụt
                    return _encode_png(_make_ground_frame(with_rock=True, with_miss=True))
                # Sau khi đứng đợi 0.8s cho thông báo tắt -> thực ra đá vừa vỡ hiện popup 'Bảo quản'!
                return _encode_png(_make_store_popup())

        orig_res = vision._resolve_mining_onnx_path
        vision._resolve_mining_onnx_path = lambda explicit_path=None: None
        try:
            adb = FalseMissThenStoreADB()
            waits = []
            wf = MiningWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=MiningConfig(max_miss_retries=1, templates_dir=TEMPLATES_DIR),
                stop_event=threading.Event(),
            )
            wf._wait = lambda sec: (waits.append(sec), wf._check_stop())
            rock = vision.MatchResult(x=480, y=360, w=88, h=80, score=0.90, label="yolo_rock_hit")
            wf._state_approach_and_mine(rock)

            self.assertEqual(wf.summary.rocks_mined, 1, "Đứng chờ thông báo tắt phải bắt được Bảo quản!")
            self.assertEqual(wf.summary.fake_rocks_skipped, 0, "Không được đánh nhầm đá giả khi chỉ bị nhận nhầm thông báo!")
            self.assertIn(0.8, waits, "Phải chờ nhịp 0.8s cho bảng thông báo tắt trước khi quyết định!")
        finally:
            vision._resolve_mining_onnx_path = orig_res

    def test_hard_example_collector_and_narrowed_pink_portal_avoidance(self):
        import tempfile
        from mining_collector import HardExampleCollector

        with tempfile.TemporaryDirectory() as tmp:
            col = HardExampleCollector(base_dir=tmp, max_samples=12, cooldown_sec=0.0)
            frame1 = _make_ground_frame(with_rock=True)
            saved1 = col.record(
                frame1,
                category="low_conf_mined",
                serial="emulator-5554",
                zone=ZONE_OBBY,
                boxes=[(1, 480, 360, 88, 80)],
                score=0.52,
                note="test low conf",
            )
            self.assertIsNotNone(saved1)
            # Frame giống hệt phải bị deduplicate (không lưu trùng)
            dup = col.record(frame1, category="low_conf_mined", boxes=[(1, 480, 360, 88, 80)], score=0.52)
            self.assertIsNone(dup)

            lbl_path = os.path.join(tmp, "labels", os.path.splitext(saved1)[0] + ".txt")
            self.assertTrue(os.path.isfile(lbl_path))
            with open(lbl_path, encoding="utf-8") as lf1:
                txt = lf1.read().strip()
            self.assertTrue(txt.startswith("1 0.500000 "), f"Nhãn YOLO gợi ý sai định dạng: {txt}")

            # Lưu Hard Negative (nhãn rỗng)
            frame2 = np.full((540, 960, 3), (40, 45, 50), dtype=np.uint8)
            saved2 = col.record(frame2, category="fake_rock_fp", boxes=[], score=0.45)
            self.assertIsNotNone(saved2)
            lbl2 = os.path.join(tmp, "labels", os.path.splitext(saved2)[0] + ".txt")
            with open(lbl2, encoding="utf-8") as lf2:
                self.assertEqual(lf2.read().strip(), "")
            self.assertEqual(col.count_saved(), 2)

        # Kiểm tra thu hẹp phạm vi né Cổng màu hồng:
        # Cổng hồng xa phía sau chiếm ~24% -> KHÔNG được kích hoạt lùi bỏ chạy (để còn đập đá đứng trước cổng!)
        wf_p = MiningWorkflow(
            adb=FakeMiningADB(scenario="no_rocks"),
            serial="emulator-5554",
            config=MiningConfig(templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf_p._wait = lambda sec: wf_p._check_stop()
        wf_p.current_zone = ZONE_OBBY
        far_portal = np.full((540, 960, 3), (120, 120, 125), dtype=np.uint8)
        # Vẽ mảng tím-hồng vừa phải ở nền xa (~24% vùng ROI trên-giữa)
        cv2.rectangle(far_portal, (355, 70), (605, 250), (245, 165, 240), -1)
        haz_far = vision.detect_pink_portal_hazard(far_portal)
        self.assertIsNotNone(haz_far)
        self.assertLess(float(haz_far["ratio"]), 0.34)
        self.assertFalse(wf_p._avoid_pink_portal_if_ahead(far_portal))

        # Cổng hồng dí sát choán >= 40% chính diện -> PHẢI kích hoạt né kẹt!
        near_portal = np.full((540, 960, 3), (120, 120, 125), dtype=np.uint8)
        cv2.rectangle(near_portal, (200, 45), (760, 295), (245, 165, 240), -1)
        self.assertTrue(wf_p._avoid_pink_portal_if_ahead(near_portal))

    def test_store_button_supports_play_plus_sell_now_3button_layout(self):
        """Acc có gói Play Plus ('Bán ngay' xanh lá bên trái) đẩy nút 'Bảo quản' xanh dương sang phải -> phải bấm đúng tâm nút xanh dương!"""
        img = np.full((540, 960, 3), (75, 70, 82), dtype=np.uint8)
        # Thẻ trắng bên phải
        cv2.rectangle(img, (595, 40), (945, 505), (255, 255, 255), -1)
        # Nút 'Bán ngay' xanh lá ở trái (616..735)
        cv2.rectangle(img, (616, 432), (735, 493), (40, 210, 55), -1)
        # Nút 'Bảo quản' xanh dương ở giữa-phải (743..863 -> tâm x=803, y=462)
        cv2.rectangle(img, (743, 432), (863, 493), (235, 195, 45), -1)
        # Nút tròn vàng '✌️' ở sát phải (870..933)
        cv2.circle(img, (901, 462), 30, (40, 195, 250), -1)

        m = vision.find_mining_store_button(img)
        self.assertIsNotNone(m, "Phải nhận diện được nút 'Bảo quản' trên layout 3 nút có 'Bán ngay'!")
        self.assertGreaterEqual(m.x, 780, f"Không được bấm lệch sang 'Bán ngay' (x={m.x})!")
        self.assertLessEqual(m.x, 825)
        self.assertGreaterEqual(m.y, 445)
        self.assertLessEqual(m.y, 480)

    def test_fixed_mode_tight_waypoints_and_switches_to_zombie_even_on_out_of_zone(self):
        """Lộ trình cố định (fixed) phải thu gọn không đi xuống Khinh khí cầu, và không bị reset stage về 0 khi out_of_zone!"""
        from workflows.mining_flow import OBBY_GPS_WAYPOINTS

        for name, wx, wy in OBBY_GPS_WAYPOINTS:
            self.assertGreaterEqual(wx, -115, f"Waypoint {name} quá sát vách núi Tây (wx={wx})")
            self.assertLessEqual(wy, 60, f"Waypoint {name} tụt xuống khu Khinh khí cầu không có đá (wy={wy})")

        wf = MiningWorkflow(
            adb=FakeMiningADB(scenario="no_rocks"),
            serial="emulator-5554",
            config=MiningConfig(nav_mode="fixed", templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf.current_zone = ZONE_OBBY
        wf._obby_stage = 1  # Đang ở chặng 2/3 -> lỡ out_of_zone -> phải giữ tiến độ sang chặng 3/3 (index 2), không reset về 0!
        wf._navigate_to_gps_waypoint = lambda *a, **kw: ("out_of_zone", None)
        teles = []
        wf._state_teleport_zone = lambda z, **kw: (teles.append(z), setattr(wf, "current_zone", z), setattr(wf, "_obby_stage", 0) if z == ZONE_OBBY else None, True)[-1]

        wf._advance_mining_circuit()
        self.assertEqual(teles[-1], ZONE_OBBY)
        self.assertEqual(wf._obby_stage, 2, "Không được để tele reset đẩy ngược _obby_stage về 0!")

        # Ở chặng cuối 3/3 (index 2) mà out_of_zone -> PHẢI chuyển thẳng sang Zombie Virus!
        wf._advance_mining_circuit()
        self.assertEqual(teles[-1], ZONE_ZOMBIE)
        self.assertEqual(wf.current_zone, ZONE_ZOMBIE)
        self.assertEqual(wf.summary.zone_switches, 1)

    def test_collects_pet_occluded_and_zombie_fence_with_fair_pruning(self):
        """Thu thập tự động ảnh đá khuất pet (`pet_occluded`), khu Zombie (`zombie_fence`, `zombie_mined`) và xoay vòng cân bằng theo nhóm!"""
        import tempfile
        import time
        from mining_collector import HardExampleCollector

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Fair per-category pruning: lưu 2 ảnh zombie_fence + 12 ảnh low_conf_mined với max_samples=10
            #    -> KHÔNG được xóa ảnh hiếm `zombie_fence`!
            col = HardExampleCollector(base_dir=tmp, max_samples=10, cooldown_sec=0.0)
            for i in range(2):
                fr = np.full((540, 960, 3), (40 + i * 35, 90, 120), dtype=np.uint8)
                self.assertIsNotNone(col.record(fr, category="zombie_fence", zone=ZONE_ZOMBIE, boxes=[(0, 480, 310, 60, 56)], score=0.33))
            for i in range(12):
                fr = np.full((540, 960, 3), (20, 20 + i * 18, 60 + i * 12), dtype=np.uint8)
                col.record(fr, category="low_conf_mined", zone=ZONE_OBBY, boxes=[(1, 480, 360, 80, 76)], score=0.60)
            counts = col.category_counts()
            self.assertEqual(col.count_saved(), 10)
            self.assertEqual(counts.get("zombie_fence", 0), 2, f"Ảnh hiếm zombie_fence không được bị Obby đẩy trôi! ({counts})")
            self.assertEqual(counts.get("low_conf_mined", 0), 8)

            # 2. Khi đập vỡ đá tại ZONE_ZOMBIE + trước đó bị che khuất tạm thời -> tự lưu cả `pet_occluded`/`zombie_fence` và `zombie_mined`!
            col2 = HardExampleCollector(base_dir=os.path.join(tmp, "wf"), max_samples=50, cooldown_sec=0.0)
            wf = MiningWorkflow(
                adb=FakeMiningADB(scenario="no_rocks"),
                serial="emulator-5554",
                config=MiningConfig(start_zone=ZONE_ZOMBIE, templates_dir=TEMPLATES_DIR),
                stop_event=threading.Event(),
            )
            wf._collector = col2
            wf._wait = lambda sec: wf._check_stop()
            wf._last_hammer_check_ts = time.monotonic()

            # 2a. Quét khu Zombie thấy đá yếu sau hàng rào (conf=0.31) -> không khóa nhầm nhưng tự lưu `zombie_fence`!
            orig_find = vision.find_mining_rocks
            try:
                calls = [0]
                def _fake_find(frame, **kw):
                    calls[0] += 1
                    if calls[0] == 1:
                        return [vision.MatchResult(x=520, y=310, w=58, h=54, score=0.31, label="yolo_rock_far")]
                    # Lượt 2 trả về đá mạnh để thoát vòng quét
                    return [vision.MatchResult(x=480, y=350, w=80, h=74, score=0.82, label="yolo_rock_hit")]

                vision.find_mining_rocks = _fake_find
                found = wf._state_search_rock()
                self.assertAlmostEqual(found.score, 0.82, places=2)
                self.assertEqual(col2.category_counts().get("zombie_fence", 0), 1)
            finally:
                vision.find_mining_rocks = orig_find

            # 2b. Đập vỡ đá thật tại ZONE_ZOMBIE sau khi bị che thoáng qua bởi pet -> lưu cả `pet_occluded` lẫn `zombie_mined`!
            occ_fr = np.full((540, 960, 3), (90, 140, 110), dtype=np.uint8)
            snap_fr = np.full((540, 960, 3), (150, 110, 80), dtype=np.uint8)
            wf._occluded_approach_snapshot = (
                occ_fr,
                vision.MatchResult(x=480, y=340, w=72, h=68, score=0.61, label="yolo_rock_far"),
                "pet_occluded",
            )
            wf._pending_mine_snapshot = (
                snap_fr,
                vision.MatchResult(x=480, y=365, w=88, h=80, score=0.81, label="yolo_rock_hit"),
            )
            store_frame = np.full((540, 960, 3), (75, 70, 82), dtype=np.uint8)
            cv2.rectangle(store_frame, (595, 40), (945, 505), (255, 255, 255), -1)
            cv2.rectangle(store_frame, (616, 432), (735, 493), (40, 210, 55), -1)
            cv2.rectangle(store_frame, (743, 432), (863, 493), (235, 195, 45), -1)
            cv2.circle(store_frame, (901, 462), 30, (40, 195, 250), -1)
            self.assertEqual(wf._handle_mining_popups(store_frame), "store")
            c2 = col2.category_counts()
            self.assertEqual(c2.get("pet_occluded", 0), 1, f"Phải lưu khoảnh khắc bị pet che ({c2})")
            self.assertEqual(c2.get("zombie_mined", 0), 1, f"Phải lưu đá thật đã đập vỡ ở khu Zombie ({c2})")

    def test_pet_4layer_filter_nametag_static_motion_and_ranking(self):
        """Bộ lọc Pet 4 lớp (không chỉnh camera): bảng tên né tên nhân vật & HUD phải, đo chuyển động tĩnh/động, và loại box Pet tự động."""
        # 1. Tạo ảnh 960x540 có: (a) tên nhân vật giữa màn (480, 248), (b) badge xanh HUD góc trên phải, (c) bảng tên Pet thật tại (345, 204)
        frame = np.full((540, 960, 3), (125, 138, 115), dtype=np.uint8)
        # (a) Tên nhân vật cố định ở giữa màn -> PHẢI bị bỏ qua
        cv2.rectangle(frame, (430, 238), (530, 256), (40, 42, 44), -1)
        for rx in range(440, 520, 8):
            cv2.rectangle(frame, (rx, 243), (rx + 4, 252), (45, 235, 65), -1)
        # (b) Badge xanh HUD góc trên phải -> PHẢI bị bỏ qua
        cv2.rectangle(frame, (780, 95), (860, 115), (40, 42, 44), -1)
        for rx in range(790, 850, 8):
            cv2.rectangle(frame, (rx, 100), (rx + 4, 110), (45, 235, 65), -1)
        # (c) Bảng tên Pet thật trên nền tối -> PHẢI bắt đúng
        cv2.rectangle(frame, (300, 195), (390, 213), (42, 44, 46), -1)
        for rx in range(308, 382, 7):
            cv2.rectangle(frame, (rx, 200), (rx + 4, 209), (45, 238, 65), -1)

        pills = vision.find_pet_nametag_pills(frame)
        self.assertEqual(len(pills), 1, f"Chỉ được bắt đúng 1 bảng tên Pet (bỏ qua tên nhân vật & HUD phải): {pills}")
        px, py, pw, ph = pills[0]
        self.assertAlmostEqual(px + pw * 0.5, 345, delta=12)
        self.assertAlmostEqual(py + ph * 0.5, 204, delta=8)

        pet_box_low = vision.MatchResult(x=345, y=285, w=82, h=92, score=0.64, label="yolo_rock_hit")
        real_rock_near_pet = vision.MatchResult(x=352, y=290, w=84, h=76, score=0.86, label="yolo_rock_hit")
        real_rock_clean = vision.MatchResult(x=620, y=315, w=80, h=74, score=0.82, label="yolo_rock_far")
        tall_pet_box = vision.MatchResult(x=510, y=310, w=78, h=162, score=0.71, label="yolo_rock_hit")

        self.assertTrue(vision.is_box_under_pet_nametag(pet_box_low, pills, 540))
        self.assertFalse(vision.is_box_under_pet_nametag(real_rock_clean, pills, 540))

        # 2. Lớp 1 (Static-Rock Gate): đá đứng im mov_pct == 0%, Pet cử động tại chỗ mov_pct >= 12%
        f1 = np.full((540, 960, 3), (85, 95, 85), dtype=np.uint8)
        cv2.circle(f1, (620, 315), 28, (180, 185, 195), -1)            # Đá thật đứng im
        cv2.rectangle(f1, (315, 255), (365, 305), (240, 230, 175), -1)  # Pet frame 1 (tương phản rõ với nền)
        f2 = f1.copy()
        cv2.rectangle(f2, (315, 255), (365, 305), (85, 95, 85), -1)
        cv2.rectangle(f2, (335, 268), (385, 318), (240, 230, 175), -1)  # Pet nhúc nhích frame 2

        rock_m = vision.measure_box_motion(f1, f2, real_rock_clean)
        pet_m = vision.measure_box_motion(f1, f2, pet_box_low)
        self.assertLessEqual(rock_m["bg_med"], 1.0)
        self.assertLess(rock_m["mov_pct"], 1.0)
        self.assertLessEqual(pet_m["bg_med"], 1.0)
        self.assertGreaterEqual(pet_m["mov_pct"], 12.0)
        self.assertGreaterEqual(pet_m["roi_mean"], 5.5)

        # 3. Lớp 2 + Lớp 4 trong _filter_mineable_rocks:
        #    - Loại box Pet conf thấp dưới bảng tên & box quá cao bất thường
        #    - Giữ lại đá thật conf >= 0.78 ngay cả khi đứng gần bảng tên Pet
        wf = MiningWorkflow(
            adb=FakeMiningADB(scenario="no_rocks"),
            serial="emulator-5554",
            config=MiningConfig(templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        kept = wf._filter_mineable_rocks(
            [pet_box_low, tall_pet_box, real_rock_near_pet, real_rock_clean],
            960,
            540,
            frame=frame,
        )
        scores = [round(r.score, 2) for r in kept]
        self.assertNotIn(0.64, scores, "Box Pet conf thấp dưới bảng tên phải bị loại!")
        self.assertNotIn(0.71, scores, "Box Pet đứng quá cao (h>=150, h/w>1.55) phải bị loại!")
        self.assertIn(0.86, scores, "Đá thật conf >= 0.78 phải được giữ lại kể cả khi Pet đứng gần!")
        self.assertIn(0.82, scores)
        # Đá sạch không dính bảng tên Pet phải được ưu tiên đứng đầu!
        self.assertAlmostEqual(kept[0].score, 0.82, places=2)

    def test_daily_limit_bubble_and_auto_stop_after_max_hits(self):
        """Phát hiện bong bóng 'Hôm nay không thể thu thập thêm gì ở đây nữa!' (3 dòng chữ, không nhầm 1 dòng miss) và tự dừng sau 3 lần."""
        # 1. Bong bóng 3 dòng chữ tối (đúng kích thước trên đầu nhân vật 960x540: ~200x88 tại y~150..238) -> PHẢI nhận True
        limit_frame = np.full((540, 960, 3), (95, 115, 110), dtype=np.uint8)
        cv2.rectangle(limit_frame, (380, 150), (580, 238), (252, 252, 252), -1)
        for y_row in (164, 186, 208):
            for x_char in range(400, 560, 11):
                cv2.rectangle(limit_frame, (x_char, y_row), (x_char + 6, y_row + 11), (48, 48, 52), -1)
        self.assertTrue(vision.has_mining_daily_limit_bubble(limit_frame))

        # 2. Bong bóng đập hụt 1 dòng ('Không dính gì cả huhu') -> PHẢI trả False
        miss_frame = np.full((540, 960, 3), (95, 115, 110), dtype=np.uint8)
        cv2.rectangle(miss_frame, (370, 175), (590, 220), (252, 252, 252), -1)
        for x_char in range(390, 570, 11):
            cv2.rectangle(miss_frame, (x_char, 192), (x_char + 6, 203), (48, 48, 52), -1)
        self.assertFalse(vision.has_mining_daily_limit_bubble(miss_frame))
        self.assertFalse(vision.has_mining_daily_limit_bubble(np.full((540, 960, 3), (95, 115, 110), dtype=np.uint8)))

        # 3. Reset bộ đếm khi thu đá 'Bảo quản' thành công, và tự dừng gọn khi chạm max_daily_limit_hits=3!
        wf = MiningWorkflow(
            adb=FakeMiningADB(scenario="no_rocks"),
            serial="emulator-5554",
            config=MiningConfig(max_daily_limit_hits=3, templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf._record_daily_limit_hit("test_1")
        wf._record_daily_limit_hit("test_2")
        self.assertEqual(wf._daily_limit_hits, 2)

        # Thu được đá (Bảo quản) -> reset bộ đếm về 0!
        store_frame = np.full((540, 960, 3), (75, 70, 82), dtype=np.uint8)
        cv2.rectangle(store_frame, (595, 40), (945, 505), (255, 255, 255), -1)
        cv2.rectangle(store_frame, (616, 432), (735, 493), (40, 210, 55), -1)
        cv2.rectangle(store_frame, (743, 432), (863, 493), (235, 195, 45), -1)
        cv2.circle(store_frame, (901, 462), 30, (40, 195, 250), -1)
        self.assertEqual(wf._handle_mining_popups(store_frame), "store")
        self.assertEqual(wf._daily_limit_hits, 0)

        # Dính liên tiếp 3 lần trong run() -> tự dừng sạch với status='Đạt giới hạn ngày'
        wf._state_ensure_ready = lambda: True
        wf._state_search_rock = lambda: vision.MatchResult(x=480, y=350, w=80, h=75, score=0.88, label="yolo_rock_hit")
        def _hit_limit(_rock):
            wf._record_daily_limit_hit("bubble")
            return False
        wf._state_approach_and_mine = _hit_limit

        summary = wf.run()
        self.assertEqual(summary.status, "Xong")
        self.assertIn("giới hạn", summary.note.lower())
        self.assertEqual(summary.daily_limit_hits, 3)


if __name__ == "__main__":
    unittest.main()
