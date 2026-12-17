"""Unit test toàn diện cho Chức năng B — Tự động Đập đá (Mining Vision + MiningWorkflow FSM)."""
from __future__ import annotations

import math
import os
import threading
import time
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
        self.keys: List[str] = []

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
        self.keys.append(keycode)


class TestMiningVisionAndFSM(unittest.TestCase):
    def setUp(self):
        import tempfile
        import workflows.mining_flow as mining_flow_mod
        from mining_collector import HardExampleCollector

        self._he_tmpdir = tempfile.TemporaryDirectory()
        self._orig_get_shared_collector = mining_flow_mod.get_shared_collector
        isolated_collector = HardExampleCollector(base_dir=self._he_tmpdir.name, max_samples=50, cooldown_sec=0.0)
        mining_flow_mod.get_shared_collector = lambda: isolated_collector

    def tearDown(self):
        import workflows.mining_flow as mining_flow_mod

        mining_flow_mod.get_shared_collector = self._orig_get_shared_collector
        self._he_tmpdir.cleanup()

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
        self.assertLessEqual(y_rot, 85, f"Vị trí vuốt camera phải ở vùng trời cao (y<=85px), thực tế y={y_rot}!")
        self.assertGreaterEqual(min(x1, x2), 190, "Điểm vuốt camera phải tránh cụm Avatar/Mặt trăng bên trái!")
        self.assertLessEqual(max(x1, x2), 620, "Điểm vuốt camera phải tránh cụm icon Sự kiện bên phải!")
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

            # Kiểm chứng cơ chế bù deadzone: khi nhịp 1 đá đứng im (x=640 -> 640), nhịp 2 phải tăng lực vuốt
            # và giữ cao độ trong dải trời cao (y<=100px), KHÔNG hạ xuống chạm vùng tên pet!
            adb_c.swipes.clear()
            orig_find = vision.find_mining_rocks
            try:
                stuck_rock = vision.MatchResult(x=640, y=306, w=110, h=96, score=0.72, label="yolo_rock_far")
                vision.find_mining_rocks = lambda fr, conf_threshold=0.25: [stuck_rock]
                wf_c._center_rock_on_screen(stuck_rock, 960, 540, max_steps=2)
                self.assertEqual(len(adb_c.swipes), 2)
                s1_x1, s1_y, s1_x2, _ = adb_c.swipes[0]
                s2_x1, s2_y, s2_x2, _ = adb_c.swipes[1]
                self.assertGreater(s2_x2 - s2_x1, s1_x2 - s1_x1, "Nhịp 2 sau khi đứng im phải tự bù lực vuốt mạnh hơn nhịp 1!")
                self.assertGreaterEqual(s2_x2 - s2_x1, 56, "Nhịp bù deadzone phải đạt tối thiểu 56px!")
                self.assertLessEqual(max(s1_y, s2_y), 100, f"Mọi nhịp vuốt căn giữa phải giữ trên trời cao (y<=100px), thực tế {(s1_y, s2_y)}!")
            finally:
                vision.find_mining_rocks = orig_find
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

        # 4. Đá khổng lồ đứng sát bên cạnh biển tên Pet (conf=0.57) KHÔNG bị giết oan,
        #    và đá thật chỉ bị đuôi Pet vẫy ở mép ngoài box (core_mov_pct == 0%) KHÔNG bị Static-Rock Gate hủy đập!
        mega_beside_pet = vision.MatchResult(x=376, y=239, w=222, h=325, score=0.57, label="yolo_rock_hit")
        self.assertFalse(vision.is_box_under_pet_nametag(mega_beside_pet, pills, 540))
        kept_mega = wf._filter_mineable_rocks([mega_beside_pet], 960, 540, frame=frame)
        self.assertEqual(len(kept_mega), 1)

        f_edge1 = np.full((540, 960, 3), (95, 100, 95), dtype=np.uint8)
        cv2.rectangle(f_edge1, (400, 200), (500, 300), (145, 145, 150), -1)  # Đá thật đứng im toàn lõi
        f_edge2 = f_edge1.copy()
        # Đuôi Pet chỉ vẫy nhẹ ở góc trên-trái (20% diện tích box), lõi giữa 50% tĩnh tuyệt đối
        cv2.rectangle(f_edge2, (400, 200), (424, 285), (240, 210, 120), -1)
        rock_edge_box = vision.MatchResult(x=450, y=250, w=100, h=100, score=0.60, label="yolo_rock_hit")
        m_edge = vision.measure_box_motion(f_edge1, f_edge2, rock_edge_box)
        self.assertGreaterEqual(m_edge["mov_pct"], 15.0)
        self.assertLess(m_edge["core_mov_pct"], 5.0)

    def test_dark_and_red_avatar_map_pin_and_gps_fail_circuit_breaker(self):
        """Tab có avatar áo đen (vd: 5560) hoặc áo đỏ vẫn phải nhận diện đúng ghim Plaza Map, loại icon xe đẩy & `!`, và không lặp tele vô hạn khi mất GPS!"""
        obby_map_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "require", "Mining", "Obby-map.png")
        if os.path.isfile(obby_map_path):
            img = cv2.imread(obby_map_path)
            pin0, hdg0 = vision.find_map_player_pin_and_heading(img)
            self.assertIsNotNone(pin0)
            self.assertIsNotNone(hdg0)

            # Tô avatar ảnh thật áo đen/tóc đen (>50% pixel tối) vào đúng tâm ghim nhân vật
            img_dark = img.copy()
            cv2.circle(img_dark, (pin0.x, pin0.y), 19, (18, 16, 15), -1)
            cv2.circle(img_dark, (pin0.x, pin0.y - 4), 8, (140, 175, 220), -1)
            pin_dark, hdg_dark = vision.find_map_player_pin_and_heading(img_dark)
            self.assertIsNotNone(pin_dark, "Avatar áo đen/tóc đen KHÔNG được bị từ chối trên Bản đồ Plaza!")
            self.assertAlmostEqual(pin_dark.x, pin0.x, delta=6)
            self.assertAlmostEqual(pin_dark.y, pin0.y, delta=6)
            self.assertIsNotNone(hdg_dark)

            # Tô avatar áo đỏ rực vào tâm ghim nhân vật
            img_red = img.copy()
            cv2.circle(img_red, (pin0.x, pin0.y), 19, (30, 35, 220), -1)
            cv2.circle(img_red, (pin0.x, pin0.y - 4), 8, (140, 175, 220), -1)
            pin_red, _ = vision.find_map_player_pin_and_heading(img_red)
            self.assertIsNotNone(pin_red, "Avatar áo đỏ KHÔNG được bị từ chối nhầm thành dấu chấm than `!`!")
            self.assertAlmostEqual(pin_red.x, pin0.x, delta=6)

        # Kiểm chứng ngắt mạch GPS fail streak: không spam tele vô hạn nếu mất GPS liên tiếp
        class _TouchFakeADB(FakeMiningADB):
            def touch_down(self, serial, x, y):
                pass

            def touch_move(self, serial, x, y):
                pass

            def touch_up(self, serial, x, y):
                pass

        wf = MiningWorkflow(
            adb=_TouchFakeADB(scenario="no_rocks"),
            serial="emulator-5560",
            config=MiningConfig(nav_mode="robot", templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf._read_map_gps = lambda: None
        teleports = []
        wf._state_teleport_zone = lambda z: teleports.append(z)
        for _ in range(5):
            wf._advance_robot_vacuum_step()
        # Chỉ tele duy nhất 1 lần ở lần lỗi thứ 2, các lần 3..5 ngắt mạch chuyển quét tại chỗ!
        self.assertEqual(len(teleports), 1, f"Không được spam tele vô hạn khi lỗi GPS liên tiếp: {teleports}")

    def test_indoor_school_hud_detection_triggers_immediate_teleport(self):
        """Khi đi lạc vào trong Trường học (thanh lịch tiết học trắng viền xanh ở đỉnh màn hình) -> nhận diện ngay & tele về Obby!"""
        # 1. Tạo khung hình giả lập bên trong Trường học (960x540): nền phòng xanh nhạt + thanh trắng viền xanh đậm 270x44 ở giữa trên
        school_fr = np.full((540, 960, 3), (210, 185, 140), dtype=np.uint8)
        # Viền xanh đậm xung quanh thanh lịch học (x: 345..615, y: 18..62)
        cv2.rectangle(school_fr, (342, 16), (618, 65), (90, 55, 35), -1)
        cv2.rectangle(school_fr, (345, 19), (615, 62), (252, 252, 252), -1)
        self.assertTrue(vision.is_inside_school_hud(school_fr))

        # 2. Khung hình Plaza ngoài trời (bầu trời/tuyết sáng không có viền tối 2 cạnh) -> KHÔNG dương tính giả!
        plaza_fr = np.full((540, 960, 3), (245, 240, 235), dtype=np.uint8)
        self.assertFalse(vision.is_inside_school_hud(plaza_fr))

        # 3. _advance_robot_vacuum_step gặp khung hình trong Trường -> tele ngay lập tức không cần đợi GPS fail streak!
        wf = MiningWorkflow(
            adb=FakeMiningADB(scenario="no_rocks"),
            serial="emulator-5560",
            config=MiningConfig(nav_mode="robot", templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf._capture_bgr_fast = lambda: school_fr
        teleports = []
        wf._state_teleport_zone = lambda z: teleports.append(z) or True
        handled, _ = wf._advance_robot_vacuum_step()
        self.assertTrue(handled)
        self.assertEqual(teleports, [ZONE_OBBY])

    def test_7am_daily_wheel_auto_spun_and_closed_in_mining(self):
        """Lúc 7h sáng qua ngày mới bung Vòng quay đầu ngày (`btn_wheel_go`) -> Đập đá tự bấm GO!, nhận OK, gửi Back đóng & không bị treo!"""
        tpl_go = vision.load_template(os.path.join(TEMPLATES_DIR, "btn_wheel_go.png"))
        tpl_ok = vision.load_template(os.path.join(TEMPLATES_DIR, "btn_ok_blue.png"))
        tpl_phone = vision.load_template(os.path.join(TEMPLATES_DIR, "icon_phone.png"))
        if tpl_go is None or tpl_ok is None or tpl_phone is None:
            self.skipTest("Thiếu template vòng quay/OK/phone")

        def make_frame(with_go=False, with_ok=False, with_phone=False):
            fr = np.full((540, 960, 3), (50, 75, 65), dtype=np.uint8)
            if with_go:
                gh, gw = tpl_go.shape[:2]
                fr[250 : 250 + gh, 430 : 430 + gw] = tpl_go
            if with_ok:
                oh, ow = tpl_ok.shape[:2]
                fr[360 : 360 + oh, 420 : 420 + ow] = tpl_ok
            if with_phone:
                ph, pw = tpl_phone.shape[:2]
                fr[210 : 210 + ph, 895 : 895 + pw] = tpl_phone
            return fr

        frames = iter([
            make_frame(with_go=True),   # _wait_lobby_ready thấy vòng quay
            make_frame(with_go=True),   # _handle_daily_wheel_once before tap
            make_frame(with_ok=True),   # sau khi bấm GO! -> hiện OK
            make_frame(with_ok=True),   # vòng chờ OK -> bấm OK
            make_frame(with_phone=True),  # clear hit 1
            make_frame(with_phone=True),  # clear hit 2
            make_frame(with_phone=True),  # late check sau settle -> sạch!
        ])

        adb = FakeMiningADB(scenario="no_rocks")
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5560",
            config=MiningConfig(templates_dir=TEMPLATES_DIR, lobby_timeout_sec=10.0),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf._capture_bgr = lambda check_crash=True: next(frames, make_frame(with_phone=True))
        wf._ensure_hammer_equipped = lambda *a, **kw: True

        ok = wf._wait_lobby_ready_after_relaunch(timeout_sec=10.0, max_frozen_restarts=0)
        self.assertTrue(ok)
        self.assertTrue(wf._wheel_spun_done)
        self.assertTrue(any(k == "KEYCODE_BACK" for k in adb.keys), "Phải gửi KEYCODE_BACK đóng vòng quay sau khi bấm OK!")

    def test_backyard_stairs_detour_strafes_west_and_pet_preserves_locked_rock(self):
        """Ở sân sau Trường học gặp đá bên kia cầu thang -> lách về phía TÂY (sân thoáng), không đâm vào tường trường; và không xóa nhầm đá thật đã khóa khi Pet chạy ngang!"""
        class _DetourADB(FakeMiningADB):
            def touch_down(self, serial, x, y):
                pass

            def touch_move(self, serial, x, y):
                pass

            def touch_up(self, serial, x, y):
                pass

        wf = MiningWorkflow(
            adb=_DetourADB(scenario="no_rocks"),
            serial="emulator-5560",
            config=MiningConfig(nav_mode="robot", templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf._last_gps = (-80, 20)
        wf._cam_heading_rad = -math.pi / 2.0  # Nhìn thẳng hướng Bắc (tường/cầu thang bên PHẢI, sân thoáng bên TRÁI!)

        # Kiểm tra bảo vệ đá đã khóa khi Pet chạy ngang (conf giảm nhẹ xuống 0.58 dưới biển tên Pet nhưng trùng vị trí đá đã khóa)
        frame = np.full((540, 960, 3), (125, 138, 115), dtype=np.uint8)
        cv2.rectangle(frame, (410, 185), (510, 203), (42, 44, 46), -1)
        for rx in range(418, 502, 7):
            cv2.rectangle(frame, (rx, 190), (rx + 4, 199), (45, 238, 65), -1)
        rock_under_pet = vision.MatchResult(x=460, y=280, w=82, h=76, score=0.58, label="yolo_rock_hit")
        # Không có preserve_near_pt -> bị lọc
        self.assertEqual(len(wf._filter_mineable_rocks([rock_under_pet], 960, 540, frame=frame)), 0)
        # Đã khóa đá thật ở gần (465, 285) -> GIỮ LẠI không giết oan khi Pet lướt qua!
        kept_locked = wf._filter_mineable_rocks([rock_under_pet], 960, 540, frame=frame, preserve_near_pt=(465, 285))
        self.assertEqual(len(kept_locked), 1)

        # Kiểm tra hướng lách cầu thang sân sau: nhìn Bắc -> lách TRÁI (dx < 0)
        moves = []
        wf._move_joystick = lambda dx, dy, duration_ms=550: moves.append((dx, dy, duration_ms))
        blank_fr = np.full((540, 960, 3), (80, 85, 95), dtype=np.uint8)
        wf._capture_bgr_fast = lambda: blank_fr
        far_rock = vision.MatchResult(x=480, y=240, w=48, h=42, score=0.86, label="yolo_rock_far")

        # Mô phỏng bám đá xa không tiến gần thêm > 1.25s -> kích hoạt lách cầu thang
        orig_find = vision.find_mining_rocks
        orig_mono = time.monotonic
        fake_t = [100.0]

        def step_mono():
            fake_t[0] += 0.45
            return fake_t[0]

        try:
            vision.find_mining_rocks = lambda fr, **kw: [far_rock]
            import workflows.mining_flow as mf_mod
            mf_mod.time.monotonic = step_mono
            wf._verify_and_face_rock_before_swing = lambda r, w, h: None
            wf._rotate_camera = lambda *a, **kw: None
            wf._state_approach_and_mine(far_rock)
        finally:
            vision.find_mining_rocks = orig_find
            import workflows.mining_flow as mf_mod
            mf_mod.time.monotonic = orig_mono

        # Phải có nhịp lùi (0, 85, 350) + lách rộng sang TRÁI (-85, -15, 850) + bước tới (0, -85, 750)
        self.assertIn((0, 85, 350), moves)
        self.assertIn((-85, -15, 850), moves, f"Nhìn hướng Bắc ở sân sau phải lách sang TRÁI (-85), nhận: {moves}")
        self.assertIn((0, -85, 750), moves)

    def test_universal_popup_dismissal_x_dimmed_and_fullscreen_esc(self):
        """Tự động tắt mọi popup khi hiện lên: (1) nút X chuẩn, (2) popup làm mờ Sảnh không có X -> ESC, (3) popup tĩnh toàn màn hình không click ngoài/X được -> ESC!"""
        tpl_phone = vision.load_template(os.path.join(TEMPLATES_DIR, "icon_phone.png"))
        tpl_x = vision.load_template(os.path.join(TEMPLATES_DIR, "btn_close_x.png"))
        if tpl_phone is None or tpl_x is None:
            self.skipTest("Thiếu template icon_phone hoặc btn_close_x")

        adb = FakeMiningADB(scenario="no_rocks")
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5560",
            config=MiningConfig(templates_dir=TEMPLATES_DIR, lobby_timeout_sec=15.0),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf.state = MiningState.SEARCH_ROCK

        # 1) Popup có nút X chuẩn (`btn_close_x`) khi đang SEARCH_ROCK -> tự bấm X đóng!
        fr_x = np.full((540, 960, 3), (60, 70, 80), dtype=np.uint8)
        xh, xw = tpl_x.shape[:2]
        fr_x[90 : 90 + xh, 760 : 760 + xw] = tpl_x
        self.assertTrue(wf._dismiss_unexpected_popup_if_any(fr_x))
        self.assertTrue(any(750 <= tx <= 830 and 80 <= ty <= 150 for tx, ty in adb.taps))

        # 2) Popup che mờ Sảnh (icon_phone dimmed, KHÔNG có nút X) khi đang SEARCH_ROCK -> gửi phím ESC/Back!
        adb.keys.clear()
        fr_dim = np.full((540, 960, 3), (30, 35, 40), dtype=np.uint8)
        ph, pw = tpl_phone.shape[:2]
        fr_dim[210 : 210 + ph, 895 : 895 + pw] = (tpl_phone.astype(np.float32) * 0.45).astype(np.uint8)
        self.assertTrue(wf._dismiss_unexpected_popup_if_any(fr_dim))
        self.assertIn("KEYCODE_BACK", adb.keys)

        # 3) Popup tĩnh toàn màn hình (không có icon_phone, không có nút X, chạm màn hình không tắt) trong _wait_lobby_ready_after_relaunch -> gửi ESC!
        adb.keys.clear()
        fr_full_popup = np.full((540, 960, 3), (95, 110, 140), dtype=np.uint8)
        cv2.rectangle(fr_full_popup, (180, 90), (780, 450), (235, 225, 200), -1)
        fr_clean_lobby = np.full((540, 960, 3), (65, 85, 75), dtype=np.uint8)
        fr_clean_lobby[210 : 210 + ph, 895 : 895 + pw] = tpl_phone

        esc_sent = [False]
        orig_back = wf._back

        def tracked_back():
            esc_sent[0] = True
            orig_back()

        wf._back = tracked_back
        wf._capture_bgr = lambda check_crash=True: fr_clean_lobby if esc_sent[0] else fr_full_popup
        wf._ensure_hammer_equipped = lambda *a, **kw: True

        import workflows.mining_flow as mf_mod
        orig_mono = mf_mod.time.monotonic
        fake_t = [500.0]

        def advance_t():
            fake_t[0] += 1.6
            return fake_t[0]

        try:
            mf_mod.time.monotonic = advance_t
            ok = wf._wait_lobby_ready_after_relaunch(timeout_sec=30.0, max_frozen_restarts=0)
        finally:
            mf_mod.time.monotonic = orig_mono

        self.assertTrue(ok)
        self.assertTrue(esc_sent[0], "Popup tĩnh toàn màn hình không click được phải gửi ESC/Back để đóng!")
        self.assertIn("KEYCODE_BACK", adb.keys)

    def test_network_unstable_single_ok_dialog_taps_ok_and_reenters_lobby(self):
        """Hộp thoại 'Mạng không ổn định ##4005' (1 nút OK xanh giữa thẻ trắng, nền tối mờ) -> bấm OK, KHÔNG nhầm hộp thoại Thoát game, và kích hoạt tải lại vào Sảnh!"""
        from workflows.mining_flow import _NetworkReloadNeeded

        # 1. Tạo hộp thoại 'Mạng không ổn định ##4005' chuẩn 960x540 (nền tối mờ + thẻ trắng giữa + đúng 1 nút OK xanh dương giữa)
        fr_net = np.full((540, 960, 3), (45, 42, 52), dtype=np.uint8)
        cv2.rectangle(fr_net, (205, 85), (755, 465), (255, 255, 255), -1)
        # Nút xanh dương OK duy nhất ở chính giữa dưới (BGR ~ 245, 195, 50 -> H~96)
        cv2.rectangle(fr_net, (390, 384), (566, 446), (245, 195, 50), -1)
        m_net = vision.find_single_ok_alert_dialog(fr_net)
        self.assertIsNotNone(m_net, "Phải nhận diện chính xác hộp thoại 1 nút OK 'Mạng không ổn định'!")
        self.assertAlmostEqual(m_net.x, 478, delta=12)
        self.assertAlmostEqual(m_net.y, 415, delta=12)

        # 2. Hộp thoại 'Thoát trò chơi?' (có nút cam ở trên + nút xanh ở dưới) TUYỆT ĐỐI không được khớp thành single_ok!
        fr_exit = np.full((540, 960, 3), (45, 42, 52), dtype=np.uint8)
        cv2.rectangle(fr_exit, (295, 165), (665, 365), (255, 255, 255), -1)
        cv2.rectangle(fr_exit, (345, 240), (615, 286), (30, 140, 245), -1)  # nút cam
        cv2.rectangle(fr_exit, (345, 294), (615, 340), (245, 190, 40), -1)  # nút xanh
        self.assertIsNotNone(vision.find_exit_game_dialog(fr_exit))
        self.assertIsNone(vision.find_single_ok_alert_dialog(fr_exit))

        # 3. Trong lúc đang đập đá (SEARCH_ROCK) gặp 'Mạng không ổn định' -> bấm OK và ném _NetworkReloadNeeded để run() chờ Sảnh & tele lại!
        adb = FakeMiningADB(scenario="no_rocks")
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5560",
            config=MiningConfig(templates_dir=TEMPLATES_DIR),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf.state = MiningState.SEARCH_ROCK
        with self.assertRaises(_NetworkReloadNeeded):
            wf._dismiss_unexpected_popup_if_any(fr_net)
        self.assertTrue(any(440 <= tx <= 520 and 385 <= ty <= 445 for tx, ty in adb.taps))

        # 4. Khi đang ở trong _wait_lobby_ready_after_relaunch -> bấm OK và trả về True (không ném exception) để chờ tiếp vào Sảnh!
        adb.taps.clear()
        wf._in_relaunch_wait = True
        self.assertTrue(wf._dismiss_unexpected_popup_if_any(fr_net))
        self.assertTrue(any(440 <= tx <= 520 and 385 <= ty <= 445 for tx, ty in adb.taps))

    def test_per_zone_switch_timeout_config_and_apply(self):
        """Kiểm chứng tinh chỉnh thời gian chuyển khu riêng cho Obby Race và Nhà Ma (Zombie Virus)."""
        from web_server import ControllerEngine

        # 1. Config mới đặt riêng cho từng khu -> tôn trọng chính xác từng khu kể cả trong chế độ robot!
        cfg_custom = MiningConfig(
            nav_mode="robot",
            zone_switch_sec=60.0,
            zone_switch_sec_obby=95.0,
            zone_switch_sec_zombie=22.0,
        )
        self.assertEqual(cfg_custom.get_effective_zone_switch_sec(ZONE_OBBY), 95.0)
        self.assertEqual(cfg_custom.get_effective_zone_switch_sec(ZONE_ZOMBIE), 22.0)

        # 2. Config cũ (chỉ đặt zone_switch_sec, 2 trường riêng = 0) -> giữ tương thích ngược hoàn toàn
        cfg_legacy_robot = MiningConfig(nav_mode="robot", zone_switch_sec=45.0)
        self.assertEqual(cfg_legacy_robot.get_effective_zone_switch_sec(ZONE_OBBY), 150.0)
        self.assertEqual(cfg_legacy_robot.get_effective_zone_switch_sec(ZONE_ZOMBIE), 60.0)

        cfg_legacy_fixed = MiningConfig(nav_mode="fixed", zone_switch_sec=40.0)
        self.assertEqual(cfg_legacy_fixed.get_effective_zone_switch_sec(ZONE_OBBY), 40.0)
        self.assertEqual(cfg_legacy_fixed.get_effective_zone_switch_sec(ZONE_ZOMBIE), 40.0)

        # 3. _apply_mining_dict nạp và kẹp ngưỡng an toàn [10..600] (hoặc 0 để về tự động)
        cfg_api = MiningConfig()
        ControllerEngine._apply_mining_dict(
            cfg_api,
            {"zone_switch_sec_obby": 85, "zone_switch_sec_zombie": 5, "zone_switch_sec": 85},
        )
        self.assertEqual(cfg_api.zone_switch_sec_obby, 85.0)
        self.assertEqual(cfg_api.zone_switch_sec_zombie, 10.0)
        self.assertEqual(cfg_api.get_effective_zone_switch_sec(ZONE_ZOMBIE), 10.0)

        ControllerEngine._apply_mining_dict(cfg_api, {"zone_switch_sec_zombie": 0})
        self.assertEqual(cfg_api.zone_switch_sec_zombie, 0.0)

    def test_miss_bubble_does_not_reset_between_swings_and_counts_spot_skip(self):
        """Đảm bảo khi bong bóng đập hụt che mất vật thể giả, bot vẫn tăng _spot_fake_skips để thoát khu không bị kẹt lặp."""
        class DisappearingFakePropADB(FakeMiningADB):
            def __init__(self):
                super().__init__(scenario="fake_rock")
                self.hits_seen = 0
                self.after_miss_captures = 0

            def touch_down(self, serial, x, y):
                pass

            def touch_move(self, serial, x, y):
                pass

            def touch_up(self, serial, x, y):
                pass

            def tap(self, serial, x, y):
                super().tap(serial, x, y)
                if abs(x - 763) < 60 and abs(y - 336) < 60:
                    self.hits_seen += 1

            def screencap_png(self, serial):
                if self.hits_seen == 0:
                    return _encode_png(_make_ground_frame(with_rock=True, with_miss=False))
                if self.after_miss_captures == 0:
                    self.after_miss_captures += 1
                    return _encode_png(_make_ground_frame(with_rock=True, with_miss=True))
                # Bong bóng đập hụt che mất hộp vật thể giả -> frame recheck không thấy đá
                return _encode_png(_make_ground_frame(with_rock=False, with_miss=False))

        orig_res = vision._resolve_mining_onnx_path
        vision._resolve_mining_onnx_path = lambda explicit_path=None: None
        try:
            adb = DisappearingFakePropADB()
            wf = MiningWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=MiningConfig(max_miss_retries=2, templates_dir=TEMPLATES_DIR),
                stop_event=threading.Event(),
            )
            wf._wait = lambda sec: wf._check_stop()
            rock = vision.MatchResult(x=480, y=360, w=88, h=80, score=0.85, label="yolo_rock_hit")
            wf._state_approach_and_mine(rock)
            self.assertGreaterEqual(
                wf._spot_fake_skips,
                1,
                "Khi vừa gặp bong bóng đập hụt rồi mất box vật thể giả, phải cộng _spot_fake_skips để tránh kẹt lặp!",
            )
        finally:
            vision._resolve_mining_onnx_path = orig_res


if __name__ == "__main__":
    unittest.main()
