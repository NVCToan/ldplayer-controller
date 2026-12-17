"""
Unit tests cho OpenCV Vision (vision.py), FSM 8 trạng thái (workflows/harvest_flow.py)
và ControllerEngine (web_server.py) dùng FakeADBClient + khung hình giả lập 960x540.
"""

from __future__ import annotations

import csv
import os
import tempfile
import threading
import time
import unittest
from typing import Dict, List, Tuple

import cv2
import numpy as np

import vision
from workflows.checkin_flow import (
    CheckinConfig,
    CheckinState,
    CheckinWorkflow,
)
from workflows.harvest_flow import (
    AccountProgress,
    AccountRecord,
    HarvestConfig,
    HarvestState,
    HarvestWorkflow,
    load_accounts_csv,
    load_failed_accounts_public,
)


def _encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def _make_icon(seed: int, size: Tuple[int, int] = (48, 36), bg: Tuple[int, int, int] = (40, 40, 40)) -> np.ndarray:
    """Tạo ảnh mẫu có họa tiết độc nhất để TM_CCOEFF_NORMED phân biệt 100% không nhận nhầm."""
    rng = np.random.default_rng(seed)
    w, h = size
    patch = np.full((h, w, 3), bg, dtype=np.uint8)
    for _ in range(8):
        x1, y1 = int(rng.integers(2, w - 6)), int(rng.integers(2, h - 6))
        x2, y2 = min(w - 2, x1 + int(rng.integers(4, 14))), min(h - 2, y1 + int(rng.integers(4, 12)))
        col = tuple(int(c) for c in rng.integers(60, 255, size=3))
        cv2.rectangle(patch, (x1, y1), (x2, y2), col, -1)
    cv2.rectangle(patch, (0, 0), (w - 1, h - 1), (255, 255, 255), 1)
    return patch


def _paste(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> Tuple[int, int]:
    h, w = patch.shape[:2]
    canvas[y : y + h, x : x + w] = patch
    return x + w // 2, y + h // 2


class FakeADBClient:
    """Giả lập màn hình game 960x540 đi qua đủ 8 trạng thái FSM."""

    def __init__(self, icons: Dict[str, np.ndarray], *, stuck_zing: bool = False) -> None:
        self.icons = icons
        self.stuck_zing = stuck_zing
        self.stage = "login_prompt"
        self.taps: List[Tuple[str, int, int]] = []
        self.inputs: List[Tuple[str, str]] = []
        self.keys: List[Tuple[str, str]] = []
        self.joysticks: List[Tuple[str, int, int, int, int, int]] = []
        self.ticks_left = 3
        self.pots_left = 3
        self.popup_clicks = 0
        self.walk_count = 0

    def _canvas(self, bg_val: int = 20) -> np.ndarray:
        return np.full((540, 960, 3), bg_val, dtype=np.uint8)

    def screencap_png(self, serial: str) -> bytes:
        c = self._canvas(20)
        if self.stage == "login_prompt":
            _paste(c, self.icons["btn_login_account"], 400, 360)
        elif self.stage == "login_methods":
            _paste(c, self.icons["btn_zing"], 420, 260)
        elif self.stage == "zing_form":
            _paste(c, self.icons["zing_user_field"], 320, 180)
            _paste(c, self.icons["zing_pass_field"], 320, 250)
            _paste(c, self.icons["btn_zing_submit"], 400, 330)
        elif self.stage == "popup":
            _paste(c, self.icons["btn_close_x"], 820, 70)
        elif self.stage == "lobby":
            _paste(c, self.icons["icon_phone"], 880, 240)
        elif self.stage == "phone_menu":
            _paste(c, self.icons["btn_go_home"], 620, 200)
            _paste(c, self.icons["btn_settings"], 720, 200)
        elif self.stage == "house_submenu":
            _paste(c, self.icons["btn_my_house"], 520, 240)
        elif self.stage == "yard":
            c = self._canvas(90)  # Sân sáng hơn để frame diff rõ khi vào nhà
            _paste(c, self.icons["icon_phone"], 880, 240)
        elif self.stage == "inside_house":
            c = self._canvas(190)  # Trong nhà sáng hẳn lên -> frame diff > 18
            _paste(c, self.icons["icon_phone"], 880, 240)
            for i in range(self.ticks_left):
                _paste(c, self.icons["tick_xanh"], 260 + i * 160, 240)
            if self.ticks_left == 0:
                for i in range(self.pots_left):
                    _paste(c, self.icons["icon_seed_pot"], 260 + i * 160, 300)
        elif self.stage == "seed_popup":
            c = self._canvas(170)
            _paste(c, self.icons["seed_purple_sunflower"], 460, 260)
        elif self.stage == "seed_confirm":
            c = self._canvas(170)
            _paste(c, self.icons["btn_plant_50"], 460, 380)
        elif self.stage == "settings":
            _paste(c, self.icons["btn_logout"], 400, 320)
        elif self.stage == "logout_confirm":
            _paste(c, self.icons["btn_logout_confirm"], 480, 300)
        return _encode_png(c)

    def tap(self, serial: str, x: int, y: int) -> None:
        self.taps.append((serial, x, y))
        if self.stage == "login_prompt":
            self.stage = "login_methods"
        elif self.stage == "login_methods":
            self.stage = "zing_form"
        elif self.stage == "zing_form" and y >= 310:
            if not self.stuck_zing:
                self.stage = "popup"
        elif self.stage == "popup":
            self.popup_clicks += 1
            self.stage = "lobby"
        elif self.stage == "lobby":
            self.stage = "phone_menu"
        elif self.stage == "phone_menu":
            if x < 680:
                self.stage = "house_submenu"
            else:
                self.stage = "settings"
        elif self.stage == "house_submenu":
            self.stage = "yard"
        elif self.stage == "inside_house":
            if x > 840:
                self.stage = "phone_menu"
            elif self.ticks_left > 0:
                self.ticks_left -= 1
            elif self.pots_left > 0:
                self.stage = "seed_popup"
        elif self.stage == "seed_popup":
            self.stage = "seed_confirm"
        elif self.stage == "seed_confirm":
            self.pots_left -= 1
            self.stage = "inside_house"
        elif self.stage == "settings":
            self.stage = "logout_confirm"
        elif self.stage == "logout_confirm":
            self.stage = "login_prompt"

    def clear_text_field(self, serial: str, max_chars: int = 32) -> None:
        pass

    def input_text(self, serial: str, text: str) -> None:
        self.inputs.append((serial, text))

    def keyevent(self, serial: str, keycode: str) -> None:
        self.keys.append((serial, keycode))

    def hold_joystick(
        self, serial: str, center_x: int, center_y: int, dx: int, dy: int, duration_ms: int = 2500
    ) -> None:
        self.joysticks.append((serial, center_x, center_y, dx, dy, duration_ms))
        self.walk_count += 1
        if self.stage == "yard":
            self.stage = "inside_house"


class TestVisionModule(unittest.TestCase):
    def test_template_matching_nms_and_crop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            canvas = np.full((540, 960, 3), 25, dtype=np.uint8)
            icon = _make_icon(seed=101, size=(40, 40))
            centers = [_paste(canvas, icon, 180, 220), _paste(canvas, icon, 440, 220), _paste(canvas, icon, 700, 220)]
            png = _encode_png(canvas)

            tpl_path = os.path.join(tmp, "tick_xanh.png")
            w, h = vision.crop_and_save_template(png, 180, 220, 220, 260, tpl_path)
            self.assertEqual((w, h), (40, 40))

            decoded = vision.decode_png(png)
            matches = vision.find_all_templates(decoded, tpl_path, threshold=0.90)
            self.assertEqual(len(matches), 3)
            for m, (cx, cy) in zip(matches, centers):
                self.assertAlmostEqual(m.x, cx, delta=2)
                self.assertAlmostEqual(m.y, cy, delta=2)

            status = vision.list_template_status(tmp)
            self.assertEqual(len(status), len(vision.ALL_TEMPLATES))
            self.assertEqual(len(vision.list_template_status(tmp, group="harvest")), len(vision.REQUIRED_TEMPLATES))
            self.assertEqual(len(vision.list_template_status(tmp, group="checkin")), len(vision.CHECKIN_TEMPLATES))
            tick_item = next(x for x in status if x["key"] == "tick_xanh")
            self.assertTrue(tick_item["exists"])

    def test_find_glowing_pass_tiles(self) -> None:
        frame = np.full((540, 960, 3), 55, dtype=np.uint8)
        # Vẽ 2 ô phát sáng hào quang trắng-lơ ở mép trên hàng dưới (y = 330..365, rộng ~120px)
        cv2.rectangle(frame, (180, 330), (300, 362), (255, 250, 240), -1)
        cv2.rectangle(frame, (520, 330), (645, 362), (255, 252, 245), -1)
        # Vẽ 1 ô xám bị khóa (V thấp ~130) và 1 ô màu xanh đậm đã nhận (S cao) -> KHÔNG được bắt
        cv2.rectangle(frame, (350, 330), (470, 362), (130, 130, 130), -1)
        cv2.rectangle(frame, (700, 330), (820, 362), (220, 80, 30), -1)

        found = vision.find_glowing_pass_tiles(frame)
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(found[0].x, 240, delta=6)
        self.assertAlmostEqual(found[1].x, 582, delta=6)
        self.assertEqual(found[0].y, int(540 * 0.80))

    def test_find_today_gift_free_buttons_and_saturation_filter(self) -> None:
        frame = np.full((540, 960, 3), 240, dtype=np.uint8)
        # Nút Free xanh dương sáng (BGR ~ (245, 195, 45) -> H~99, S~208, V~245) dài 152x47 ở cột phải
        cv2.rectangle(frame, (656, 95), (808, 142), (245, 195, 45), -1)
        # Nút VIP bị khóa màu xám (BGR = 195,195,195 -> S=0) -> KHÔNG được bắt
        cv2.rectangle(frame, (656, 165), (808, 212), (195, 195, 195), -1)
        # Nút VIP tím sáng (BGR = 240, 120, 180 -> H~135) kèm chữ trắng -> KHÔNG phải nút Free xanh dương, PHẢI là nút VIP tím!
        cv2.rectangle(frame, (656, 235), (808, 282), (240, 120, 180), -1)
        cv2.putText(frame, "+ Nhan", (685, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3)
        # Nút xanh dương XEM QUẢNG CÁO ('🎬 Nhận' có bảng quay phim cam-đỏ bên trái) -> TUYỆT ĐỐI KHÔNG được bắt!
        cv2.rectangle(frame, (656, 305), (808, 352), (245, 195, 45), -1)
        cv2.rectangle(frame, (680, 315), (706, 341), (30, 80, 240), -1)  # Icon bảng quay phim cam-đỏ

        found = vision.find_today_gift_free_buttons(frame)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].x, 732, delta=4)
        self.assertAlmostEqual(found[0].y, 118, delta=4)

        ad_match = vision.MatchResult(x=732, y=328, w=152, h=47, score=0.92)
        self.assertTrue(vision.has_ad_clapperboard_icon(frame, ad_match))
        self.assertFalse(vision.has_ad_clapperboard_icon(frame, found[0]))

        vip_found = vision.find_today_gift_vip_buttons(frame)
        self.assertEqual(len(vip_found), 1)
        self.assertAlmostEqual(vip_found[0].x, 732, delta=4)
        self.assertAlmostEqual(vip_found[0].y, 258, delta=4)

        grey_match = vision.MatchResult(x=732, y=188, w=120, h=37, score=0.90)
        purple_match = vision.MatchResult(x=732, y=258, w=120, h=37, score=0.90)
        self.assertLess(vision.compute_patch_mean_saturation(frame, grey_match), 10.0)
        self.assertGreater(vision.compute_patch_mean_saturation(frame, purple_match), 100.0)

    def test_hsv_green_checkmarks_and_frame_diff(self) -> None:
        frame = np.full((540, 960, 3), 30, dtype=np.uint8)
        # Vẽ 3 vòng tròn xanh lá tươi (BGR ~ (40, 220, 50)) ở vùng giữa màn hình
        for cx in (280, 480, 680):
            cv2.circle(frame, (cx, 260), 18, (40, 220, 50), -1)
        found = vision.find_green_checkmarks_hsv(frame)
        self.assertEqual(len(found), 3)

        frame_bright = np.full((540, 960, 3), 200, dtype=np.uint8)
        self.assertEqual(vision.compute_frame_diff(frame, frame), 0.0)
        self.assertGreater(vision.compute_frame_diff(frame, frame_bright), 100.0)


class TestHarvestFSM(unittest.TestCase):
    def _build_templates(self, tpl_dir: str) -> Dict[str, np.ndarray]:
        icons: Dict[str, np.ndarray] = {}
        for idx, meta in enumerate(vision.REQUIRED_TEMPLATES, start=1):
            key = meta["key"]
            img = _make_icon(seed=1000 + idx)
            icons[key] = img
            ok, buf = cv2.imencode(".png", img)
            assert ok
            with open(os.path.join(tpl_dir, f"{key}.png"), "wb") as f:
                f.write(buf.tobytes())
        return icons

    def test_full_8_state_fsm_and_secret_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)
            results_csv = os.path.join(tmp, "results.csv")
            secret_pw = "SuperSecretPass_999!"

            adb = FakeADBClient(icons)
            logs: List[str] = []
            visited_states: List[str] = []

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                joystick_hold_ms=10,
                accounts_csv="",
                results_csv=results_csv,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
                log_cb=lambda msg, ser, lvl: logs.append(msg),
                progress_cb=lambda data: visited_states.append(data["state"]),
            )
            # Rút ngắn thời gian chờ nghỉ trong unit test bằng cách patch _wait nhỏ hơn
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.01))

            progress = wf.run([AccountRecord(index=1, username="tester_01", password=secret_pw)])

            self.assertEqual(wf.state, HarvestState.COMPLETED)
            self.assertEqual(len(progress), 1)
            self.assertEqual(progress[0].status, "Xong")
            self.assertEqual(progress[0].harvested, 3)
            self.assertEqual(progress[0].planted, 3)

            # Kiểm tra đã đi qua đủ 8 trạng thái FSM chính
            for required_state in (
                "LOGIN_PROMPT",
                "LOGIN_METHODS",
                "ZING_FORM",
                "WAIT_AND_CLEAR_POPUPS",
                "GO_HOME",
                "WALK_INTO_HOUSE",
                "HARVEST_AND_PLANT",
                "LOGOUT",
            ):
                self.assertIn(required_state, visited_states)

            # Tuyệt đối không lộ mật khẩu trong log hay results.csv
            for line in logs:
                self.assertNotIn(secret_pw, line)
            with open(results_csv, "r", encoding="utf-8-sig") as f:
                raw_csv = f.read()
                self.assertNotIn(secret_pw, raw_csv)
            with open(results_csv, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["username"], "tester_01")
                self.assertEqual(rows[0]["status"], "XONG")
                self.assertEqual(rows[0]["harvested"], "3")
                self.assertEqual(rows[0]["planted"], "3")

    def test_stuck_zing_or_captcha_stops_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)
            results_csv = os.path.join(tmp, "results.csv")
            adb = FakeADBClient(icons, stuck_zing=True)
            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                zing_submit_verify_sec=0.05,
                results_csv=results_csv,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.01))

            progress = wf.run([AccountRecord(index=1, username="bad_acc", password="wrong_password_123")])
            self.assertEqual(progress[0].status, "Cần xử lý thủ công")
            with open(results_csv, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(rows[0]["status"], "CAN_XU_LY_THU_CONG")
                self.assertNotIn("wrong_password_123", str(rows[0]))

    def test_instant_stop_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)
            adb = FakeADBClient(icons)
            stop_ev = threading.Event()
            cfg = HarvestConfig(
                poll_interval_sec=0.2,
                results_csv=os.path.join(tmp, "results.csv"),
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=stop_ev)
            t0 = time.monotonic()
            threading.Timer(0.05, stop_ev.set).start()
            wf.run([AccountRecord(index=1, username="acc_stop", password="pw")])
            elapsed = time.monotonic() - t0
            self.assertEqual(wf.state, HarvestState.STOPPED)
            self.assertLess(elapsed, 1.0)

    def test_parallel_multi_tab_csv_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)
            results_csv = os.path.join(tmp, "results.csv")

            def run_tab(serial: str, uname: str) -> None:
                adb = FakeADBClient(icons)
                cfg = HarvestConfig(poll_interval_sec=0.01, results_csv=results_csv, templates_dir=tpl_dir)
                wf = HarvestWorkflow(adb=adb, serial=serial, config=cfg, stop_event=threading.Event())
                orig_wait = wf._wait
                wf._wait = lambda sec: orig_wait(min(sec, 0.005))
                wf.run([AccountRecord(index=1, username=uname, password="secret")])

            t1 = threading.Thread(target=run_tab, args=("emulator-5554", "tab0_user"))
            t2 = threading.Thread(target=run_tab, args=("emulator-5556", "tab1_user"))
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)

            with open(results_csv, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["serial"] for r in rows}, {"emulator-5554", "emulator-5556"})
            self.assertEqual({r["username"] for r in rows}, {"tab0_user", "tab1_user"})

    def test_farm_tutorial_auto_bypass_then_harvest(self) -> None:
        """Acc dính Tutorial Nông trại (Hank + Bàn tay + Joystick vào ruộng) -> tự vượt xong về nhà thu hoạch & trồng 3 chậu bình thường!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)
            # Tạo mẫu bàn tay trắng đơn giản để masked matching hoạt động chuẩn
            hand_img = np.full((50, 50, 3), 25, dtype=np.uint8)
            cv2.circle(hand_img, (25, 25), 14, (255, 255, 255), -1)
            cv2.rectangle(hand_img, (28, 8), (40, 26), (255, 255, 255), -1)
            icons["tutorial_hand"] = hand_img
            ok, buf = cv2.imencode(".png", hand_img)
            assert ok
            with open(os.path.join(tpl_dir, "tutorial_hand.png"), "wb") as f:
                f.write(buf.tobytes())

            results_csv = os.path.join(tmp, "results.csv")
            adb = FakeADBClient(icons)
            adb.stage = "lobby"
            tut_step = [0]  # 0=chưa vào, 1=Hank1, 2=Hand Nhà ta, 3=Đè Joystick vào ruộng, 4=Hank2, 5=Thẻ BASIC nhận cà rốt (ESC thoát!), 6=Done (bấm thẳng btn_my_house!)
            tut_done = [False]
            esc_on_carrot = [False]
            direct_my_house_clicked = [False]
            visited_states: List[str] = []

            orig_screencap = adb.screencap_png
            orig_tap = adb.tap
            orig_key = adb.keyevent
            orig_hold = adb.hold_joystick

            def _tut_screencap(serial: str) -> bytes:
                if adb.stage == "yard" and not tut_done[0]:
                    if tut_step[0] == 0:
                        tut_step[0] = 1
                    c = np.full((540, 960, 3), 80, dtype=np.uint8)
                    if tut_step[0] == 1:
                        _paste(c, icons["npc_hank"], 56, 378)
                    elif tut_step[0] == 2:
                        _paste(c, icons["tutorial_hand"], 670, 75)
                    elif tut_step[0] == 3:
                        # Đứng ở vỉa hè chờ ĐÈ Joystick bước vào ruộng
                        c = np.full((540, 960, 3), 110, dtype=np.uint8)
                    elif tut_step[0] == 4:
                        _paste(c, icons["npc_hank"], 56, 378)
                    elif tut_step[0] == 5:
                        # Màn thẻ BASIC nhận cà rốt (nền be H~21, S~40, V~200 -> BGR ~(168, 188, 200))
                        c = np.full((540, 960, 3), (168, 188, 200), dtype=np.uint8)
                    elif tut_step[0] >= 6:
                        # Đã xong Tutorial -> hiện icon_phone + nút btn_my_house sẵn trên HUD góc trên phải!
                        c = np.full((540, 960, 3), 125, dtype=np.uint8)
                        _paste(c, icons["icon_phone"], 880, 240)
                        _paste(c, icons["btn_my_house"], 656, 59)
                    return _encode_png(c)
                return orig_screencap(serial)

            def _tut_tap(serial: str, x: int, y: int) -> None:
                if adb.stage == "yard" and not tut_done[0]:
                    adb.taps.append((serial, x, y))
                    if tut_step[0] == 1:
                        tut_step[0] = 2
                        return
                    if tut_step[0] == 2 and x > 600 and y < 160:
                        tut_step[0] = 3
                        return
                    if tut_step[0] == 4:
                        tut_step[0] = 5
                        return
                    if tut_step[0] >= 6 and 630 <= x <= 720 and y < 120:
                        # Bot bấm THẲNG nút 'Nhà ta' trên HUD (KHÔNG cần mở Điện thoại lại!)
                        direct_my_house_clicked[0] = True
                        tut_done[0] = True
                        return
                orig_tap(serial, x, y)

            def _tut_key(serial: str, keycode: str) -> None:
                if adb.stage == "yard" and not tut_done[0] and tut_step[0] == 5 and keycode == "KEYCODE_BACK":
                    esc_on_carrot[0] = True
                    tut_step[0] = 6  # ESC thoát màn nhận cà rốt!
                    return
                orig_key(serial, keycode)

            def _tut_hold(serial: str, center_x: int, center_y: int, dx: int, dy: int, duration_ms: int = 2500) -> None:
                if adb.stage == "yard" and not tut_done[0] and tut_step[0] == 3:
                    tut_step[0] = 4  # Đã bước vào ruộng -> Hank hiện lên!
                    return
                orig_hold(serial, center_x, center_y, dx, dy, duration_ms)

            adb.screencap_png = _tut_screencap
            adb.tap = _tut_tap
            adb.keyevent = _tut_key
            adb.hold_joystick = _tut_hold

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                joystick_hold_ms=10,
                farm_tutorial_settle_sec=0.05,
                go_home_timeout_sec=0.15,
                results_csv=results_csv,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
                progress_cb=lambda data: visited_states.append(data["state"]),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            progress = wf.run([AccountRecord(index=1, username="tut_acc", password="pw")])
            self.assertEqual(progress[0].status, "Xong")
            self.assertEqual(progress[0].harvested, 3)
            self.assertEqual(progress[0].planted, 3)
            self.assertIn("FARM_TUTORIAL", visited_states)
            self.assertTrue(esc_on_carrot[0])             # Đã gửi ESC thoát màn nhận cà rốt!
            self.assertTrue(direct_my_house_clicked[0])   # Đã bấm THẲNG nút 'Nhà ta' không cần mở Điện thoại!
            self.assertTrue(tut_done[0])

    def test_combo_checkin_then_harvest_full_pipeline(self) -> None:
        """Bật run_checkin_before_harvest=True -> chạy nối tiếp Login -> Điểm danh -> Vào nhà Thu hoạch & Trồng 3 chậu -> Đăng xuất!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons: Dict[str, np.ndarray] = {}
            for idx, meta in enumerate(vision.ALL_TEMPLATES, start=1):
                key = meta["key"]
                img = _make_icon(seed=3000 + idx)
                icons[key] = img
                ok, buf = cv2.imencode(".png", img)
                assert ok
                with open(os.path.join(tpl_dir, f"{key}.png"), "wb") as f:
                    f.write(buf.tobytes())

            results_csv = os.path.join(tmp, "results.csv")
            adb = FakeADBClient(icons)
            visited_states: List[str] = []

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                joystick_hold_ms=10,
                run_checkin_before_harvest=True,
                results_csv=results_csv,
                templates_dir=tpl_dir,
            )
            c_cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.05,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
                progress_cb=lambda data: visited_states.append(data["state"]),
                checkin_config=c_cfg,
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            progress = wf.run([AccountRecord(index=1, username="combo_acc", password="pw")])
            self.assertEqual(progress[0].status, "Xong")
            self.assertEqual(progress[0].harvested, 3)
            self.assertEqual(progress[0].planted, 3)
            self.assertIn("CHECKIN", visited_states)
            self.assertLess(visited_states.index("CHECKIN"), visited_states.index("GO_HOME"))
            self.assertLess(visited_states.index("GO_HOME"), visited_states.index("HARVEST_AND_PLANT"))
            self.assertLess(visited_states.index("HARVEST_AND_PLANT"), visited_states.index("LOGOUT"))
            self.assertIn("ĐD(", progress[0].note)

    def test_already_logged_in_on_popup_works_in_combo_and_standalone(self) -> None:
        """Khi game đã đăng nhập sẵn (đang có popup nút X che icon Điện thoại, KHÔNG có nút Đăng nhập) -> cả Combo lẫn Thu hoạch lẻ đều chạy trơn tru, không báo lỗi thiếu nút đăng nhập!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons: Dict[str, np.ndarray] = {}
            for idx, meta in enumerate(vision.ALL_TEMPLATES, start=1):
                key = meta["key"]
                img = _make_icon(seed=3500 + idx)
                icons[key] = img
                ok, buf = cv2.imencode(".png", img)
                assert ok
                with open(os.path.join(tpl_dir, f"{key}.png"), "wb") as f:
                    f.write(buf.tobytes())

            for combo_mode in (True, False):
                results_csv = os.path.join(tmp, f"results_{combo_mode}.csv")
                adb = FakeADBClient(icons)
                adb.stage = "popup"  # Đã đăng nhập sẵn, chỉ hiện popup nút X (không có btn_login_account, không có icon_phone!)

                cfg = HarvestConfig(
                    poll_interval_sec=0.01,
                    login_prompt_timeout_sec=0.08,
                    joystick_hold_ms=10,
                    run_checkin_before_harvest=combo_mode,
                    results_csv=results_csv,
                    templates_dir=tpl_dir,
                )
                c_cfg = CheckinConfig(
                    poll_interval_sec=0.01,
                    lobby_settle_sec=0.05,
                    enable_wheel=False,
                    enable_mail=False,
                    enable_daily_quests=False,
                    enable_today_gift=False,
                    enable_play_pass=False,
                    enable_shop=False,
                    templates_dir=tpl_dir,
                )
                wf = HarvestWorkflow(
                    adb=adb,
                    serial="emulator-5554",
                    config=cfg,
                    stop_event=threading.Event(),
                    checkin_config=c_cfg,
                )
                orig_wait = wf._wait
                wf._wait = lambda sec: orig_wait(min(sec, 0.005))

                progress = wf.run([AccountRecord(index=1, username="already_in_acc", password="pw")])
                self.assertEqual(progress[0].status, "Xong", f"combo={combo_mode} note={progress[0].note}")
                self.assertEqual(progress[0].harvested, 3)
                self.assertEqual(progress[0].planted, 3)

    def test_hidden_tick_revealed_after_planting_first_pot(self) -> None:
        """Lúc đầu 1 Tick xanh bị khuất (chỉ thấy 2 Tick) -> sau khi trồng chậu #1 mới lộ Tick #3 -> vẫn thu hoạch & trồng đủ 3/3!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)
            results_csv = os.path.join(tmp, "results.csv")

            adb = FakeADBClient(icons)
            adb.stage = "inside_house"
            # Trạng thái 3 chậu: chậu 0, 1 có tick hiển thị; chậu 2 bị khuất (hidden_tick=True) tới khi trồng xong chậu đầu tiên!
            visible_ticks = [2]
            hidden_tick_revealed = [False]
            empty_pots = [0]
            planted_cnt = [0]
            orig_sc = adb.screencap_png
            orig_tp = adb.tap

            def _sc(serial: str) -> bytes:
                if adb.stage == "inside_house":
                    c = np.full((540, 960, 3), 190, dtype=np.uint8)
                    _paste(c, icons["icon_phone"], 880, 240)
                    for i in range(visible_ticks[0]):
                        _paste(c, icons["tick_xanh"], 260 + i * 160, 240)
                    for i in range(empty_pots[0]):
                        _paste(c, icons["icon_seed_pot"], 260 + i * 160, 320)
                    return _encode_png(c)
                return orig_sc(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "inside_house":
                    adb.taps.append((serial, x, y))
                    if x > 840:
                        adb.stage = "phone_menu"
                    elif visible_ticks[0] > 0 and y < 290:
                        visible_ticks[0] -= 1
                        empty_pots[0] += 1
                    elif empty_pots[0] > 0:
                        adb.stage = "seed_popup"
                    return
                if adb.stage == "seed_confirm":
                    adb.taps.append((serial, x, y))
                    empty_pots[0] -= 1
                    planted_cnt[0] += 1
                    # Sau khi trồng chậu đầu tiên -> camera dịch chuyển làm lộ ra Tick xanh #3 vốn bị khuất!
                    if planted_cnt[0] == 1 and not hidden_tick_revealed[0]:
                        hidden_tick_revealed[0] = True
                        visible_ticks[0] += 1
                    adb.stage = "inside_house"
                    return
                orig_tp(serial, x, y)

            adb.screencap_png = _sc
            adb.tap = _tp

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                harvest_delay_sec=0.01,
                plant_delay_sec=0.01,
                results_csv=results_csv,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            prog = AccountProgress(index=1, username="hidden_tick_acc")
            h_cnt, p_cnt, note = wf._state_harvest_and_plant(prog)
            self.assertEqual(h_cnt, 3)  # Thu hoạch đủ cả Tick #3 vừa mới lộ sau khi trồng chậu #1!
            self.assertEqual(p_cnt, 3)  # Và trồng đủ cả 3/3 chậu!

    def test_pot_overlapped_by_jump_button_nudges_before_tapping(self) -> None:
        """Chậu trống bị nút Nhảy ~(843, 426) đè lên -> bot KHÔNG bấm nhầm vào nút Nhảy mà nhích vài bước cho tách ra rồi trồng thành công!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)

            stage = ["pot_under_jump"]
            jump_taps = [0]
            nudges = [0]

            class _JumpOverlapADB:
                def screencap_png(self, serial: str) -> bytes:
                    c = np.full((540, 960, 3), 45, dtype=np.uint8)
                    if stage[0] == "pot_under_jump":
                        # Đặt icon_seed_pot trùng đúng tâm nút Nhảy (843, 426)
                        _paste(c, icons["icon_seed_pot"], 823, 406)
                    elif stage[0] == "pot_clear":
                        # Sau khi nhích vài bước sang phải/xuống -> icon chậu dịch lên-trái khỏi nút Nhảy!
                        _paste(c, icons["icon_seed_pot"], 620, 310)
                    elif stage[0] == "seed_modal":
                        _paste(c, icons["seed_purple_sunflower"], 220, 300)
                    elif stage[0] == "plant_confirm":
                        _paste(c, icons["btn_plant_50"], 460, 360)
                    return _encode_png(c)

                def tap(self, serial: str, x: int, y: int) -> None:
                    if stage[0] == "pot_under_jump":
                        jump_taps[0] += 1  # Không được phép bấm vào đây khi đang bị nút Nhảy đè!
                    elif stage[0] == "pot_clear" and 590 <= x <= 690:
                        stage[0] = "seed_modal"
                    elif stage[0] == "seed_modal":
                        stage[0] = "plant_confirm"
                    elif stage[0] == "plant_confirm":
                        stage[0] = "done"

                def touch_down(self, serial: str, x: int, y: int) -> None:
                    pass

                def touch_move(self, serial: str, x: int, y: int) -> None:
                    if stage[0] == "pot_under_jump":
                        nudges[0] += 1
                        stage[0] = "pot_clear"

                def touch_up(self, serial: str, x: int, y: int) -> None:
                    pass

                def keyevent(self, serial: str, keycode: str) -> None:
                    pass

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                harvest_delay_sec=0.01,
                plant_delay_sec=0.01,
                max_pots=1,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=_JumpOverlapADB(),
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            prog = AccountProgress(index=1, username="jump_overlap_acc")
            h_cnt, p_cnt, note = wf._state_harvest_and_plant(prog)
            self.assertEqual(jump_taps[0], 0)   # Tuyệt đối không bấm nhầm vào nút Nhảy!
            self.assertGreaterEqual(nudges[0], 1)  # Có nhích Joystick né nút Nhảy!
            self.assertEqual(p_cnt, 1)          # Trồng thành công chậu sau khi tách khỏi nút Nhảy!

    def test_go_home_directly_taps_my_house_when_already_in_farm_yard(self) -> None:
        """Khi nhân vật đang ở sẵn Vườn nhà / Nông trại (HUD đã có nút 'Nhà ta' btn_my_house, trong Điện thoại KHÔNG có nút 'Vào nhà') -> bấm thẳng 'Nhà ta', KHÔNG báo lỗi thiếu btn_go_home!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)

            adb = FakeADBClient(icons)
            adb.stage = "farm_yard"
            phone_opened_in_farm = [0]
            my_house_taps = [0]
            orig_sc = adb.screencap_png
            orig_tp = adb.tap

            def _sc(serial: str) -> bytes:
                if adb.stage == "farm_yard":
                    # Đang đứng ở Nông trại: có icon Điện thoại + nút 'Nhà ta' trên HUD (nền sáng khác với home_yard)
                    c = np.full((540, 960, 3), 145, dtype=np.uint8)
                    _paste(c, icons["icon_phone"], 880, 260)
                    _paste(c, icons["btn_my_house"], 875, 110)
                    return _encode_png(c)
                if adb.stage == "farm_phone_no_go_home":
                    # Điện thoại mở khi ở Nông trại -> TUYỆT ĐỐI không có nút 'Vào nhà'!
                    c = np.full((540, 960, 3), 65, dtype=np.uint8)
                    _paste(c, icons["btn_settings"], 720, 320)
                    return _encode_png(c)
                return orig_sc(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "farm_yard":
                    adb.taps.append((serial, x, y))
                    if 850 <= x <= 940 and 90 <= y <= 170:
                        my_house_taps[0] += 1
                        adb.stage = "yard"  # Dịch chuyển về trước cửa nhà!
                        return
                    if x > 840 and y > 220:
                        phone_opened_in_farm[0] += 1
                        adb.stage = "farm_phone_no_go_home"
                        return
                orig_tp(serial, x, y)

            adb.screencap_png = _sc
            adb.tap = _tp

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                joystick_hold_ms=10,
                harvest_delay_sec=0.01,
                plant_delay_sec=0.01,
                results_csv=os.path.join(tmp, "results.csv"),
                failed_accounts_csv=os.path.join(tmp, "failed.csv"),
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            progs = wf.run([AccountRecord(index=1, username="farm_yard_acc", password="p1")])
            self.assertEqual(progs[0].status, "Xong")
            self.assertEqual(phone_opened_in_farm[0], 0)  # Không cần mở Điện thoại vô ích!
            self.assertEqual(my_house_taps[0], 1)         # Bấm thẳng nút 'Nhà ta' trên HUD!
            self.assertEqual(progs[0].harvested, 3)
            self.assertEqual(progs[0].planted, 3)

    def test_tick_under_joystick_outer_ring_nudges_and_harvests(self) -> None:
        """Bong bóng Tick xanh rơi vào vòng ngoài cụm nút Di chuyển (Joystick r <= 98px) -> KHÔNG bấm vào Joystick mà nhích vài bước cho tách ra rồi thu hoạch thành công!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)
            stage = ["tick_under_joy"]
            joy_taps = [0]
            nudges = [0]

            class _JoyOverlapADB:
                def screencap_png(self, serial: str) -> bytes:
                    c = np.full((540, 960, 3), 185, dtype=np.uint8)
                    _paste(c, icons["icon_phone"], 880, 240)
                    if stage[0] == "tick_under_joy":
                        # Đặt Tick ở (225, 420) — cách tâm Joystick (150, 405) ~76px (vùng vòng ngoài mũi tên di chuyển!)
                        _paste(c, icons["tick_xanh"], 205, 400)
                    elif stage[0] == "tick_clear":
                        _paste(c, icons["tick_xanh"], 480, 260)
                    return _encode_png(c)

                def tap(self, serial: str, x: int, y: int) -> None:
                    if stage[0] == "tick_under_joy":
                        joy_taps[0] += 1  # Tuyệt đối không được bấm khi còn nằm trong vòng Joystick!
                    elif stage[0] == "tick_clear" and 450 <= x <= 550:
                        stage[0] = "done"

                def touch_down(self, serial: str, x: int, y: int) -> None:
                    pass

                def touch_move(self, serial: str, x: int, y: int) -> None:
                    if stage[0] == "tick_under_joy":
                        nudges[0] += 1
                        stage[0] = "tick_clear"

                def touch_up(self, serial: str, x: int, y: int) -> None:
                    pass

                def keyevent(self, serial: str, keycode: str) -> None:
                    pass

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                harvest_delay_sec=0.01,
                plant_delay_sec=0.01,
                max_pots=1,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=_JoyOverlapADB(),
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            prog = AccountProgress(index=1, username="joy_overlap_acc")
            h_cnt, p_cnt, note = wf._state_harvest_and_plant(prog)
            self.assertEqual(joy_taps[0], 0)
            self.assertGreaterEqual(nudges[0], 1)
            self.assertEqual(h_cnt, 1)

    def test_failed_account_logged_and_continues_to_remaining_accounts(self) -> None:
        """Khi acc #1 bị lỗi & không thể đăng xuất -> xóa data game (pm clear) tải về Login, ghi failed_accounts.csv và TIẾP TỤC chạy acc #2/#3!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons = self._build_templates(tpl_dir)

            # Giả lập acc #1 kẹt màn hình xám (không đăng xuất được) -> sau khi bị clear_app_data & launch_app
            # thì hiện lại màn hình Login sạch (btn_login_account) để sang acc #2/#3!
            ops = {"stop": 0, "clear": 0, "launch": 0}
            wiped = [False]

            class _StuckThenWipeADB:
                def screencap_png(self, serial: str) -> bytes:
                    c = np.full((540, 960, 3), 180, dtype=np.uint8)
                    if wiped[0]:
                        _paste(c, icons["btn_login_account"], 480, 360)
                    return _encode_png(c)

                def tap(self, serial: str, x: int, y: int) -> None:
                    pass

                def keyevent(self, serial: str, keycode: str) -> None:
                    pass

                def force_stop_app(self, serial: str, pkg: str) -> None:
                    ops["stop"] += 1

                def clear_app_data(self, serial: str, pkg: str) -> None:
                    ops["clear"] += 1
                    wiped[0] = True

                def launch_app(self, serial: str, pkg: str) -> None:
                    ops["launch"] += 1

            failed_csv = os.path.join(tmp, "failed.csv")
            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                login_prompt_timeout_sec=0.05,
                popup_timeout_sec=0.05,
                logout_timeout_sec=0.05,
                max_crash_restarts=0,
                results_csv=os.path.join(tmp, "results.csv"),
                failed_accounts_csv=failed_csv,
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=_StuckThenWipeADB(),
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))
            # Bỏ qua chờ dài trong _wait_for_template để test chạy dưới 1 giây
            wf._wait_for_template = lambda key, timeout_sec, threshold=None: None

            accs = [
                AccountRecord(index=1, username="stuck_acc_1", password="p1"),
                AccountRecord(index=2, username="next_acc_2", password="p2"),
                AccountRecord(index=3, username="next_acc_3", password="p3"),
            ]
            progs = wf.run(accs)
            self.assertEqual(progs[0].status, "Lỗi")
            # Đã tự động xóa data game (pm clear) & mở lại về màn Login + bật cờ vượt cắt cảnh!
            self.assertGreaterEqual(ops["stop"], 1)
            self.assertGreaterEqual(ops["clear"], 1)
            self.assertGreaterEqual(ops["launch"], 1)
            self.assertTrue(wf._intro_expected)
            # KHÔNG dừng chương trình: acc #2 và #3 vẫn được chạy tiếp!
            self.assertNotEqual(progs[1].status, "Chờ")
            self.assertNotEqual(progs[2].status, "Chờ")
            # Acc lỗi phải được ghi đầy đủ vào failed_accounts.csv để chạy lại sau
            failed_rows = load_failed_accounts_public(failed_csv)
            failed_users = [r["username"] for r in failed_rows]
            self.assertIn("stuck_acc_1", failed_users)


class FakeCheckinADBClient:
    """Giả lập đầy đủ luồng Điểm danh 960x540 (Điều khoản -> Quay 1 lần -> Thư -> NV VIP/3KC -> Quà -> Vé mùa -> Shop, không đăng xuất)."""

    def __init__(self, icons: Dict[str, np.ndarray]) -> None:
        self.icons = icons
        self.stage = "agree_terms"
        self.taps: List[Tuple[str, int, int]] = []
        self.keys: List[Tuple[str, str]] = []
        self.swipes: List[Tuple[str, int, int, int, int, int]] = []
        self.wheel_go_taps = 0
        self.mail_left = 1
        self.quest_instant_left = 2
        self.quest_claim_left = 2
        self.quest_diamond_left = 1
        self.gift_blue_left = 1
        self.gift_plus_left = 1
        self.pass_glow_left = 2
        self.shop_plus_left = 2  # Mô phỏng ô nhiều lượt (VD: 0/2)
        self.wheel_dim_frames = 2  # 2 frame đầu vòng quay mới phủ nền tối làm mờ điện thoại trước khi hiện GO!
        self.gift_claim_order: List[str] = []
        self._after_ok_stage = "lobby"

    def _canvas(self, bg_val: int = 35) -> np.ndarray:
        return np.full((540, 960, 3), bg_val, dtype=np.uint8)

    def screencap_png(self, serial: str) -> bytes:
        c = self._canvas(35)
        if self.stage == "agree_terms":
            _paste(c, self.icons["btn_agree_all"], 420, 400)
        elif self.stage == "wheel":
            # Vòng quay phủ lớp tối lên Sảnh làm mờ icon_phone (~55% độ sáng)
            dimmed_phone = (self.icons["icon_phone"].astype(np.float32) * 0.55).astype(np.uint8)
            _paste(c, dimmed_phone, 880, 260)
            if self.wheel_dim_frames > 0:
                self.wheel_dim_frames -= 1
            else:
                _paste(c, self.icons["btn_wheel_go"], 440, 250)
        elif self.stage == "popup_event":
            _paste(c, self.icons["btn_close_x"], 820, 60)
        elif self.stage == "lobby":
            _paste(c, self.icons["icon_phone"], 880, 260)
            _paste(c, self.icons["icon_daily_quest"], 30, 150)
            _paste(c, self.icons["icon_today_gift"], 740, 50)
            _paste(c, self.icons["icon_play_pass"], 650, 50)
            _paste(c, self.icons["icon_shop"], 860, 50)
        elif self.stage == "phone_menu":
            _paste(c, self.icons["icon_mail"], 680, 200)
            _paste(c, self.icons["btn_close_x"], 880, 60)
        elif self.stage == "mail_panel":
            _paste(c, self.icons["btn_close_x"], 840, 60)
            if self.mail_left > 0:
                _paste(c, self.icons["btn_mail_claim_all"], 720, 440)
        elif self.stage == "mail_open_box":
            c = self._canvas(15)
            _paste(c, self.icons["btn_mail_open_all"], 430, 430)
        elif self.stage == "reward_ok":
            # Giả lập bảng KẾT QUẢ nền trắng sáng (mean > 200) kèm nút OK — bắt buộc phải bấm OK mới thoát!
            c = self._canvas(230)
            _paste(c, self.icons["btn_ok_blue"], 440, 430)
        elif self.stage == "quest_panel":
            _paste(c, self.icons["btn_close_x"], 840, 50)
            for i in range(self.quest_instant_left):
                _paste(c, self.icons["btn_quest_instant"], 700, 190 + i * 70)
            if self.quest_instant_left == 0:
                for i in range(self.quest_claim_left):
                    _paste(c, self.icons["btn_claim_blue"], 700, 190 + i * 70)
            if self.quest_instant_left == 0 and self.quest_claim_left == 0 and self.quest_diamond_left > 0:
                _paste(c, self.icons["btn_quest_diamond"], 770, 95)
        elif self.stage == "gift_panel":
            c = self._canvas(220)
            _paste(c, self.icons["btn_close_x"], 840, 50)
            if self.gift_blue_left > 0:
                # Mốc 1: Nút xanh dương 'Nhận' Free (152x47)
                cv2.rectangle(c, (656, 95), (808, 142), (245, 195, 45), -1)
                # Mốc 2: Nút '+ Nhận' đang bị XÁM (chưa mở khóa — grayscale của btn_gift_claim_plus!)
                gray_btn = cv2.cvtColor(cv2.cvtColor(self.icons["btn_gift_claim_plus"], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                _paste(c, gray_btn, 700, 240)
            elif self.gift_plus_left > 0:
                # Sau khi nhận xong Free mốc 1 -> nút VIP mốc 2 mới sáng màu tím!
                _paste(c, self.icons["btn_gift_claim_plus"], 700, 240)
            # Ô giả quảng cáo (không khớp -> tuyệt đối không bị bấm)
            cv2.rectangle(c, (680, 360), (770, 400), (80, 180, 250), -1)
        elif self.stage == "play_pass":
            c = self._canvas(55)
            _paste(c, self.icons["btn_close_x"], 860, 40)
            if self.pass_glow_left >= 1:
                cv2.rectangle(c, (190, 330), (310, 362), (255, 250, 240), -1)
            if self.pass_glow_left >= 2:
                cv2.rectangle(c, (420, 330), (540, 362), (255, 252, 245), -1)
        elif self.stage == "shop_panel":
            _paste(c, self.icons["btn_close_x"], 860, 40)
            # Thẻ gói 3 Kim cương miễn phí ở cuối Cửa hàng (Sản phẩm tiền tệ)
            _paste(c, self.icons["shop_free_diamond_3"], 360, 260)
            if self.shop_plus_left > 0:
                btn_variant = self.icons["btn_shop_claim_plus"].copy()
                btn_variant[:4, :] = (255, 255, 255)
                _paste(c, btn_variant, 360, 315)
            # Nút '+ Nhận phần thưởng' của gói khác ở cột bên cạnh (tuyệt đối KHÔNG được bấm!)
            _paste(c, self.icons["btn_shop_claim_plus"], 560, 315)
        return _encode_png(c)

    def tap(self, serial: str, x: int, y: int) -> None:
        self.taps.append((serial, x, y))
        if self.stage == "agree_terms":
            self.stage = "wheel"
        elif self.stage == "wheel":
            self.wheel_go_taps += 1
            self._after_ok_stage = "wheel"
            self.stage = "reward_ok"
        elif self.stage == "reward_ok":
            self.stage = self._after_ok_stage
        elif self.stage == "popup_event":
            self.stage = "lobby"
        elif self.stage == "lobby":
            if x > 840 and y > 200:
                self.stage = "phone_menu"
            elif x < 120:
                self.stage = "quest_panel"
            elif 630 <= x <= 710 and y < 120:
                self.stage = "play_pass"
            elif 720 <= x <= 820 and y < 120:
                self.stage = "gift_panel"
            elif x > 820 and y < 120:
                self.stage = "shop_panel"
        elif self.stage == "phone_menu":
            if x > 820 and y < 120:
                self.stage = "lobby"
            else:
                self.stage = "mail_panel"
        elif self.stage == "mail_panel":
            if x > 800 and y < 120:
                self.stage = "lobby"
            elif self.mail_left > 0:
                self.mail_left -= 1
                self.stage = "mail_open_box"
        elif self.stage == "mail_open_box":
            self._after_ok_stage = "mail_panel"
            self.stage = "reward_ok"
        elif self.stage == "quest_panel":
            if x > 820 and y < 100:
                self.stage = "lobby"
            elif self.quest_instant_left > 0:
                self.quest_instant_left -= 1
            elif self.quest_claim_left > 0:
                self.quest_claim_left -= 1
                self._after_ok_stage = "quest_panel"
                self.stage = "reward_ok"
            elif self.quest_diamond_left > 0:
                self.quest_diamond_left -= 1
                self._after_ok_stage = "quest_panel"
                self.stage = "reward_ok"
        elif self.stage == "gift_panel":
            if x > 820 and y < 100:
                self.stage = "lobby"
            elif self.gift_blue_left > 0 and y < 160:
                self.gift_blue_left -= 1
                self.gift_claim_order.append("free")
                self._after_ok_stage = "gift_panel"
                self.stage = "reward_ok"
            elif self.gift_blue_left == 0 and self.gift_plus_left > 0 and y >= 200:
                self.gift_plus_left -= 1
                self.gift_claim_order.append("vip")
                self._after_ok_stage = "gift_panel"
                self.stage = "reward_ok"
        elif self.stage == "play_pass":
            if x > 820 and y < 100:
                self.stage = "lobby"
            elif self.pass_glow_left > 0:
                self.pass_glow_left -= 1
                self._after_ok_stage = "play_pass"
                self.stage = "reward_ok"
        elif self.stage == "shop_panel":
            if x > 820 and y < 100:
                self.stage = "lobby"
            elif self.shop_plus_left > 0:
                self.shop_plus_left -= 1
                self._after_ok_stage = "shop_panel"
                self.stage = "reward_ok"

    def keyevent(self, serial: str, keycode: str) -> None:
        self.keys.append((serial, keycode))
        if keycode == "KEYCODE_BACK":
            if self.stage == "wheel":
                self.stage = "popup_event"
            elif self.stage in ("mail_panel", "quest_panel", "gift_panel", "play_pass", "shop_panel", "phone_menu"):
                self.stage = "lobby"

    def swipe(self, serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.swipes.append((serial, x1, y1, x2, y2, duration_ms))


class TestCheckinFSM(unittest.TestCase):
    def _build_all_templates(self, tpl_dir: str) -> Dict[str, np.ndarray]:
        icons: Dict[str, np.ndarray] = {}
        for idx, meta in enumerate(vision.ALL_TEMPLATES, start=1):
            key = meta["key"]
            if key == "btn_claim_blue":
                # Nút 'Nhận' xanh dương thuần (KHÔNG có icon cam-đỏ xem quảng cáo)
                img = np.full((36, 48, 3), (235, 190, 45), dtype=np.uint8)
                cv2.rectangle(img, (8, 10), (40, 26), (255, 240, 210), -1)
                cv2.rectangle(img, (14, 14), (34, 22), (210, 150, 30), -1)
                cv2.rectangle(img, (0, 0), (47, 35), (255, 255, 255), 1)
            else:
                bg = (240, 120, 180) if key in ("btn_gift_claim_plus", "btn_shop_claim_plus") else (40, 40, 40)
                img = _make_icon(seed=2000 + idx, bg=bg)
            icons[key] = img
            ok, buf = cv2.imencode(".png", img)
            assert ok
            with open(os.path.join(tpl_dir, f"{key}.png"), "wb") as f:
                f.write(buf.tobytes())
        return icons

    def test_full_checkin_flow_stays_logged_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            visited: List[str] = []
            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.05,
                wheel_spin_wait_sec=1.0,
                quest_max_scrolls=1,
                gift_max_scrolls=1,
                pass_max_swipes=1,
                shop_max_scrolls=1,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(
                adb=adb,
                serial="emulator-5556",
                config=cfg,
                stop_event=threading.Event(),
                progress_cb=lambda data: visited.append(data["state"]),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])

            self.assertEqual(wf.state, CheckinState.COMPLETED)
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(adb.wheel_go_taps, 1)  # Chỉ quay vòng quay ĐÚNG 1 lần
            self.assertEqual(summary.wheel_spun, 1)
            self.assertEqual(summary.mail_claimed, 1)
            self.assertEqual(summary.quest_instant, 2)
            self.assertEqual(summary.quest_claimed, 2)
            self.assertEqual(summary.quest_diamond, 1)
            self.assertEqual(summary.gift_claimed, 2)  # Chỉ nhận nút xanh + tím, KHÔNG bấm ô QC hay nút xám
            self.assertEqual(adb.gift_claim_order, ["free", "vip"])  # Nhận Free mốc 1 TRƯỚC rồi mới nhận VIP!
            self.assertEqual(summary.pass_claimed, 2)  # Nhận đủ 2 ô lấp lánh hàng dưới Vé mùa
            self.assertEqual(summary.shop_claimed, 1)  # CHỈ nhận đúng 1 gói 3 Kim cương miễn phí ở cuối Cửa hàng!
            self.assertEqual(adb.stage, "lobby")       # KHÔNG đăng xuất — vẫn ở Sảnh sẵn nối A!
            for expected_state in (
                "ENSURE_IN_LOBBY",
                "CLAIM_MAIL",
                "DAILY_QUESTS",
                "TODAY_GIFT",
                "PLAY_PASS",
                "SHOP_FREE_REWARDS",
                "COMPLETED",
            ):
                self.assertIn(expected_state, visited)

    def test_checkin_instant_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            stop_ev = threading.Event()
            cfg = CheckinConfig(poll_interval_sec=0.2, templates_dir=tmp)
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=stop_ev)
            t0 = time.monotonic()
            threading.Timer(0.05, stop_ev.set).start()
            summary = wf.run([])
            self.assertEqual(wf.state, CheckinState.STOPPED)
            self.assertEqual(summary.status, "Đã dừng")
            self.assertLess(time.monotonic() - t0, 1.0)

    def test_no_esc_during_loading_after_crash_or_agree(self) -> None:
        """Sau khi game văng tự mở lại hoặc bấm Đồng ý điều khoản, tuyệt đối không bấm ESC lúc đang loading."""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.loading_frames = 8
            adb.crashed_once = True
            adb.launched_pkgs: List[str] = []
            adb.keys_during_loading: List[str] = []

            orig_screencap = adb.screencap_png
            orig_key = adb.keyevent

            def _fg_pkg(serial: str) -> str:
                if adb.crashed_once:
                    return "com.ldmnq.launcher3"
                return "com.vng.playtogether"

            def _launch(serial: str, pkg: str) -> None:
                adb.launched_pkgs.append(pkg)
                adb.crashed_once = False
                adb.stage = "loading_after_relaunch"

            def _screencap_wrap(serial: str) -> bytes:
                if adb.stage == "loading_after_relaunch":
                    # Khung hình loading có thanh tiến độ thay đổi liên tục
                    c = np.full((540, 960, 3), 25 + (adb.loading_frames * 15) % 80, dtype=np.uint8)
                    cv2.rectangle(c, (100, 460), (200 + (8 - adb.loading_frames) * 70, 490), (240, 200, 50), -1)
                    adb.loading_frames -= 1
                    if adb.loading_frames <= 0:
                        adb.stage = "lobby"
                    return _encode_png(c)
                return orig_screencap(serial)

            def _key_wrap(serial: str, keycode: str) -> None:
                if adb.stage == "loading_after_relaunch":
                    adb.keys_during_loading.append(keycode)
                orig_key(serial, keycode)

            adb.get_foreground_package = _fg_pkg
            adb.launch_app = _launch
            adb.screencap_png = _screencap_wrap
            adb.keyevent = _key_wrap

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.05,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(adb.launched_pkgs, ["com.vng.playtogether"])
            self.assertEqual(adb.keys_during_loading, [])  # 0 phím ESC/Back trong lúc loading!

    def test_delayed_wheel_after_clear_lobby_is_caught(self) -> None:
        """Khi vừa load xong Sảnh sáng rõ 1-2 frame rồi Vòng quay mới trồi lên -> vẫn bắt & quay đúng 1 lần!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            adb.wheel_dim_frames = 0
            # Giả lập: 2 frame đầu hiện Sảnh sáng rõ, đến frame 3 server mới đẩy Vòng quay lên!
            clear_frames_before_wheel = [2]
            orig_screencap = adb.screencap_png

            def _delayed_wheel_screencap(serial: str) -> bytes:
                if adb.stage == "lobby" and clear_frames_before_wheel[0] > 0:
                    clear_frames_before_wheel[0] -= 1
                    if clear_frames_before_wheel[0] == 0:
                        adb.stage = "wheel"
                return orig_screencap(serial)

            adb.screencap_png = _delayed_wheel_screencap

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.08,
                wheel_spin_wait_sec=1.0,
                enable_wheel=True,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(adb.wheel_go_taps, 1)
            self.assertEqual(summary.wheel_spun, 1)
            self.assertEqual(adb.stage, "lobby")

    def test_wheel_retries_if_first_go_tap_ignored(self) -> None:
        """Nếu cú tap GO! đầu tiên bị game nuốt (vòng quay chưa xoay) -> tự phát hiện & bấm lại lần 2 thành công!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "wheel"
            adb.wheel_dim_frames = 0
            ignored_first = [True]
            orig_tap = adb.tap

            def _tap_ignore_first(serial: str, x: int, y: int) -> None:
                if adb.stage == "wheel" and ignored_first[0]:
                    ignored_first[0] = False
                    adb.taps.append((serial, x, y))
                    return  # Giả lập tap đầu bị nuốt, vòng quay đứng im
                orig_tap(serial, x, y)

            adb.tap = _tap_ignore_first

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.05,
                wheel_spin_wait_sec=1.0,
                enable_wheel=True,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.01))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(adb.wheel_go_taps, 1)  # Chỉ 1 lần quay THẬT thành công (sau khi tap đầu bị nuốt)
            self.assertEqual(summary.wheel_spun, 1)
            self.assertEqual(adb.stage, "lobby")

    def test_shop_box_detail_opens_all_turns_and_returns_to_shop(self) -> None:
        """Cửa hàng end-to-end: mở sạch 3 lượt Hộp ở trang trên -> kéo dọc lề phải trống (x=95%) xuống cuối trang -> CHỈ nhận gói 3 Kim cương (bỏ qua gói bên cạnh) rồi về Sảnh!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            adb.box_turns_left = 3
            adb.box_substage = "list"  # list -> detail -> chest -> rare_anim -> card -> detail -> ... -> list
            shop_page = [0]            # 0 = trang Hộp phía trên; 1 = trang cuối 'Sản phẩm tiền tệ'
            dia3_left = [1]
            wrong_pack_taps = [0]
            orig_screencap = adb.screencap_png
            orig_tap = adb.tap
            orig_swipe = adb.swipe

            def _box_screencap(serial: str) -> bytes:
                if adb.stage != "shop_panel":
                    return orig_screencap(serial)
                if adb.box_substage == "list":
                    c = np.full((540, 960, 3), (150, 225, 250), dtype=np.uint8)
                    _paste(c, icons["btn_close_x"], 900, 30)
                    if shop_page[0] == 0:
                        if adb.box_turns_left > 0:
                            # Nút tím 1 dòng '+ Nhận phần thưởng' (BGR ~ (210, 75, 145) -> H~135, S~164, V~210) kèm chữ trắng
                            cv2.rectangle(c, (90, 428), (212, 453), (210, 75, 145), -1)
                            cv2.putText(c, "+ Nhan", (102, 446), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    else:
                        # Cuối Cửa hàng ('Sản phẩm tiền tệ'): gói 3 Kim cương miễn phí + gói kế bên không được bấm
                        _paste(c, icons["shop_free_diamond_3"], 200, 260)
                        if dia3_left[0] > 0:
                            _paste(c, icons["btn_shop_claim_plus"], 200, 315)
                        _paste(c, icons["btn_shop_claim_plus"], 520, 315)
                    return _encode_png(c)
                if adb.box_substage == "detail":
                    # Nền xanh da trời nhạt đặc trưng của màn Chi tiết Hộp
                    c = np.full((540, 960, 3), (235, 185, 125), dtype=np.uint8)
                    cv2.rectangle(c, (20, 460), (140, 520), (130, 195, 230), -1)  # Góc dưới trái đặc trưng
                    if adb.box_turns_left > 0:
                        # Nút tím to '+ Nhận thưởng' góc dưới phải (202x67) kèm chữ trắng
                        cv2.rectangle(c, (606, 461), (808, 528), (210, 75, 145), -1)
                        cv2.putText(c, "+ Nhan thuong", (622, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 3)
                    else:
                        # Hết lượt -> nút xám
                        cv2.rectangle(c, (606, 461), (808, 528), (170, 170, 170), -1)
                    return _encode_png(c)
                if adb.box_substage == "chest":
                    # Ảnh 3: Hộp gỗ trên nền xanh dương đậm
                    c = np.full((540, 960, 3), (185, 115, 70), dtype=np.uint8)
                    cv2.rectangle(c, (360, 180), (600, 400), (45, 75, 130), -1)
                    return _encode_png(c)
                # Ảnh 4: Thẻ TRENDY nền xanh lá
                c = np.full((540, 960, 3), (75, 185, 70), dtype=np.uint8)
                return _encode_png(c)

            def _box_tap(serial: str, x: int, y: int) -> None:
                if adb.stage != "shop_panel":
                    orig_tap(serial, x, y)
                    return
                adb.taps.append((serial, x, y))
                if adb.box_substage == "list":
                    if x > 860 and y < 80:
                        adb.stage = "lobby"
                    elif shop_page[0] == 0 and adb.box_turns_left > 0:
                        adb.box_substage = "detail"
                    elif shop_page[0] == 1:
                        if x >= 450 and y >= 280:
                            wrong_pack_taps[0] += 1
                        elif dia3_left[0] > 0 and 180 <= x <= 290 and 300 <= y <= 380:
                            dia3_left[0] -= 1
                            adb._after_ok_stage = "shop_panel"
                            adb.stage = "reward_ok"
                elif adb.box_substage == "detail":
                    if x > 860 and y < 80:
                        adb.box_substage = "list"
                    elif adb.box_turns_left > 0 and x > 550 and y > 430:
                        adb.box_turns_left -= 1
                        adb.box_substage = "chest"
                elif adb.box_substage == "chest":
                    adb.box_substage = "rare_anim"  # Mô phỏng quà hiếm có thêm bước animation dài hơn bình thường
                elif adb.box_substage == "rare_anim":
                    adb.box_substage = "card"
                elif adb.box_substage == "card":
                    adb.box_substage = "detail"

            def _box_swipe(serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
                orig_swipe(serial, x1, y1, x2, y2, duration_ms)
                if adb.stage == "shop_panel" and adb.box_substage == "list" and shop_page[0] == 0:
                    shop_page[0] = 1

            adb.screencap_png = _box_screencap
            adb.tap = _box_tap
            adb.swipe = _box_swipe

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.05,
                shop_max_scrolls=2,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_snowfield_event=False,
                enable_christmas_event=False,
                enable_play_pass=False,
                enable_shop=True,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(adb.box_turns_left, 0)       # Mở sạch đủ 3 lượt Hộp ở trang trên!
            self.assertEqual(dia3_left[0], 0)             # Nhận đúng gói 3 Kim cương cuối trang!
            self.assertEqual(wrong_pack_taps[0], 0)       # Tuyệt đối không bấm gói kế bên ở cuối trang!
            self.assertEqual(summary.shop_claimed, 4)     # 3 lượt hộp + 1 gói 3 KC
            self.assertTrue(len(adb.swipes) >= 1)
            self.assertTrue(all(x1 >= 880 and x2 >= 880 for _, x1, _, x2, _, _ in adb.swipes))  # Kéo dọc lề phải trống!
            self.assertEqual(adb.stage, "lobby")

    def test_return_to_lobby_never_clicks_exit_dialog_ok(self) -> None:
        """Khi hộp thoại 'Bạn có chắc muốn thoát trò chơi không?' (icon_phone mờ + nút OK xanh) hiện ra -> TUYỆT ĐỐI không bấm OK, phải gửi Back để hủy!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "exit_dialog"
            clicked_ok = [False]
            orig_screencap = adb.screencap_png
            orig_tap = adb.tap
            orig_key = adb.keyevent

            def _exit_screencap(serial: str) -> bytes:
                if adb.stage == "exit_dialog":
                    c = np.full((540, 960, 3), 25, dtype=np.uint8)
                    dimmed_phone = (icons["icon_phone"].astype(np.float32) * 0.50).astype(np.uint8)
                    _paste(c, dimmed_phone, 880, 260)
                    # Nút OK xanh dương của hộp thoại thoát game
                    _paste(c, icons["btn_ok_blue"], 540, 330)
                    return _encode_png(c)
                return orig_screencap(serial)

            def _exit_tap(serial: str, x: int, y: int) -> None:
                if adb.stage == "exit_dialog":
                    clicked_ok[0] = True
                orig_tap(serial, x, y)

            def _exit_key(serial: str, keycode: str) -> None:
                if adb.stage == "exit_dialog" and keycode == "KEYCODE_BACK":
                    adb.stage = "lobby"
                orig_key(serial, keycode)

            adb.screencap_png = _exit_screencap
            adb.tap = _exit_tap
            adb.keyevent = _exit_key

            cfg = CheckinConfig(poll_interval_sec=0.01, templates_dir=tmp)
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            ok = wf._return_to_lobby(max_attempts=5)
            self.assertTrue(ok)
            self.assertFalse(clicked_ok[0])  # TUYỆT ĐỐI không bấm nút OK thoát game!
            self.assertEqual(adb.stage, "lobby")

    def test_stubborn_close_x_falls_back_to_esc(self) -> None:
        """Popup có dấu X nhưng bấm X không chịu đóng -> tự động gửi ESC/Back để đóng sạch popup!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "stubborn_popup"
            x_taps = [0]
            esc_sent = [0]
            orig_screencap = adb.screencap_png
            orig_tap = adb.tap
            orig_key = adb.keyevent

            def _sc(serial: str) -> bytes:
                if adb.stage == "stubborn_popup":
                    c = np.full((540, 960, 3), 45, dtype=np.uint8)
                    _paste(c, icons["btn_close_x"], 820, 60)
                    return _encode_png(c)
                return orig_screencap(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "stubborn_popup":
                    x_taps[0] += 1
                    return  # Giả lập bấm X không có tác dụng (popup lì!)
                orig_tap(serial, x, y)

            def _ky(serial: str, keycode: str) -> None:
                if adb.stage == "stubborn_popup" and keycode == "KEYCODE_BACK":
                    esc_sent[0] += 1
                    adb.stage = "lobby"
                    return
                orig_key(serial, keycode)

            adb.screencap_png = _sc
            adb.tap = _tp
            adb.keyevent = _ky

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.05,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertGreaterEqual(x_taps[0], 1)
            self.assertGreaterEqual(esc_sent[0], 1)
            self.assertEqual(adb.stage, "lobby")

    def test_daily_quests_resilient_claim_during_refresh_animation(self) -> None:
        """Nhiệm vụ hàng ngày không thoát non khi nút 'Nhận' tạm mất 1 frame lúc danh sách đang refresh/thu gọn sau VIP."""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            # Đảm bảo btn_quest_diamond có màu tím sáng rõ (btn_claim_blue đã thuần xanh dương không lẫn cam-đỏ QC)
            img_dia = _make_icon(seed=4444, bg=(210, 80, 215))
            icons["btn_quest_diamond"] = img_dia
            ok, buf = cv2.imencode(".png", img_dia)
            assert ok
            with open(os.path.join(tmp, "btn_quest_diamond.png"), "wb") as f:
                f.write(buf.tobytes())

            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            adb.quest_instant_left = 2
            adb.quest_claim_left = 3
            adb.quest_diamond_left = 1
            refresh_blank_frames = [0]
            orig_screencap = adb.screencap_png
            orig_tap = adb.tap

            def _sc(serial: str) -> bytes:
                if adb.stage == "quest_panel" and refresh_blank_frames[0] > 0:
                    refresh_blank_frames[0] -= 1
                    c = np.full((540, 960, 3), 35, dtype=np.uint8)
                    _paste(c, icons["btn_close_x"], 840, 50)
                    return _encode_png(c)
                return orig_screencap(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                was_quest_claim = (
                    adb.stage == "quest_panel"
                    and adb.quest_instant_left == 0
                    and adb.quest_claim_left > 0
                    and not (x > 820 and y < 100)
                )
                orig_tap(serial, x, y)
                if was_quest_claim:
                    # Giả lập sau khi đóng bảng thưởng, danh sách nhiệm vụ bị trống 1 frame hiệu ứng thu gọn!
                    refresh_blank_frames[0] = 1

            adb.screencap_png = _sc
            adb.tap = _tp

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.05,
                quest_max_scrolls=2,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=True,
                enable_today_gift=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(summary.quest_instant, 2)
            self.assertEqual(summary.quest_claimed, 3)  # Nhận ĐỦ 3/3 nút Nhận xanh bất chấp frame refresh trống!
            self.assertEqual(summary.quest_diamond, 1)  # Và nhận luôn 3 KC tím!
            self.assertEqual(adb.stage, "lobby")

    def test_farm_tutorial_walks_via_walk_controls_without_blue_sky(self) -> None:
        """Tutorial Nông trại nhận diện nút Nhảy/Joystick trên nền tòa nhà (không có trời xanh) -> tự đè Joystick đi vào ruộng!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            # Tạo nền vỉa hè + tòa nhà nâu/xám (0% trời xanh) kèm nút Nhảy tròn mờ + mũi tên trắng ở (843, 426)
            walk_canvas = np.full((540, 960, 3), (170, 175, 180), dtype=np.uint8)
            cv2.rectangle(walk_canvas, (0, 0), (960, 220), (140, 160, 195), -1)  # Tòa nhà nâu be, không có trời xanh
            cv2.circle(walk_canvas, (843, 426), 58, (115, 120, 120), -1)
            # Mũi tên trắng hướng lên bên trong nút Nhảy
            pts = np.array([[843, 396], [820, 422], [833, 422], [833, 448], [853, 448], [853, 422], [866, 422]], dtype=np.int32)
            cv2.fillPoly(walk_canvas, [pts], (240, 240, 240))
            self.assertTrue(vision.has_walk_controls(walk_canvas))

            blank_canvas = np.full((540, 960, 3), (140, 160, 195), dtype=np.uint8)
            self.assertFalse(vision.has_walk_controls(blank_canvas))

            # Mô phỏng FSM _state_farm_tutorial: Hank hết thoại -> hiện walk_canvas -> bot đè Joystick -> gặp lại Hank -> xong!
            stage = ["hank1"]
            walk_moves = [0]
            down_calls = [0]
            up_calls = [0]

            class _FakeWalkTutADB:
                def screencap_png(self, serial: str) -> bytes:
                    c = np.full((540, 960, 3), 120, dtype=np.uint8)
                    if stage[0] == "hank1":
                        _paste(c, icons["npc_hank"], 140, 250)
                        return _encode_png(c)
                    if stage[0] == "walk":
                        return _encode_png(walk_canvas)
                    if stage[0] == "hank2":
                        _paste(c, icons["npc_hank"], 140, 250)
                        return _encode_png(c)
                    # done -> icon_phone sáng rõ
                    _paste(c, icons["icon_phone"], 880, 260)
                    return _encode_png(c)

                def tap(self, serial: str, x: int, y: int) -> None:
                    if stage[0] == "hank1":
                        stage[0] = "walk"
                    elif stage[0] == "hank2":
                        stage[0] = "done"

                def touch_down(self, serial: str, x: int, y: int) -> None:
                    down_calls[0] += 1

                def touch_move(self, serial: str, x: int, y: int) -> None:
                    walk_moves[0] += 1
                    if stage[0] == "walk" and walk_moves[0] >= 3:
                        stage[0] = "hank2"

                def touch_up(self, serial: str, x: int, y: int) -> None:
                    up_calls[0] += 1

                def keyevent(self, serial: str, keycode: str) -> None:
                    pass

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                farm_tutorial_settle_sec=0.02,
                templates_dir=tmp,
            )
            wf = HarvestWorkflow(
                adb=_FakeWalkTutADB(),
                serial="emulator-5556",
                config=cfg,
                stop_event=threading.Event(),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))
            prog = AccountProgress(index=1, username="walk_tut_acc")

            ok, reason = wf._state_farm_tutorial(prog)
            self.assertTrue(ok, reason)
            self.assertGreaterEqual(down_calls[0], 1)
            self.assertGreaterEqual(walk_moves[0], 3)
            self.assertGreaterEqual(up_calls[0], 1)

    def test_frozen_game_force_stops_and_relaunches(self) -> None:
        """Khi chờ vào Sảnh quá ngưỡng (mặc định 3 phút / 180s) nghi game treo -> tự force-stop tắt hẳn app và mở lại thành công!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "frozen_loading"
            force_stopped: List[str] = []
            launched: List[str] = []
            orig_screencap = adb.screencap_png

            def _sc(serial: str) -> bytes:
                if adb.stage == "frozen_loading":
                    c = np.full((540, 960, 3), 20, dtype=np.uint8)
                    return _encode_png(c)
                return orig_screencap(serial)

            def _force_stop(serial: str, pkg: str) -> None:
                force_stopped.append(pkg)

            def _launch(serial: str, pkg: str) -> None:
                launched.append(pkg)
                adb.stage = "lobby"

            adb.screencap_png = _sc
            adb.force_stop_app = _force_stop
            adb.launch_app = _launch

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_timeout_sec=0.35,
                lobby_settle_sec=0.03,
                max_crash_restarts=2,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(force_stopped, ["com.vng.playtogether"])
            self.assertEqual(launched, ["com.vng.playtogether"])

    def test_tutorial_hand_multiscale_detects_080x_carrot_hand(self) -> None:
        """Bàn tay chỉ dẫn thu hoạch cà rốt bị thu nhỏ 0.80x -> find_tutorial_hand đa tỷ lệ vẫn bắt chính xác!"""
        with tempfile.TemporaryDirectory() as tmp:
            # Vẽ bàn tay trắng có viền đen (64x61) trên nền nâu đất
            tpl = np.full((61, 64, 3), (60, 90, 120), dtype=np.uint8)
            pts = np.array([[48, 8], [56, 16], [34, 48], [16, 42], [22, 26]], dtype=np.int32)
            cv2.fillPoly(tpl, [pts], (255, 255, 255))
            cv2.polylines(tpl, [pts], True, (25, 25, 25), 3)
            tpl_path = os.path.join(tmp, "tutorial_hand.png")
            cv2.imwrite(tpl_path, tpl)

            # Lật ngang (hướng lên-trái TL) và thu nhỏ 0.80x rồi dán lên khung hình 960x540
            canvas = np.full((540, 960, 3), (65, 95, 130), dtype=np.uint8)
            hand_tl_080 = cv2.resize(cv2.flip(tpl, 1), (51, 49), interpolation=cv2.INTER_AREA)
            _paste(canvas, hand_tl_080, 444, 363)

            m = vision.find_tutorial_hand(canvas, tpl_path, threshold=0.90)
            self.assertIsNotNone(m)
            assert m is not None
            self.assertEqual(m.label, "tutorial_hand_tl")
            self.assertGreaterEqual(m.score, 0.90)
            self.assertTrue(440 <= m.x <= 465 and 360 <= m.y <= 380)

    def test_failed_accounts_auto_record_retry_and_adb_disconnect_guard(self) -> None:
        """Tài khoản lỗi tự lưu vào failed_accounts.csv, mất kết nối ADB tự dừng vòng lặp không đốt acc sau, và chạy lại thành công thì tự gỡ khỏi failed_accounts.csv!"""
        from workflows.harvest_flow import load_failed_accounts_public, record_failed_account

        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons: Dict[str, np.ndarray] = {}
            for idx, meta in enumerate(vision.ALL_TEMPLATES, start=1):
                key = meta["key"]
                img = _make_icon(seed=5100 + idx)
                icons[key] = img
                ok, buf = cv2.imencode(".png", img)
                assert ok
                with open(os.path.join(tpl_dir, f"{key}.png"), "wb") as f:
                    f.write(buf.tobytes())

            failed_csv = os.path.join(tmp, "failed_accounts.csv")
            results_csv = os.path.join(tmp, "results.csv")

            # 1. Mô phỏng ADB rớt kết nối trên acc #1 -> tự lưu acc #1 vào failed_accounts.csv và DỪNG ngay, KHÔNG đốt acc #2, #3!
            class _OfflineADB:
                def screencap_png(self, serial: str) -> bytes:
                    raise RuntimeError("Chụp màn hình thất bại: error: device 'emulator-5556' not found")

            cfg_off = HarvestConfig(
                poll_interval_sec=0.01,
                results_csv=results_csv,
                failed_accounts_csv=failed_csv,
                templates_dir=tpl_dir,
            )
            wf_off = HarvestWorkflow(
                adb=_OfflineADB(),
                serial="emulator-5556",
                config=cfg_off,
                stop_event=threading.Event(),
            )
            accs = [
                AccountRecord(index=1, username="fail_acc_1", password="p1"),
                AccountRecord(index=2, username="untouched_acc_2", password="p2"),
                AccountRecord(index=3, username="untouched_acc_3", password="p3"),
            ]
            prog_off = wf_off.run(accs)
            self.assertEqual(prog_off[0].status, "Lỗi")
            self.assertEqual(prog_off[1].status, "Chờ")  # KHÔNG bị đánh dấu lỗi oan!
            self.assertEqual(prog_off[2].status, "Chờ")

            failed_pub = load_failed_accounts_public(failed_csv)
            self.assertEqual([x["username"] for x in failed_pub], ["fail_acc_1"])
            # Đảm bảo không lộ mật khẩu ra API công khai
            self.assertNotIn("password", failed_pub[0])

            # 2. Bật chế độ use_failed_accounts=True chạy lại failed_accounts.csv -> thành công thì TỰ GỠ khỏi failed_accounts.csv!
            adb_ok = FakeADBClient(icons)
            cfg_retry = HarvestConfig(
                poll_interval_sec=0.01,
                joystick_hold_ms=10,
                use_failed_accounts=True,
                results_csv=results_csv,
                failed_accounts_csv=failed_csv,
                templates_dir=tpl_dir,
            )
            wf_retry = HarvestWorkflow(
                adb=adb_ok,
                serial="emulator-5556",
                config=cfg_retry,
                stop_event=threading.Event(),
            )
            orig_wait = wf_retry._wait
            wf_retry._wait = lambda sec: orig_wait(min(sec, 0.005))

            prog_retry = wf_retry.run()
            self.assertEqual(len(prog_retry), 1)
            self.assertEqual(prog_retry[0].username, "fail_acc_1")
            self.assertEqual(prog_retry[0].status, "Xong")
            self.assertEqual(load_failed_accounts_public(failed_csv), [])  # Đã tự gỡ khỏi danh sách lỗi!

    def test_shop_special_claim_and_lobby_reentry(self) -> None:
        """Cửa hàng: lỡ thoát nhầm ra Sảnh (thấy icon_shop sáng rõ) -> tự bấm vào lại Cửa hàng và CHỈ nhận đúng gói 3 Kim cương miễn phí (không bấm gói kế bên)!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            adb.shop_plus_left = 0
            dia3_left = [1]
            wrong_pack_taps = [0]
            kicked_to_lobby_once = [True]
            shop_entries = [0]
            orig_sc = adb.screencap_png
            orig_tp = adb.tap

            def _sc(serial: str) -> bytes:
                if adb.stage == "shop_panel":
                    if kicked_to_lobby_once[0]:
                        kicked_to_lobby_once[0] = False
                        adb.stage = "lobby"
                        return orig_sc(serial)
                    c = np.full((540, 960, 3), (150, 225, 250), dtype=np.uint8)
                    _paste(c, icons["btn_close_x"], 900, 30)
                    _paste(c, icons["shop_free_diamond_3"], 200, 260)
                    if dia3_left[0] > 0:
                        _paste(c, icons["btn_shop_claim_plus"], 200, 315)
                    # Gói khác ở cột bên phải -> TUYỆT ĐỐI không được bấm!
                    _paste(c, icons["btn_shop_claim_plus"], 520, 315)
                    return _encode_png(c)
                return orig_sc(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "lobby" and x > 820 and y < 120:
                    shop_entries[0] += 1
                    adb.stage = "shop_panel"
                    return
                if adb.stage == "shop_panel":
                    if x > 860 and y < 80:
                        adb.stage = "lobby"
                        return
                    if x >= 450 and y >= 280:
                        wrong_pack_taps[0] += 1
                        return
                    if dia3_left[0] > 0 and 180 <= x <= 290 and 300 <= y <= 380:
                        dia3_left[0] -= 1
                        adb._after_ok_stage = "shop_panel"
                        adb.stage = "reward_ok"
                        return
                orig_tp(serial, x, y)

            adb.screencap_png = _sc
            adb.tap = _tp

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.03,
                shop_max_scrolls=1,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_snowfield_event=False,
                enable_christmas_event=False,
                enable_play_pass=False,
                enable_shop=True,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertGreaterEqual(shop_entries[0], 2)  # Vào lần 1 bị đá ra Sảnh -> tự phát hiện icon_shop & vào lại lần 2!
            self.assertEqual(wrong_pack_taps[0], 0)       # Tuyệt đối không bấm nhầm gói khác!
            self.assertEqual(dia3_left[0], 0)
            self.assertEqual(summary.shop_claimed, 1)

    def test_pause_and_resume_continues_same_account(self) -> None:
        """Tạm dừng giữa chừng (pause_event) không chạy tiếp thao tác ADB; bấm Tiếp tục chạy nốt đúng acc hiện tại không lặp lại từ đầu!"""
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons: Dict[str, np.ndarray] = {}
            for idx, meta in enumerate(vision.ALL_TEMPLATES, start=1):
                key = meta["key"]
                img = _make_icon(seed=6100 + idx)
                icons[key] = img
                ok, buf = cv2.imencode(".png", img)
                assert ok
                with open(os.path.join(tpl_dir, f"{key}.png"), "wb") as f:
                    f.write(buf.tobytes())

            adb = FakeADBClient(icons)
            pause_ev = threading.Event()
            stop_ev = threading.Event()
            paused_triggered = [False]
            taps_while_paused = [0]
            orig_tap = adb.tap

            def _tap_wrap(serial: str, x: int, y: int) -> None:
                if pause_ev.is_set():
                    taps_while_paused[0] += 1
                was_logout_confirm = adb.stage == "logout_confirm"
                orig_tap(serial, x, y)
                if was_logout_confirm:
                    # Reset 3 chậu giả lập cho tài khoản kế tiếp
                    adb.ticks_left = 3
                    adb.pots_left = 3
                if not paused_triggered[0] and adb.stage == "lobby":
                    paused_triggered[0] = True
                    pause_ev.set()
                    threading.Timer(0.25, pause_ev.clear).start()

            adb.tap = _tap_wrap

            cfg = HarvestConfig(
                poll_interval_sec=0.01,
                joystick_hold_ms=10,
                results_csv=os.path.join(tmp, "results.csv"),
                failed_accounts_csv=os.path.join(tmp, "failed.csv"),
                templates_dir=tpl_dir,
            )
            wf = HarvestWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=cfg,
                stop_event=stop_ev,
                pause_event=pause_ev,
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            accs = [
                AccountRecord(index=1, username="acc_one", password="p1"),
                AccountRecord(index=2, username="acc_two", password="p2"),
            ]
            progs = wf.run(accs)
            self.assertTrue(paused_triggered[0])
            self.assertEqual(taps_while_paused[0], 0)
            self.assertEqual([p.status for p in progs], ["Xong", "Xong"])
            self.assertEqual([p.harvested for p in progs], [3, 3])

    def test_shop_purple_detector_rejects_paid_purple_banner_slices(self) -> None:
        """Banner gói nạp màu tím (499k) bị cắt sát mép hoặc có nền tím nối tiếp phía trên/dưới -> KHÔNG được nhận nhầm thành nút '+ Nhận phần thưởng'!"""
        # 1. Mảng tím bị cắt sát mép dưới ROI (y=502..524) -> phải bị loại
        edge_canvas = np.full((540, 960, 3), (150, 225, 250), dtype=np.uint8)
        cv2.rectangle(edge_canvas, (90, 500), (212, 524), (210, 75, 145), -1)
        cv2.putText(edge_canvas, "Lan song", (98, 518), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        self.assertEqual(vision.find_shop_purple_claim_buttons(edge_canvas), [])

        # 2. Mảng tím bị đục rỗng/lõm (fill_ratio < 0.78) như tranh banner có đồ vật che giữa -> phải bị loại
        art_canvas = np.full((540, 960, 3), (150, 225, 250), dtype=np.uint8)
        cv2.rectangle(art_canvas, (90, 220), (212, 245), (210, 75, 145), -1)
        cv2.rectangle(art_canvas, (130, 220), (190, 245), (40, 40, 40), -1)  # Đục lõm giữa (fill < 0.6)
        cv2.putText(art_canvas, "+ Nhan", (94, 238), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        self.assertEqual(vision.find_shop_purple_claim_buttons(art_canvas), [])

        # 3. Nút tím viên thuốc chuẩn tách biệt trên nền sáng -> PHẢI nhận chính xác!
        real_canvas = np.full((540, 960, 3), (150, 225, 250), dtype=np.uint8)
        cv2.rectangle(real_canvas, (90, 428), (212, 453), (210, 75, 145), -1)
        cv2.putText(real_canvas, "+ Nhan", (102, 446), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        hits = vision.find_shop_purple_claim_buttons(real_canvas)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].x, 151, delta=4)
        self.assertAlmostEqual(hits[0].y, 440, delta=4)

    def test_shop_basic_reward_card_dismisses_and_claims_next_item(self) -> None:
        """Nhận gói 3 Kim cương cuối Cửa hàng mở thẻ BASIC (từ chối 2 nhịp tap đầu lúc animation) -> vẫn đóng dứt điểm rồi về Sảnh gọn gàng!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            adb.shop_plus_left = 0
            dia3_left = [1]
            basic_taps_needed = [0]
            orig_sc = adb.screencap_png
            orig_tp = adb.tap
            orig_ky = adb.keyevent

            def _sc(serial: str) -> bytes:
                if adb.stage == "basic_card":
                    # Nền be sáng đặc trưng của thẻ BASIC (H~22, S~45, V~205)
                    c = np.full((540, 960, 3), (155, 195, 208), dtype=np.uint8)
                    return _encode_png(c)
                if adb.stage == "shop_panel":
                    c = np.full((540, 960, 3), (150, 225, 250), dtype=np.uint8)
                    _paste(c, icons["btn_close_x"], 900, 30)
                    _paste(c, icons["shop_free_diamond_3"], 200, 260)
                    if dia3_left[0] > 0:
                        _paste(c, icons["btn_shop_claim_plus"], 200, 315)
                    return _encode_png(c)
                return orig_sc(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "basic_card":
                    basic_taps_needed[0] -= 1
                    if basic_taps_needed[0] <= 0:
                        adb.stage = "shop_panel"
                    return
                if adb.stage == "shop_panel":
                    if x > 860 and y < 80:
                        adb.stage = "lobby"
                        return
                    if dia3_left[0] > 0 and 180 <= x <= 290 and 300 <= y <= 380:
                        dia3_left[0] -= 1
                        basic_taps_needed[0] = 3  # Bỏ qua 2 tap đầu lúc animation, tap thứ 3 mới đóng!
                        adb.stage = "basic_card"
                        return
                orig_tp(serial, x, y)

            def _ky(serial: str, keycode: str) -> None:
                if adb.stage == "basic_card" and keycode == "KEYCODE_BACK":
                    basic_taps_needed[0] -= 1
                    if basic_taps_needed[0] <= 0:
                        adb.stage = "shop_panel"
                    return
                orig_ky(serial, keycode)

            adb.screencap_png = _sc
            adb.tap = _tp
            adb.keyevent = _ky

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.03,
                shop_max_scrolls=1,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_snowfield_event=False,
                enable_christmas_event=False,
                enable_play_pass=False,
                enable_shop=True,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(dia3_left[0], 0)
            self.assertEqual(summary.shop_claimed, 1)
            self.assertEqual(adb.stage, "lobby")

    def test_christmas_calendar_scrolls_left_and_claims_glowing_tile(self) -> None:
        """Bật checkbox Quà Giáng Sinh -> bấm icon 'Sự kiện' trên Sảnh -> kéo thanh bên trái xuống mở Lịch Quà Tặng Giáng Sinh và nhận đúng ô phát sáng viền trắng!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            left_scrolled = [False]
            on_xmas = [False]
            xmas_tile_left = [1]
            orig_sc = adb.screencap_png
            orig_tp = adb.tap
            orig_sw = adb.swipe

            def _sc(serial: str) -> bytes:
                if adb.stage == "lobby":
                    c = vision.decode_png(orig_sc(serial))
                    # Đặt icon_event ở góc trên phải cạnh Cửa hàng
                    _paste(c, icons["icon_event"], 805, 55)
                    return _encode_png(c)
                if adb.stage == "event_panel":
                    c = np.full((540, 960, 3), (120, 175, 110), dtype=np.uint8)
                    _paste(c, icons["btn_close_x"], 900, 35)
                    # Thanh bên trái: sau khi kéo xuống mới hiện event_christmas_calendar!
                    cv2.rectangle(c, (0, 60), (250, 540), (240, 240, 240), -1)
                    if left_scrolled[0]:
                        _paste(c, icons["event_christmas_calendar"], 30, 305)
                    if on_xmas[0] and xmas_tile_left[0] > 0:
                        # Ô ngày 5 phát sáng viền trắng tinh ở (728..814, 133..202)
                        cv2.rectangle(c, (728, 133), (814, 202), (255, 255, 255), -1)
                        cv2.rectangle(c, (736, 141), (806, 194), (140, 165, 245), -1)
                    return _encode_png(c)
                return orig_sc(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "lobby" and 790 <= x <= 865 and 40 <= y <= 115:
                    adb.stage = "event_panel"
                    return
                if adb.stage == "event_panel":
                    if x > 860 and y < 80:
                        adb.stage = "lobby"
                        return
                    if left_scrolled[0] and x < 240 and 290 <= y <= 380:
                        on_xmas[0] = True
                        return
                    if on_xmas[0] and xmas_tile_left[0] > 0 and 715 <= x <= 825 and 120 <= y <= 215:
                        xmas_tile_left[0] -= 1
                        adb._after_ok_stage = "event_panel"
                        adb.stage = "reward_ok"
                        return
                    return
                orig_tp(serial, x, y)

            def _sw(serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
                orig_sw(serial, x1, y1, x2, y2, duration_ms)
                if adb.stage == "event_panel" and x1 < 250 and y1 > y2:
                    left_scrolled[0] = True

            adb.screencap_png = _sc
            adb.tap = _tp
            adb.swipe = _sw

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.03,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_snowfield_event=False,
                enable_christmas_event=True,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertTrue(left_scrolled[0])
            self.assertTrue(on_xmas[0])
            self.assertEqual(xmas_tile_left[0], 0)
            self.assertEqual(summary.christmas_claimed, 1)
            self.assertIn("GS:1", summary.note)

    def test_snowfield_event_and_christmas_share_event_panel(self) -> None:
        """Bật cả Điểm danh Đồng tuyết + Quà Giáng Sinh -> mở icon 'Sự kiện' ĐÚNG 1 LẦN, nhận ô vàng chanh Đồng tuyết -> kéo thanh trái sang Lịch Giáng Sinh nhận ô viền trắng rồi về Sảnh!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            event_opens = [0]
            left_scrolled = [False]
            active_tab = ["snow"]  # snow -> xmas
            snow_tile_left = [1]
            xmas_tile_left = [1]
            orig_sc = adb.screencap_png
            orig_tp = adb.tap
            orig_sw = adb.swipe

            def _make_snow_board(has_lime_tile: bool) -> np.ndarray:
                c = np.full((540, 960, 3), (110, 120, 80), dtype=np.uint8)
                _paste(c, icons["btn_close_x"], 900, 35)
                cv2.rectangle(c, (0, 60), (250, 540), (240, 240, 240), -1)
                if not left_scrolled[0]:
                    _paste(c, icons["event_snowfield_checkin"], 30, 138)
                else:
                    _paste(c, icons["event_christmas_calendar"], 30, 305)
                # Ngày 1: vàng chanh rực (BGR ~ (136, 255, 234)) nếu chưa nhận; xám tối nếu đã nhận
                if has_lime_tile:
                    cv2.rectangle(c, (293, 336), (378, 501), (136, 255, 234), -1)
                else:
                    cv2.rectangle(c, (293, 336), (378, 501), (115, 115, 115), -1)
                # Ngày 2..6: nền cyan khóa + gói thẻ vàng nhỏ trong ngày 6 (tuyệt đối KHÔNG bị nhận nhầm!)
                for idx in range(1, 6):
                    x1 = 293 + idx * 88
                    cv2.rectangle(c, (x1, 336), (x1 + 82, 501), (218, 202, 155), -1)
                cv2.rectangle(c, (736, 398), (778, 444), (40, 215, 250), -1)  # Gói vàng nhỏ ngày 6
                return c

            # 1. Kiểm tra trực tiếp detector HSV: có ô vàng chanh -> bắt trúng tâm; đã nhận -> trả None (bỏ qua gói vàng ngày 6)
            m_unclaimed = vision.find_snowfield_claimable_tile(_make_snow_board(True))
            self.assertIsNotNone(m_unclaimed)
            assert m_unclaimed is not None
            self.assertTrue(315 <= m_unclaimed.x <= 355 and 395 <= m_unclaimed.y <= 445)
            self.assertIsNone(vision.find_snowfield_claimable_tile(_make_snow_board(False)))

            # 2. Kiểm tra luồng FSM nối liền Đồng tuyết -> Giáng Sinh trong cùng 1 lần mở bảng Sự kiện
            def _sc(serial: str) -> bytes:
                if adb.stage == "lobby":
                    c = vision.decode_png(orig_sc(serial))
                    _paste(c, icons["icon_event"], 805, 55)
                    return _encode_png(c)
                if adb.stage == "event_panel":
                    if active_tab[0] == "snow":
                        return _encode_png(_make_snow_board(snow_tile_left[0] > 0))
                    c = np.full((540, 960, 3), (120, 175, 110), dtype=np.uint8)
                    _paste(c, icons["btn_close_x"], 900, 35)
                    cv2.rectangle(c, (0, 60), (250, 540), (240, 240, 240), -1)
                    if left_scrolled[0]:
                        _paste(c, icons["event_christmas_calendar"], 30, 305)
                    if xmas_tile_left[0] > 0:
                        cv2.rectangle(c, (728, 133), (814, 202), (255, 255, 255), -1)
                        cv2.rectangle(c, (736, 141), (806, 194), (140, 165, 245), -1)
                    return _encode_png(c)
                return orig_sc(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "lobby" and 790 <= x <= 865 and 40 <= y <= 115:
                    event_opens[0] += 1
                    adb.stage = "event_panel"
                    return
                if adb.stage == "event_panel":
                    if x > 860 and y < 80:
                        adb.stage = "lobby"
                        return
                    if not left_scrolled[0] and x < 240 and 120 <= y <= 220:
                        active_tab[0] = "snow"
                        return
                    if left_scrolled[0] and x < 240 and 290 <= y <= 380:
                        active_tab[0] = "xmas"
                        return
                    if active_tab[0] == "snow" and snow_tile_left[0] > 0 and 290 <= x <= 385 and 330 <= y <= 505:
                        snow_tile_left[0] -= 1
                        adb._after_ok_stage = "event_panel"
                        adb.stage = "reward_ok"
                        return
                    if active_tab[0] == "xmas" and xmas_tile_left[0] > 0 and 715 <= x <= 825 and 120 <= y <= 215:
                        xmas_tile_left[0] -= 1
                        adb._after_ok_stage = "event_panel"
                        adb.stage = "reward_ok"
                        return
                    return
                orig_tp(serial, x, y)

            def _sw(serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
                orig_sw(serial, x1, y1, x2, y2, duration_ms)
                if adb.stage == "event_panel" and x1 < 250 and y1 > y2:
                    left_scrolled[0] = True

            adb.screencap_png = _sc
            adb.tap = _tp
            adb.swipe = _sw

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.03,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_little_mouse_event=False,
                enable_snowfield_event=True,
                enable_christmas_event=True,
                enable_fast_growth_event=False,
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(event_opens[0], 1)  # Mở bảng Sự kiện đúng 1 lần cho cả 2 sự kiện!
            self.assertEqual(snow_tile_left[0], 0)
            self.assertEqual(xmas_tile_left[0], 0)
            self.assertEqual(summary.snowfield_claimed, 1)
            self.assertEqual(summary.christmas_claimed, 1)
            self.assertIn("ĐT:1", summary.note)
            self.assertIn("GS:1", summary.note)
            self.assertEqual(adb.stage, "lobby")

    def test_per_tab_csv_import_isolation_persistence_and_reset(self) -> None:
        """2 tab LDPlayer (emulator-5554 và emulator-5556) import 2 file CSV riêng hoàn toàn độc lập, nhớ qua lần mở lại app và reset về CSV chung không ảnh hưởng tab kia!"""
        import web_server

        with tempfile.TemporaryDirectory() as tmp:
            orig_data = web_server.DATA_DIR
            orig_acc = web_server.ACCOUNTS_CSV_PATH
            orig_res = web_server.RESULTS_CSV_PATH
            orig_fail = web_server.FAILED_ACCOUNTS_CSV_PATH
            orig_cp = web_server.CHECKPOINTS_JSON_PATH
            orig_cfg = web_server.CONFIG_JSON_PATH
            try:
                web_server.DATA_DIR = tmp
                web_server.ACCOUNTS_CSV_PATH = os.path.join(tmp, "accounts.csv")
                web_server.RESULTS_CSV_PATH = os.path.join(tmp, "results.csv")
                web_server.FAILED_ACCOUNTS_CSV_PATH = os.path.join(tmp, "failed_accounts.csv")
                web_server.CHECKPOINTS_JSON_PATH = os.path.join(tmp, "tab_checkpoints.json")
                web_server.CONFIG_JSON_PATH = os.path.join(tmp, "config.json")
                with open(web_server.ACCOUNTS_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
                    f.write("username,password\nshared_acc,p0\n")

                eng = web_server.ControllerEngine(auto_scan=False)
                eng.devices = [
                    {"serial": "emulator-5554", "name": "LDPlayer-1", "online": True, "state": "device"},
                    {"serial": "emulator-5556", "name": "LDPlayer-2", "online": True, "state": "device"},
                ]
                eng.target_serial = "emulator-5554"

                r1 = eng.import_accounts_csv(
                    "username,password\nacc_a1,p1\nacc_a2,p2\n",
                    serial="emulator-5554",
                    filename="nhom1.csv",
                )
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["count"], 2)

                r2 = eng.import_accounts_csv(
                    "username,password\nacc_b1,p1\nacc_b2,p2\nacc_b3,p3\n",
                    serial="emulator-5556",
                    filename="nhom2.csv",
                )
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["count"], 3)

                # Tab 1 chỉ thấy nhom1.csv; Tab 2 chỉ thấy nhom2.csv
                eng.target_serial = "emulator-5554"
                st1 = eng.get_state()
                self.assertEqual([a["username"] for a in st1["accounts"]], ["acc_a1", "acc_a2"])
                self.assertEqual(st1["accounts_csv_label"], "nhom1.csv")
                self.assertTrue(st1["accounts_csv_is_custom"])

                eng.target_serial = "emulator-5556"
                st2 = eng.get_state()
                self.assertEqual([a["username"] for a in st2["accounts"]], ["acc_b1", "acc_b2", "acc_b3"])
                self.assertEqual(st2["accounts_csv_label"], "nhom2.csv")
                self.assertTrue(st2["accounts_csv_is_custom"])

                # Danh sách devices hiển thị đúng nhãn & số acc của từng tab
                dev_map = {d["serial"]: d for d in st2["devices"]}
                self.assertEqual(dev_map["emulator-5554"]["csv_label"], "nhom1.csv")
                self.assertEqual(dev_map["emulator-5554"]["csv_count"], 2)
                self.assertEqual(dev_map["emulator-5556"]["csv_label"], "nhom2.csv")
                self.assertEqual(dev_map["emulator-5556"]["csv_count"], 3)

                # Chặn ghi đè CSV của tab đang chạy A nhưng vẫn cho tab khác import bình thường
                eng.sessions["emulator-5556"].features["A"].enabled = True
                blocked = eng.import_accounts_csv("username,password\nx,y\n", serial="emulator-5556", filename="x.csv")
                self.assertFalse(blocked["ok"])
                eng.sessions["emulator-5556"].features["A"].enabled = False

                # Giả lập khởi động lại app -> vẫn tự khôi phục đúng 2 file CSV riêng cho từng tab!
                eng2 = web_server.ControllerEngine(auto_scan=False)
                eng2.target_serial = "emulator-5554"
                self.assertEqual([a["username"] for a in eng2.get_state()["accounts"]], ["acc_a1", "acc_a2"])
                eng2.target_serial = "emulator-5556"
                self.assertEqual([a["username"] for a in eng2.get_state()["accounts"]], ["acc_b1", "acc_b2", "acc_b3"])

                # Đưa Tab 1 về CSV chung -> Tab 2 vẫn giữ nguyên nhom2.csv!
                rst = eng2.reset_tab_accounts_csv("emulator-5554")
                self.assertTrue(rst["ok"])
                eng2.target_serial = "emulator-5554"
                self.assertEqual([a["username"] for a in eng2.get_state()["accounts"]], ["shared_acc"])
                self.assertFalse(eng2.get_state()["accounts_csv_is_custom"])
                eng2.target_serial = "emulator-5556"
                self.assertEqual([a["username"] for a in eng2.get_state()["accounts"]], ["acc_b1", "acc_b2", "acc_b3"])
            finally:
                web_server.DATA_DIR = orig_data
                web_server.ACCOUNTS_CSV_PATH = orig_acc
                web_server.RESULTS_CSV_PATH = orig_res
                web_server.FAILED_ACCOUNTS_CSV_PATH = orig_fail
                web_server.CHECKPOINTS_JSON_PATH = orig_cp
                web_server.CONFIG_JSON_PATH = orig_cfg

    def test_daily_checkpoint_resume_day_rollover_and_reset(self) -> None:
        """Tự lưu checkpoint sau khi đăng xuất OK, tự bỏ qua acc đã XONG khi chạy lại (Resume), tự reset qua ngày mới và không lưu mật khẩu!"""
        from workflows.harvest_flow import load_tab_checkpoint, reset_tab_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = os.path.join(tmp, "templates")
            os.makedirs(tpl_dir)
            icons: Dict[str, np.ndarray] = {}
            for idx, meta in enumerate(vision.ALL_TEMPLATES, start=1):
                key = meta["key"]
                img = _make_icon(seed=7100 + idx)
                icons[key] = img
                ok, buf = cv2.imencode(".png", img)
                assert ok
                with open(os.path.join(tpl_dir, f"{key}.png"), "wb") as f:
                    f.write(buf.tobytes())

            cp_json = os.path.join(tmp, "tab_checkpoints.json")
            results_csv = os.path.join(tmp, "results.csv")
            failed_csv = os.path.join(tmp, "tab0_fail.csv")
            accs = [
                AccountRecord(index=1, username="u_one", password="SECRET_PASS_1"),
                AccountRecord(index=2, username="u_two", password="SECRET_PASS_2"),
                AccountRecord(index=3, username="u_three", password="SECRET_PASS_3"),
            ]

            # 1. Lượt 1: Chạy xong u_one rồi giả lập bị dừng ngang trước khi chạy u_two
            adb1 = FakeADBClient(icons)
            stop1 = threading.Event()
            ran_users_1: List[str] = []
            orig_text_1 = adb1.input_text
            orig_tap_1 = adb1.tap

            def _txt1(serial: str, text: str) -> None:
                if text.startswith("u_"):
                    ran_users_1.append(text)
                orig_text_1(serial, text)

            def _tap1(serial: str, x: int, y: int) -> None:
                was_logout_confirm = adb1.stage == "logout_confirm"
                orig_tap_1(serial, x, y)
                if was_logout_confirm:
                    adb1.ticks_left = 3
                    adb1.pots_left = 3

            def _on_prog1(data: Dict) -> None:
                # Dừng ngay khi u_one đã Xong (vừa đăng xuất xong và lưu checkpoint), trước khi chạy sang u_two!
                accs_p = data.get("accounts") or []
                if accs_p and accs_p[0].get("status") == "Xong":
                    stop1.set()

            adb1.input_text = _txt1
            adb1.tap = _tap1

            cfg1 = HarvestConfig(
                poll_interval_sec=0.01,
                joystick_hold_ms=10,
                skip_done_today=True,
                results_csv=results_csv,
                failed_accounts_csv=failed_csv,
                checkpoint_json=cp_json,
                csv_label="accounts-1-36-tab0.csv",
                templates_dir=tpl_dir,
            )
            wf1 = HarvestWorkflow(
                adb=adb1,
                serial="emulator-5554",
                config=cfg1,
                stop_event=stop1,
                progress_cb=_on_prog1,
            )
            orig_w1 = wf1._wait
            wf1._wait = lambda sec: orig_w1(min(sec, 0.005))
            wf1.run(accs)
            self.assertEqual(ran_users_1, ["u_one"])

            # File checkpoint phải có u_one và TUYỆT ĐỐI không chứa mật khẩu!
            with open(cp_json, "r", encoding="utf-8") as f:
                raw_cp = f.read()
            self.assertIn("u_one", raw_cp)
            self.assertNotIn("SECRET_PASS_1", raw_cp)
            self.assertNotIn("SECRET_PASS_2", raw_cp)

            # 2. Lượt 2: Bật lại với skip_done_today=True -> tự bỏ qua u_one, chỉ chạy u_two & u_three!
            adb2 = FakeADBClient(icons)
            ran_users_2: List[str] = []
            orig_text_2 = adb2.input_text
            orig_tap_2 = adb2.tap

            def _txt2(serial: str, text: str) -> None:
                if text.startswith("u_"):
                    ran_users_2.append(text)
                orig_text_2(serial, text)

            def _tap2(serial: str, x: int, y: int) -> None:
                was_logout_confirm = adb2.stage == "logout_confirm"
                orig_tap_2(serial, x, y)
                if was_logout_confirm:
                    adb2.ticks_left = 3
                    adb2.pots_left = 3

            adb2.input_text = _txt2
            adb2.tap = _tap2

            wf2 = HarvestWorkflow(adb=adb2, serial="emulator-5554", config=cfg1, stop_event=threading.Event())
            orig_w2 = wf2._wait
            wf2._wait = lambda sec: orig_w2(min(sec, 0.005))
            progs2 = wf2.run(accs)
            self.assertEqual(ran_users_2, ["u_two", "u_three"])
            self.assertEqual([p.status for p in progs2], ["Xong", "Xong", "Xong"])

            # 3. Lượt 3: Cả 3/3 đã xong hôm nay -> không chạy lại bất kỳ acc nào
            adb3 = FakeADBClient(icons)
            ran_users_3: List[str] = []
            adb3.input_text = lambda s, t: ran_users_3.append(t)
            wf3 = HarvestWorkflow(adb=adb3, serial="emulator-5554", config=cfg1, stop_event=threading.Event())
            wf3.run(accs)
            self.assertEqual(ran_users_3, [])
            self.assertEqual(wf3.state, HarvestState.COMPLETED)

            # 4. Kiểm tra mốc reset 07:00 sáng giờ Việt Nam (06:59 vẫn là ngày cũ, 07:00 mới sang ngày mới!)
            from datetime import datetime as _dt
            from workflows.harvest_flow import today_date_str

            self.assertEqual(today_date_str(_dt(2026, 12, 5, 23, 55, 0)), "2026-12-05")
            self.assertEqual(today_date_str(_dt(2026, 12, 6, 0, 5, 0)), "2026-12-05")
            self.assertEqual(today_date_str(_dt(2026, 12, 6, 6, 59, 59)), "2026-12-05")
            self.assertEqual(today_date_str(_dt(2026, 12, 6, 7, 0, 0)), "2026-12-06")

            cp_tomorrow = load_tab_checkpoint(cp_json, "emulator-5554", today="2099-01-01")
            self.assertEqual(cp_tomorrow["done"], {})

            # 5. Reset riêng tab emulator-5554 -> làm trống done của tab này
            reset_tab_checkpoint(cp_json, "emulator-5554", csv_label="accounts-1-36-tab0.csv")
            cp_after_reset = load_tab_checkpoint(cp_json, "emulator-5554")
            self.assertEqual(cp_after_reset["done"], {})

    def test_manual_done_toggle_range_and_per_tab_failed_csv_isolation(self) -> None:
        """Tick Done thủ công từng acc / theo khoảng + tách riêng file lỗi theo tên CSV gốc từng tab (tab0_fail vs tab1_fail)!"""
        import web_server
        from workflows.harvest_flow import record_failed_account

        with tempfile.TemporaryDirectory() as tmp:
            orig_data = web_server.DATA_DIR
            orig_acc = web_server.ACCOUNTS_CSV_PATH
            orig_res = web_server.RESULTS_CSV_PATH
            orig_fail = web_server.FAILED_ACCOUNTS_CSV_PATH
            orig_cp = web_server.CHECKPOINTS_JSON_PATH
            orig_cfg = web_server.CONFIG_JSON_PATH
            try:
                web_server.DATA_DIR = tmp
                web_server.ACCOUNTS_CSV_PATH = os.path.join(tmp, "accounts.csv")
                web_server.RESULTS_CSV_PATH = os.path.join(tmp, "results.csv")
                web_server.FAILED_ACCOUNTS_CSV_PATH = os.path.join(tmp, "failed_accounts.csv")
                web_server.CHECKPOINTS_JSON_PATH = os.path.join(tmp, "tab_checkpoints.json")
                web_server.CONFIG_JSON_PATH = os.path.join(tmp, "config.json")
                with open(web_server.ACCOUNTS_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
                    f.write("username,password\nshared_acc,p0\n")

                eng = web_server.ControllerEngine(auto_scan=False)
                eng.devices = [
                    {"serial": "emulator-5554", "name": "LDPlayer-0", "online": True, "state": "device"},
                    {"serial": "emulator-5556", "name": "LDPlayer-1", "online": True, "state": "device"},
                ]
                eng.target_serial = "emulator-5554"

                eng.import_accounts_csv(
                    "username,password\na1,p1\na2,p2\na3,p3\n",
                    serial="emulator-5554",
                    filename="accounts-1-36-tab0.csv",
                )
                eng.import_accounts_csv(
                    "username,password\nb1,p1\nb2,p2\n",
                    serial="emulator-5556",
                    filename="accounts-36-70-tab1.csv",
                )

                # Kiểm tra 2 tab có 2 file lỗi hoàn toàn tách biệt theo tên file gốc
                fail0 = eng.get_tab_failed_csv_path("emulator-5554")
                fail1 = eng.get_tab_failed_csv_path("emulator-5556")
                self.assertEqual(os.path.basename(fail0), "accounts-1-36-tab0_fail.csv")
                self.assertEqual(os.path.basename(fail1), "accounts-36-70-tab1_fail.csv")

                record_failed_account(fail0, username="a1", password="p1", status="LOI", last_state="GO_HOME", note="err0")
                record_failed_account(fail1, username="b1", password="p1", status="LOI", last_state="GO_HOME", note="err1")

                eng.target_serial = "emulator-5554"
                st0 = eng.get_state()
                self.assertEqual(st0["failed_csv_file"], "accounts-1-36-tab0_fail.csv")
                self.assertEqual([x["username"] for x in st0["failed_accounts"]], ["a1"])

                eng.target_serial = "emulator-5556"
                st1 = eng.get_state()
                self.assertEqual(st1["failed_csv_file"], "accounts-36-70-tab1_fail.csv")
                self.assertEqual([x["username"] for x in st1["failed_accounts"]], ["b1"])

                # Đánh dấu Done thủ công cho a1 trên tab0 -> tự gỡ a1 khỏi accounts-1-36-tab0_fail.csv nhưng tab1 vẫn giữ b1!
                res_done = eng.set_account_done("a1", True, serial="emulator-5554")
                self.assertTrue(res_done["ok"])

                eng.target_serial = "emulator-5554"
                st0_after = eng.get_state()
                self.assertEqual(st0_after["failed_accounts"], [])
                self.assertEqual(st0_after["checkpoint"]["done_count"], 1)
                self.assertEqual(st0_after["checkpoint"]["next_index"], 2)
                self.assertEqual(st0_after["checkpoint"]["next_username"], "a2")
                self.assertTrue(st0_after["accounts"][0]["done_today"])
                self.assertEqual(st0_after["accounts"][0]["status"], "Xong (Thủ công)")

                # Đánh dấu Done theo khoảng #1 -> #2 trên tab0
                res_rng = eng.mark_accounts_range_done(1, 2, done=True, serial="emulator-5554")
                self.assertTrue(res_rng["ok"])
                self.assertEqual(res_rng["count"], 2)
                st0_rng = eng.get_state()
                self.assertEqual(st0_rng["checkpoint"]["done_count"], 2)
                self.assertEqual(st0_rng["checkpoint"]["next_index"], 3)
                self.assertEqual(st0_rng["checkpoint"]["next_username"], "a3")

                # Giả lập tắt app mở lại -> checkpoint thủ công vẫn còn nguyên, file lỗi tab1 vẫn tách riêng!
                eng_reborn = web_server.ControllerEngine(auto_scan=False)
                eng_reborn.target_serial = "emulator-5554"
                st_reborn = eng_reborn.get_state()
                self.assertEqual(st_reborn["checkpoint"]["done_count"], 2)
                self.assertEqual(st_reborn["checkpoint"]["next_username"], "a3")

                # Bỏ Done a2 -> còn 1/3 xong, kế tiếp quay về #2 (a2)
                eng_reborn.set_account_done("a2", False, serial="emulator-5554")
                st_unmark = eng_reborn.get_state()
                self.assertEqual(st_unmark["checkpoint"]["done_count"], 1)
                self.assertEqual(st_unmark["checkpoint"]["next_username"], "a2")

                # Đánh Done b1 trên tab1, sau đó Reset hôm nay của riêng tab0 -> tab1 vẫn còn 1/2 xong!
                eng_reborn.set_account_done("b1", True, serial="emulator-5556")
                rst0 = eng_reborn.reset_tab_daily_progress("emulator-5554")
                self.assertTrue(rst0["ok"])
                eng_reborn.target_serial = "emulator-5554"
                self.assertEqual(eng_reborn.get_state()["checkpoint"]["done_count"], 0)
                eng_reborn.target_serial = "emulator-5556"
                self.assertEqual(eng_reborn.get_state()["checkpoint"]["done_count"], 1)
            finally:
                web_server.DATA_DIR = orig_data
                web_server.ACCOUNTS_CSV_PATH = orig_acc
                web_server.RESULTS_CSV_PATH = orig_res
                web_server.FAILED_ACCOUNTS_CSV_PATH = orig_fail
                web_server.CHECKPOINTS_JSON_PATH = orig_cp
                web_server.CONFIG_JSON_PATH = orig_cfg

    def test_fish_trap_tutorial_silver_nine_dialogue_hand_and_esc_exit(self) -> None:
        """Tutorial Bẫy cá (Silver Nine): khung thoại kem + sao vàng -> bấm theo bàn tay chỉ dẫn -> hội thoại tiếp -> gửi ESC thoát về Sảnh -> không bấm nhầm Joystick!"""
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            # Tạo mẫu bàn tay trắng chuẩn viền đen để kiểm tra find_tutorial_hand
            hand_tpl = np.full((60, 60, 3), (60, 90, 120), dtype=np.uint8)
            pts = np.array([[46, 8], [54, 16], [32, 46], [16, 40], [22, 26]], dtype=np.int32)
            cv2.fillPoly(hand_tpl, [pts], (255, 255, 255))
            cv2.polylines(hand_tpl, [pts], True, (25, 25, 25), 3)
            cv2.imwrite(os.path.join(tmp, "tutorial_hand.png"), hand_tpl)

            def _make_silver_nine_dialogue() -> np.ndarray:
                c = np.full((540, 960, 3), (120, 110, 100), dtype=np.uint8)
                # Bảng 'Quản lý tất cả bẫy cá' nền sáng phía trên
                cv2.rectangle(c, (135, 65), (825, 415), (210, 210, 210), -1)
                # Hộp thoại NPC màu kem ấm (BGR ~(233, 245, 252) -> HSV H~15, S~19, V~252)
                cv2.rectangle(c, (225, 385), (835, 532), (233, 245, 252), -1)
                # Ngôi sao vàng cam góc dưới phải hộp thoại (BGR ~(60, 175, 245) -> HSV H~18, S~192, V~245)
                cv2.circle(c, (802, 504), 9, (60, 175, 245), -1)
                return c

            # 1. Kiểm tra trực tiếp detector HSV: nhận đúng khung thoại Silver Nine và loại bỏ Sảnh / thẻ BASIC / nền trắng
            self.assertTrue(vision.has_npc_dialogue_box(_make_silver_nine_dialogue()))
            self.assertFalse(vision.has_npc_dialogue_box(np.full((540, 960, 3), (120, 140, 100), dtype=np.uint8)))
            self.assertFalse(vision.has_npc_dialogue_box(np.full((540, 960, 3), (233, 245, 252), dtype=np.uint8)))
            self.assertFalse(vision.has_npc_dialogue_box(np.full((540, 960, 3), (155, 195, 208), dtype=np.uint8)))

            # 2. Mô phỏng end-to-end _state_go_home -> bật Tutorial Bẫy cá (Silver Nine) -> bàn tay chỉ dẫn -> thoại tiếp -> bảng mở tĩnh -> ESC về Sảnh!
            stage = ["lobby_before_phone"]
            esc_calls = [0]
            joystick_downs = [0]
            hand_taps = [0]

            class _FishTrapTutADB:
                def screencap_png(self, serial: str) -> bytes:
                    if stage[0] == "lobby_before_phone":
                        c = np.full((540, 960, 3), (110, 130, 120), dtype=np.uint8)
                        _paste(c, icons["icon_phone"], 880, 260)
                        return _encode_png(c)
                    if stage[0] in ("dialogue_1", "dialogue_2"):
                        return _encode_png(_make_silver_nine_dialogue())
                    if stage[0] == "hand_step":
                        c = np.full((540, 960, 3), (120, 110, 100), dtype=np.uint8)
                        cv2.rectangle(c, (135, 65), (825, 450), (210, 210, 210), -1)
                        # Đặt bàn tay trắng chỉ vào góc trên phải (x~750, y~85) để chắc chắn KHÔNG kích hoạt nhầm đi vào ruộng!
                        _paste(c, hand_tpl, 720, 70)
                        return _encode_png(c)
                    if stage[0] == "panel_wait_esc":
                        c = np.full((540, 960, 3), (120, 110, 100), dtype=np.uint8)
                        cv2.rectangle(c, (135, 65), (825, 450), (210, 210, 210), -1)
                        return _encode_png(c)
                    # lobby_clear
                    c = np.full((540, 960, 3), (110, 130, 120), dtype=np.uint8)
                    _paste(c, icons["icon_phone"], 880, 260)
                    return _encode_png(c)

                def tap(self, serial: str, x: int, y: int) -> None:
                    if stage[0] == "lobby_before_phone" and x >= 850:
                        stage[0] = "dialogue_1"
                        return
                    if stage[0] == "dialogue_1" and y >= 380:
                        stage[0] = "hand_step"
                        return
                    if stage[0] == "hand_step" and 720 <= x <= 800 and 60 <= y <= 140:
                        hand_taps[0] += 1
                        stage[0] = "dialogue_2"
                        return
                    if stage[0] == "dialogue_2" and y >= 380:
                        stage[0] = "panel_wait_esc"
                        return

                def keyevent(self, serial: str, keycode: str) -> None:
                    if keycode == "KEYCODE_BACK":
                        esc_calls[0] += 1
                        if stage[0] == "panel_wait_esc":
                            stage[0] = "lobby_clear"

                def touch_down(self, serial: str, x: int, y: int) -> None:
                    joystick_downs[0] += 1

                def touch_move(self, serial: str, x: int, y: int) -> None:
                    pass

                def touch_up(self, serial: str, x: int, y: int) -> None:
                    pass

            cfg = HarvestConfig(
                poll_interval_sec=0.02,
                farm_tutorial_settle_sec=0.05,
                templates_dir=tmp,
            )
            wf = HarvestWorkflow(
                adb=_FishTrapTutADB(),
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
            )
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.05))
            prog = AccountProgress(index=1, username="fish_tut_acc")

            # Mở Điện thoại -> phát hiện ngay Tutorial Bẫy cá (Silver Nine)!
            hit_tut = wf._state_go_home(prog)
            self.assertTrue(hit_tut)
            self.assertEqual(stage[0], "dialogue_1")

            # Chạy vòng vượt Tutorial: thoại 1 -> bấm bàn tay -> thoại 2 -> ESC thoát ra Sảnh!
            ok, reason = wf._state_farm_tutorial(prog)
            self.assertTrue(ok, reason)
            self.assertEqual(stage[0], "lobby_clear")
            self.assertEqual(hand_taps[0], 1)
            self.assertGreaterEqual(esc_calls[0], 1)
            self.assertEqual(joystick_downs[0], 0)  # Tuyệt đối không đè nhầm Joystick trong Tutorial Bẫy cá!

    def test_min_account_duration_holds_before_logout_and_supports_instant_stop(self) -> None:
        """Acc xong sớm hơn min_account_duration_sec -> giữ phiên tới đủ giờ mới gọi _state_logout, và vẫn dừng tức thì khi bấm Stop!"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = HarvestConfig(
                min_account_duration_sec=1,
                results_csv=os.path.join(tmp, "r.csv"),
                failed_accounts_csv=os.path.join(tmp, "f.csv"),
                checkpoint_json=os.path.join(tmp, "cp.json"),
                templates_dir=tmp,
            )
            acc = AccountRecord(index=1, username="fast_acc", password="p1")
            prog = AccountProgress(index=1, username="fast_acc")

            # 1. Xong sớm (0s < 1s) -> phải giữ đủ ~1s rồi mới thoát ra để logout
            wf = HarvestWorkflow(adb=None, serial="emulator-5554", config=cfg, stop_event=threading.Event())
            wf._account_start_ts = time.monotonic()
            t0 = time.monotonic()
            wf._wait_min_account_duration(acc, prog)
            elapsed = time.monotonic() - t0
            self.assertGreaterEqual(elapsed, 0.90)

            # 2. Đang giữ phiên dài (360s) nhưng bấm Stop -> dừng tức thì (< 0.5s)!
            stop_ev = threading.Event()
            cfg_long = HarvestConfig(min_account_duration_sec=360, templates_dir=tmp)
            wf2 = HarvestWorkflow(adb=None, serial="emulator-5554", config=cfg_long, stop_event=stop_ev)
            wf2._account_start_ts = time.monotonic()
            threading.Timer(0.15, stop_ev.set).start()
            t1 = time.monotonic()
            with self.assertRaises(Exception):
                wf2._wait_min_account_duration(acc, prog)
            self.assertLess(time.monotonic() - t1, 0.8)

    def test_little_mouse_detector_and_full_event_scan_without_early_exit(self) -> None:
        """Sự kiện Chuột nhỏ xin chào: nhận đúng ô sáng (kể cả ngày 7) và thiếu 1 sự kiện KHÔNG thoát sớm khỏi bảng Sự kiện!"""
        # 1. Kiểm tra detector find_little_mouse_claimable_tile (đúng lưới 2x3 + ổ khóa góc trên-phải như game thật)
        def _make_mouse_board(claimed_days: Tuple[int, ...], locked_days: Tuple[int, ...], day7_ready: bool = False) -> np.ndarray:
            c = np.full((540, 960, 3), (120, 175, 220), dtype=np.uint8)
            cols = [(0.3260, 0.4354), (0.4448, 0.5531), (0.5625, 0.6729)]
            rows = [(0.3741, 0.6222), (0.6537, 0.9019)]
            for r_i, (ry1, ry2) in enumerate(rows):
                y1, y2 = int(540 * ry1), int(540 * ry2)
                for c_i, (cx1, cx2) in enumerate(cols):
                    day = r_i * 3 + c_i + 1
                    x1, x2 = int(960 * cx1), int(960 * cx2)
                    if day in claimed_days:
                        # Đã nhận: nền tối xám mờ + dấu sao nâu (V thấp)
                        cv2.rectangle(c, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (100, 110, 125), -1)
                    elif day in locked_days:
                        # Đang khóa: nền trắng sáng + ổ khóa tròn màu xám đậm góc trên-phải
                        cv2.rectangle(c, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (242, 248, 252), -1)
                        cv2.circle(c, (x2 - 8, y1 + 12), 14, (115, 115, 115), -1)
                    else:
                        # Ô hôm nay sẵn nhận: nền trắng sáng, KHÔNG có ổ khóa xám
                        cv2.rectangle(c, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (242, 248, 252), -1)
                        cv2.circle(c, ((x1 + x2) // 2, (y1 + y2) // 2), 20, (60, 210, 255), -1)
            # Cột Ngày 7 (Trứng chuột): nền sáng + khung cam sáng nếu sẵn sàng, tối nếu chưa
            if day7_ready:
                cv2.rectangle(c, (int(960 * 0.70), int(540 * 0.56)), (int(960 * 0.94), int(540 * 0.90)), (240, 248, 255), -1)
                cv2.rectangle(c, (int(960 * 0.73), int(540 * 0.78)), (int(960 * 0.91), int(540 * 0.88)), (40, 145, 245), -1)
            else:
                cv2.rectangle(c, (int(960 * 0.70), int(540 * 0.56)), (int(960 * 0.94), int(540 * 0.90)), (110, 115, 125), -1)
            return c

        m_day2 = vision.find_little_mouse_claimable_tile(_make_mouse_board(claimed_days=(1,), locked_days=(3, 4, 5, 6)))
        self.assertIsNotNone(m_day2)
        assert m_day2 is not None
        self.assertEqual(m_day2.label, "little_mouse_day_2")

        m_none = vision.find_little_mouse_claimable_tile(_make_mouse_board(claimed_days=(1,), locked_days=(2, 3, 4, 5, 6)))
        self.assertIsNone(m_none)

        m_day7 = vision.find_little_mouse_claimable_tile(_make_mouse_board(claimed_days=(1, 2, 3, 4, 5, 6), locked_days=(), day7_ready=True))
        self.assertIsNotNone(m_day7)
        assert m_day7 is not None
        self.assertEqual(m_day7.label, "little_mouse_day_7")

        # 2. Kiểm tra FSM quét HẾT tất cả sự kiện đang bật dù 1 sự kiện không tồn tại (KHÔNG thoát sớm!)
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            adb.stage = "lobby"
            orig_sc, orig_tp = adb.screencap_png, adb.tap
            active_tab = ["none"]
            mouse_left = [1]
            xmas_left = [1]
            event_opens = [0]

            def _sc(serial: str) -> bytes:
                if adb.stage == "lobby":
                    c = vision.decode_png(orig_sc(serial))
                    _paste(c, icons["icon_event"], 805, 55)
                    return _encode_png(c)
                if adb.stage == "event_panel":
                    if active_tab[0] == "mouse":
                        c = _make_mouse_board(
                            claimed_days=(1,) if mouse_left[0] > 0 else (1, 2),
                            locked_days=(3, 4, 5, 6),
                        )
                    else:
                        c = np.full((540, 960, 3), (120, 175, 110), dtype=np.uint8)
                        if active_tab[0] == "xmas" and xmas_left[0] > 0:
                            cv2.rectangle(c, (728, 133), (814, 202), (255, 255, 255), -1)
                            cv2.rectangle(c, (736, 141), (806, 194), (140, 165, 245), -1)
                    _paste(c, icons["btn_close_x"], 900, 35)
                    cv2.rectangle(c, (0, 60), (250, 540), (240, 240, 240), -1)
                    # Chỉ có Chuột nhỏ và Giáng Sinh — cố tình KHÔNG có Đồng tuyết & Lớn nhanh như thổi!
                    _paste(c, icons["event_little_mouse"], 30, 120)
                    _paste(c, icons["event_christmas_calendar"], 30, 305)
                    return _encode_png(c)
                return orig_sc(serial)

            def _tp(serial: str, x: int, y: int) -> None:
                if adb.stage == "lobby" and 790 <= x <= 865 and 40 <= y <= 115:
                    event_opens[0] += 1
                    adb.stage = "event_panel"
                    return
                if adb.stage == "event_panel":
                    if x > 860 and y < 80:
                        adb.stage = "lobby"
                        return
                    if x < 240 and 100 <= y <= 190:
                        active_tab[0] = "mouse"
                        return
                    if x < 240 and 290 <= y <= 370:
                        active_tab[0] = "xmas"
                        return
                    if active_tab[0] == "mouse" and mouse_left[0] > 0 and 420 <= x <= 540 and 200 <= y <= 345:
                        mouse_left[0] -= 1
                        adb._after_ok_stage = "event_panel"
                        adb.stage = "reward_ok"
                        return
                    if active_tab[0] == "xmas" and xmas_left[0] > 0 and 715 <= x <= 825 and 120 <= y <= 215:
                        xmas_left[0] -= 1
                        adb._after_ok_stage = "event_panel"
                        adb.stage = "reward_ok"
                        return
                    return
                orig_tp(serial, x, y)

            adb.screencap_png = _sc
            adb.tap = _tp

            cfg = CheckinConfig(
                poll_interval_sec=0.01,
                lobby_settle_sec=0.03,
                enable_wheel=False,
                enable_mail=False,
                enable_daily_quests=False,
                enable_today_gift=False,
                enable_little_mouse_event=True,
                enable_snowfield_event=True,     # KHÔNG tồn tại trong bảng -> phải bỏ qua, không thoát bảng!
                enable_christmas_event=True,     # Nằm sau Đồng tuyết -> vẫn phải được kiểm tra & nhận!
                enable_fast_growth_event=True,   # KHÔNG tồn tại -> không gây lỗi!
                enable_play_pass=False,
                enable_shop=False,
                templates_dir=tmp,
            )
            wf = CheckinWorkflow(adb=adb, serial="emulator-5556", config=cfg, stop_event=threading.Event())
            orig_wait = wf._wait
            wf._wait = lambda sec: orig_wait(min(sec, 0.005))

            summary = wf.run([])
            self.assertEqual(summary.status, "Xong")
            self.assertEqual(event_opens[0], 1)
            self.assertEqual(summary.little_mouse_claimed, 1)
            self.assertEqual(summary.christmas_claimed, 1)
            self.assertIn("CN:1", summary.note)
            self.assertIn("GS:1", summary.note)
            self.assertEqual(adb.stage, "lobby")

    def test_glowing_pass_split_open_all_and_tap_to_open_box_dismissal(self) -> None:
        """Kiểm tra tách ô lấp lánh dính liền, bấm 'Mở tất cả' lệch nền, và thoát màn 'Nhấp vào màn hình để mở hộp'."""
        # 1. 2 ô phát sáng dính sát nhau (rộng ~240px) + 1 ô hào quang vàng ấm -> phải tách ra đủ 3 tâm!
        pass_frame = np.full((540, 960, 3), 55, dtype=np.uint8)
        cv2.rectangle(pass_frame, (170, 330), (410, 362), (255, 250, 240), -1)  # 2 ô trắng-lơ dính liền
        cv2.rectangle(pass_frame, (600, 330), (710, 362), (160, 245, 255), -1)  # 1 ô hào quang vàng ấm
        tiles = vision.find_glowing_pass_tiles(pass_frame)
        self.assertEqual(len(tiles), 3)

        # 2. find_open_all_button khớp nút cyan 'Mở tất cả' ngay cả khi nền viền ngoài khác hoàn toàn ảnh mẫu
        with tempfile.TemporaryDirectory() as tmp:
            tpl = np.full((42, 130, 3), (30, 30, 30), dtype=np.uint8)
            cv2.rectangle(tpl, (6, 6), (124, 36), (240, 200, 50), -1)
            cv2.rectangle(tpl, (26, 14), (104, 28), (255, 255, 255), -1)
            tpl_path = os.path.join(tmp, "btn_mail_open_all.png")
            cv2.imwrite(tpl_path, tpl)

            # Dán lõi nút lên nền sáng hoàn toàn khác (viền ngoài 220 thay vì 30)
            screen = np.full((540, 960, 3), (210, 220, 230), dtype=np.uint8)
            screen[426:456, 421:539] = tpl[6:36, 6:124]
            m_open = vision.find_open_all_button(screen, tpl_path, threshold=0.66)
            self.assertIsNotNone(m_open)
            assert m_open is not None
            self.assertAlmostEqual(m_open.x, 480, delta=6)

            # 3. _dismiss_rewards_loop xử lý trơn tru: Mở tất cả -> Nhấp màn hình để mở hộp -> OK -> về bảng gốc!
            icons = self._build_all_templates(tmp)
            icons["btn_mail_open_all"] = tpl
            cv2.imwrite(os.path.join(tmp, "btn_mail_open_all.png"), tpl)

            adb = FakeCheckinADBClient(icons)
            seq = ["open_all", "tap_box", "reward_ok", "panel"]
            taps_log: List[Tuple[int, int]] = []

            def _sc_box(serial: str) -> bytes:
                st = seq[0]
                if st == "open_all":
                    c = np.full((540, 960, 3), 20, dtype=np.uint8)
                    _paste(c, tpl, 415, 420)
                    return _encode_png(c)
                if st == "tap_box":
                    # Nền tối mờ + hộp quà rực rỡ ở chính giữa + dòng chữ trắng 'Nhấp vào màn hình để mở hộp' ở dưới
                    c = np.full((540, 960, 3), 24, dtype=np.uint8)
                    cv2.rectangle(c, (400, 200), (560, 340), (70, 200, 255), -1)
                    cv2.rectangle(c, (340, 440), (620, 462), (245, 245, 245), -1)
                    return _encode_png(c)
                if st == "reward_ok":
                    c = np.full((540, 960, 3), 230, dtype=np.uint8)
                    _paste(c, icons["btn_ok_blue"], 440, 430)
                    return _encode_png(c)
                c = np.full((540, 960, 3), 90, dtype=np.uint8)
                _paste(c, icons["btn_close_x"], 880, 40)
                return _encode_png(c)

            def _tp_box(serial: str, x: int, y: int) -> None:
                taps_log.append((x, y))
                st = seq[0]
                if st == "open_all" and 400 <= x <= 560 and 410 <= y <= 470:
                    seq[0] = "tap_box"
                elif st == "tap_box" and 350 <= x <= 610 and 220 <= y <= 490:
                    seq[0] = "reward_ok"
                elif st == "reward_ok" and 420 <= x <= 520 and 410 <= y <= 480:
                    seq[0] = "panel"

            adb.screencap_png = _sc_box
            adb.tap = _tp_box
            wf = CheckinWorkflow(
                adb=adb,
                serial="emulator-5556",
                config=CheckinConfig(poll_interval_sec=0.01, templates_dir=tmp),
                stop_event=threading.Event(),
            )
            orig_w = wf._wait
            wf._wait = lambda s: orig_w(min(s, 0.005))

            handled = wf._dismiss_rewards_loop(
                max_sec=4.0,
                allow_open_all=True,
                return_if_seen=("btn_close_x",),
            )
            self.assertGreaterEqual(handled, 3)
            self.assertEqual(seq[0], "panel")

    def test_global_npc_dialogue_auto_dismiss_across_workflows(self) -> None:
        """Khung thoại NPC giới thiệu content mới (nền kem / trắng, NPC trái / phải) tự động được bấm bỏ qua ở mọi workflow."""
        from workflows.mining_flow import MiningConfig, MiningWorkflow

        # Tạo khung hình có hộp thoại NPC màu trắng-kem + ngôi sao vàng ở góc dưới phải
        npc_frame = np.full((540, 960, 3), (120, 145, 95), dtype=np.uint8)
        cv2.rectangle(npc_frame, (240, 395), (820, 525), (242, 248, 252), -1)
        cv2.circle(npc_frame, (790, 495), 14, (45, 200, 255), -1)  # Sao vàng-cam góc dưới phải
        self.assertTrue(vision.has_npc_dialogue_box(npc_frame))

        # Ảnh nền sáng toàn màn (như bảng thưởng) KHÔNG được nhận nhầm thành khung thoại NPC
        bright_panel = np.full((540, 960, 3), (240, 246, 250), dtype=np.uint8)
        cv2.circle(bright_panel, (790, 495), 14, (45, 200, 255), -1)
        self.assertFalse(vision.has_npc_dialogue_box(bright_panel))

        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            adb = FakeCheckinADBClient(icons)
            taps: List[Tuple[int, int]] = []
            adb.tap = lambda s, x, y: taps.append((x, y))

            c_wf = CheckinWorkflow(adb=adb, serial="e1", config=CheckinConfig(templates_dir=tmp), stop_event=threading.Event())
            c_wf._wait = lambda s: None
            self.assertTrue(c_wf._dismiss_unexpected_popup_if_any(npc_frame))

            h_wf = HarvestWorkflow(adb=adb, serial="e1", config=HarvestConfig(templates_dir=tmp), stop_event=threading.Event())
            h_wf._wait = lambda s: None
            h_wf.state = HarvestState.WALK_INTO_HOUSE
            self.assertTrue(h_wf._dismiss_unexpected_popup_if_any(npc_frame))
            # Ở trạng thái GO_HOME thì nhường cho FARM_TUTORIAL tự xử lý (không nuốt sớm!)
            h_wf.state = HarvestState.GO_HOME
            self.assertFalse(h_wf._dismiss_unexpected_popup_if_any(npc_frame))

            m_wf = MiningWorkflow(adb=adb, serial="e1", config=MiningConfig(templates_dir=tmp), stop_event=threading.Event())
            m_wf._wait = lambda s: None
            self.assertTrue(m_wf._dismiss_unexpected_popup_if_any(npc_frame))
            self.assertGreaterEqual(len(taps), 3)

    def test_tutorial_hand_outline_guard_and_checkin_anti_misclick(self) -> None:
        """find_tutorial_hand chặn vùng trắng trơn không có viền đen, và Checkin không click nhầm HUD góc trên-trái hay lặp vô hạn sau khi tắt hướng dẫn."""
        real_tpl_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "templates",
            "tutorial_hand.png",
        )
        real_hand = cv2.imread(real_tpl_path)
        self.assertIsNotNone(real_hand, "Thiếu templates/tutorial_hand.png thật để test outline guard")
        assert real_hand is not None

        # 1. Vùng giấy trắng phẳng (giống icon 'Nhiệm vụ hàng ngày' không có viền đen quanh ngón tay) -> PHẢI bị loại kể cả threshold=0.72!
        flat_white_screen = np.full((540, 960, 3), (120, 145, 130), dtype=np.uint8)
        cv2.rectangle(flat_white_screen, (18, 108), (88, 178), (242, 244, 248), -1)
        self.assertIsNone(vision.find_tutorial_hand(flat_white_screen, real_tpl_path, threshold=0.72))

        # 2. Dán đúng tutorial_hand.png thật (trắng lõi + viền đen đậm) -> vẫn bắt nét >= 0.90!
        real_screen = np.full((540, 960, 3), (110, 130, 120), dtype=np.uint8)
        _paste(real_screen, real_hand, 430, 230)
        m_real = vision.find_tutorial_hand(real_screen, real_tpl_path, threshold=0.90)
        self.assertIsNotNone(m_real)
        assert m_real is not None
        self.assertGreaterEqual(m_real.score, 0.90)

        # 3. CheckinWorkflow._dismiss_unexpected_popup_if_any:
        #    (a) Sảnh sáng (icon_phone sáng) + khớp bàn tay ở góc trên-trái HUD (x<=16%, y<=42%) -> HỦY cửa sổ, 0 tap!
        #    (b) Lặp lại đúng 1 tọa độ bàn tay (<=14px) -> chỉ tap 1 lần rồi tự hủy, KHÔNG reset timer _last_npc_dialogue_ts!
        with tempfile.TemporaryDirectory() as tmp:
            icons = self._build_all_templates(tmp)
            cv2.imwrite(os.path.join(tmp, "tutorial_hand.png"), real_hand)
            adb = FakeCheckinADBClient(icons)
            taps: List[Tuple[int, int]] = []
            adb.tap = lambda s, x, y: taps.append((x, y))

            wf = CheckinWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=CheckinConfig(templates_dir=tmp),
                stop_event=threading.Event(),
            )
            wf._wait = lambda s: None

            # (a) Sảnh sáng + bàn tay ở góc trên-trái (18, 108) -> không click nhầm!
            lobby_hud_frame = np.full((540, 960, 3), (115, 135, 120), dtype=np.uint8)
            _paste(lobby_hud_frame, icons["icon_phone"], 880, 260)
            _paste(lobby_hud_frame, real_hand, 18, 108)
            wf._last_npc_dialogue_ts = time.monotonic()
            wf._npc_hand_taps = 0
            wf._last_npc_hand_pos = None
            self.assertFalse(wf._dismiss_unexpected_popup_if_any(lobby_hud_frame))
            self.assertEqual(len(taps), 0)
            self.assertEqual(wf._last_npc_dialogue_ts, 0.0)

            # (b) Màn tối (không có icon_phone sáng) + bàn tay ở giữa (430, 230):
            #     Lần 1 tap 1 cái và giữ nguyên _last_npc_dialogue_ts; lần 2 trùng tọa độ -> tự hủy không tap tiếp!
            t_start = time.monotonic()
            wf._last_npc_dialogue_ts = t_start
            wf._npc_hand_taps = 0
            wf._last_npc_hand_pos = None
            self.assertTrue(wf._dismiss_unexpected_popup_if_any(real_screen))
            self.assertEqual(len(taps), 1)
            self.assertEqual(wf._last_npc_dialogue_ts, t_start, "Không được reset lại _last_npc_dialogue_ts gây kẹt vô hạn!")
            self.assertFalse(wf._dismiss_unexpected_popup_if_any(real_screen))
            self.assertEqual(len(taps), 1)
            self.assertEqual(wf._last_npc_dialogue_ts, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
