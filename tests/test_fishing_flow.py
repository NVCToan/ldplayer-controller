"""Unit test toàn diện cho Chức năng C — Tự động Câu cá & AI Lọc bóng 5 Map (YOLO26 ONNX + FishingWorkflow FSM)."""
from __future__ import annotations

import os
import threading
import unittest
from typing import List, Tuple

import cv2
import numpy as np

import vision
import web_server
from workflows.fishing_flow import (
    FishingConfig,
    FishingState,
    FishingWorkflow,
    _NetworkReloadNeeded,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES_DIR = os.path.join(ROOT, "templates")
FISHING_MODELS_DIR = os.path.join(ROOT, "models", "fishing")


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


def _make_water_frame(
    with_bite: bool = False,
    with_rod_x: bool = True,
    with_hud: bool = True,
    with_fish_appear: bool = False,
) -> np.ndarray:
    img = np.full((540, 960, 3), (175, 130, 35), dtype=np.uint8)
    if with_hud:
        _paste_tpl(img, "icon_phone", 895, 210)
    if with_rod_x:
        _paste_tpl(img, "btn_mine_unequip_x", 718, 392)
    if with_bite:
        # Vẽ dấu chấm than '!' đỏ-cam viền trắng chuẩn Play Together NGAY TRÊN ĐẦU NHÂN VẬT (480, 170)
        cv2.rectangle(img, (471, 142), (489, 198), (255, 255, 255), -1)
        cv2.rectangle(img, (475, 146), (485, 178), (35, 60, 245), -1)  # thân dọc đỏ-cam
        cv2.circle(img, (480, 189), 5, (35, 60, 245), -1)             # chấm tròn dưới
        # Vẽ thanh tên & đầu nhân vật ngay bên dưới dấu '!' (giống trong game)
        cv2.rectangle(img, (438, 205), (522, 222), (30, 35, 40), -1)
        cv2.putText(img, "Player1", (446, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 240, 120), 1)
        cv2.circle(img, (480, 246), 19, (65, 55, 50), -1)
        cv2.circle(img, (474, 244), 4, (230, 230, 230), -1)
        cv2.circle(img, (486, 244), 4, (230, 230, 230), -1)
    if with_fish_appear:
        # Vẽ dấu '!' trên mặt nước phẳng (không có đầu nhân vật bên dưới) -> chỉ báo cá xuất hiện
        cv2.rectangle(img, (341, 192), (359, 248), (255, 255, 255), -1)
        cv2.rectangle(img, (345, 196), (355, 228), (35, 60, 245), -1)
        cv2.circle(img, (350, 239), 5, (35, 60, 245), -1)
    return img


def _make_catch_popup(
    play_plus: bool = False,
    rarity: str = "",
    cy_offset: int = 0,
    with_crown: bool = False,
) -> np.ndarray:
    img = _make_water_frame(with_bite=False, with_rod_x=False)
    cv2.rectangle(img, (570, 45), (945, 505), (255, 255, 255), -1)
    if rarity:
        cx, cy, r = 771, 158 + cy_offset, 46
        if rarity == "vvip_grad":
            # Gradient động VVIP pha mạnh (top-left hồng tím -> bottom-right xanh cyan)
            ys, xs = np.mgrid[0:540, 0:960]
            mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= r ** 2
            t = np.clip(((xs - (cx - r)) + (ys - (cy - r))) / float(4 * r), 0.0, 1.0)
            tl = np.array([255.0, 175.0, 232.0])  # hồng tím BGR
            br = np.array([250.0, 228.0, 148.0])  # xanh cyan sáng BGR
            for ch in range(3):
                vals = (tl[ch] * (1.0 - t) + br[ch] * t).astype(np.uint8)
                img[:, :, ch][mask] = vals[mask]
        else:
            bgr_map = {
                "white": (196, 221, 229),      # kem/be nhạt thực tế Play Together
                "green": (102, 228, 163),      # xanh lá mạ thực tế
                "blue": (217, 187, 79),        # xanh dương cyan thực tế
                "purple": (233, 158, 236),     # hồng tím orchid thực tế
                "vvip_flat": (255, 187, 165),  # VVIP ở pha phẳng nhất trong chu kỳ
            }
            cv2.circle(img, (cx, cy), r, bgr_map[rarity], -1)
        # Vẽ thân cá ở tâm vòng tròn (khác màu nền)
        cv2.ellipse(img, (cx, cy), (24, 11), 0, 0, 360, (210, 130, 30), -1)
        if with_crown:
            # Vẽ vương miện vàng ở đỉnh 12h ngay mép trên vòng tròn (khớp y=108..124 trên ảnh thật)
            cv2.rectangle(img, (cx - 12, cy - r - 2), (cx + 12, cy - r + 12), (35, 195, 245), -1)
    if play_plus:
        # 3 nút: Bán ngay (xanh lá) + Bảo quản (xanh dương) + Khoe (vàng)
        cv2.rectangle(img, (585, 425), (695, 485), (75, 200, 60), -1)
        cv2.rectangle(img, (708, 425), (840, 485), (245, 190, 40), -1)
        cv2.rectangle(img, (852, 425), (930, 485), (30, 195, 250), -1)
    else:
        cv2.rectangle(img, (615, 425), (765, 485), (245, 190, 40), -1)
        cv2.rectangle(img, (775, 425), (925, 485), (30, 195, 250), -1)
    return img


def _make_confirm_sell_dialog() -> np.ndarray:
    """Giả lập hộp thoại 'Xác nhận bán' cá vương miện / level cao (960x540)."""
    img = np.full((540, 960, 3), (65, 58, 68), dtype=np.uint8)
    cv2.rectangle(img, (212, 82), (748, 464), (255, 255, 255), -1)
    # Nút cam 'Không' (trái) & nút xanh dương 'Xác nhận' (phải) cùng hàng
    cv2.rectangle(img, (284, 380), (464, 438), (38, 150, 248), -1)
    cv2.rectangle(img, (498, 380), (678, 438), (242, 194, 58), -1)
    return img


class FakeFishingADB:
    def __init__(self) -> None:
        self.taps: List[Tuple[int, int]] = []
        self.keys: List[str] = []

    def get_foreground_package(self, serial: str) -> str:
        return "com.vng.playtogether"

    def screencap_png(self, serial: str) -> bytes:
        return _encode_png(_make_water_frame())

    def tap(self, serial: str, x: int, y: int) -> None:
        self.taps.append((x, y))

    def keyevent(self, serial: str, keycode: str) -> None:
        self.keys.append(keycode)


class TestFishingVisionAndFSM(unittest.TestCase):
    def test_fishing_onnx_models_discovery_and_inference(self):
        models = vision.list_fishing_models(FISHING_MODELS_DIR)
        names = [m["name"] for m in models]
        for expected in ("all", "camping", "mall", "moon-village", "sewer"):
            self.assertIn(expected, names, f"Thiếu model câu cá {expected}.onnx trong models/fishing/")
        # Chạy thử suy luận 320x320 trên ảnh nước trống với model all.onnx
        res = vision.find_fishing_shadows_onnx(
            _make_water_frame(),
            model_name="all",
            models_dir=FISHING_MODELS_DIR,
            conf_threshold=0.45,
        )
        self.assertIsNotNone(res)
        self.assertIsInstance(res, list)

    def test_exclamation_bite_and_catch_buttons_detectors(self):
        # 1. Không có dấu '!' -> None (chống dương tính giả trên mặt nước + HUD)
        clean_water = _make_water_frame(with_bite=False)
        self.assertIsNone(vision.find_fishing_exclamation_mark(clean_water))

        # 2. Có dấu '!' cá cắn -> bắt trúng ngay tâm (480, 170)
        bite_fr = _make_water_frame(with_bite=True)
        m_bite = vision.find_fishing_exclamation_mark(bite_fr)
        self.assertIsNotNone(m_bite, "Phải bắt được dấu chấm than '!' cá cắn!")
        self.assertAlmostEqual(m_bite.x, 480, delta=12)
        self.assertAlmostEqual(m_bite.y, 170, delta=18)

        # 3. Thẻ bắt cá thường (2 nút) vs Play Plus (3 nút có 'Bán ngay')
        b_norm = vision.find_fishing_catch_buttons(_make_catch_popup(play_plus=False))
        self.assertIsNotNone(b_norm)
        self.assertIsNotNone(b_norm["store"])
        self.assertIsNone(b_norm["sell_now"])

        b_plus = vision.find_fishing_catch_buttons(_make_catch_popup(play_plus=True))
        self.assertIsNotNone(b_plus)
        self.assertIsNotNone(b_plus["store"])
        self.assertIsNotNone(b_plus["sell_now"])
        self.assertLess(b_plus["sell_now"].x, b_plus["store"].x)

    def test_fishing_fsm_shadow_filter_skip_then_bite_and_sell_now(self):
        """
        AI lọc bóng bỏ bóng nhỏ `shadow-1` (bấm nút KÉO 845,424 để thu cần),
        lượt 2 gặp '!' trên mặt nước (Cá xuất hiện -> KHÔNG giật sớm!), giữ bóng vây `shadow-s5`,
        tới khi nổ '!' trên đầu nhân vật -> bấm nút KÉO (845, 424) -> thẻ Play Plus bấm 'Bán ngay'!
        """
        adb = FakeFishingADB()
        cfg = FishingConfig(
            rod_slot=2,
            model_name="all",
            enable_shadow_filter=True,
            allowed_shadows=["shadow-5", "shadow-6", "shadow-7", "shadow-s5"],
            catch_action="sell_now",
            max_fish=1,
            shadow_scan_interval_sec=0.01,
            skip_confirm_hits=2,
            cast_x=763,
            cast_y=336,
            reel_x=845,
            reel_y=424,
            auto_reboot_ram_percent=0.0,
            auto_reboot_interval_min=0.0,
            templates_dir=TEMPLATES_DIR,
            models_dir=FISHING_MODELS_DIR,
        )
        wf = FishingWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
        wf._wait = lambda sec: wf._check_stop()

        idle_fr = _make_water_frame(with_bite=False, with_rod_x=True, with_hud=True)
        fish_wait_fr = _make_water_frame(with_bite=False, with_rod_x=False, with_hud=False)
        fish_appear_fr = _make_water_frame(with_bite=False, with_rod_x=False, with_hud=False, with_fish_appear=True)
        bite_fr = _make_water_frame(with_bite=True, with_rod_x=False, with_hud=False)
        catch_plus_fr = _make_catch_popup(play_plus=True)

        # Kiểm tra bộ phân loại: '!' trên mặt nước -> fish_appear (bite=None); '!' trên đầu nhân vật -> bite!
        cls_appear = vision.classify_fishing_exclamations(fish_appear_fr, use_ai=False)
        self.assertIsNone(cls_appear["bite"], "Dấu '!' trên mặt nước không được nhận nhầm là cá cắn!")
        self.assertIsNotNone(cls_appear["fish_appear"], "Phải nhận diện được dấu '!' cá xuất hiện trên mặt nước!")

        cls_bite = vision.classify_fishing_exclamations(bite_fr, use_ai=False)
        self.assertIsNotNone(cls_bite["bite"], "Phải nhận diện được dấu '!' cá cắn trên đầu nhân vật!")

        # Chuỗi frame fast:
        # Lượt 1: confirm vào FISHING -> 2 nhịp thấy bóng nhỏ shadow-1 -> bấm (845, 424) thu cần -> đợi về IDLE
        # Lượt 2: confirm vào FISHING -> thấy '!' cá xuất hiện (KHÔNG giật!) -> thấy bóng vây shadow-s5 -> thấy '!' đầu nhân vật -> kéo (845, 424) -> thẻ Play Plus -> về IDLE
        fast_seq = iter([
            fish_wait_fr,     # confirm cast 1
            fish_wait_fr,     # shadow-1 hit 1
            fish_wait_fr,     # shadow-1 hit 2 -> skip & tap reel (845, 424)
            idle_fr,          # _wait_until_idle sau khi skip
            fish_wait_fr,     # confirm cast 2
            fish_appear_fr,   # cá xuất hiện (KHÔNG kéo!) + shadow-s5
            bite_fr,          # cá cắn trên đầu nhân vật -> tap reel (845, 424)
            catch_plus_fr,    # thẻ bắt cá Play Plus -> bấm 'Bán ngay'
            idle_fr,          # _wait_until_idle sau khi bấm 'Bán ngay'
        ])
        shadow_seq = iter([
            [vision.MatchResult(x=460, y=310, w=32, h=20, score=0.88, label="shadow-1")],
            [vision.MatchResult(x=462, y=312, w=32, h=20, score=0.90, label="shadow-1")],
            [vision.MatchResult(x=470, y=300, w=68, h=42, score=0.92, label="shadow-s5")],
        ])
        wf._capture_bgr_fast = lambda: next(fast_seq, idle_fr)
        wf._capture_bgr = lambda check_crash=True: idle_fr

        orig_find_shadows = vision.find_fishing_shadows_onnx
        import workflows.fishing_flow as ff_mod
        orig_mono = ff_mod.time.monotonic
        fake_t = [100.0]

        def step_t():
            fake_t[0] += 0.50
            return fake_t[0]

        try:
            vision.find_fishing_shadows_onnx = lambda *a, **kw: next(shadow_seq, [])
            ff_mod.time.monotonic = step_t
            summary = wf.run()
        finally:
            vision.find_fishing_shadows_onnx = orig_find_shadows
            ff_mod.time.monotonic = orig_mono

        self.assertEqual(summary.status, "Xong")
        self.assertEqual(summary.casts_done, 2)
        self.assertEqual(summary.shadows_skipped, 1)
        self.assertEqual(summary.fish_appeared, 1)
        self.assertEqual(summary.fish_caught, 1)
        self.assertEqual(summary.fish_sold, 1)
        self.assertEqual(summary.last_shadow, "shadow-s5")
        # Xác nhận đã bấm đúng nút Quăng (763, 336) 2 lần và nút Kéo (845, 424) 2 lần (1 bỏ bóng + 1 kéo cá)!
        self.assertEqual(adb.taps.count((763, 336)), 2)
        self.assertEqual(adb.taps.count((845, 424)), 2)

    def test_fishing_multi_pull_tug_of_war_and_idle_recast(self):
        """
        Kiểm tra 2 tình huống thực chiến quan trọng:
        1. Đang câu mà tự về trạng thái RẢNH (IDLE) -> lập tức quăng lại (không chờ timeout thừa!).
        2. Cá có thanh máu (dằn co 3 đợt kéo): mỗi lần xuất hiện '!' trên đầu nhân vật -> bấm kéo tiếp (845, 424)
           cho đến khi hiện thẻ bắt cá mới dừng!
        """
        adb = FakeFishingADB()
        cfg = FishingConfig(
            rod_slot=2,
            enable_shadow_filter=False,
            catch_action="store",
            max_fish=1,
            cast_x=763,
            cast_y=336,
            reel_x=845,
            reel_y=424,
            auto_reboot_ram_percent=0.0,
            auto_reboot_interval_min=0.0,
            templates_dir=TEMPLATES_DIR,
            models_dir=FISHING_MODELS_DIR,
        )
        wf = FishingWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
        wf._wait = lambda sec: wf._check_stop()

        idle_fr = _make_water_frame(with_bite=False, with_rod_x=True, with_hud=True)
        fish_wait_fr = _make_water_frame(with_bite=False, with_rod_x=False, with_hud=False)
        bite_fr = _make_water_frame(with_bite=True, with_rod_x=False, with_hud=False)
        catch_fr = _make_catch_popup(play_plus=False)

        fast_seq = iter([
            # Lượt 1: vào FISHING rồi bị về IDLE (2 nhịp liên tiếp) -> thoát ngay để quăng lại!
            fish_wait_fr,  # confirm cast 1
            idle_fr,       # idle hit 1
            idle_fr,       # idle hit 2 -> thoát CAST_AND_WATCH về quăng lại ngay!
            # Lượt 2: cá dằn co 3 đợt kéo!
            fish_wait_fr,  # confirm cast 2
            bite_fr,       # đợt #1: '!' trên đầu nhân vật -> bấm (845, 424)
            fish_wait_fr,  # đang dằn co chờ đợt 2
            bite_fr,       # đợt #2: '!' lại xuất hiện -> bấm kéo tiếp (845, 424)
            fish_wait_fr,  # đang dằn co chờ đợt 3
            bite_fr,       # đợt #3: '!' lại xuất hiện -> bấm kéo tiếp (845, 424)
            catch_fr,      # kéo được cá lên -> bấm 'Bảo quản'
            idle_fr,       # _wait_until_idle
        ])
        wf._capture_bgr_fast = lambda: next(fast_seq, idle_fr)
        wf._capture_bgr = lambda check_crash=True: idle_fr

        import workflows.fishing_flow as ff_mod
        orig_mono = ff_mod.time.monotonic
        fake_t = [500.0]

        def step_t():
            fake_t[0] += 0.65
            return fake_t[0]

        try:
            ff_mod.time.monotonic = step_t
            summary = wf.run()
        finally:
            ff_mod.time.monotonic = orig_mono

        self.assertEqual(summary.status, "Xong")
        self.assertEqual(summary.casts_done, 2)
        self.assertEqual(summary.fish_caught, 1)
        # 2 lần quăng cần (763, 336) và đủ 3 đợt kéo cần dằn co (845, 424)!
        self.assertEqual(adb.taps.count((763, 336)), 2)
        self.assertEqual(adb.taps.count((845, 424)), 3)

    def test_fishing_handles_network_disconnect_and_web_server_config(self):
        """Hộp thoại 'Mạng không ổn định ##4005' trong Câu cá -> bấm OK & ném _NetworkReloadNeeded; và cấu hình C trong web_server hợp lệ."""
        adb = FakeFishingADB()
        wf = FishingWorkflow(
            adb=adb,
            serial="emulator-5554",
            config=FishingConfig(templates_dir=TEMPLATES_DIR, models_dir=FISHING_MODELS_DIR),
            stop_event=threading.Event(),
        )
        wf._wait = lambda sec: wf._check_stop()
        wf.state = FishingState.CAST_AND_WATCH

        fr_net = np.full((540, 960, 3), (45, 42, 52), dtype=np.uint8)
        cv2.rectangle(fr_net, (205, 85), (755, 465), (255, 255, 255), -1)
        cv2.rectangle(fr_net, (390, 384), (566, 446), (245, 195, 50), -1)
        with self.assertRaises(_NetworkReloadNeeded):
            wf._dismiss_unexpected_popup_if_any(fr_net)
        self.assertTrue(any(440 <= tx <= 520 and 385 <= ty <= 445 for tx, ty in adb.taps))

        # Kiểm tra cấu hình Feature C trong ControllerEngine (có cả nút kéo reel_x, reel_y)
        fc = FishingConfig()
        web_server.ControllerEngine._apply_fishing_dict(
            fc,
            {
                "model_name": "camping",
                "rod_slot": 3,
                "catch_action": "sell_now",
                "enable_shadow_filter": True,
                "allowed_shadows": ["shadow-5", "shadow-s6", "invalid_cls"],
                "shadow_conf": 0.55,
                "cast_x": 763,
                "cast_y": 336,
                "reel_x": 845,
                "reel_y": 424,
            },
        )
        self.assertEqual(fc.model_name, "camping")
        self.assertEqual(fc.rod_slot, 3)
        self.assertEqual(fc.catch_action, "sell_now")
        self.assertEqual(fc.allowed_shadows, ["shadow-5", "shadow-s6"])
        self.assertAlmostEqual(fc.shadow_conf, 0.55, places=2)
        self.assertEqual((fc.reel_x, fc.reel_y), (845, 424))

    def test_fishing_bite_onnx_model_inference(self):
        """Model AI bắt dấu '!' `models/fishing_bite.onnx` nạp mượt qua cv2.dnn và phân biệt đúng ảnh thật có/không có '!'."""
        bite_model = vision.preload_fishing_bite_model()
        self.assertIsNotNone(bite_model, "Thiếu models/fishing_bite.onnx hoặc không nạp được qua cv2.dnn!")
        # Không báo dương tính giả trên ảnh mặt nước trống
        self.assertIsNone(vision.find_fishing_bite_onnx(_make_water_frame(with_bite=False), conf_threshold=0.30))

        val_img_dir = os.path.join(ROOT, "fishing_dataset", "yolo_bite_v1", "val", "images")
        val_lbl_dir = os.path.join(ROOT, "fishing_dataset", "yolo_bite_v1", "val", "labels")
        if os.path.isdir(val_img_dir) and os.path.isdir(val_lbl_dir):
            pos_checked = 0
            pos_hits = 0
            neg_checked = 0
            neg_fp = 0
            for fn in sorted(os.listdir(val_img_dir)):
                if not fn.lower().endswith((".jpg", ".png")):
                    continue
                lbl_p = os.path.join(val_lbl_dir, f"{os.path.splitext(fn)[0]}.txt")
                if not os.path.isfile(lbl_p):
                    continue
                with open(lbl_p, "r", encoding="utf-8") as f:
                    has_bite = bool(f.read().strip())
                img = cv2.imread(os.path.join(val_img_dir, fn))
                if img is None:
                    continue
                hit = vision.find_fishing_bite_onnx(img, conf_threshold=0.30) is not None
                if has_bite:
                    pos_checked += 1
                    if hit:
                        pos_hits += 1
                else:
                    neg_checked += 1
                    if hit:
                        neg_fp += 1
            if pos_checked > 0:
                self.assertGreaterEqual(
                    pos_hits / float(pos_checked),
                    0.90,
                    f"AI fishing_bite.onnx bắt dấu '!' quá thấp trên mẫu val ({pos_hits}/{pos_checked})",
                )
            if neg_checked > 0:
                self.assertLessEqual(
                    neg_fp / float(neg_checked),
                    0.10,
                    f"AI fishing_bite.onnx báo nhầm quá cao trên mẫu âm ({neg_fp}/{neg_checked})",
                )

    def test_fish_rarity_5_colors_and_confirm_sell_dialog(self):
        """Phân loại chính xác cả 5 độ hiếm (Trắng, Xanh lá, Xanh dương, Tím, VVIP 2 pha) và hộp thoại Xác nhận bán."""
        # 1. Thẻ trắng trống (chưa có vòng tròn cá) -> None
        self.assertIsNone(vision.classify_fish_rarity(_make_catch_popup(play_plus=True, rarity="")))
        # 2. Đủ 5 độ hiếm (kể cả vương miện ở đỉnh, vòng tròn lệch tâm y, và VVIP cả pha gradient lẫn pha phẳng)
        self.assertEqual(vision.classify_fish_rarity(_make_catch_popup(play_plus=True, rarity="white")), "white")
        self.assertEqual(
            vision.classify_fish_rarity(_make_catch_popup(play_plus=True, rarity="green", with_crown=True)),
            "green",
        )
        self.assertEqual(
            vision.classify_fish_rarity(_make_catch_popup(play_plus=True, rarity="blue", cy_offset=12)),
            "blue",
        )
        self.assertEqual(
            vision.classify_fish_rarity(_make_catch_popup(play_plus=False, rarity="purple", cy_offset=-10)),
            "purple",
        )
        self.assertEqual(
            vision.classify_fish_rarity(_make_catch_popup(play_plus=True, rarity="vvip_grad", with_crown=True)),
            "vvip",
        )
        self.assertEqual(
            vision.classify_fish_rarity(_make_catch_popup(play_plus=True, rarity="vvip_flat")),
            "vvip",
        )

        # 2.5. Nhận diện Vương miện (phân biệt rõ với chữ NEW nằm cao hơn)
        self.assertTrue(vision.has_fish_crown(_make_catch_popup(play_plus=True, rarity="green", with_crown=True)))
        self.assertFalse(vision.has_fish_crown(_make_catch_popup(play_plus=True, rarity="green", with_crown=False)))
        # Vẽ giả chữ NEW vàng cao hơn mép trên vòng tròn 20px (không có vương miện) -> vẫn phải False!
        new_only = _make_catch_popup(play_plus=True, rarity="blue", with_crown=False)
        cv2.rectangle(new_only, (750, 86), (792, 98), (35, 200, 250), -1)
        self.assertFalse(vision.has_fish_crown(new_only))

        # 3. Hộp thoại 'Xác nhận bán' (cá vương miện / level cao)
        dlg = vision.find_fishing_confirm_sell_dialog(_make_confirm_sell_dialog())
        self.assertIsNotNone(dlg)
        self.assertLess(dlg["cancel"].x, dlg["confirm"].x)
        self.assertAlmostEqual(dlg["confirm"].x, 588, delta=12)
        self.assertAlmostEqual(dlg["confirm"].y, 409, delta=12)
        # Không báo nhầm trên mặt nước hay thẻ bắt cá thường
        self.assertIsNone(vision.find_fishing_confirm_sell_dialog(_make_water_frame()))
        self.assertIsNone(vision.find_fishing_confirm_sell_dialog(_make_catch_popup(play_plus=True, rarity="green")))

    def test_crown_fish_two_step_sell_and_rarity_counting_in_fsm(self):
        """
        Kiểm tra FSM Chức năng C:
        - Bán ngay cá vương miện -> bấm 'Bán ngay' rồi tự xác thực bước 2 bấm 'Xác nhận' (không bị popup guard đóng nhầm).
        - Đếm chính xác tổng từng hạng cá (Trắng, Xanh lá, Xanh dương, Tím, VVIP).
        - Nếu hộp 'Xác nhận bán' hiện trễ ở vòng quét sau -> xử lý sạch mà KHÔNG đếm trùng fish_caught!
        """
        adb = FakeFishingADB()
        cfg = FishingConfig(
            catch_action="sell_now",
            templates_dir=TEMPLATES_DIR,
            models_dir=FISHING_MODELS_DIR,
        )
        wf = FishingWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
        wf._wait = lambda sec: wf._check_stop()

        idle_fr = _make_water_frame(with_bite=False, with_rod_x=True, with_hud=True)
        confirm_fr = _make_confirm_sell_dialog()

        # 1. Cá xanh lá vương miện -> Bán ngay -> hiện Xác nhận bán -> bấm Xác nhận -> về IDLE
        seq1 = iter([confirm_fr, idle_fr])
        wf._capture_bgr_fast = lambda: next(seq1, idle_fr)
        res = wf._handle_fishing_popups(_make_catch_popup(play_plus=True, rarity="green", with_crown=True))
        self.assertEqual(res, "catch")
        self.assertEqual(wf.summary.fish_caught, 1)
        self.assertEqual(wf.summary.fish_sold, 1)
        self.assertEqual(wf.summary.crown_caught, 1)
        self.assertEqual(wf.summary.rarity_counts["green"], 1)
        # Đã bấm 'Bán ngay' (~640, 455) và 'Xác nhận' (~588, 409)
        self.assertTrue(any(585 <= x <= 695 and 425 <= y <= 485 for x, y in adb.taps))
        self.assertTrue(any(540 <= x <= 635 and 380 <= y <= 438 for x, y in adb.taps))

        # 2. Hộp thoại 'Xác nhận bán' nằm trong _is_intentional_fishing_ui & xử lý dự phòng không cộng trùng
        self.assertTrue(wf._is_intentional_fishing_ui(confirm_fr))
        res_late = wf._handle_fishing_popups(confirm_fr)
        self.assertEqual(res_late, "confirm_sell")
        self.assertEqual(wf.summary.fish_caught, 1)
        self.assertEqual(wf.summary.fish_sold, 1)

        # 3. Câu thêm 4 màu còn lại (white, blue, purple, vvip) -> đủ cả 5 màu mỗi loại 1 con
        wf._capture_bgr_fast = lambda: idle_fr
        for r_key in ("white", "blue", "purple", "vvip_grad"):
            self.assertEqual(
                wf._handle_fishing_popups(_make_catch_popup(play_plus=True, rarity=r_key)),
                "catch",
            )
        self.assertEqual(wf.summary.fish_caught, 5)
        self.assertEqual(wf.summary.fish_sold, 5)
        self.assertEqual(
            wf.summary.rarity_counts,
            {"white": 1, "green": 1, "blue": 1, "purple": 1, "vvip": 1},
        )

    def test_giant_fish_hp_bar_multicolor_nameplate_and_edge_trigger(self):
        """
        Kiểm tra đầy đủ chế độ Cá khổng lồ (bóng 6, 7) và dấu '!' đa màu trên nền biển:
        - Nhận diện thanh máu đỏ 'Cá khổng lồ' ở đỉnh giữa màn hình.
        - Bắt được dấu '!' MÀU XANH LÁ trên nền biển xanh cyan (nhờ bộ dò tương phản trên thanh tên).
        - Bắt được dấu '!' NHỎ (~6x16px) khi camera zoom xa Cá khổng lồ.
        - Edge-Trigger trong _state_reel_and_collect: dấu '!' lưu lại 2 frame liên tiếp KHÔNG bấm đúp,
          chỉ kéo đợt mới khi '!' tắt rồi xuất hiện lại!
        """
        # 1. Nền biển xanh cyan + thanh tên nhân vật capsule tối có chữ xanh lá (zoom thường)
        ocean = np.full((540, 960, 3), (242, 224, 30), dtype=np.uint8)
        cv2.rectangle(ocean, (565, 248), (653, 264), (70, 95, 75), -1)
        cv2.putText(ocean, "PlayerVIP", (570, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (55, 215, 70), 1)
        # Không có dấu '!' -> None
        self.assertFalse(vision.has_giant_fish_hp_bar(ocean))
        self.assertIsNone(vision.find_exclamation_above_nameplate(ocean, zoomed_out=False))

        # Vẽ dấu '!' MÀU XANH LÁ ngay trên thanh tên nhân vật -> bắt trúng (~1.5ms)
        ocean_green_bite = ocean.copy()
        cv2.rectangle(ocean_green_bite, (606, 206), (616, 232), (80, 235, 110), -1)
        cv2.circle(ocean_green_bite, (611, 240), 4, (80, 235, 110), -1)
        m_np = vision.find_exclamation_above_nameplate(ocean_green_bite, zoomed_out=False)
        self.assertIsNotNone(m_np, "Phải bắt được dấu '!' màu xanh lá trên đầu nhân vật!")
        self.assertEqual(m_np.label, "fish_bite_np")

        # 2. Chế độ zoom xa Cá khổng lồ (thanh máu đỏ ở đỉnh + thanh tên nhỏ 38x7px + dấu '!' nhỏ 6x16px)
        giant_wait = np.full((540, 960, 3), (240, 220, 32), dtype=np.uint8)
        cv2.rectangle(giant_wait, (360, 44), (620, 50), (45, 75, 245), -1)  # thanh máu đỏ Cá khổng lồ
        cv2.rectangle(giant_wait, (665, 270), (703, 277), (65, 92, 72), -1)  # thanh tên nhỏ zoom xa
        cv2.line(giant_wait, (669, 273), (699, 273), (55, 215, 70), 2)       # chữ xanh lá trong thanh tên
        self.assertTrue(vision.has_giant_fish_hp_bar(giant_wait))
        self.assertIsNone(vision.find_exclamation_above_nameplate(giant_wait, zoomed_out=True))

        giant_bite = giant_wait.copy()
        cv2.rectangle(giant_bite, (681, 250), (686, 261), (75, 185, 245), -1)  # thân '!' nhỏ màu vàng-cam
        cv2.rectangle(giant_bite, (681, 263), (686, 266), (75, 185, 245), -1)  # chấm '.' nhỏ
        m_giant = vision.find_exclamation_above_nameplate(giant_bite, zoomed_out=True)
        self.assertIsNotNone(m_giant, "Phải bắt được dấu '!' nhỏ zoom xa khi kéo Cá khổng lồ!")
        self.assertEqual(m_giant.label, "fish_bite_giant")

        # 3. Kiểm tra FSM _state_reel_and_collect với Cá khổng lồ + Edge-Trigger chống bấm đúp
        adb = FakeFishingADB()
        cfg = FishingConfig(
            catch_action="store",
            reel_x=845,
            reel_y=424,
            templates_dir=TEMPLATES_DIR,
            models_dir=FISHING_MODELS_DIR,
        )
        wf = FishingWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
        wf._wait = lambda sec: wf._check_stop()

        catch_vvip = _make_catch_popup(play_plus=False, rarity="vvip_grad")
        idle_fr = _make_water_frame(with_bite=False, with_rod_x=True, with_hud=True)
        seq = iter([
            giant_wait,  # vào trận Cá khổng lồ (bite_cleared=True)
            giant_bite,  # đợt #2 -> KÉO 1 phát!
            giant_bite,  # dấu '!' đợt #2 vẫn còn lưu -> Edge-Trigger KHÔNG được bấm đúp!
            giant_wait,  # dấu '!' tắt -> reset edge-trigger
            giant_bite,  # đợt #3 -> KÉO 1 phát!
            catch_vvip,  # hết máu -> hiện thẻ VVIP -> bấm Bảo quản!
            idle_fr,
        ])
        wf._capture_bgr_fast = lambda: next(seq, idle_fr)

        import workflows.fishing_flow as ff_mod
        orig_mono = ff_mod.time.monotonic
        fake_t = [1000.0]

        def step_t():
            fake_t[0] += 0.50
            return fake_t[0]

        try:
            ff_mod.time.monotonic = step_t
            wf._state_reel_and_collect()
        finally:
            ff_mod.time.monotonic = orig_mono

        # Phải kéo đúng 2 đợt thêm (#2 và #3, KHÔNG bấm đúp!) và đếm 1 cá VVIP!
        self.assertEqual(adb.taps.count((845, 424)), 2)
        self.assertEqual(wf.summary.fish_caught, 1)
        self.assertEqual(wf.summary.rarity_counts["vvip"], 1)

    def test_selective_sell_keep_rules_and_anti_early_pull_guard(self):
        """
        Kiểm tra 2 nâng cấp quan trọng:
        1. Tùy chọn Giữ / Bán cá giống app VIP (theo màu, Vương miện, NEW, Kỷ lục mới):
           - Bán Trắng thường; GIỮ Xanh lá Vương miện, VVIP, cá NEW, cá Kỷ lục mới!
        2. Chống giật sớm vào dấu '!' trên bóng cá khổng lồ: khi thanh tên nhân vật ở x=609,
           dấu '!' trên đầu bóng cá ở x=352 (dù bên dưới có bóng cá + phao tương phản mạnh)
           PHẢI bị is_exclamation_above_character() từ chối (False)!
        """
        adb = FakeFishingADB()
        cfg = FishingConfig(
            catch_action="sell_now",
            sell_rarities=["white", "green"],
            keep_crown=True,
            keep_new=True,
            keep_new_record=True,
            templates_dir=TEMPLATES_DIR,
            models_dir=FISHING_MODELS_DIR,
        )
        wf = FishingWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
        wf._wait = lambda sec: wf._check_stop()
        idle_fr = _make_water_frame(with_bite=False, with_rod_x=True, with_hud=True)
        wf._capture_bgr_fast = lambda: idle_fr

        # 1a. Cá trắng thường -> BÁN NGAY
        white_ok = _make_catch_popup(play_plus=True, rarity="white")
        self.assertEqual(wf._handle_fishing_popups(white_ok), "catch")
        self.assertEqual(wf.summary.fish_sold, 1)

        # 1b. Cá xanh lá Vương miện (keep_crown=True) -> GIỮ (Bảo quản)
        green_crown = _make_catch_popup(play_plus=True, rarity="green", with_crown=True)
        self.assertEqual(wf._handle_fishing_popups(green_crown), "catch")
        self.assertEqual(wf.summary.fish_sold, 1)

        # 1c. Cá VVIP (không nằm trong sell_rarities) -> GIỮ (Bảo quản)
        vvip_card = _make_catch_popup(play_plus=True, rarity="vvip_grad")
        self.assertEqual(wf._handle_fishing_popups(vvip_card), "catch")
        self.assertEqual(wf.summary.fish_sold, 1)

        # 1d. Cá xanh lá có badge NEW vàng viền đỏ (keep_new=True) -> GIỮ
        green_new = _make_catch_popup(play_plus=True, rarity="green")
        cv2.rectangle(green_new, (746, 80), (796, 100), (25, 35, 225), -1)  # viền đỏ NEW
        cv2.rectangle(green_new, (750, 84), (792, 96), (35, 210, 250), -1)  # lõi vàng NEW
        self.assertTrue(vision.has_fish_new_badge(green_new))
        self.assertEqual(wf._handle_fishing_popups(green_new), "catch")
        self.assertEqual(wf.summary.fish_sold, 1)

        # 1e. Cá trắng có dải băng Kỷ lục mới đỏ san hô (keep_new_record=True) -> GIỮ
        white_rec = _make_catch_popup(play_plus=True, rarity="white")
        cv2.rectangle(white_rec, (800, 208), (922, 236), (105, 108, 230), -1)
        self.assertTrue(vision.has_fish_new_record(white_rec))
        self.assertEqual(wf._handle_fishing_popups(white_rec), "catch")
        self.assertEqual(wf.summary.fish_sold, 1)
        self.assertEqual(wf.summary.fish_caught, 5)

        # 2. Anti-early-pull: bóng cá + phao sáng ở x=352, thanh tên nhân vật ở x=609 -> False!
        scene = np.full((540, 960, 3), (235, 215, 35), dtype=np.uint8)
        cv2.rectangle(scene, (565, 248), (653, 264), (65, 90, 72), -1)
        cv2.putText(scene, "PlayerVIP", (570, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (55, 215, 70), 1)
        # Vẽ bóng cá to + phao sáng rực bên dưới dấu '!' ở x=352
        cv2.ellipse(scene, (345, 255), (36, 18), 35, 0, 360, (95, 70, 25), -1)
        cv2.circle(scene, (365, 275), 10, (80, 245, 255), -1)
        m_fish_appear = vision.MatchResult(x=352, y=213, w=12, h=30, score=0.64, label="fish_bite_ai")
        self.assertFalse(
            vision.is_exclamation_above_character(scene, m_fish_appear),
            "Dấu '!' trên bóng cá ở x=352 (lệch thanh tên x=609) tuyệt đối KHÔNG được nhận là cá cắn!",
        )


if __name__ == "__main__":
    unittest.main()
