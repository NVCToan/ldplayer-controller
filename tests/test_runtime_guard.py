"""
Unit tests cho bộ bảo vệ RAM & Watchdog dùng chung (`workflows/runtime_guard.py`)
và tích hợp tự hồi phục OOM / xả RAM VirtualBox trong `MiningWorkflow`.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import vision
from workflows.harvest_flow import is_adb_disconnect_error as harvest_is_disconnect
from workflows.mining_flow import MiningConfig, MiningState, MiningWorkflow
from workflows.runtime_guard import (
    RuntimeHealthGuard,
    is_adb_disconnect_error,
    is_oom_error,
    release_process_memory,
)


class _DummyGuardADB:
    def __init__(self, *, reconnect_ok: bool = False, restart_ok: bool = True) -> None:
        self.reconnect_ok = reconnect_ok
        self.restart_ok = restart_ok
        self.reconnect_calls = 0
        self.boot_checks = 0
        self.restart_calls = 0
        self.launch_calls = 0

    def reconnect_device(self, serial: str) -> bool:
        self.reconnect_calls += 1
        return self.reconnect_ok

    def is_device_boot_completed(self, serial: str) -> bool:
        self.boot_checks += 1
        return self.reconnect_ok

    def restart_ldplayer_instance(self, serial: str, wait_boot_sec: float = 95.0, stop_event=None) -> bool:
        self.restart_calls += 1
        return self.restart_ok

    def launch_app(self, serial: str, package: str) -> None:
        self.launch_calls += 1


class TestRuntimeHealthGuard(unittest.TestCase):
    def test_error_classifiers_and_backward_compat(self) -> None:
        oom_msg = (
            "OpenCV(5.1.0) D:\\a\\opencv-python\\alloc.cpp:73: "
            "error: (-4:Insufficient memory) Failed to allocate 12477624 bytes in function 'OutOfMemoryError'"
        )
        self.assertTrue(is_oom_error(oom_msg))
        self.assertTrue(is_adb_disconnect_error(oom_msg))
        self.assertTrue(harvest_is_disconnect(oom_msg))
        self.assertFalse(is_oom_error("error: device offline"))
        self.assertTrue(is_adb_disconnect_error("error: device offline"))
        self.assertFalse(is_adb_disconnect_error("normal timeout"))

    def test_release_process_memory_clears_vision_caches(self) -> None:
        with vision._TEMPLATE_CACHE_LOCK:
            vision._TEMPLATE_CACHE["__test_tpl__"] = (1, 1, np.zeros((4, 4, 3), dtype=np.uint8))
        with vision._ONNX_NET_LOCK:
            vision._ONNX_NET_CACHE["__test_onnx__"] = (1, 1, object())

        res = release_process_memory(clear_templates=True, clear_onnx=True)
        self.assertGreaterEqual(res["templates_cleared"], 1)
        self.assertGreaterEqual(res["onnx_cleared"], 1)
        self.assertNotIn("__test_tpl__", vision._TEMPLATE_CACHE)
        self.assertNotIn("__test_onnx__", vision._ONNX_NET_CACHE)

    def test_prevent_oom_skips_reboot_if_gc_drops_ram_below_threshold(self) -> None:
        adb = _DummyGuardADB()
        ram_seq = iter([84.0, 72.0])
        logs = []
        guard = RuntimeHealthGuard(
            adb=adb,
            serial="emulator-5560",
            log_fn=lambda msg, lvl: logs.append((lvl, msg)),
            wait_fn=lambda s: None,
            get_ram_percent_fn=lambda: next(ram_seq),
            ram_threshold_percent=80.0,
            clear_onnx_on_cleanup=True,
        )
        self.assertFalse(guard.check_and_prevent_oom())
        self.assertEqual(adb.restart_calls, 0)

    def test_prevent_oom_reboots_on_high_ram_and_respects_cooldown(self) -> None:
        adb = _DummyGuardADB()
        # Lần 1: 86% -> GC xong vẫn 85% -> reboot -> sau reboot còn 81% (giả sử Chrome ăn nền)
        ram_seq = iter([86.0, 85.0, 81.0, 82.0])
        guard = RuntimeHealthGuard(
            adb=adb,
            serial="emulator-5560",
            wait_fn=lambda s: None,
            get_ram_percent_fn=lambda: next(ram_seq),
            ram_threshold_percent=80.0,
            min_reboot_cooldown_sec=120.0,
            clear_onnx_on_cleanup=True,
        )
        self.assertTrue(guard.check_and_prevent_oom())
        self.assertEqual(adb.restart_calls, 1)
        self.assertEqual(adb.launch_calls, 1)
        self.assertEqual(guard.reboots_done, 1)

        # Gọi lại ngay sau đó dù RAM 82% -> bị cooldown chặn không reboot lặp vô tận
        self.assertFalse(guard.check_and_prevent_oom())
        self.assertEqual(adb.restart_calls, 1)

    def test_prevent_oom_reboots_by_unit_count(self) -> None:
        adb = _DummyGuardADB()
        guard = RuntimeHealthGuard(
            adb=adb,
            serial="emulator-5554",
            wait_fn=lambda s: None,
            get_ram_percent_fn=lambda: 45.0,
            ram_threshold_percent=80.0,
            reboot_every_units=2,
            unit_label="acc",
        )
        self.assertFalse(guard.check_and_prevent_oom(count_unit=True))
        self.assertEqual(adb.restart_calls, 0)
        self.assertTrue(guard.check_and_prevent_oom(count_unit=True))
        self.assertEqual(adb.restart_calls, 1)
        self.assertEqual(guard.units_since_reboot, 0)

    def test_recover_from_oom_clears_caches_and_reboots_tab(self) -> None:
        adb = _DummyGuardADB()
        with vision._ONNX_NET_LOCK:
            vision._ONNX_NET_CACHE["__oom_onnx__"] = (1, 1, object())
        guard = RuntimeHealthGuard(
            adb=adb,
            serial="emulator-5560",
            wait_fn=lambda s: None,
            get_ram_percent_fn=lambda: 38.0,
            auto_recover=True,
            max_recoveries=2,
        )
        ok = guard.try_recover_from_error("OpenCV(5.1.0): (-4:Insufficient memory) OutOfMemoryError")
        self.assertTrue(ok)
        self.assertEqual(adb.restart_calls, 1)
        self.assertEqual(adb.launch_calls, 1)
        self.assertNotIn("__oom_onnx__", vision._ONNX_NET_CACHE)

    def test_multi_tab_ram_relief_runs_sequentially_and_skips_second_if_ram_dropped(self) -> None:
        """2 tab cùng thấy RAM >= 75% -> chỉ 1 tab reboot trước; tab 2 đo lại thấy RAM đã mát (<75%) thì bỏ qua!"""
        import time

        state = {"ram": 84.0, "active": 0, "max_active": 0, "reboots": []}
        lock = threading.Lock()

        class SharedRamADB:
            def restart_ldplayer_instance(self, serial: str, wait_boot_sec: float = 110.0, stop_event=None) -> bool:
                with lock:
                    state["active"] += 1
                    state["max_active"] = max(state["max_active"], state["active"])
                    state["reboots"].append(serial)
                time.sleep(0.18)
                with lock:
                    state["ram"] = 46.0  # Tab 1 xả xong làm RAM tụt mạnh dưới 75%
                    state["active"] -= 1
                return True

            def launch_app(self, serial: str, package: str) -> None:
                pass

        adb = SharedRamADB()
        results = {}

        def run_tab(ser: str):
            g = RuntimeHealthGuard(
                adb=adb,
                serial=ser,
                wait_fn=lambda s: None,
                get_ram_percent_fn=lambda: state["ram"],
                ram_threshold_percent=75.0,
            )
            results[ser] = g.check_and_prevent_oom()

        t1 = threading.Thread(target=run_tab, args=("emulator-5556",))
        t2 = threading.Thread(target=run_tab, args=("emulator-5558",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        self.assertEqual(state["max_active"], 1, "Tuyệt đối không được reboot 2 tab song song!")
        self.assertEqual(len(state["reboots"]), 1, "Tab 1 xả RAM xuống 46% rồi thì Tab 2 không cần reboot thừa!")
        self.assertEqual(sum(1 for v in results.values() if v), 1)

    def test_multi_tab_ram_relief_reboots_second_sequentially_if_ram_still_high(self) -> None:
        """Nếu Tab 1 xả xong mà RAM vẫn >= 75% -> tới lượt Tab 2 xả tuần tự (không bao giờ chồng chéo!)."""
        import time

        state = {"ram": 88.0, "active": 0, "max_active": 0, "reboots": []}
        lock = threading.Lock()

        class HeavyRamADB:
            def restart_ldplayer_instance(self, serial: str, wait_boot_sec: float = 110.0, stop_event=None) -> bool:
                with lock:
                    state["active"] += 1
                    state["max_active"] = max(state["max_active"], state["active"])
                    state["reboots"].append(serial)
                time.sleep(0.15)
                with lock:
                    state["ram"] = 78.0 if len(state["reboots"]) == 1 else 42.0
                    state["active"] -= 1
                return True

            def launch_app(self, serial: str, package: str) -> None:
                pass

        adb = HeavyRamADB()
        results = {}

        def run_tab(ser: str):
            g = RuntimeHealthGuard(
                adb=adb,
                serial=ser,
                wait_fn=lambda s: None,
                get_ram_percent_fn=lambda: state["ram"],
                ram_threshold_percent=75.0,
            )
            results[ser] = g.check_and_prevent_oom()

        t1 = threading.Thread(target=run_tab, args=("emulator-5556",))
        t2 = threading.Thread(target=run_tab, args=("emulator-5558",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        self.assertEqual(state["max_active"], 1, "Tuyệt đối không được reboot 2 tab song song!")
        self.assertEqual(len(state["reboots"]), 2, "Cả 2 tab phải lần lượt xả RAM khi RAM vẫn >= 75%!")
        self.assertEqual(sum(1 for v in results.values() if v), 2)


class TestMiningWorkflowOOMRecovery(unittest.TestCase):
    def test_mining_recovers_from_opencv_oom_and_completes_goal(self) -> None:
        adb = _DummyGuardADB()
        logs = []
        cfg = MiningConfig(
            max_rocks=1,
            auto_reboot_ram_percent=0.0,
            auto_reboot_interval_min=0.0,
            auto_recover_disconnect=True,
        )
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5554",
            config=cfg,
            stop_event=threading.Event(),
            log_cb=lambda msg, ser, lvl: logs.append((lvl, msg)),
        )
        wf._wait = lambda s: None
        wf._ensure_game_foreground = lambda force_check=False: None
        wf._wait_lobby_ready_after_relaunch = lambda timeout_sec=80.0: None
        teleports = []
        wf._state_teleport_zone = lambda zone: teleports.append(zone)

        search_calls = {"n": 0}

        def fake_search():
            wf._set_state(MiningState.SEARCH_ROCK)
            search_calls["n"] += 1
            if search_calls["n"] == 1:
                raise RuntimeError(
                    "OpenCV(5.1.0) alloc.cpp:73: error: (-4:Insufficient memory) "
                    "Failed to allocate 12477624 bytes in function 'OutOfMemoryError'"
                )
            return vision.MatchResult(x=480, y=320, w=80, h=80, score=0.9, label="yolo_rock_hit")

        def fake_mine(rock):
            wf._set_state(MiningState.APPROACH_AND_MINE)
            wf.summary.rocks_mined += 1

        wf._state_search_rock = fake_search
        wf._state_approach_and_mine = fake_mine

        summary = wf.run()
        self.assertEqual(summary.status, "Xong")
        self.assertEqual(summary.rocks_mined, 1)
        self.assertEqual(adb.restart_calls, 1)
        self.assertEqual(adb.launch_calls, 1)
        # Phải tele lại khu sau khi reboot hồi phục
        self.assertEqual(len(teleports), 2)

    def test_mining_logs_real_failed_state_not_completed(self) -> None:
        adb = _DummyGuardADB()
        logs = []
        cfg = MiningConfig(
            max_rocks=1,
            auto_reboot_ram_percent=0.0,
            auto_reboot_interval_min=0.0,
            auto_recover_disconnect=False,
        )
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5554",
            config=cfg,
            stop_event=threading.Event(),
            log_cb=lambda msg, ser, lvl: logs.append((lvl, msg)),
        )
        wf._wait = lambda s: None
        wf._ensure_game_foreground = lambda force_check=False: None
        wf._state_teleport_zone = lambda zone: None

        def boom_search():
            wf._set_state(MiningState.SEARCH_ROCK)
            raise ValueError("unexpected fatal bug")

        wf._state_search_rock = boom_search
        summary = wf.run()

        self.assertEqual(summary.status, "Lỗi")
        err_logs = [m for lvl, m in logs if lvl == "error"]
        self.assertTrue(any("lỗi tại SEARCH_ROCK:" in m for m in err_logs), msg=str(err_logs))

    def test_mining_ram_guard_defers_clean_until_6h_unless_emergency(self) -> None:
        """Riêng Chức năng B (Đập đá): mặc định 360 phút (6h) mới clean/reboot tab, không reboot sớm ở 80% RAM."""
        self.assertEqual(MiningConfig().auto_reboot_interval_min, 360.0)

        adb = _DummyGuardADB()
        ram_val = {"pct": 82.0}
        guard = RuntimeHealthGuard(
            adb=adb,
            serial="emulator-5554",
            get_ram_percent_fn=lambda: ram_val["pct"],
            wait_fn=lambda s: None,
            ram_threshold_percent=75.0,
            reboot_interval_sec=360.0 * 60.0,
            min_reboot_cooldown_sec=360.0 * 60.0,
            defer_first_ram_reboot=True,
            emergency_ram_percent=93.0,
        )

        # Mới chạy 10 phút & RAM = 82% -> KHÔNG reboot tab Đập đá sớm!
        guard.last_reboot_ts = time.monotonic() - 600.0
        self.assertFalse(guard.check_and_prevent_oom())
        self.assertEqual(adb.restart_calls, 0)

        # RAM chạm ngưỡng khẩn cấp 94% (sau >= 5 phút) -> vẫn tự cứu để chống treo Windows!
        ram_val["pct"] = 94.0
        self.assertTrue(guard.check_and_prevent_oom())
        self.assertEqual(adb.restart_calls, 1)

        # Sau reboot, RAM hạ về 80% và mới chạy 30 phút -> không reboot
        ram_val["pct"] = 80.0
        guard.last_reboot_ts = time.monotonic() - 1800.0
        self.assertFalse(guard.check_and_prevent_oom())
        self.assertEqual(adb.restart_calls, 1)

        # Đủ chu kỳ 6 giờ (360 phút) -> clean/reboot đúng hạn!
        guard.last_reboot_ts = time.monotonic() - (360.0 * 60.0 + 5.0)
        self.assertTrue(guard.check_and_prevent_oom())
        self.assertEqual(adb.restart_calls, 2)

    def test_wait_lobby_after_oom_reboot_relaunches_when_on_launcher_instead_of_stopping(self) -> None:
        """
        Hồi quy sự cố tab 5554 (00:26-00:28): sau khi Watchdog reboot vì OutOfMemoryError,
        nếu màn hình vẫn bị đá ra LDPlayer Launcher lúc `_wait_lobby_ready_after_relaunch` đang chạy,
        tuyệt đối KHÔNG ném `_GameCrashed` thoát khỏi vòng hồi phục làm dừng tab, mà phải tự mở lại game!
        """
        from workflows.mining_flow import _GameCrashed

        class _LauncherRecoveryADB(_DummyGuardADB):
            def __init__(self) -> None:
                super().__init__()
                self.fg_pkg = "com.vng.playtogether"

            def get_foreground_package(self, serial: str) -> str:
                return self.fg_pkg

            def launch_app(self, serial: str, package: str) -> None:
                super().launch_app(serial, package)
                # Lần launch đầu (ngay sau reboot) giả lập bị LDPlayer Launcher nuốt mất focus;
                # lần launch thứ 2 (từ _wait_lobby_ready_after_relaunch) mới lên game thành công!
                if self.launch_calls == 1:
                    self.fg_pkg = "com.android.launcher3"
                else:
                    self.fg_pkg = package

        adb = _LauncherRecoveryADB()
        logs = []
        cfg = MiningConfig(
            max_rocks=1,
            auto_reboot_ram_percent=0.0,
            auto_reboot_interval_min=0.0,
            auto_recover_disconnect=True,
        )
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5554",
            config=cfg,
            stop_event=threading.Event(),
            log_cb=lambda msg, ser, lvl: logs.append((lvl, msg)),
        )
        wf._wait = lambda s: None
        wf._tap = lambda x, y: None
        wf._handle_mining_popups = lambda fr: False
        wf._dismiss_unexpected_popup_if_any = lambda fr: False
        wf._ensure_hammer_equipped = lambda fr, force_slot_fallback=False: True
        wf._state_teleport_zone = lambda zone: None

        # _capture_bgr(check_crash=True) sẽ ném _GameCrashed nếu đang ở Launcher -> khóa chặt rằng
        # _wait_lobby_ready_after_relaunch phải gọi check_crash=False!
        def fake_capture(check_crash: bool = True):
            if check_crash and wf._is_on_launcher():
                raise _GameCrashed("Game bị văng ra màn hình chính LDPlayer")
            return np.zeros((540, 960, 3), dtype=np.uint8)

        wf._capture_bgr = fake_capture
        wf._find_clear_phone = lambda fr: (
            (vision.MatchResult(x=880, y=180, w=40, h=40, score=0.95, label="phone"), False)
            if adb.fg_pkg == "com.vng.playtogether"
            else (None, False)
        )

        search_calls = {"n": 0}

        def fake_search():
            wf._set_state(MiningState.SEARCH_ROCK)
            search_calls["n"] += 1
            if search_calls["n"] == 1:
                raise RuntimeError("OpenCV OutOfMemoryError: Failed to allocate")
            return vision.MatchResult(x=480, y=320, w=80, h=80, score=0.9, label="yolo_rock_hit")

        def fake_mine(rock):
            wf._set_state(MiningState.APPROACH_AND_MINE)
            wf.summary.rocks_mined += 1

        wf._state_search_rock = fake_search
        wf._state_approach_and_mine = fake_mine

        summary = wf.run()
        self.assertEqual(summary.status, "Xong", msg=f"Logs: {logs}")
        self.assertEqual(summary.rocks_mined, 1)
        self.assertEqual(adb.restart_calls, 1)
        # 1 lần do Watchdog gọi + 1 lần tự mở lại bên trong _wait_lobby_ready_after_relaunch
        self.assertGreaterEqual(adb.launch_calls, 2)

    def test_mining_resets_crash_count_after_healthy_mining_cycle(self) -> None:
        """
        Văng game rải rác cách nhau nhiều lượt đập thành công (không liên tiếp) phải reset `crash_count = 0`,
        không được cộng dồn cả ngày rồi dừng oan khi vượt `max_crash_restarts`.
        """
        from workflows.mining_flow import _GameCrashed

        adb = _DummyGuardADB()
        cfg = MiningConfig(
            max_rocks=4,
            max_crash_restarts=2,
            auto_reboot_ram_percent=0.0,
            auto_reboot_interval_min=0.0,
            auto_recover_disconnect=True,
        )
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5554",
            config=cfg,
            stop_event=threading.Event(),
        )
        wf._wait = lambda s: None
        wf._ensure_game_foreground = lambda force_check=False: False
        wf._wait_lobby_ready_after_relaunch = lambda timeout_sec=80.0: True
        wf._state_teleport_zone = lambda zone: None

        # Xen kẽ: đập được 1 viên -> văng 1 lần -> lặp 4 lần (tổng 3 lần văng > max_crash_restarts=2)
        calls = {"n": 0}

        def fake_search():
            calls["n"] += 1
            if calls["n"] in (2, 4, 6):
                raise _GameCrashed("Game bị văng ra màn hình chính LDPlayer")
            return vision.MatchResult(x=480, y=320, w=80, h=80, score=0.9, label="yolo_rock_hit")

        def fake_mine(rock):
            wf.summary.rocks_mined += 1

        wf._state_search_rock = fake_search
        wf._state_approach_and_mine = fake_mine

        summary = wf.run()
        self.assertEqual(summary.status, "Xong")
        self.assertEqual(summary.rocks_mined, 4)
        self.assertEqual(adb.launch_calls, 3)

    def test_wait_lobby_frozen_timeout_force_stops_and_relaunches_like_checkin(self) -> None:
        """
        Áp dụng đúng logic Điểm danh: chờ tải quá timeout (mặc định 180s = 3 phút) mà chưa vào được Sảnh
        -> coi là game bị treo, chủ động `force_stop_app` đóng hẳn app rồi `launch_app` mở lại và vào Sảnh thành công!
        """
        self.assertEqual(MiningConfig().lobby_timeout_sec, 180.0)

        class _FrozenADB(_DummyGuardADB):
            def __init__(self) -> None:
                super().__init__()
                self.force_stop_calls = 0

            def get_foreground_package(self, serial: str) -> str:
                return "com.vng.playtogether"

            def force_stop_app(self, serial: str, package: str) -> None:
                self.force_stop_calls += 1

        adb = _FrozenADB()
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5554",
            config=MiningConfig(max_crash_restarts=2, lobby_timeout_sec=180.0),
            stop_event=threading.Event(),
        )
        wf._wait = lambda s: time.sleep(0.05) if s >= 1.0 else None
        wf._tap = lambda x, y: None
        wf._handle_mining_popups = lambda fr: False
        wf._dismiss_unexpected_popup_if_any = lambda fr: False
        wf._ensure_hammer_equipped = lambda fr, force_slot_fallback=False: True
        wf._capture_bgr = lambda check_crash=True: np.zeros((540, 960, 3), dtype=np.uint8)
        # Lượt đầu giả lập game bị treo loading (không thấy phone); chỉ sau khi force_stop_app mở lại mới vào Sảnh!
        wf._find_clear_phone = lambda fr: (
            (vision.MatchResult(x=880, y=180, w=40, h=40, score=0.95, label="phone"), False)
            if adb.force_stop_calls >= 1
            else (None, False)
        )

        # Dùng timeout nhỏ (1.0s) trong test để chạy nhanh nhưng vẫn đi qua đúng luồng timeout -> force_stop -> launch!
        ok = wf._wait_lobby_ready_after_relaunch(timeout_sec=1.0, max_frozen_restarts=2)
        self.assertTrue(ok)
        self.assertEqual(adb.force_stop_calls, 1)
        self.assertEqual(adb.launch_calls, 1)

    def test_mining_escalates_game_frozen_to_ldplayer_reboot_and_resumes(self) -> None:
        """
        Nếu `_wait_lobby_ready_after_relaunch` đã thử force-stop đủ lượt mà vẫn ném `_GameFrozen`,
        `MiningWorkflow.run()` phải leo thang reboot sạch tab LDPlayer qua Watchdog rồi quay lại đập đá tiếp!
        """
        from workflows.harvest_flow import _GameFrozen

        adb = _DummyGuardADB()
        cfg = MiningConfig(
            max_rocks=1,
            max_crash_restarts=1,
            auto_reboot_ram_percent=0.0,
            auto_reboot_interval_min=0.0,
            auto_recover_disconnect=True,
        )
        wf = MiningWorkflow(
            adb=adb,
            serial="emulator-5554",
            config=cfg,
            stop_event=threading.Event(),
        )
        wf._wait = lambda s: None
        wf._ensure_game_foreground = lambda force_check=False: False
        wf._state_teleport_zone = lambda zone: None

        lobby_calls = {"n": 0}

        def fake_wait_lobby(timeout_sec=180.0):
            lobby_calls["n"] += 1
            if lobby_calls["n"] == 1:
                raise _GameFrozen("Chờ quá 180s chưa vào được Sảnh chính")
            return True

        wf._wait_lobby_ready_after_relaunch = fake_wait_lobby

        search_calls = {"n": 0}

        def fake_search():
            search_calls["n"] += 1
            if search_calls["n"] == 1:
                # Lần đầu giả lập đang ở trạng thái cần chờ lobby (ví dụ vừa văng)
                raise _GameFrozen("Chờ quá 180s chưa vào được Sảnh chính")
            return vision.MatchResult(x=480, y=320, w=80, h=80, score=0.9, label="yolo_rock_hit")

        def fake_mine(rock):
            wf.summary.rocks_mined += 1

        wf._state_search_rock = fake_search
        wf._state_approach_and_mine = fake_mine

        summary = wf.run()
        self.assertEqual(summary.status, "Xong")
        self.assertEqual(summary.rocks_mined, 1)
        # Lần 1 _GameFrozen từ search -> reboot #1 -> fake_wait_lobby #1 lại _GameFrozen -> reboot #2 -> vào Sảnh -> đập xong!
        self.assertEqual(adb.restart_calls, 2)
        self.assertEqual(lobby_calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
