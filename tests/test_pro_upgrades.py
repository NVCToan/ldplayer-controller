"""
Unit tests cho các nâng cấp Ver1 Pro của LDController:
- Persistent ADB Shell fallback & Fast Capture (`adb_client.py`)
- Hộp đen chẩn đoán lỗi & chống path traversal (`blackbox.py`)
- Watchdog tự hồi phục khi mất kết nối ADB & tự chụp Hộp đen khi acc lỗi (`workflows/harvest_flow.py`)
- Fleet Overview, System Telemetry & các bug fix (`web_server.py`)
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from adb_client import ADBClient
import blackbox
from web_server import ControllerEngine
from workflows.harvest_flow import HarvestConfig, HarvestWorkflow


def _make_blank_bgr(color=(40, 80, 120)) -> np.ndarray:
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[:, :] = color
    return img


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class TestBlackboxRecorder(unittest.TestCase):
    def test_ring_buffer_dump_secret_sanitization_and_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = blackbox.BlackboxRecorder(snapshots_dir=tmp, serial="emulator-5554", max_frames=3, min_interval_sec=0.0)
            for idx in range(5):
                rec.record(_make_blank_bgr((idx * 30, 50, 100)), state=f"STATE_{idx}", force=True)

            snap_id = rec.dump(
                username="acc_test",
                state="ZING_FORM",
                reason="Lỗi đăng nhập với secret=MySuperSecret123!",
                workflow="A",
                secret="MySuperSecret123!",
            )
            self.assertIsNotNone(snap_id)

            snaps = blackbox.list_snapshots(tmp)
            self.assertEqual(len(snaps), 1)
            meta = snaps[0]
            self.assertEqual(len(meta["frames"]), 3)  # Ring buffer giữ tối đa 3 frame cuối
            self.assertNotIn("MySuperSecret123!", meta["reason"])
            self.assertIn("***", meta["reason"])

            first_file = meta["frames"][0]["file"]
            valid_path = blackbox.resolve_snapshot_image_path(tmp, meta["id"], first_file)
            self.assertIsNotNone(valid_path)
            self.assertTrue(os.path.isfile(valid_path))

            # Chống path traversal tuyệt đối
            self.assertIsNone(blackbox.resolve_snapshot_image_path(tmp, "../evil", first_file))
            self.assertIsNone(blackbox.resolve_snapshot_image_path(tmp, meta["id"], "../meta.json"))
            self.assertIsNone(blackbox.resolve_snapshot_image_path(tmp, meta["id"], "meta.json"))

            removed = blackbox.clear_snapshots(tmp)
            self.assertEqual(removed, 1)
            self.assertEqual(blackbox.list_snapshots(tmp), [])


class _MockRunADB(ADBClient):
    """Subclass override `_run` -> ADBClient phải tự động fallback không mở shell thật."""

    def __init__(self) -> None:
        super().__init__(adb_path="fake_adb.exe", use_persistent_shell=True)
        self.calls = []

    def _run(self, args, serial=None, timeout=12.0, binary=False):
        self.calls.append((serial, list(args)))
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")


class TestADBClientUpgrades(unittest.TestCase):
    def test_mock_subclass_uses_run_fallback_cleanly(self) -> None:
        adb = _MockRunADB()
        self.assertTrue(adb.prefer_fast_capture)
        adb.tap("emulator-5554", 120, 240)
        adb.touch_down("emulator-5554", 149, 403)
        adb.touch_move("emulator-5554", 149, 320)
        adb.touch_up("emulator-5554", 149, 320)
        adb.keyevent("emulator-5554", "KEYCODE_BACK")
        adb.close_shells()

        cmds = [c[1] for c in adb.calls]
        self.assertIn(["shell", "input", "tap", "120", "240"], cmds)
        self.assertIn(["shell", "input", "touchscreen", "motionevent", "DOWN", "149", "403"], cmds)
        self.assertIn(["shell", "input", "keyevent", "KEYCODE_BACK"], cmds)


class _FastCaptureAndWatchdogADB:
    prefer_fast_capture = True

    def __init__(self, fail_disconnect_first: bool = False) -> None:
        self.fast_calls = 0
        self.png_calls = 0
        self.reconnect_calls = 0
        self.restart_calls = 0
        self.launch_calls = 0
        self.fail_disconnect_first = fail_disconnect_first
        self._tripped = False

    def screencap_bgr_fast(self, serial: str) -> np.ndarray:
        self.fast_calls += 1
        if self.fail_disconnect_first and not self._tripped:
            self._tripped = True
            raise RuntimeError("device offline")
        return _make_blank_bgr((20, 40, 60))

    def screencap_png(self, serial: str) -> bytes:
        self.png_calls += 1
        return _encode_png(_make_blank_bgr())

    def reconnect_device(self, serial: str) -> bool:
        self.reconnect_calls += 1
        return False

    def restart_ldplayer_instance(self, serial: str, wait_boot_sec: float = 95.0, stop_event=None) -> bool:
        self.restart_calls += 1
        return True

    def launch_app(self, serial: str, package_name: str = "com.vng.playtogether") -> None:
        self.launch_calls += 1

    def get_foreground_package(self, serial: str) -> str:
        return "com.vng.playtogether"

    def tap(self, serial: str, x: int, y: int) -> None:
        pass

    def keyevent(self, serial: str, keycode: str) -> None:
        pass


class TestHarvestBlackboxAndWatchdog(unittest.TestCase):
    def test_fast_capture_and_blackbox_dump_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acc_csv = os.path.join(tmp, "accounts.csv")
            res_csv = os.path.join(tmp, "results.csv")
            with open(acc_csv, "w", encoding="utf-8-sig", newline="") as f:
                f.write("username,password\nuser_bb,SecretPass999!\n")

            adb = _FastCaptureAndWatchdogADB(fail_disconnect_first=False)
            cfg = HarvestConfig(
                poll_interval_sec=0.02,
                login_prompt_timeout_sec=0.08,
                popup_timeout_sec=0.08,
                accounts_csv=acc_csv,
                results_csv=res_csv,
                templates_dir=tmp,
                auto_reboot_every_n_accounts=0,
                auto_reboot_ram_percent=0.0,
                enable_blackbox=True,
            )
            wf = HarvestWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
            )
            wf._wait = lambda s: None  # tăng tốc test
            progress = wf.run()

            self.assertGreater(adb.fast_calls, 0)
            self.assertEqual(adb.png_calls, 0)
            self.assertEqual(len(progress), 1)

            snap_dir = os.path.join(tmp, "debug_snapshots")
            snaps = blackbox.list_snapshots(snap_dir)
            self.assertGreaterEqual(len(snaps), 1)
            self.assertEqual(snaps[0]["username"], "user_bb")
            self.assertNotIn("SecretPass999!", snaps[0]["reason"])

    def test_watchdog_recovers_from_adb_disconnect_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acc_csv = os.path.join(tmp, "accounts.csv")
            res_csv = os.path.join(tmp, "results.csv")
            with open(acc_csv, "w", encoding="utf-8-sig", newline="") as f:
                f.write("username,password\nacc1,p1\nacc2,p2\n")

            adb = _FastCaptureAndWatchdogADB(fail_disconnect_first=True)
            cfg = HarvestConfig(
                poll_interval_sec=0.02,
                login_prompt_timeout_sec=0.05,
                popup_timeout_sec=0.05,
                accounts_csv=acc_csv,
                results_csv=res_csv,
                templates_dir=tmp,
                auto_reboot_every_n_accounts=0,
                auto_reboot_ram_percent=0.0,
                auto_recover_disconnect=True,
            )
            wf = HarvestWorkflow(
                adb=adb,
                serial="emulator-5554",
                config=cfg,
                stop_event=threading.Event(),
            )
            wf._wait = lambda s: None
            wf._state_logout = lambda prog: (True, "")
            progress = wf.run()

            # Watchdog phải gọi reconnect -> restart_ldplayer_instance -> launch_app và tiếp tục chạy acc2!
            self.assertEqual(adb.reconnect_calls, 1)
            self.assertEqual(adb.restart_calls, 1)
            self.assertGreaterEqual(adb.launch_calls, 1)
            self.assertEqual(progress[0].status, "Lỗi")
            # acc2 đã được thử chạy (không bị bỏ trống "Chờ")
            self.assertNotEqual(progress[1].status, "Chờ")


class TestControllerEngineFleetAndFixes(unittest.TestCase):
    def test_system_metrics_and_unban_no_attribute_error(self) -> None:
        eng = ControllerEngine(auto_scan=False)
        try:
            st = eng.get_state()
            self.assertIn("system_metrics", st)
            self.assertIn("debug_snapshots", st)
            self.assertTrue(st["system_metrics"]["persistent_shell"])
            self.assertTrue(st["system_metrics"]["fast_capture"])

            # Kiểm tra hàm unban không bị lỗi self._log (đã sửa sang self.add_log)
            res = eng.unban_restricted_account("nonexistent_user_xyz")
            self.assertFalse(res["ok"])

            # Fleet action khi chưa có tab online trả lỗi sạch sẽ
            fres = eng.fleet_action("start_a_all")
            self.assertFalse(fres["ok"])
            self.assertTrue(eng.fleet_action("stop_all")["ok"])
        finally:
            eng.shutdown()


if __name__ == "__main__":
    unittest.main()
