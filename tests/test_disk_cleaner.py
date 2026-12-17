"""
Unit tests cho bộ giám sát & tự động dọn rác ổ C (`disk_cleaner.py`).
Mọi test đều chạy trong thư mục tạm cô lập, tuyệt đối không chạm vào dữ liệu thật trên ổ C.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import disk_cleaner


class TestDiskCleaner(unittest.TestCase):
    def test_ldplayer_bak_deleted_only_when_valid_vdi_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ld_root = os.path.join(tmp, "LDPlayer14")
            vm_ok = os.path.join(ld_root, "vms", "leidian3")
            vm_missing_vdi = os.path.join(ld_root, "vms", "leidian9")
            os.makedirs(vm_ok, exist_ok=True)
            os.makedirs(vm_missing_vdi, exist_ok=True)

            # Tạo file data.vdi giả dạng sparse (105 MB) để hợp lệ
            vdi_path = os.path.join(vm_ok, "data.vdi")
            with open(vdi_path, "wb") as f:
                f.seek(105 * 1024 * 1024 - 1)
                f.write(b"\0")

            bak_ok = os.path.join(vm_ok, "data.original.bak")
            with open(bak_ok, "wb") as f:
                f.write(b"x" * 4096)
            # Đẩy mtime lùi 120s để vượt qua min_bak_age_sec=30s
            old_ts = os.path.getmtime(bak_ok) - 120
            os.utime(bak_ok, (old_ts, old_ts))

            # VM không có data.vdi -> tuyệt đối không được xóa .original.bak
            bak_keep = os.path.join(vm_missing_vdi, "data.original.bak")
            with open(bak_keep, "wb") as f:
                f.write(b"y" * 4096)
            os.utime(bak_keep, (old_ts, old_ts))

            res = disk_cleaner.clean_drive_c(
                ldplayer_roots=[ld_root],
                clean_ldplayer_junk=True,
                clean_temp=False,
                clean_pip_cache=False,
                clean_nvidia=False,
                clean_recycle_bin=False,
            )

            self.assertTrue(res["ok"])
            self.assertTrue(os.path.isfile(vdi_path))
            self.assertFalse(os.path.exists(bak_ok))
            self.assertTrue(os.path.isfile(bak_keep))
            self.assertEqual(res["details"]["ldplayer_junk"]["deleted_count"], 1)

    def test_clean_temp_pip_nvidia_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_temp = os.path.join(tmp, "Temp")
            fake_local = os.path.join(tmp, "LocalAppData")
            fake_progdata = os.path.join(tmp, "ProgramData")

            pip_cache = os.path.join(fake_local, "pip", "cache")
            nv_ota = os.path.join(
                fake_progdata, "NVIDIA Corporation", "NVIDIA App", "UpdateFramework", "ota-artifacts"
            )
            nv_dx = os.path.join(fake_local, "NVIDIA", "DXCache")
            for d in (fake_temp, pip_cache, nv_ota, nv_dx):
                os.makedirs(d, exist_ok=True)

            files = [
                os.path.join(fake_temp, "old_tmp.bin"),
                os.path.join(pip_cache, "wheel.whl"),
                os.path.join(nv_ota, "driver.exe"),
                os.path.join(nv_dx, "shader.bin"),
            ]
            for fp in files:
                with open(fp, "wb") as f:
                    f.write(b"a" * 8192)
                old_ts = os.path.getmtime(fp) - 600
                os.utime(fp, (old_ts, old_ts))

            res = disk_cleaner.clean_drive_c(
                ldplayer_roots=[],
                clean_ldplayer_junk=False,
                clean_temp=True,
                clean_pip_cache=True,
                clean_nvidia=True,
                clean_recycle_bin=False,
                temp_dir_override=fake_temp,
                local_appdata_override=fake_local,
                programdata_override=fake_progdata,
                min_temp_age_sec=60.0,
            )

            self.assertTrue(res["ok"])
            for fp in files:
                self.assertFalse(os.path.exists(fp))
            self.assertEqual(res["details"]["temp_files"]["deleted_count"], 1)
            self.assertEqual(res["details"]["pip_cache"]["deleted_count"], 1)
            self.assertEqual(res["details"]["nvidia_cache"]["deleted_count"], 2)

    def test_auto_clean_guard_triggers_only_on_red_and_respects_cooldown(self) -> None:
        calls = []
        state = {"free_percent": 18.0, "is_red": False}

        def fake_usage():
            return {
                "ok": True,
                "free_gb": 50.0,
                "free_percent": state["free_percent"],
                "is_red": state["is_red"],
            }

        def fake_clean():
            calls.append(1)
            return {
                "ok": True,
                "timestamp": "18:00:00",
                "freed_gb": 12.5,
                "after_free_gb": 62.5,
                "after_free_percent": 13.1,
                "is_red_after": False,
            }

        logs = []
        guard = disk_cleaner.DiskAutoCleanGuard(
            cooldown_sec=1800.0,
            get_usage_fn=fake_usage,
            clean_fn=fake_clean,
            log_fn=lambda msg, lvl: logs.append((lvl, msg)),
        )

        # Ổ C xanh (18% trống) -> không dọn
        self.assertIsNone(guard.check_and_auto_clean())
        self.assertEqual(len(calls), 0)

        # Ổ C báo đỏ (8.5% trống) -> tự động dọn
        state["free_percent"] = 8.5
        state["is_red"] = True
        rep = guard.check_and_auto_clean()
        self.assertIsNotNone(rep)
        self.assertEqual(len(calls), 1)
        self.assertEqual(guard.total_auto_cleans, 1)

        # Gọi lại ngay trong cooldown -> bỏ qua tránh lặp vô tận
        self.assertIsNone(guard.check_and_auto_clean())
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
