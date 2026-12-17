import os
import tempfile
import unittest
from unittest.mock import patch

import adb_client


class TestAdbDiscovery(unittest.TestCase):
    def test_find_adb_falls_back_to_extra_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adb_dir = os.path.join(tmp, "adb")
            os.makedirs(adb_dir, exist_ok=True)
            fake_adb = os.path.join(adb_dir, "adb.exe")
            with open(fake_adb, "wb") as f:
                f.write(b"MZ")

            with patch.object(adb_client, "_find_adb_from_running_ldplayer", return_value=None), patch.object(
                adb_client, "_find_adb_from_registry", return_value=None
            ), patch.object(adb_client, "_iter_fixed_drive_roots", return_value=[]), patch.object(
                adb_client.shutil, "which", return_value=None
            ):
                found = adb_client.find_adb_executable(extra_roots=[tmp])
                self.assertEqual(found, fake_adb)

    def test_find_adb_prefers_running_ldplayer_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_adb = os.path.join(tmp, "adb.exe")
            with open(proc_adb, "wb") as f:
                f.write(b"MZ")

            with patch.object(adb_client, "_find_adb_from_running_ldplayer", return_value=proc_adb), patch.object(
                adb_client, "_find_adb_from_registry", return_value=None
            ):
                found = adb_client.find_adb_executable()
                self.assertEqual(found, proc_adb)

    def test_find_adb_scans_custom_drive_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ld_dir = os.path.join(tmp, "LDPlayer", "LDPlayer14")
            os.makedirs(ld_dir, exist_ok=True)
            fake_adb = os.path.join(ld_dir, "adb.exe")
            with open(fake_adb, "wb") as f:
                f.write(b"MZ")

            with patch.object(adb_client, "_find_adb_from_running_ldplayer", return_value=None), patch.object(
                adb_client, "_find_adb_from_registry", return_value=None
            ), patch.object(adb_client, "_iter_fixed_drive_roots", return_value=[tmp]), patch.object(
                adb_client.shutil, "which", return_value=None
            ):
                found = adb_client.find_adb_executable()
                self.assertEqual(found, fake_adb)


if __name__ == "__main__":
    unittest.main()
