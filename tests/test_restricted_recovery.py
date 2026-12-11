"""Test detector + OCR thời gian hạn chế + lưu cứng & tự động mở khóa acc bị hạn chế."""
from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime

import cv2

import vision
from workflows.harvest_flow import (
    load_restricted_accounts,
    mark_account_restricted,
    unmark_account_restricted,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(ROOT, "require", "Banded-acc")


def _load(name: str):
    path = os.path.join(IMG_DIR, name)
    if not os.path.isfile(path):
        raise unittest.SkipTest(f"thiếu ảnh mẫu {name}")
    return cv2.imread(path)


class TestRestrictedRecoveryVision(unittest.TestCase):
    def test_restricted_dialog_only_on_ban_screen(self):
        self.assertTrue(vision.is_login_restricted_dialog(_load("1-hanche.jpg")))
        self.assertFalse(vision.is_login_restricted_dialog(_load("2-tailaidulieugame.jpg")))
        self.assertFalse(vision.is_login_restricted_dialog(_load("3-doancatcanhlucmoivao.jpg")))

    def test_restricted_dialog_rejects_generic_notice_card_via_ocr(self):
        """Hộp thoại thông báo thường (cùng thẻ trắng + nút xanh dương) KHÔNG được nhận nhầm là Bị hạn chế!"""
        import numpy as np

        self.assertTrue(vision._text_has_restricted_keywords("DANG NHAP BI HAN CHE\nTHOI GIAN HAN CHE: 12ngay"))
        self.assertTrue(vision._text_has_restricted_keywords("Thong tin lien he: https://support.vnggames.com/"))
        self.assertFalse(vision._text_has_restricted_keywords("THONG BAO\nVui long cap nhat du lieu moi"))
        self.assertFalse(vision._text_has_restricted_keywords("Loi ket noi mang. Vui long thu lai."))

        if not vision._find_tesseract_exe():
            self.skipTest("Máy chưa cài Tesseract-OCR")

        # Vẽ hộp thoại thông báo thường có y hệt layout màu (thẻ trắng + nền tối + nút xanh dương OK)
        img = np.full((540, 960, 3), (85, 78, 82), dtype=np.uint8)
        cv2.rectangle(img, (215, 85), (745, 460), (255, 255, 255), -1)
        cv2.rectangle(img, (395, 375), (565, 435), (240, 195, 45), -1)  # nút xanh dương BGR
        cv2.putText(img, "NOTICE", (420, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (50, 50, 50), 2)
        cv2.putText(img, "Network connection error", (300, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 60, 60), 2)
        cv2.putText(img, "Please try again later", (315, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 60, 60), 2)
        self.assertFalse(
            vision.is_login_restricted_dialog(img),
            "Hộp thoại thông báo mạng thường KHÔNG được nhận nhầm là ĐĂNG NHẬP BỊ HẠN CHẾ!",
        )

    def test_download_screen_only_on_download(self):
        self.assertTrue(vision.is_download_screen(_load("2-tailaidulieugame.jpg")))
        self.assertFalse(vision.is_download_screen(_load("1-hanche.jpg")))
        self.assertFalse(vision.is_download_screen(_load("3-doancatcanhlucmoivao.jpg")))

    def test_intro_cutscene_dialogue_box(self):
        self.assertTrue(vision.has_npc_dialogue_box(_load("3-doancatcanhlucmoivao.jpg")))
        self.assertFalse(vision.has_npc_dialogue_box(_load("1-hanche.jpg")))

    def test_parse_restricted_text_variants(self):
        now = datetime(2026, 12, 6, 22, 0)
        info = vision.parse_restricted_text(
            "Bat dau : 2026-12-04 00:06:37\nTHOI GIAN HAN CHE : 12ngay 09gid\n",
            now=now,
        )
        self.assertEqual(info["duration_text"], "12 ngày 09 giờ")
        self.assertEqual(info["restricted_until"], "2026-12-19 07:00")
        self.assertEqual(info["started_at"], "2026-12-04 00:06:37")
        self.assertFalse(info["permanent"])
        self.assertIn("19/12/2026 07:00", str(info["note"]))

        perm = vision.parse_restricted_text("THOI GIAN HAN CHE : Vinh vien", now=now)
        self.assertTrue(perm["permanent"])
        self.assertEqual(perm["restricted_until"], "")

    def test_extract_restricted_info_from_real_screenshot(self):
        if not vision._find_tesseract_exe():
            self.skipTest("Máy chưa cài Tesseract-OCR")
        now = datetime(2026, 12, 6, 22, 30)
        info = vision.extract_login_restricted_info(_load("1-hanche.jpg"), now=now)
        self.assertEqual(info["duration_text"], "12 ngày 09 giờ")
        self.assertEqual(info["restricted_until"], "2026-12-19 07:30")
        self.assertIn("12 ngày 09 giờ", str(info["note"]))

    def test_restricted_store_persist_and_auto_unban(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "restricted_accounts.json")
            t0 = datetime(2026, 12, 6, 22, 0)
            mark_account_restricted(
                path,
                "acc30",
                {
                    "duration_text": "12 ngày 09 giờ",
                    "restricted_until": "2026-12-19 07:00",
                    "permanent": False,
                    "note": "Bị hạn chế 12 ngày 09 giờ (đến 19/12/2026 07:00)",
                },
                now=t0,
            )
            mark_account_restricted(
                path,
                "acc_perm",
                {"duration_text": "Vĩnh viễn", "restricted_until": "", "permanent": True, "note": "Bị hạn chế Vĩnh viễn"},
                now=t0,
            )

            # Trước ngày hết hạn: cả 2 vẫn bị khóa
            active, unbanned = load_restricted_accounts(path, now=datetime(2026, 12, 18, 23, 59), auto_unban=True)
            self.assertEqual(unbanned, [])
            self.assertIn("acc30", active)
            self.assertIn("acc_perm", active)

            # Đúng/sau ngày hết hạn: acc30 tự động mở khóa, acc_perm vẫn giữ nguyên
            active2, unbanned2 = load_restricted_accounts(path, now=datetime(2026, 12, 19, 7, 1), auto_unban=True)
            self.assertEqual(unbanned2, ["acc30"])
            self.assertNotIn("acc30", active2)
            self.assertIn("acc_perm", active2)

            # Mở khóa thủ công acc_perm
            self.assertTrue(unmark_account_restricted(path, "acc_perm"))
            active3, _ = load_restricted_accounts(path, now=datetime(2026, 12, 19, 7, 2), auto_unban=True)
            self.assertEqual(active3, {})


if __name__ == "__main__":
    unittest.main()
