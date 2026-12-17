"""Unit test toàn diện cho AI Robot Hút Bụi v3 (4 Khu Vàng / 5 Khu Đỏ, Xoay vòng đều, Zombie Nhà Ma) & MiningWorkflow."""
from __future__ import annotations

import os
import tempfile
import threading
import unittest

from mining_planner import (
    CELL_SIZE,
    MAP_VERSION,
    OBSTACLE_LOCK_THRESHOLD,
    ZONE_OBBY,
    ZONE_ZOMBIE,
    RobotCoveragePlanner,
    cell_to_world,
    world_to_cell,
)
from tests.test_mining_flow import TEMPLATES_DIR, FakeMiningADB
from workflows.mining_flow import MiningConfig, MiningWorkflow
import web_server


class TestRobotCoveragePlanner(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.map_path = os.path.join(self._tmp.name, "mining_robot_map.json")
        self.planner = RobotCoveragePlanner(storage_path=self.map_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_v3_geometry_4_yellow_5_red_obby_and_zombie_front_yard(self):
        # Kiểm tra phiên bản lưới 20px và đủ 4 Khu Vàng / 5 Khu Đỏ ở Obby + 1 Vàng / 1 Đỏ ở Zombie
        snap = self.planner.get_ui_snapshot()
        self.assertEqual(snap["version"], MAP_VERSION)
        self.assertEqual(snap["cell_size"], CELL_SIZE)
        self.assertEqual(len(snap["zones"][ZONE_OBBY]["yellow_zones"]), 4)
        self.assertEqual(len(snap["zones"][ZONE_OBBY]["red_zones"]), 6)
        self.assertEqual(len(snap["zones"][ZONE_ZOMBIE]["yellow_zones"]), 1)
        self.assertEqual(len(snap["zones"][ZONE_ZOMBIE]["red_zones"]), 1)

        # 6 Khu Đỏ cấm ở Obby (bao gồm R6 cầu thang sau trường) PHẢI bị khóa cứng
        obby_red_samples = [
            (-60, -300),  # Red 1: Cổng
            (-80, -200),  # Red 2: Khán đài
            (0, -160),    # Red 3: Sân nhỏ trước khán đài
            (0, 0),       # Red 4: Trường
            (-40, 160),   # Red 5: Khí cầu
            (-80, 0),     # Red 6: Cầu thang sau trường (cửa sau)
            (-80, -20),   # Red 6: Đầu trên cầu thang sau trường
        ]
        for wx, wy in obby_red_samples:
            gx, gy = world_to_cell(wx, wy)
            self.assertTrue(
                self.planner.is_blocked(ZONE_OBBY, gx, gy),
                f"Khu Đỏ ({wx},{wy}) -> ô ({gx},{gy}) phải bị khóa!",
            )

        # 4 Khu Vàng khai thác ở Obby PHẢI đi được & gán đúng subzone_id 1..4
        obby_yellow_samples = [
            (0, -360, 1),    # Yellow 1: Sân trước cổng & vui chơi
            (-80, -400, 2),  # Yellow 2: Hông cổng
            (-100, -280, 3), # Yellow 3: Sau cổng & khán đài
            (-100, 40, 4),   # Yellow 4: Sau trường
        ]
        for wx, wy, expected_sub in obby_yellow_samples:
            gx, gy = world_to_cell(wx, wy)
            self.assertFalse(self.planner.is_blocked(ZONE_OBBY, gx, gy))
            self.assertEqual(self.planner.get_cell_subzone_id(ZONE_OBBY, gx, gy), expected_sub)

        # Zombie Virus: Sân trước cổng Nhà Ma đi được, còn trong Nhà Ma bị khóa cứng!
        z_yard = world_to_cell(140, 260)
        z_house = world_to_cell(160, 340)
        self.assertFalse(self.planner.is_blocked(ZONE_ZOMBIE, *z_yard))
        self.assertEqual(self.planner.get_cell_subzone_id(ZONE_ZOMBIE, *z_yard), 1)
        self.assertTrue(self.planner.is_blocked(ZONE_ZOMBIE, *z_house))

        # Kiểm tra Hard Margin chống kẹt rãnh núi Tây, chống lố rìa trước (Đông) & rìa trên (Bắc)
        self.assertTrue(self.planner.is_blocked(ZONE_OBBY, *world_to_cell(-120, -280)))  # Rãnh núi sau khán đài
        self.assertTrue(self.planner.is_blocked(ZONE_OBBY, *world_to_cell(-120, -400)))  # Rãnh núi hông cổng
        self.assertTrue(self.planner.is_blocked(ZONE_OBBY, *world_to_cell(40, -340)))    # Rìa trước sát đường nhựa
        self.assertTrue(self.planner.is_blocked(ZONE_OBBY, *world_to_cell(0, -440)))     # Rìa Bắc trên cùng
        self.assertTrue(self.planner.is_blocked(ZONE_ZOMBIE, *world_to_cell(220, 260)))  # Mép rào phải Zombie
        # Kiểm tra cột đi an toàn vẫn mở thông 100%
        self.assertFalse(self.planner.is_blocked(ZONE_OBBY, *world_to_cell(20, -340)))
        self.assertFalse(self.planner.is_blocked(ZONE_OBBY, *world_to_cell(-100, -280)))
        self.assertEqual(len(self.planner.walkable_cells(ZONE_OBBY)), 88)
        self.assertEqual(len(self.planner.walkable_cells(ZONE_ZOMBIE)), 18)

        # Kiểm tra A* từ chân cầu thang sân sau (-80, 20) lên (-80, -60) PHẢI vòng qua cột thoáng Tây (wx=-100), không đâm cầu thang!
        _, prev_stairs = self.planner._dijkstra_from(ZONE_OBBY, world_to_cell(-80, 20))
        st_cur = world_to_cell(-80, -60)
        stairs_path = []
        while st_cur in prev_stairs:
            stairs_path.append(st_cur)
            st_cur = prev_stairs[st_cur]
        self.assertNotIn(world_to_cell(-80, 0), stairs_path)
        self.assertNotIn(world_to_cell(-80, -20), stairs_path)
        self.assertIn(world_to_cell(-100, 0), stairs_path)

        # Kiểm tra Soft Wall Clearance: đi dọc Khu 1 từ (0,-420) xuống (0,-220) ưu tiên bám giữa (wx=0)
        dist_map, prev_map = self.planner._dijkstra_from(ZONE_OBBY, world_to_cell(0, -420))
        cur_c = world_to_cell(0, -220)
        mid_path_xs = []
        while cur_c in prev_map:
            mid_path_xs.append(cell_to_world(*cur_c)[0])
            cur_c = prev_map[cur_c]
        self.assertTrue(all(x == 0 for x in mid_path_xs), f"A* phải bám giữa hành lang thoáng wx=0, nhận: {mid_path_xs}")

        # Đường A* từ Khu 4 Sau trường (-100, 80) sang Khu 1 KHÔNG được cắt qua bất kỳ Khu Đỏ nào
        plan = self.planner.choose_next_target(ZONE_OBBY, -100, 80, now_ts=100.0)
        self.assertIsNotNone(plan)
        for gx, gy in plan["path"]:
            self.assertFalse(self.planner.is_blocked(ZONE_OBBY, gx, gy))

        # Học mỏ đá & học vật cản Bumper (3 lần đụng -> tự khóa thành tường và lưu JSON bền vững!)
        rock_wx, rock_wy = -100, 20
        self.planner.record_rock_mined(ZONE_OBBY, rock_wx, rock_wy)
        self.planner.record_rock_mined(ZONE_OBBY, rock_wx, rock_wy)

        obs_cell = world_to_cell(-100, -260)
        obs_wx, obs_wy = cell_to_world(*obs_cell)
        for expected in range(1, OBSTACLE_LOCK_THRESHOLD + 1):
            cell, sc = self.planner.record_obstacle(ZONE_OBBY, obs_wx, obs_wy)
            self.assertEqual(cell, obs_cell)
            self.assertEqual(sc, expected)
            if expected < OBSTACLE_LOCK_THRESHOLD:
                self.assertFalse(self.planner.is_blocked(ZONE_OBBY, *obs_cell))
            else:
                self.assertTrue(self.planner.is_blocked(ZONE_OBBY, *obs_cell))

        reloaded = RobotCoveragePlanner(storage_path=self.map_path)
        self.assertTrue(reloaded.is_blocked(ZONE_OBBY, *obs_cell))
        snap2 = reloaded.get_ui_snapshot()
        self.assertEqual(snap2["total_rocks_learned"], 2)
        self.assertEqual(snap2["total_learned_walls"], 1)

    def test_obby_even_round_robin_alternating_rotation_and_switch(self):
        """AI PHẢI quét đều cả 4 Khu Vàng [1->2->3->4], hết lượt trả None (đổi Zombie), lượt sau đảo chiều [1->3->4->2]!"""
        def run_one_full_pass(start_wx: int, start_wy: int, now_ts: float):
            wx, wy = start_wx, start_wy
            order = []
            for _ in range(120):
                plan = self.planner.choose_next_target(ZONE_OBBY, wx, wy, respawn_sec=300.0, now_ts=now_ts)
                if plan is None:
                    break
                sid = plan["subzone_id"]
                if not order or order[-1] != sid:
                    order.append(sid)
                tx, ty = plan["next_waypoint"]
                self.planner.mark_segment_visited(ZONE_OBBY, wx, wy, tx, ty, now_ts=now_ts)
                wx, wy = tx, ty
            return order

        pass1 = run_one_full_pass(0, -340, now_ts=1000.0)
        self.assertEqual(pass1, [1, 2, 3, 4], f"Lượt 1 phải xoay đều 1->2->3->4, nhận: {pass1}")

        # Sau khi hết respawn_sec, lượt 2 tự đảo chiều sang [1, 3, 4, 2]
        pass2 = run_one_full_pass(0, -340, now_ts=1400.0)
        self.assertEqual(pass2, [1, 3, 4, 2], f"Lượt 2 phải đảo chiều 1->3->4->2, nhận: {pass2}")

    def test_completed_subzones_do_not_reopen_mid_pass_before_school_back_finishes(self):
        """Nếu Khu 1..3 đã DONE mà thời gian trôi quá respawn_sec trong khi Khu 4 (Sau trường) chưa xong -> KHÔNG được mở lại Khu 1 giữa chừng!"""
        self.planner.mark_subzone_done(ZONE_OBBY, 1, now_ts=100.0)
        self.planner.mark_subzone_done(ZONE_OBBY, 2, now_ts=200.0)
        self.planner.mark_subzone_done(ZONE_OBBY, 3, now_ts=300.0)
        # Quá respawn_sec=420s so với Khu 1 (600 - 100 = 500s) nhưng Khu 4 chưa DONE -> phải tiếp tục chọn Khu 4!
        plan = self.planner.choose_next_target(ZONE_OBBY, -100, -100, respawn_sec=420.0, now_ts=600.0)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["subzone_id"], 4, "Phải hoàn tất Khu 4 (Sau trường) trước khi mở lại Khu 1!")
        # Sau khi Khu 4 DONE -> đủ 1 lượt -> trả None để chuyển ngay sang Zombie Virus!
        self.planner.mark_subzone_done(ZONE_OBBY, 4, now_ts=650.0)
        self.assertIsNone(self.planner.choose_next_target(ZONE_OBBY, -100, 0, respawn_sec=420.0, now_ts=660.0))

    def test_empty_sweep_fast_advances_subzone(self):
        """Quét 2 lượt liên tiếp không thấy đá trong Khu 1 -> chốt DONE Khu 1 & nhảy thẳng sang Khu 2!"""
        now = 500.0
        p0 = self.planner.choose_next_target(ZONE_OBBY, 0, -340, respawn_sec=300.0, now_ts=now)
        self.assertIsNotNone(p0)
        self.assertEqual(p0["subzone_id"], 1)

        # 2 lượt quét trống tại Khu 1 -> tự động đóng Khu 1
        sid1, cnt1, closed1 = self.planner.record_empty_sweep(ZONE_OBBY, 0, -340, subzone_id=1, now_ts=now)
        self.assertEqual((sid1, cnt1, closed1), (1, 1, False))
        sid2, cnt2, closed2 = self.planner.record_empty_sweep(ZONE_OBBY, 0, -300, subzone_id=1, now_ts=now + 1.0)
        self.assertEqual((sid2, cnt2, closed2), (1, 2, True))

        p1 = self.planner.choose_next_target(ZONE_OBBY, 0, -300, respawn_sec=300.0, now_ts=now + 2.0)
        self.assertIsNotNone(p1)
        self.assertEqual(p1["subzone_id"], 2, "Sau khi Khu 1 quét trống phải xoay ngay sang Khu 2!")

    def test_decay_user_wall_toggle_and_zombie_front_yard_coverage(self):
        # Đụng kẹt 2 lần rồi đi qua trơn tru -> Decay giảm điểm kẹt
        cell = world_to_cell(140, 260)
        wx, wy = cell_to_world(*cell)
        self.planner.record_obstacle(ZONE_ZOMBIE, wx, wy)
        self.planner.record_obstacle(ZONE_ZOMBIE, wx, wy)
        self.planner.mark_visited(ZONE_ZOMBIE, wx, wy, now_ts=200.0)
        self.assertFalse(self.planner.is_blocked(ZONE_ZOMBIE, *cell))

        # Toggle tường thủ công trên Mini-map UI (khóa rồi mở lại)
        r1 = self.planner.toggle_user_wall(ZONE_ZOMBIE, *cell)
        self.assertTrue(r1["ok"] and r1["blocked"])
        self.assertTrue(self.planner.is_blocked(ZONE_ZOMBIE, *cell))
        r2 = self.planner.toggle_user_wall(ZONE_ZOMBIE, *cell)
        self.assertTrue(r2["ok"] and not r2["blocked"])
        self.assertFalse(self.planner.is_blocked(ZONE_ZOMBIE, *cell))

        # Phủ sạch toàn bộ sân trước cổng Nhà Ma (Yellow 1 Zombie) -> trả None để quay lại Obby!
        for gx, gy in self.planner.walkable_cells(ZONE_ZOMBIE):
            self.planner.mark_visited(ZONE_ZOMBIE, *cell_to_world(gx, gy), radius_px=0.0, now_ts=300.0)
        self.assertIsNone(self.planner.choose_next_target(ZONE_ZOMBIE, wx, wy, respawn_sec=120.0, now_ts=310.0))
        # Quá thời gian respawn (120s) -> mở quét lại!
        self.assertIsNotNone(self.planner.choose_next_target(ZONE_ZOMBIE, wx, wy, respawn_sec=120.0, now_ts=450.0))

    def test_mining_workflow_robot_mode_coverage_geofence_and_switch_zone(self):
        class RTFakeADB(FakeMiningADB):
            def touch_down(self, serial, x, y):
                pass

            def touch_move(self, serial, x, y):
                pass

            def touch_up(self, serial, x, y):
                pass

        adb = RTFakeADB(scenario="no_rocks")
        cfg = MiningConfig(nav_mode="robot", start_zone=ZONE_ZOMBIE, templates_dir=TEMPLATES_DIR)
        wf = MiningWorkflow(adb=adb, serial="emulator-5554", config=cfg, stop_event=threading.Event())
        wf._wait = lambda sec: wf._check_stop()
        wf._planner = self.planner
        wf.current_zone = ZONE_ZOMBIE

        # Geofence Obby cho phép Khu 1 & Khu 2 (-440), dải cỏ Khu 4 Sau trường (-157, 6) & (-154, -90),
        # nhưng chặn lố rìa trước (wx > 48), vách núi trên (<-130 ở wy=-300), hành lang cạnh Trường & Khí cầu
        self.assertFalse(wf._is_out_of_obby_red_walls(0, -440))
        self.assertFalse(wf._is_out_of_obby_red_walls(-100, -440))
        self.assertFalse(wf._is_out_of_obby_red_walls(-157, 6))
        self.assertFalse(wf._is_out_of_obby_red_walls(-154, -90))
        self.assertFalse(wf._is_out_of_obby_red_walls(-39, -461))
        self.assertTrue(wf._is_out_of_obby_red_walls(50, -300))
        self.assertTrue(wf._is_out_of_obby_red_walls(-145, -300))
        self.assertTrue(wf._is_out_of_obby_red_walls(-195, 0))
        self.assertTrue(wf._is_out_of_obby_red_walls(-45, 100))
        self.assertTrue(wf._is_out_of_obby_red_walls(-39, 174))

        # Geofence Zombie cho phép sân trước Nhà Ma (260) nhưng chặn sâu trong Nhà Ma (360)
        self.assertFalse(wf._is_out_of_zombie_red_walls(140, 260))
        self.assertTrue(wf._is_out_of_zombie_red_walls(160, 360))

        # Đánh dấu 17/21 ô sân trước Nhà Ma (< 90%), chừa 4 ô góc phải -> Lượt 1 đi tới góc phải, phủ >=90%, Lượt 2 đổi sang Obby!
        walkables = self.planner.walkable_cells(ZONE_ZOMBIE)
        for gx, gy in walkables[:-4]:
            self.planner.mark_visited(ZONE_ZOMBIE, *cell_to_world(gx, gy), radius_px=0.0)

        plan_preview = self.planner.choose_next_target(ZONE_ZOMBIE, 120, 260)
        self.assertIsNotNone(plan_preview)
        target_wx, target_wy = plan_preview["next_waypoint"]
        gps_seq = iter([
            {"wx": 120, "wy": 260, "heading_deg": 0.0, "matched_pois": 4, "in_obby_strip": False},
            {"wx": target_wx, "wy": target_wy, "heading_deg": 0.0, "matched_pois": 4, "in_obby_strip": False},
            {"wx": target_wx, "wy": target_wy, "heading_deg": 0.0, "matched_pois": 4, "in_obby_strip": False},
        ])
        wf._read_map_gps = lambda: next(gps_seq, None)
        wf._move_scanning_for_rocks = lambda dx, dy, dur, **kw: None

        # Lượt 1: chạy tới cụm ô còn lại của sân trước Nhà Ma (tự động phủ nốt >=90% nhờ bán kính cảm biến 44px)
        wf._advance_mining_circuit()
        self.assertEqual(wf.current_zone, ZONE_ZOMBIE)
        self.assertEqual(wf._last_gps, (target_wx, target_wy))

        # Lượt 2: đã phủ sạch sân trước Nhà Ma -> tự chuyển sang Obby Race!
        wf._advance_mining_circuit()
        self.assertEqual(wf.current_zone, ZONE_OBBY)
        self.assertEqual(wf.summary.zone_switches, 1)

        # Kiểm tra cấu hình nav_mode hợp lệ trong web_server
        mc = MiningConfig()
        web_server.ControllerEngine._apply_mining_dict(mc, {"nav_mode": "fixed"})
        self.assertEqual(mc.nav_mode, "fixed")
        web_server.ControllerEngine._apply_mining_dict(mc, {"nav_mode": "robot"})
        self.assertEqual(mc.nav_mode, "robot")
        web_server.ControllerEngine._apply_mining_dict(mc, {"nav_mode": "invalid_xyz"})
        self.assertEqual(mc.nav_mode, "robot")


if __name__ == "__main__":
    unittest.main()
