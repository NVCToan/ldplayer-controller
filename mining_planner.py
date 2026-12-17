"""
AI Robot Hút Bụi (Geometry-Aware Grid Coverage Planner + Zone Round-Robin) cho Chức năng B — Đập đá Play Together VNG.

Kiến trúc chuẩn Robotics (2 tầng: Zone Round-Robin Scheduler + A* Lưới mịn 20x20px):
- Định nghĩa trực tiếp các **Khu Vàng khai thác (Allowed Zones)** và **Khu Đỏ cấm/tường (Forbidden Zones)**
  theo đúng tọa độ GPS thực đo trên hệ `PLAZA_MAP_POIS` (Gốc (0, 0) = Trường học; +X = Đông, +Y = Nam):
  * Obby Race: 4 Khu Vàng (1. Sân trước cổng & vui chơi, 2. Hông cổng, 3. Sau cổng & khán đài, 4. Sau trường)
               + 5 Khu Đỏ cấm (1. Cổng, 2. Khán đài, 3. Sân nhỏ trước khán đài, 4. Trường, 5. Khí cầu).
  * Zombie Virus: 1 Khu Vàng (Sân trước cổng Nhà Ma) + 1 Khu Đỏ cấm (Ngôi nhà ma & phía sau).
- Chiếu tự động bản đồ hình học xuống lưới A* mịn `20x20px` để lách mượt qua hành lang hẹp sau Cổng & Khán đài
  mà không cắt góc đâm tường.
- Bộ điều phối Xoay Vòng Khu (Zone Round-Robin Scheduler):
  * Luân chuyển dứt khoát từng Khu Vàng (`PENDING -> ACTIVE -> DONE`), đảo chiều giữa các lượt
    (`1->2->3->4` và `1->3->4->2`), không bao giờ quẩn quanh mãi ở 1–2 khu đầu.
  * Khi quét phủ >= 80% khu HOẶC quét trống liên tiếp không thấy đá -> chốt DONE khu đó và sang khu kế tiếp.
  * Khi đảo đủ 1 lượt hết tất cả Khu Vàng -> tự động chuyển sang map còn lại (`OBBY_RACE <-> ZOMBIE_VIRUS`).
- Tự học trực tuyến (Online Learning) và lưu bền vào `data/mining_robot_map.json` (chia sẻ đa tab):
  1. `obstacle_score`: Bumper phát hiện kẹt >= 3 lần -> tự khóa tường; đi trơn tru -> giảm dần (Decay).
  2. `rock_heat` & `rocks_mined`: Học mỏ hay mọc đá thật.
  3. `fake_skips`: Hạ ưu tiên vị trí đá trang trí / đá giả.
  4. `user_wall`: Cho phép click trực tiếp trên Mini-map SVG khóa/mở tường thủ công.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import sys
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

ZONE_OBBY = "OBBY_RACE"
ZONE_ZOMBIE = "ZOMBIE_VIRUS"

CELL_SIZE: int = 20
MAP_VERSION: int = 3
OBSTACLE_LOCK_THRESHOLD: int = 3
DEFAULT_VISIT_RADIUS_PX: float = 44.0
DEFAULT_SUBZONE_COMPLETION_PCT: float = 80.0
DEFAULT_EMPTY_SWEEPS_TO_ADVANCE: int = 2


def _default_storage_path() -> str:
    if getattr(sys, "frozen", False):
        root = os.path.dirname(os.path.abspath(sys.executable))
    else:
        root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, "data", "mining_robot_map.json")


def _point_in_rect(wx: float, wy: float, rect: Dict) -> bool:
    return float(rect["x1"]) <= wx <= float(rect["x2"]) and float(rect["y1"]) <= wy <= float(rect["y2"])


ZONE_SPECS: Dict[str, Dict] = {
    ZONE_OBBY: {
        "label": "Obby Race & Sau Trường Học",
        "bounds": {"x1": -132, "y1": -464, "x2": 56, "y2": 224},
        # Vùng đệm an toàn (Hard Margin):
        # - Tây (rãnh núi sau trường/khán đài/hông cổng): bỏ cột wx=-120 (giữ wx >= -100, cách vách núi 19..24px)
        # - Đông (rìa phía trước Khu 1): bỏ cột wx=40 (giữ wx <= 20, cách mép đường nhựa x2=47 tận 27px chống lố map)
        # - Bắc (rìa trên Khu 1 & 2): bỏ hàng wy=-440 (giữ wy >= -420, cách mép trên 34..35px)
        # - Nam (sát Khí cầu R5 wy=99): giữ wy <= 80 (cách R5 19px)
        "safe_bounds": {"x1": -106, "y1": -430, "x2": 28, "y2": 84},
        "gx_min": -6,
        "gx_max": 2,
        "gy_min": -23,
        "gy_max": 11,
        # 4 Khu Vàng được phép khai thác (đo khớp <1.1px với PLAZA_MAP_POIS từ ảnh Obby-map.png)
        "yellow_zones": [
            {
                "id": 1,
                "code": "Y1",
                "name": "Sân trước cổng & vui chơi",
                "short_name": "1. Sân trước cổng",
                "x1": -38,
                "y1": -454,
                "x2": 47,
                "y2": -207,
                "completion_pct": 80.0,
            },
            {
                "id": 2,
                "code": "Y2",
                "name": "Hông cổng",
                "short_name": "2. Hông cổng",
                "x1": -121,
                "y1": -455,
                "x2": -39,
                "y2": -355,
                "completion_pct": 80.0,
            },
            {
                "id": 3,
                "code": "Y3",
                "name": "Sau cổng & khán đài",
                "short_name": "3. Sau cổng & khán đài",
                "x1": -124,
                "y1": -355,
                "x2": -40,
                "y2": -104,
                "completion_pct": 78.0,
            },
            {
                "id": 4,
                "code": "Y4",
                "name": "Sau trường",
                "short_name": "4. Sau trường",
                "x1": -119,
                "y1": -104,
                "x2": -67,
                "y2": 97,
                "completion_pct": 80.0,
            },
        ],
        # 5 Khu Đỏ cấm (tường/không có đá — ưu tiên cao hơn Khu Vàng khi giao nhau)
        "red_zones": [
            {
                "id": 1,
                "code": "R1",
                "name": "Cổng",
                "short_name": "1. Cổng",
                "x1": -81,
                "y1": -352,
                "x2": -40,
                "y2": -253,
            },
            {
                "id": 2,
                "code": "R2",
                "name": "Khán đài",
                "short_name": "2. Khán đài",
                "x1": -97,
                "y1": -250,
                "x2": -55,
                "y2": -129,
            },
            {
                "id": 3,
                "code": "R3",
                "name": "Sân nhỏ trước khán đài",
                "short_name": "3. Sân nhỏ",
                "x1": -27,
                "y1": -205,
                "x2": 47,
                "y2": -103,
            },
            {
                "id": 4,
                "code": "R4",
                "name": "Trường",
                "short_name": "4. Trường",
                "x1": -57,
                "y1": -101,
                "x2": 43,
                "y2": 96,
            },
            {
                "id": 5,
                "code": "R5",
                "name": "Khí cầu",
                "short_name": "5. Khí cầu",
                "x1": -123,
                "y1": 99,
                "x2": 49,
                "y2": 218,
            },
            {
                "id": 6,
                "code": "R6",
                "name": "Cầu thang sau trường",
                "short_name": "6. Cầu thang trường",
                "x1": -88,
                "y1": -28,
                "x2": -57,
                "y2": 12,
            },
        ],
        # Luân phiên 2 chiều xoay vòng giữa các lượt để rà đều toàn map
        "rotation_orders": [
            [1, 2, 3, 4],
            [1, 3, 4, 2],
        ],
        "landmarks": {
            (-3, -15): "Cổng Obby",
            (1, -17): "Sân chơi",
            (-4, -20): "Hông cổng",
            (-6, -11): "Sau khán đài",
            (-5, 0): "Sau trường",
            (0, 0): "Trường học",
            (1, 8): "Khí cầu",
        },
    },
    ZONE_ZOMBIE: {
        "label": "Zombie Virus (Sân Trước Cổng Nhà Ma)",
        "bounds": {"x1": 75, "y1": 216, "x2": 236, "y2": 398},
        # Vùng đệm an toàn sân trước Nhà Ma: bỏ cột sát rào phải wx=220 (giữ wx 100..200, wy 240..280)
        "safe_bounds": {"x1": 96, "y1": 236, "x2": 208, "y2": 284},
        "gx_min": 4,
        "gx_max": 11,
        "gy_min": 11,
        "gy_max": 19,
        # Đá chỉ xuất hiện ở Sân trước cổng Nhà Ma (wy: 224..303), ngôi nhà & xung quanh không có đá!
        "yellow_zones": [
            {
                "id": 1,
                "code": "Z1",
                "name": "Sân trước cổng Nhà Ma",
                "short_name": "1. Trước cổng Nhà Ma",
                "x1": 85,
                "y1": 224,
                "x2": 223,
                "y2": 303,
                "completion_pct": 90.0,
            },
        ],
        "red_zones": [
            {
                "id": 1,
                "code": "ZR1",
                "name": "Ngôi nhà ma",
                "short_name": "Nhà Ma (Cấm)",
                "x1": 85,
                "y1": 296,
                "x2": 227,
                "y2": 390,
            },
        ],
        "rotation_orders": [
            [1],
        ],
        "landmarks": {
            (8, 12): "Cổng Nhà Ma",
            (5, 13): "Cánh trái",
            (10, 13): "Cánh phải",
            (8, 17): "Nhà Ma",
        },
    },
}


def cell_key(gx: int, gy: int) -> str:
    return f"{int(gx)},{int(gy)}"


def parse_cell_key(key: str) -> Optional[Tuple[int, int]]:
    try:
        a, b = key.split(",", 1)
        return int(a), int(b)
    except Exception:
        return None


def world_to_cell(wx: float, wy: float) -> Tuple[int, int]:
    return int(round(float(wx) / float(CELL_SIZE))), int(round(float(wy) / float(CELL_SIZE)))


def cell_to_world(gx: int, gy: int) -> Tuple[int, int]:
    return int(gx) * CELL_SIZE, int(gy) * CELL_SIZE


def _build_zone_geometry_cache() -> None:
    """Rasterize các hình chữ nhật Vàng (khai thác), Đỏ (cấm) & vùng đệm Margin rìa map xuống lưới mịn CELL_SIZE."""
    for spec in ZONE_SPECS.values():
        static_walls: Set[Tuple[int, int]] = set()
        margin_walls: Set[Tuple[int, int]] = set()
        cell_subzone: Dict[Tuple[int, int], int] = {}
        cell_red_zone: Dict[Tuple[int, int], int] = {}
        subzone_cells: Dict[int, Set[Tuple[int, int]]] = {
            int(yz["id"]): set() for yz in spec.get("yellow_zones", [])
        }
        subzone_by_id: Dict[int, Dict] = {
            int(yz["id"]): yz for yz in spec.get("yellow_zones", [])
        }
        safe_bounds = spec.get("safe_bounds")

        for gy in range(spec["gy_min"], spec["gy_max"] + 1):
            for gx in range(spec["gx_min"], spec["gx_max"] + 1):
                wx, wy = cell_to_world(gx, gy)
                red_hit = next(
                    (int(rz["id"]) for rz in spec.get("red_zones", []) if _point_in_rect(wx, wy, rz)),
                    None,
                )
                if red_hit is not None:
                    static_walls.add((gx, gy))
                    cell_red_zone[(gx, gy)] = red_hit
                    continue
                yel_hit = next(
                    (int(yz["id"]) for yz in spec.get("yellow_zones", []) if _point_in_rect(wx, wy, yz)),
                    None,
                )
                if yel_hit is not None:
                    if safe_bounds is not None and not _point_in_rect(wx, wy, safe_bounds):
                        static_walls.add((gx, gy))
                        margin_walls.add((gx, gy))
                        cell_subzone[(gx, gy)] = yel_hit
                        continue
                    cell_subzone[(gx, gy)] = yel_hit
                    subzone_cells.setdefault(yel_hit, set()).add((gx, gy))
                else:
                    static_walls.add((gx, gy))

        spec["static_walls"] = static_walls
        spec["margin_walls"] = margin_walls
        spec["cell_subzone"] = cell_subzone
        spec["cell_red_zone"] = cell_red_zone
        spec["subzone_cells"] = subzone_cells
        spec["subzone_by_id"] = subzone_by_id


_build_zone_geometry_cache()


class RobotCoveragePlanner:
    """
    Bộ não AI Robot Hút Bụi 2 tầng:
    - Tầng Khu (Zone Round-Robin Scheduler): luân chuyển đều qua từng Khu Vàng, không quẩn quanh khu đầu.
    - Tầng Lưới mịn 20x20px + A*: tìm đường né 100% các Khu Đỏ cấm + vật cản tự học.
    An toàn đa luồng (thread-safe) để nhiều tab LDPlayer cùng chia sẻ bộ nhớ bản đồ.
    """

    def __init__(self, storage_path: Optional[str] = None) -> None:
        self.storage_path = storage_path or _default_storage_path()
        self._lock = threading.RLock()
        # Learned persistent state per zone -> cell_key -> dict
        self._cells: Dict[str, Dict[str, Dict]] = {ZONE_OBBY: {}, ZONE_ZOMBIE: {}}
        # Session-only visitation timestamps per zone -> cell_key -> monotonic ts
        self._session_visited: Dict[str, Dict[str, float]] = {ZONE_OBBY: {}, ZONE_ZOMBIE: {}}
        # Session-only Zone Round-Robin Scheduler state
        self._session_completed_subzones: Dict[str, Dict[int, float]] = {ZONE_OBBY: {}, ZONE_ZOMBIE: {}}
        self._subzone_empty_sweeps: Dict[str, Dict[int, int]] = {ZONE_OBBY: {}, ZONE_ZOMBIE: {}}
        self._active_subzone: Dict[str, Optional[int]] = {ZONE_OBBY: None, ZONE_ZOMBIE: None}
        self._rotation_idx: Dict[str, int] = {ZONE_OBBY: 0, ZONE_ZOMBIE: 0}
        self._last_respawn_sec: Dict[str, float] = {ZONE_OBBY: 420.0, ZONE_ZOMBIE: 420.0}
        # Live pose per tab serial for real-time Mini-map UI
        self._live_poses: Dict[str, Dict] = {}
        self._load()

    # ------------------------------------------------------------------
    # Persistence (JSON atomic save/load)
    # ------------------------------------------------------------------
    def _ensure_cell_record(self, zone: str, gx: int, gy: int) -> Dict:
        zmap = self._cells.setdefault(zone, {})
        k = cell_key(gx, gy)
        rec = zmap.get(k)
        if rec is None:
            rec = {
                "obstacle_score": 0,
                "rock_heat": 0.0,
                "rocks_mined": 0,
                "fake_skips": 0,
                "visits": 0,
                "user_wall": None,  # None=AI tự học, True=khóa tường tay, False=mở khóa tay
            }
            zmap[k] = rec
        return rec

    def _load(self) -> None:
        if not self.storage_path or not os.path.isfile(self.storage_path):
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if (
                not isinstance(raw, dict)
                or int(raw.get("version", 0)) != MAP_VERSION
                or int(raw.get("cell_size", 0)) != CELL_SIZE
            ):
                return
            zones_raw = raw.get("zones", {})
            for zone in ZONE_SPECS:
                zraw = zones_raw.get(zone, {})
                if not isinstance(zraw, dict):
                    continue
                for k, v in zraw.items():
                    parsed = parse_cell_key(k)
                    if parsed is None or not isinstance(v, dict):
                        continue
                    if not self.in_zone_bounds(zone, parsed[0], parsed[1]):
                        continue
                    uw = v.get("user_wall", None)
                    if uw not in (None, True, False):
                        uw = None
                    self._cells[zone][k] = {
                        "obstacle_score": max(0, min(5, int(v.get("obstacle_score", 0)))),
                        "rock_heat": max(0.0, round(float(v.get("rock_heat", 0.0)), 3)),
                        "rocks_mined": max(0, int(v.get("rocks_mined", 0))),
                        "fake_skips": max(0, int(v.get("fake_skips", 0))),
                        "visits": max(0, int(v.get("visits", 0))),
                        "user_wall": uw,
                    }
        except Exception:
            pass

    def save(self) -> None:
        if not self.storage_path:
            return
        try:
            with self._lock:
                payload = {
                    "version": MAP_VERSION,
                    "cell_size": CELL_SIZE,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "zones": self._cells,
                }
            parent = os.path.dirname(self.storage_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = self.storage_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.storage_path)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Grid & Sub-zone Geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def in_zone_bounds(zone: str, gx: int, gy: int) -> bool:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return False
        return spec["gx_min"] <= gx <= spec["gx_max"] and spec["gy_min"] <= gy <= spec["gy_max"]

    @staticmethod
    def is_in_red_zone(zone: str, wx: float, wy: float) -> Optional[Dict]:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return None
        for rz in spec.get("red_zones", []):
            if _point_in_rect(wx, wy, rz):
                return rz
        return None

    @staticmethod
    def find_yellow_subzone(zone: str, wx: float, wy: float) -> Optional[Dict]:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return None
        if RobotCoveragePlanner.is_in_red_zone(zone, wx, wy) is not None:
            return None
        for yz in spec.get("yellow_zones", []):
            if _point_in_rect(wx, wy, yz):
                return yz
        return None

    @staticmethod
    def get_cell_subzone_id(zone: str, gx: int, gy: int) -> Optional[int]:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return None
        return spec.get("cell_subzone", {}).get((gx, gy))

    def is_static_wall(self, zone: str, gx: int, gy: int) -> bool:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return True
        return (gx, gy) in spec["static_walls"]

    def is_blocked(self, zone: str, gx: int, gy: int) -> bool:
        if not self.in_zone_bounds(zone, gx, gy):
            return True
        with self._lock:
            rec = self._cells.get(zone, {}).get(cell_key(gx, gy))
            if rec is not None and rec.get("user_wall") is not None:
                return bool(rec["user_wall"])
            if self.is_static_wall(zone, gx, gy):
                return True
            if rec is not None and int(rec.get("obstacle_score", 0)) >= OBSTACLE_LOCK_THRESHOLD:
                return True
            return False

    def nearest_walkable_cell(self, zone: str, wx: float, wy: float) -> Optional[Tuple[int, int]]:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return None
        gx0, gy0 = world_to_cell(wx, wy)
        if not self.is_blocked(zone, gx0, gy0):
            return (gx0, gy0)
        best: Optional[Tuple[float, Tuple[int, int]]] = None
        for gx in range(spec["gx_min"], spec["gx_max"] + 1):
            for gy in range(spec["gy_min"], spec["gy_max"] + 1):
                if self.is_blocked(zone, gx, gy):
                    continue
                cwx, cwy = cell_to_world(gx, gy)
                d = math.hypot(cwx - wx, cwy - wy)
                if best is None or d < best[0]:
                    best = (d, (gx, gy))
        return best[1] if best is not None else None

    def _current_rotation_order(self, zone: str) -> List[int]:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return []
        orders = spec.get("rotation_orders") or []
        if not orders:
            return [int(yz["id"]) for yz in spec.get("yellow_zones", [])]
        idx = int(self._rotation_idx.get(zone, 0)) % len(orders)
        return list(orders[idx])

    def _subzone_coverage_unlocked(
        self,
        zone: str,
        subzone_id: int,
        *,
        respawn_sec: float = 420.0,
        now_ts: Optional[float] = None,
    ) -> Tuple[int, int, float]:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return 0, 0, 0.0
        ts = time.monotonic() if now_ts is None else float(now_ts)
        visited_map = self._session_visited.get(zone, {})
        walkable = 0
        fresh = 0
        for cell in spec.get("subzone_cells", {}).get(subzone_id, set()):
            if self.is_blocked(zone, cell[0], cell[1]):
                continue
            walkable += 1
            last_v = visited_map.get(cell_key(*cell), 0.0)
            if last_v > 0.0 and (ts - last_v) < respawn_sec:
                fresh += 1
        pct = round((fresh / float(max(1, walkable))) * 100.0, 1) if walkable > 0 else 100.0
        return walkable, fresh, pct

    def _check_and_complete_subzone_unlocked(
        self,
        zone: str,
        subzone_id: Optional[int],
        *,
        respawn_sec: Optional[float] = None,
        now_ts: Optional[float] = None,
    ) -> bool:
        if subzone_id is None:
            return False
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return False
        yz = spec.get("subzone_by_id", {}).get(subzone_id)
        if yz is None:
            return False
        eff_respawn = float(self._last_respawn_sec.get(zone, 420.0)) if respawn_sec is None else float(respawn_sec)
        walkable, _fresh, pct = self._subzone_coverage_unlocked(
            zone, subzone_id, respawn_sec=eff_respawn, now_ts=now_ts
        )
        thr = float(yz.get("completion_pct", DEFAULT_SUBZONE_COMPLETION_PCT))
        if walkable == 0 or pct >= thr:
            ts_done = time.monotonic() if now_ts is None else float(now_ts)
            self._session_completed_subzones.setdefault(zone, {})[subzone_id] = ts_done
            if self._active_subzone.get(zone) == subzone_id:
                self._active_subzone[zone] = None
            return True
        return False

    # ------------------------------------------------------------------
    # Online Self-Learning updates (Bumper, Rock Heatmap, Fake Rock, Visits)
    # ------------------------------------------------------------------
    def mark_visited(
        self,
        zone: str,
        wx: float,
        wy: float,
        now_ts: Optional[float] = None,
        *,
        radius_px: float = DEFAULT_VISIT_RADIUS_PX,
    ) -> Optional[Tuple[int, int]]:
        """
        Đánh dấu ô vừa quét xong (kèm vùng quét cảm biến `radius_px` trong cùng Khu Vàng không xuyên tường)
        và giảm điểm kẹt (Decay chống học sai).
        """
        if zone not in ZONE_SPECS:
            return None
        gx, gy = world_to_cell(wx, wy)
        if not self.in_zone_bounds(zone, gx, gy):
            return None
        ts = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            rec = self._ensure_cell_record(zone, gx, gy)
            rec["visits"] = int(rec.get("visits", 0)) + 1
            if int(rec.get("obstacle_score", 0)) > 0:
                rec["obstacle_score"] = max(0, int(rec["obstacle_score"]) - 1)
            vmap = self._session_visited.setdefault(zone, {})
            vmap[cell_key(gx, gy)] = ts

            base_sid = self.get_cell_subzone_id(zone, gx, gy)
            if radius_px > 0.0:
                r_cells = max(1, int(math.ceil(radius_px / float(CELL_SIZE))))
                for dgx in range(-r_cells, r_cells + 1):
                    for dgy in range(-r_cells, r_cells + 1):
                        nx, ny = gx + dgx, gy + dgy
                        if (nx, ny) == (gx, gy) or self.is_blocked(zone, nx, ny):
                            continue
                        nwx, nwy = cell_to_world(nx, ny)
                        if math.hypot(nwx - wx, nwy - wy) > radius_px:
                            continue
                        nsid = self.get_cell_subzone_id(zone, nx, ny)
                        if base_sid is not None and nsid != base_sid:
                            continue
                        if self._has_clear_line(zone, (gx, gy), (nx, ny)):
                            vmap[cell_key(nx, ny)] = ts

            if base_sid is not None:
                self._check_and_complete_subzone_unlocked(zone, base_sid, now_ts=ts)
        self.save()
        return (gx, gy)

    def mark_segment_visited(
        self,
        zone: str,
        wx1: float,
        wy1: float,
        wx2: float,
        wy2: float,
        now_ts: Optional[float] = None,
        *,
        radius_px: float = DEFAULT_VISIT_RADIUS_PX,
    ) -> int:
        """Đánh dấu các ô nằm dọc đoạn đường robot thực tế vừa chạy qua."""
        if zone not in ZONE_SPECS:
            return 0
        dist = math.hypot(wx2 - wx1, wy2 - wy1)
        steps = max(1, int(math.ceil(dist / float(CELL_SIZE))))
        ts = time.monotonic() if now_ts is None else float(now_ts)
        marked = 0
        touched_sids: Set[int] = set()
        with self._lock:
            vmap = self._session_visited.setdefault(zone, {})
            for i in range(steps + 1):
                t = i / float(steps)
                wx = wx1 + (wx2 - wx1) * t
                wy = wy1 + (wy2 - wy1) * t
                gx, gy = world_to_cell(wx, wy)
                if not self.in_zone_bounds(zone, gx, gy) or self.is_blocked(zone, gx, gy):
                    continue
                vmap[cell_key(gx, gy)] = ts
                marked += 1
                base_sid = self.get_cell_subzone_id(zone, gx, gy)
                if base_sid is not None:
                    touched_sids.add(base_sid)
                if radius_px > 0.0:
                    r_cells = max(1, int(math.ceil(radius_px / float(CELL_SIZE))))
                    for dgx in range(-r_cells, r_cells + 1):
                        for dgy in range(-r_cells, r_cells + 1):
                            nx, ny = gx + dgx, gy + dgy
                            if self.is_blocked(zone, nx, ny):
                                continue
                            nwx, nwy = cell_to_world(nx, ny)
                            if math.hypot(nwx - wx, nwy - wy) > radius_px:
                                continue
                            if base_sid is not None and self.get_cell_subzone_id(zone, nx, ny) != base_sid:
                                continue
                            if self._has_clear_line(zone, (gx, gy), (nx, ny)):
                                vmap[cell_key(nx, ny)] = ts
            for sid in touched_sids:
                self._check_and_complete_subzone_unlocked(zone, sid, now_ts=ts)
        return marked

    def walkable_cells(self, zone: str) -> List[Tuple[int, int]]:
        """Trả về danh sách có thứ tự tất cả các ô lưới 20px đi được trong zone."""
        if zone not in ZONE_SPECS:
            return []
        spec = ZONE_SPECS[zone]
        with self._lock:
            out: List[Tuple[int, int]] = []
            for gy in range(spec["gy_min"], spec["gy_max"] + 1):
                for gx in range(spec["gx_min"], spec["gx_max"] + 1):
                    if not self.is_blocked(zone, gx, gy):
                        out.append((gx, gy))
            return out

    def record_empty_sweep(
        self,
        zone: str,
        wx: float,
        wy: float,
        *,
        subzone_id: Optional[int] = None,
        max_empty: int = DEFAULT_EMPTY_SWEEPS_TO_ADVANCE,
        now_ts: Optional[float] = None,
    ) -> Tuple[Optional[int], int, bool]:
        """
        Ghi nhận 1 lần quét 360° không thấy đá trong Khu Vàng hiện tại.
        Nếu đạt >= `max_empty` lần trống liên tiếp -> chốt DONE khu đó để xoay sang khu kế tiếp ngay!
        """
        if zone not in ZONE_SPECS:
            return None, 0, False
        ts_done = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            sid = subzone_id
            if sid is None:
                yz = self.find_yellow_subzone(zone, wx, wy)
                if yz is not None:
                    sid = int(yz["id"])
                else:
                    nearest = self.nearest_walkable_cell(zone, wx, wy)
                    if nearest is not None:
                        sid = self.get_cell_subzone_id(zone, nearest[0], nearest[1])
            if sid is None:
                sid = self._active_subzone.get(zone)
            if sid is None:
                return None, 0, False

            cnt_map = self._subzone_empty_sweeps.setdefault(zone, {})
            new_cnt = int(cnt_map.get(sid, 0)) + 1
            cnt_map[sid] = new_cnt
            completed = False
            if new_cnt >= max(1, int(max_empty)):
                self._session_completed_subzones.setdefault(zone, {})[sid] = ts_done
                if self._active_subzone.get(zone) == sid:
                    self._active_subzone[zone] = None
                completed = True
            return sid, new_cnt, completed

    def mark_subzone_done(self, zone: str, subzone_id: int, now_ts: Optional[float] = None) -> bool:
        if zone not in ZONE_SPECS:
            return False
        if subzone_id not in ZONE_SPECS[zone].get("subzone_by_id", {}):
            return False
        ts_done = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._session_completed_subzones.setdefault(zone, {})[int(subzone_id)] = ts_done
            if self._active_subzone.get(zone) == int(subzone_id):
                self._active_subzone[zone] = None
            return True

    def record_rock_mined(self, zone: str, wx: float, wy: float) -> Optional[Tuple[int, int]]:
        """Học điểm 'mỏ vàng': cộng điểm nhiệt rock_heat khi đập thành công 1 cục đá thật."""
        if zone not in ZONE_SPECS:
            return None
        gx, gy = world_to_cell(wx, wy)
        if not self.in_zone_bounds(zone, gx, gy):
            return None
        with self._lock:
            rec = self._ensure_cell_record(zone, gx, gy)
            rec["rocks_mined"] = int(rec.get("rocks_mined", 0)) + 1
            rec["rock_heat"] = round(min(20.0, float(rec.get("rock_heat", 0.0)) + 1.0), 3)
            if int(rec.get("obstacle_score", 0)) > 0:
                rec["obstacle_score"] = max(0, int(rec["obstacle_score"]) - 1)
            sid = self.get_cell_subzone_id(zone, gx, gy)
            if sid is not None:
                self._subzone_empty_sweeps.setdefault(zone, {})[sid] = 0
        self.save()
        return (gx, gy)

    def record_fake_rock(self, zone: str, wx: float, wy: float) -> Optional[Tuple[int, int]]:
        """Học vị trí hay gặp đá trang trí / đá giả để hạ độ ưu tiên."""
        if zone not in ZONE_SPECS:
            return None
        gx, gy = world_to_cell(wx, wy)
        if not self.in_zone_bounds(zone, gx, gy):
            return None
        with self._lock:
            rec = self._ensure_cell_record(zone, gx, gy)
            rec["fake_skips"] = min(20, int(rec.get("fake_skips", 0)) + 1)
        self.save()
        return (gx, gy)

    def record_obstacle(self, zone: str, wx: float, wy: float) -> Tuple[Optional[Tuple[int, int]], int]:
        """Cảm biến Bumper: đụng kẹt tại (wx, wy) -> tăng obstacle_score; >= 3 lần tự khóa thành tường!"""
        if zone not in ZONE_SPECS:
            return None, 0
        gx, gy = world_to_cell(wx, wy)
        if not self.in_zone_bounds(zone, gx, gy):
            return None, 0
        with self._lock:
            rec = self._ensure_cell_record(zone, gx, gy)
            new_score = min(5, int(rec.get("obstacle_score", 0)) + 1)
            rec["obstacle_score"] = new_score
        self.save()
        return (gx, gy), new_score

    def clear_session_visits(self, zone: str, *, rotate_order: bool = True) -> None:
        """
        Xóa dấu đã quét của phiên khi xong 1 lượt & đổi map (giữ nguyên toàn bộ tri thức đã học!).
        Đồng thời đảo chiều xoay vòng khu cho lượt kế tiếp để rà đều toàn bộ bản đồ.
        """
        with self._lock:
            self._session_visited[zone] = {}
            self._session_completed_subzones[zone] = {}
            self._subzone_empty_sweeps[zone] = {}
            self._active_subzone[zone] = None
            if rotate_order:
                orders = ZONE_SPECS.get(zone, {}).get("rotation_orders") or []
                if len(orders) > 1:
                    self._rotation_idx[zone] = (int(self._rotation_idx.get(zone, 0)) + 1) % len(orders)

    def toggle_user_wall(self, zone: str, gx: int, gy: int) -> Dict:
        """Người dùng click trên Mini-map UI để vẽ tường đỏ hoặc mở khóa ô thủ công."""
        if not self.in_zone_bounds(zone, gx, gy):
            return {"ok": False, "error": "Ô nằm ngoài phạm vi khu vực."}
        with self._lock:
            currently_blocked = self.is_blocked(zone, gx, gy)
            rec = self._ensure_cell_record(zone, gx, gy)
            if currently_blocked:
                rec["user_wall"] = False if self.is_static_wall(zone, gx, gy) else None
                rec["obstacle_score"] = 0
                new_blocked = False
            else:
                rec["user_wall"] = True
                new_blocked = True
        self.save()
        return {"ok": True, "zone": zone, "gx": gx, "gy": gy, "blocked": new_blocked}

    def reset_learned_map(self, zone: Optional[str] = None) -> None:
        """Reset dữ liệu tự học (giữ nguyên bản đồ Vàng/Đỏ tĩnh)."""
        targets = [zone] if (zone in ZONE_SPECS) else list(ZONE_SPECS.keys())
        with self._lock:
            for z in targets:
                self._cells[z] = {}
                self._session_visited[z] = {}
                self._session_completed_subzones[z] = {}
                self._subzone_empty_sweeps[z] = {}
                self._active_subzone[z] = None
                self._rotation_idx[z] = 0
        self.save()

    # ------------------------------------------------------------------
    # Pathfinding (Dijkstra/A* with corner-cut guard) + Line-of-Sight Smoothing
    # ------------------------------------------------------------------
    def _dijkstra_from(
        self,
        zone: str,
        start: Tuple[int, int],
    ) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], Tuple[int, int]]]:
        dist: Dict[Tuple[int, int], float] = {start: 0.0}
        prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
        pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
        dirs = (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, 1.414),
            (1, -1, 1.414),
            (-1, 1, 1.414),
            (-1, -1, 1.414),
        )
        while pq:
            d, (gx, gy) = heapq.heappop(pq)
            if d > dist.get((gx, gy), 1e9):
                continue
            for dx, dy, step_cost in dirs:
                nx, ny = gx + dx, gy + dy
                if self.is_blocked(zone, nx, ny):
                    continue
                # Chống cắt góc tường khi đi đường chéo
                if dx != 0 and dy != 0:
                    if self.is_blocked(zone, gx + dx, gy) or self.is_blocked(zone, gx, gy + dy):
                        continue
                rec = self._cells.get(zone, {}).get(cell_key(nx, ny))
                soft_pen = 0.35 * int(rec.get("obstacle_score", 0)) if rec else 0.0
                # Soft Wall Clearance: cộng phí nhẹ cho ô giáp tường/vách núi để A* tự đi giữa hành lang thoáng
                wall_adj = 0
                for cdx, cdy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if self.is_blocked(zone, nx + cdx, ny + cdy):
                        wall_adj += 1
                clearance_pen = min(0.75, 0.35 * wall_adj)
                nd = d + step_cost + soft_pen + clearance_pen
                if nd < dist.get((nx, ny), 1e9):
                    dist[(nx, ny)] = nd
                    prev[(nx, ny)] = (gx, gy)
                    heapq.heappush(pq, (nd, (nx, ny)))
        return dist, prev

    def _has_clear_line(self, zone: str, c1: Tuple[int, int], c2: Tuple[int, int]) -> bool:
        x1, y1 = cell_to_world(*c1)
        x2, y2 = cell_to_world(*c2)
        steps = max(4, int(math.hypot(x2 - x1, y2 - y1) / 8.0))
        for i in range(1, steps + 1):
            t = i / float(steps)
            wx = x1 + (x2 - x1) * t
            wy = y1 + (y2 - y1) * t
            gx, gy = world_to_cell(wx, wy)
            if self.is_blocked(zone, gx, gy):
                return False
        return True

    def get_subzone_progress(
        self,
        zone: str,
        *,
        respawn_sec: float = 420.0,
        now_ts: Optional[float] = None,
    ) -> List[Dict]:
        spec = ZONE_SPECS.get(zone)
        if not spec:
            return []
        ts = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            done_map = self._session_completed_subzones.get(zone, {})
            active_sid = self._active_subzone.get(zone)
            empty_map = self._subzone_empty_sweeps.get(zone, {})
            out: List[Dict] = []
            for yz in spec.get("yellow_zones", []):
                sid = int(yz["id"])
                walkable, fresh, pct = self._subzone_coverage_unlocked(
                    zone, sid, respawn_sec=respawn_sec, now_ts=ts
                )
                done_ts = done_map.get(sid)
                is_done = (
                    (done_ts is not None and (ts - done_ts) < respawn_sec)
                    or (pct >= float(yz.get("completion_pct", DEFAULT_SUBZONE_COMPLETION_PCT)))
                )
                status = "done" if is_done else ("active" if active_sid == sid else "pending")
                out.append(
                    {
                        "id": sid,
                        "code": yz["code"],
                        "name": yz["name"],
                        "short_name": yz["short_name"],
                        "x1": yz["x1"],
                        "y1": yz["y1"],
                        "x2": yz["x2"],
                        "y2": yz["y2"],
                        "completion_pct": float(yz.get("completion_pct", DEFAULT_SUBZONE_COMPLETION_PCT)),
                        "walkable": walkable,
                        "fresh": fresh,
                        "coverage_pct": pct,
                        "empty_sweeps": int(empty_map.get(sid, 0)),
                        "status": status,
                    }
                )
            return out

    def choose_next_target(
        self,
        zone: str,
        cur_wx: float,
        cur_wy: float,
        *,
        respawn_sec: float = 420.0,
        now_ts: Optional[float] = None,
    ) -> Optional[Dict]:
        """
        Chọn mục tiêu tiếp theo theo kiến trúc 2 tầng:
        1. Tầng Khu (Zone Round-Robin): xoay vòng đều qua từng Khu Vàng chưa DONE theo chiều lượt hiện tại.
           - Khu nào đã đạt >= `completion_pct` HOẶC quét trống đủ ngưỡng -> chốt DONE và sang khu tiếp theo.
           - Đã đảo đủ 1 lượt hết mọi Khu Vàng -> trả về `None` để FSM chuyển sang map kia!
        2. Tầng Lưới mịn 20x20px + A*: tìm đường né 100% các Khu Đỏ cấm + vật cản tự học, kèm Line-of-Sight smoothing.
        """
        if zone not in ZONE_SPECS:
            return None
        ts = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            spec = ZONE_SPECS[zone]
            start = self.nearest_walkable_cell(zone, cur_wx, cur_wy)
            if start is None:
                return None

            dist_map, prev_map = self._dijkstra_from(zone, start)
            if not dist_map:
                return None

            self._last_respawn_sec[zone] = float(respawn_sec)
            visited_map = self._session_visited.setdefault(zone, {})
            done_map = self._session_completed_subzones.setdefault(zone, {})
            # Chỉ mở lại lượt mới sau khi TẤT CẢ khu đã DONE VÀ quá respawn_sec tính từ mốc hoàn tất cả lượt
            # (`max(done_map.values())`), tuyệt đối không để Khu 1..2 tự mở lại giữa chừng hoặc ngay lúc Khu 4 vừa xong
            # khiến robot quay về Khu 1 mãi mà không trả None để đổi sang Zombie Virus!
            all_sids = set(spec.get("subzone_by_id", {}).keys())
            had_full_pass_done = bool(all_sids) and all(sid in done_map for sid in all_sids)
            if had_full_pass_done:
                pass_done_ts = max(done_map.values())
                if (ts - pass_done_ts) >= respawn_sec:
                    done_map.clear()
                    self._subzone_empty_sweeps.setdefault(zone, {}).clear()
                    orders = spec.get("rotation_orders") or []
                    if orders:
                        self._rotation_idx[zone] = (int(self._rotation_idx.get(zone, 0)) + 1) % len(orders)
                    stale_cells = [k for k, lv in visited_map.items() if (ts - lv) >= respawn_sec]
                    for k in stale_cells:
                        visited_map.pop(k, None)
            else:
                safety_expire = max(respawn_sec * 3.0, 1800.0)
                expired_sids = [sid for sid, dts in done_map.items() if (ts - dts) >= safety_expire]
                for sid in expired_sids:
                    done_map.pop(sid, None)
                    self._subzone_empty_sweeps.setdefault(zone, {}).pop(sid, None)
            base_order = self._current_rotation_order(zone)

            # Nếu chưa có khu active và robot đang đứng sẵn trong 1 khu chưa DONE -> bắt đầu xoay vòng từ khu đó
            active_sid = self._active_subzone.get(zone)
            cur_sid = self.get_cell_subzone_id(zone, start[0], start[1])
            if active_sid is not None and active_sid not in done_map and active_sid in base_order:
                pivot = base_order.index(active_sid)
                candidate_order = base_order[pivot:] + base_order[:pivot]
            elif cur_sid is not None and cur_sid not in done_map and cur_sid in base_order:
                pivot = base_order.index(cur_sid)
                candidate_order = base_order[pivot:] + base_order[:pivot]
            else:
                candidate_order = list(base_order)

            # Tính tổng độ phủ hiện tại trên toàn bộ các ô tới được
            total_fresh = 0
            for cell in dist_map:
                lv = visited_map.get(cell_key(*cell), 0.0)
                if lv > 0.0 and (ts - lv) < respawn_sec:
                    total_fresh += 1
            reachable_total = max(1, len(dist_map))
            coverage_pct = round((total_fresh / float(reachable_total)) * 100.0, 1)

            chosen_sid: Optional[int] = None
            chosen_target: Optional[Tuple[int, int]] = None
            chosen_dirty_count = 0
            chosen_sub_cov = 0.0

            for sid in candidate_order:
                if sid in done_map:
                    continue
                yz = spec.get("subzone_by_id", {}).get(sid)
                if yz is None:
                    done_map[sid] = ts
                    continue

                _sw, _sf, sub_cov = self._subzone_coverage_unlocked(
                    zone, sid, respawn_sec=respawn_sec, now_ts=ts
                )
                if sub_cov >= float(yz.get("completion_pct", DEFAULT_SUBZONE_COMPLETION_PCT)):
                    done_map[sid] = ts
                    continue

                sid_cells = spec.get("subzone_cells", {}).get(sid, set())
                dirty_cells: List[Tuple[float, Tuple[int, int]]] = []
                for cell in sid_cells:
                    if cell not in dist_map:
                        continue
                    k = cell_key(*cell)
                    last_v = visited_map.get(k, 0.0)
                    if last_v > 0.0 and (ts - last_v) < respawn_sec:
                        continue
                    if cell == start:
                        continue
                    cwx, cwy = cell_to_world(*cell)
                    if math.hypot(cwx - cur_wx, cwy - cur_wy) < (CELL_SIZE * 1.15):
                        continue
                    rec = self._cells.get(zone, {}).get(k, {})
                    rock_heat = float(rec.get("rock_heat", 0.0))
                    fake_skips = int(rec.get("fake_skips", 0))
                    never_visited_bonus = 0.55 if last_v == 0.0 else 0.0
                    path_dist = dist_map[cell]
                    score = (
                        path_dist
                        - min(rock_heat, 6.0) * 0.30
                        + min(fake_skips, 5) * 0.45
                        - never_visited_bonus
                    )
                    dirty_cells.append((score, cell))

                if not dirty_cells:
                    done_map[sid] = ts
                    continue

                dirty_cells.sort(key=lambda item: item[0])
                chosen_sid = sid
                chosen_target = dirty_cells[0][1]
                chosen_dirty_count = len(dirty_cells)
                chosen_sub_cov = sub_cov
                break

            if chosen_sid is None or chosen_target is None:
                self._active_subzone[zone] = None
                return None

            self._active_subzone[zone] = chosen_sid
            yz_info = spec["subzone_by_id"][chosen_sid]
            sector_label = str(yz_info["short_name"])

            # Truy vết đường đi A* từ start -> chosen_target
            path: List[Tuple[int, int]] = []
            cur = chosen_target
            while cur != start and cur in prev_map:
                path.append(cur)
                cur = prev_map[cur]
            path.append(start)
            path.reverse()

            # Line-of-Sight smoothing: lưới 20px nên cho phép nhìn xa tối đa 6 ô (~120px) trên đường thẳng sạch!
            next_cell = path[min(1, len(path) - 1)]
            max_look = min(len(path) - 1, 6)
            for idx in range(max_look, 0, -1):
                if self._has_clear_line(zone, start, path[idx]):
                    next_cell = path[idx]
                    break

            remaining_subzones = sum(1 for s in base_order if s not in done_map)
            return {
                "start_cell": start,
                "target_cell": chosen_target,
                "target_world": cell_to_world(*chosen_target),
                "subzone_id": chosen_sid,
                "sector_label": sector_label,
                "subzone_name": str(yz_info["name"]),
                "subzone_coverage_pct": chosen_sub_cov,
                "next_cell": next_cell,
                "next_waypoint": cell_to_world(*next_cell),
                "path": path,
                "coverage_pct": coverage_pct,
                "remaining": chosen_dirty_count,
                "remaining_subzones": remaining_subzones,
                "completed_subzones": sorted(done_map.keys()),
                "rotation_order": base_order,
                "reachable": reachable_total,
            }

    # ------------------------------------------------------------------
    # Live UI Snapshot cho Mini-map SVG tỷ lệ thật
    # ------------------------------------------------------------------
    def update_live_pose(
        self,
        serial: str,
        zone: str,
        wx: float,
        wy: float,
        heading_deg: Optional[float] = None,
        target_cell: Optional[Tuple[int, int]] = None,
        path: Optional[List[Tuple[int, int]]] = None,
        coverage_pct: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._live_poses[serial] = {
                "serial": serial,
                "zone": zone,
                "wx": int(round(wx)),
                "wy": int(round(wy)),
                "cell": list(world_to_cell(wx, wy)),
                "heading_deg": round(float(heading_deg), 1) if heading_deg is not None else None,
                "target_cell": list(target_cell) if target_cell else None,
                "target_world": list(cell_to_world(*target_cell)) if target_cell else None,
                "path": [list(c) for c in (path or [])],
                "path_world": [list(cell_to_world(*c)) for c in (path or [])],
                "coverage_pct": coverage_pct,
                "updated_at": time.strftime("%H:%M:%S"),
            }

    def clear_live_pose(self, serial: str) -> None:
        with self._lock:
            self._live_poses.pop(serial, None)

    def get_ui_snapshot(self, respawn_sec: float = 420.0) -> Dict:
        now_ts = time.monotonic()
        with self._lock:
            zones_out: Dict[str, Dict] = {}
            total_rocks = 0
            total_learned_walls = 0

            for zone, spec in ZONE_SPECS.items():
                cells_list: List[Dict] = []
                walkable_count = 0
                fresh_count = 0
                visited_map = self._session_visited.get(zone, {})
                for gy in range(spec["gy_min"], spec["gy_max"] + 1):
                    for gx in range(spec["gx_min"], spec["gx_max"] + 1):
                        k = cell_key(gx, gy)
                        rec = self._cells.get(zone, {}).get(k, {})
                        static_w = self.is_static_wall(zone, gx, gy)
                        margin_w = (gx, gy) in spec.get("margin_walls", set())
                        user_w = rec.get("user_wall", None)
                        obs_score = int(rec.get("obstacle_score", 0))
                        learned_w = (user_w is None) and (not static_w) and (obs_score >= OBSTACLE_LOCK_THRESHOLD)
                        blocked = self.is_blocked(zone, gx, gy)
                        last_v = visited_map.get(k, 0.0)
                        fresh = (not blocked) and last_v > 0.0 and (now_ts - last_v) < respawn_sec
                        if not blocked:
                            walkable_count += 1
                            if fresh:
                                fresh_count += 1
                        if learned_w:
                            total_learned_walls += 1
                        rm = int(rec.get("rocks_mined", 0))
                        total_rocks += rm
                        cwx, cwy = cell_to_world(gx, gy)
                        cells_list.append(
                            {
                                "gx": gx,
                                "gy": gy,
                                "wx": cwx,
                                "wy": cwy,
                                "blocked": blocked,
                                "static_wall": static_w,
                                "margin_wall": margin_w,
                                "learned_wall": learned_w,
                                "user_wall": user_w,
                                "obstacle_score": obs_score,
                                "rock_heat": round(float(rec.get("rock_heat", 0.0)), 2),
                                "rocks_mined": rm,
                                "fake_skips": int(rec.get("fake_skips", 0)),
                                "visits": int(rec.get("visits", 0)),
                                "fresh": fresh,
                                "subzone_id": spec.get("cell_subzone", {}).get((gx, gy)),
                                "red_zone_id": spec.get("cell_red_zone", {}).get((gx, gy)),
                                "landmark": spec["landmarks"].get((gx, gy), ""),
                            }
                        )

                yellow_progress = self.get_subzone_progress(zone, respawn_sec=respawn_sec, now_ts=now_ts)
                zones_out[zone] = {
                    "label": spec["label"],
                    "bounds": dict(spec["bounds"]),
                    "safe_bounds": dict(spec["safe_bounds"]) if spec.get("safe_bounds") else None,
                    "gx_min": spec["gx_min"],
                    "gx_max": spec["gx_max"],
                    "gy_min": spec["gy_min"],
                    "gy_max": spec["gy_max"],
                    "cols": spec["gx_max"] - spec["gx_min"] + 1,
                    "rows": spec["gy_max"] - spec["gy_min"] + 1,
                    "walkable": walkable_count,
                    "fresh": fresh_count,
                    "coverage_pct": round((fresh_count / float(max(1, walkable_count))) * 100.0, 1),
                    "active_subzone": self._active_subzone.get(zone),
                    "rotation_order": self._current_rotation_order(zone),
                    "yellow_zones": yellow_progress,
                    "red_zones": [dict(rz) for rz in spec.get("red_zones", [])],
                    "cells": cells_list,
                }

            return {
                "version": MAP_VERSION,
                "cell_size": CELL_SIZE,
                "total_rocks_learned": total_rocks,
                "total_learned_walls": total_learned_walls,
                "zones": zones_out,
                "live_poses": dict(self._live_poses),
            }


_SHARED_PLANNER_LOCK = threading.Lock()
_SHARED_PLANNER: Optional[RobotCoveragePlanner] = None


def get_shared_planner(storage_path: Optional[str] = None) -> RobotCoveragePlanner:
    global _SHARED_PLANNER
    with _SHARED_PLANNER_LOCK:
        if _SHARED_PLANNER is None or (storage_path and _SHARED_PLANNER.storage_path != storage_path):
            _SHARED_PLANNER = RobotCoveragePlanner(storage_path=storage_path)
        return _SHARED_PLANNER
