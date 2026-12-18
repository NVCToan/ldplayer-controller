"""
Công cụ chẩn đoán & kiểm chứng thực tế Cảm biến đọc RAM Câu cá (Read-Only).

Cách dùng khi đã mở LDPlayer + Play Together (đứng ở Sảnh):
  python tools/test_fishing_memory.py --serial emulator-5554
  python tools/test_fishing_memory.py --serial emulator-5554 --live --seconds 45
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from adb_client import ADBClient, find_adb_executable
import fishing_memory


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm chứng cảm biến đọc RAM Read-Only cho Câu cá Play Together.")
    parser.add_argument("--serial", default="emulator-5554", help="ADB serial tab LDPlayer (mặc định emulator-5554)")
    parser.add_argument("--no-balo-tap", action="store_true", help="Không tự bấm mở/đóng Balo (chỉ quét nhanh)")
    parser.add_argument("--live", action="store_true", help="Theo dõi live fish_state trong RAM liên tục")
    parser.add_argument("--seconds", type=float, default=30.0, help="Thời gian theo dõi live (giây)")
    args = parser.parse_args()

    procs = fishing_memory.list_headless_vm_processes()
    print(f"[1] Tìm thấy {len(procs)} tiến trình máy ảo (*Headless.exe):")
    for p in procs:
        print(f"    PID={p['pid']} | {p['name']} | {p['cmdline'][:120]}")

    pid = fishing_memory.resolve_vm_pid_for_serial(args.serial, processes=procs)
    print(f"[2] Map serial '{args.serial}' (ld_index={fishing_memory.serial_to_ld_index(args.serial)}) -> PID={pid}")
    if not pid:
        print("LỖI: Không tìm thấy tiến trình máy ảo tương ứng! Hãy mở LDPlayer trước.")
        return 1

    offsets_path = os.path.join(ROOT, "data", "fishing_offsets.json")
    offsets = fishing_memory.load_fishing_offsets(offsets_path)
    print(f"[3] Offsets ({offsets_path}): {offsets.to_dict()}")

    sensor = fishing_memory.FishingMemorySensor(serial=args.serial, offsets=offsets)
    try:
        if not sensor.attach():
            print(f"LỖI attach: {sensor.last_error}")
            return 2

        if args.no_balo_tap:
            ok, msg = sensor.calibrate()
        else:
            adb_path = find_adb_executable() or "adb"
            adb = ADBClient(adb_path)
            ok, msg = sensor.calibrate(
                open_balo_fn=lambda: adb.tap(args.serial, 917, 303),
                close_balo_fn=lambda: adb.tap(args.serial, 922, 45),
                log_fn=lambda m, l="info": print(f"    [{l}] {m}"),
            )

        print(f"[4] Kết quả hiệu chuẩn: ok={ok} | {msg}")
        if not ok:
            return 3

        if args.live:
            print(f"[5] Theo dõi live RAM trong {args.seconds:.0f}s (thử quăng cần / kéo cá để xem state nhảy!)...")
            deadline = time.monotonic() + max(1.0, args.seconds)
            last_key = None
            while time.monotonic() < deadline:
                snap = sensor.read_snapshot()
                key = (snap.fish_state, snap.balo_state, snap.holding_rod, snap.ok)
                if key != last_key:
                    ts = time.strftime("%H:%M:%S")
                    print(
                        f"    [{ts}] state={snap.fish_state:2d} ({snap.label:22s}) | "
                        f"balo={snap.balo_state:3d} | rod={'Cầm' if snap.holding_rod else 'Trống'} | ok={snap.ok}"
                    )
                    last_key = key
                time.sleep(0.03)
        return 0
    finally:
        sensor.close()


if __name__ == "__main__":
    raise SystemExit(main())
