---
name: ldplayer-playtogether-fsm
description: >-
  Use this skill when working on the ldplayer-controller Windows desktop app
  (LDController.exe) that automates Play Together VNG on LDPlayer 14 (960x540
  DPI 160) via WGC/Win32/ADB, DirectML ONNX/OpenCV, and Finite State Machines
  (FSM), including Checkin, Harvest/Plant, Mining (Feature B), Fishing (Feature C),
  per-tab CSV isolation, model training, unit tests, and PyInstaller builds.
---

# LDPlayer Controller — Play Together VNG FSM, Vision & Performance Skill

Concise technical runbook for `C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller`.

## 1. Core Architecture & High-Performance Stack

100% portable layout — every path resolves relative to `APP_ROOT` (script dir or `.exe` dir) and `BUNDLE_ROOT` (`_MEIPASS` when frozen). Never hardcode user-specific paths or secrets.

- `adb_client.py` (Ultra-low-latency Capture & Input):
  - **5-Tier `screencap_bgr_fast()`**: T1 **WGC D3D11 (`_WGCWindowStream`, `windows-capture`, ~0.6 ms)** → T2 Win32 `PrintWindow` (~26 ms) → T3 ADB TCP socket (~365 ms) → T4 subprocess → T5 PNG.
  - **Zero-latency Win32 Input**: `PostMessageW` (`WM_LBUTTONDOWN/MOVE/UP`) directly to LDPlayer `RenderWindow` (**`bind_hwnd`**, `<0.1 ms` verified via `/dev/input/event4`) for `tap`, `touch_down`, `touch_move`, `touch_up`. Auto-falls back to Persistent ADB Shell `input` when window is minimized.
  - **CRITICAL GOTCHA**: `PostMessageW` to `subWin` delivers `0` events — ONLY `RenderWindow` (`bind_hwnd`) feeds `/dev/input/event4`. Never use `sendevent` shell chains (spawns 8 processes, ~326 ms).
- `vision.py` (DirectML GPU + OpenCV Engine):
  - `_OnnxModelRunner` auto-selects discrete GPU (`NVIDIA GeForce GTX 1650`) via DXGI `ctypes` (`onnxruntime-directml`, `DmlExecutionProvider`) with **per-model `self.lock`** (parallel Mining + Fishing tabs never contend on a global lock), auto-detects `input_size`, falls back cleanly to OpenCV DNN (`cv2.setNumThreads(4)`).
  - `_TEMPLATE_CACHE` (mtime/size-validated), NMS template matching, HSV/Hough detectors, Mining AI (`models/mining_rock.onnx`), Fishing Bite AI (`models/fishing_bite.onnx`), Shadow AI (`models/fishing/*.onnx`).
- `workflows/checkin_flow.py`: `CheckinWorkflow` FSM (no logout so it chains into Harvest):
  - `ENSURE_IN_LOBBY` → `CLAIM_MAIL` → `DAILY_QUESTS` → `TODAY_GIFT` → `SNOWFIELD_EVENT` → `CHRISTMAS_EVENT` → `PLAY_PASS` → `SHOP_FREE_REWARDS` → `COMPLETED`.
- `workflows/harvest_flow.py`: `HarvestWorkflow` FSM (multi-account CSV + Combo Checkin):
  - `LOGIN_PROMPT`/`CHECKIN` → `LOGIN_METHODS` → `ZING_FORM` → `WAIT_AND_CLEAR_POPUPS` → `GO_HOME` → (`FARM_TUTORIAL`) → `WALK_INTO_HOUSE` → `HARVEST_AND_PLANT` → `LOGOUT`.
- `workflows/mining_flow.py` (**Feature B — Đập đá**):
  - `TELEPORT_ZONE` (`Obby Race` ↔ `Zombie Virus`) → `SEARCH_ROCK` (`nav_mode="robot"` A* 55×55 grid + Plaza Map GPS + self-learning heatmap/fake-rock memory, or `"fixed"`) → `APPROACH_AND_MINE` (2-class `rock_far`/`rock_hit` + 4-layer Pet guard + auto-repair + `Bảo quản`).
  - **Model `models/mining_rock.onnx` (`rock_v6`, 640×640)**: fine-tuned with Haunted House graveyard tombstone Hard Negatives (`mAP50=0.944`, `0/46` close tombstone FPs, `20/20` real Zombie rocks).
  - **Per-Zone Switch Timeout**: `zone_switch_sec_obby` & `zone_switch_sec_zombie` via `MiningConfig.get_effective_zone_switch_sec(zone)`. Custom values (>0, min `10s`) are respected verbatim even in `robot` mode; `0` falls back to legacy `zone_switch_sec` rules.
  - **Miss-Bubble Anti-Loop**: Never reset `consecutive_misses` when a miss bubble temporarily fades between swings; increment `_spot_fake_skips` even when a miss bubble briefly occludes a fake prop.
- `fishing_memory.py` & `data/fishing_offsets.json` (**Read-Only RAM Sensor — Zero `!` Required**):
  - Pure `ctypes` `OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION)` + `VirtualQueryEx` + `ReadProcessMemory` on `Ld9BoxHeadless.exe`, deterministically mapped per tab (`serial -> leidian<idx> -> PID` with word-boundary regex).
  - Scans `pattern_hex` (`20 41 CD CC 4C 3E ?? ?? ?? ?? ?? ?? 00 00`), computes `baloAddress = match + 238`, calibrates via Balo toggle (`300 <-> 0`), reads `fish_state` (`+324`) & `holding_rod` (`+549 != 0`) in `<0.05 ms` at 40 Hz (`GameFishState`: `0=IDLE, 1=CASTING, 3=WAITING, 4=FISH_APPEARED, 5=BITE, 8/12=FAIL/LINE_BROKEN, 9=SUCCESS, 11=ROD_BROKEN, 15=GIANT_BITE, 17=GIANT_GLIDING, 20=GIANT_TO_BAG, 24=GIANT_STUNNED [50ms spam], 25=UNSTUNNED`).
  - Diagnostic CLI: `python tools/test_fishing_memory.py --serial emulator-5554 --live`.
- `workflows/fishing_flow.py` (**Feature C — Câu cá**):
  - **Memory-First (`use_memory_sensor=True`, `pull_delay_ms`) + Automatic Vision Fallback**: reads `GameFishState` directly from RAM (immune to wings/crowds/boats/night/zoom-out) and falls back cleanly to Vision (`models/fishing_bite.onnx` + `find_exclamation_above_nameplate`) if VM handle/calibration is unavailable. Invalidates `baloAddress` on crash/relaunch/disconnect/stale reads.
  - **Card Pack 3-Step Auto-Open**: `find_fishing_card_pack_open_button` (`MỞ`) → `find_fishing_card_open_all_button` (`Mở tất cả`) → `find_fishing_card_result_ok_button` (`KẾT QUẢ` / `OK`), tracked in `cards_opened`.
  - **5-Rarity & Badges + Selective Sell/Keep + 2-Step Confirm**: `_locate_fish_rarity_circle()` (`white/green/blue/purple/vvip`), `has_fish_crown()`, `has_fish_new_badge()`, `has_fish_new_record()`, `find_fishing_confirm_sell_dialog()`.
  - **Shadow Filter AI**: `models/fishing/*.onnx` triggered strictly on `FISH_APPEARED (4)`.
- `web_server.py` & `web_ui/index.html`:
  - `pywebview` native Dark Mode (*Obsidian Command*) UI, per-serial `TabSession`, `/api/state?hash=...` MD5 delta-hash + `document.hidden` polling pause to eliminate WebView2 idle CPU overhead, startup `_cleanup_stale_mei_dirs()`.
- `build_exe.py`: Packages `LDController.exe` (`PyInstaller --onefile --windowed`, bundles `onnxruntime` + `windows_capture` + `models/` + `templates/`). Always delete temporary `build/` and `dist/` after verifying root `LDController.exe`.

## 2. Battle-Tested FSM, OpenCV & System Gotchas

### A. Shared Resilience & Android/LDPlayer Internals
- **Play Together v2.34.1 `EXIT_SELF (status=0)` Crash Root Cause**: Unity 6 + ARM64 binary translation (`libhoudini`) + 5 Chrome/Vuplex WebView processes consume **2.2–2.7 GB** right after lobby entry. On LDPlayer 14 with `4096 MB` RAM and **`Swap = 0 MB`**, VM RAM hits `<600 MB` free, kills `com.android.chrome:sandboxed_process0`, and Play Together calls `exit(0)` cleanly (0 tombstones/native crashes). **Fix**: allocate **6144–8192 MB RAM/tab** on 32 GB hosts, randomize cloned IMEI/Android ID (`!HaeginSecurity!` Play Integrity `-100`), keep Mining RAM reboot cycle around `180–240 min`.
- **Already-Logged-In & Popups**: Never click `btn_ok_blue` when `icon_phone` is dimmed (`brightness_ratio < 0.75`) — send `KEYCODE_BACK`. Never send ESC during loading (require static frame diff `< 1.5`). Wait `>= 180s` without Lobby → `_GameFrozen` → `force_stop_app` + `launch_app`.
- **Pause/Resume & Disconnect**: Freeze timers (`_consume_paused_sec()`), release Joystick `touch_up` cleanly; stop CSV loop immediately on `is_adb_disconnect_error()`.

### B. Checkin & Harvest Specifics
- **Checkin**: Daily Quests default `quest_max_scrolls = 1`. Events (`icon_event`): Snowfield neon-lime (`find_snowfield_claimable_tile`) & Christmas glowing tile (`find_christmas_glowing_tile`). Shop: swipe strictly along empty right margin `x = 95%`; bottom currency section claims ONLY `+ Nhận phần thưởng` under `shop_free_diamond_3`.
- **Harvest**: Check `_find_clear_my_house()` (`btn_my_house`) before opening Phone. Multi-scale `find_tutorial_hand` + `has_walk_controls()` Hough Jump detector + `_hud_overlap_zone()` dodge.
- **Per-Tab CSV & Secrets**: `data/accounts_<serial>.csv` persisted in `data/config.json` (`tab_csvs`); failed rows auto-save to `data/failed_accounts.csv`. Never expose passwords in UI, logs, API, or `results.csv`.

### C. YOLO Model Training (`.venv_train`)
- Training env: `.venv_train\Scripts\python.exe` (`torch 2.5.1+cu121`, `ultralytics`, `onnx 1.23.2`), scripts `tools/train_mining_yolo.py` & `tools/train_fishing_bite_yolo.py`.
- **GTX 1650 (4 GB VRAM) Gotcha**: When LDPlayer/DWM shares VRAM and free VRAM `< 3.5 GB`, CUDA spills to WDDM Shared RAM (~12.6 s/it — **4–8x slower than CPU**!). Keep `free_gb >= 3.5` guard so training automatically runs on multi-core CPU (~3.1 s/it, `batch=16`). Always export ONNX with `opset=12, simplify=False` for full OpenCV DNN + DirectML compatibility.

### D. Windows PowerShell & Build Hygiene
- Shell is **Windows PowerShell 5.1**: avoid `&&`/`||` and fragile inline `python -c` double-quote escaping — write diagnostic scripts to `<scratch>/*.py`.
- Always check `Get-Process -Name LDController -ErrorAction SilentlyContinue` before `python build_exe.py` (if running, root `LDController.exe` is locked).

## 3. Standard Verification & Build Commands

Run from `C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller`:

```powershell
# 1. Compile check + unit tests (Mining + Fishing + Harvest/Checkin)
python -m py_compile adb_client.py vision.py web_server.py workflows\mining_flow.py workflows\fishing_flow.py
python -m unittest tests.test_mining_flow tests.test_fishing_flow -v
python -m unittest discover -s tests -v

# 2. Check LDController.exe is not locked, build & clean temp folders
Get-Process -Name LDController -ErrorAction SilentlyContinue
python build_exe.py
Remove-Item -Recurse -Force build, dist -ErrorAction SilentlyContinue
```
