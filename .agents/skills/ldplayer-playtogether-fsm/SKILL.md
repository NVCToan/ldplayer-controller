---
name: ldplayer-playtogether-fsm
description: >-
  Use this skill when working on the ldplayer-controller Windows desktop app
  (LDController.exe) that automates Play Together VNG on LDPlayer 14 (960x540
  DPI 160) via ADB, OpenCV, and Finite State Machines (FSM), including Checkin,
  Harvest/Plant, Combo CSV, per-tab CSV isolation, OpenCV detectors, unit tests,
  and PyInstaller builds.
---

# LDPlayer Controller — Play Together VNG FSM & OpenCV Skill

Technical runbook and architecture reference for `C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller`.

## 1. Core Architecture & Portability

100% portable layout — every path resolves relative to `APP_ROOT` (script dir or `.exe` dir) and `BUNDLE_ROOT` (`_MEIPASS` when frozen). Never hardcode user-specific absolute paths in code.

- `adb_client.py`: Background ADB wrapper (`screencap -p`, `tap`, `swipe`, `motionevent DOWN/MOVE/UP`, `keyevent`, `text`, `get_foreground_package`, `launch_app`, `force_stop_app`).
- `vision.py`: OpenCV engine with `_TEMPLATE_CACHE` (mtime/size-validated), `38` registered templates (`18` Harvest + `20` Checkin), NMS template matching, HSV color detectors, brightness/saturation guards, and Hough Circle detectors.
- `workflows/checkin_flow.py`: `CheckinWorkflow` FSM (no logout at end so it chains into Harvest):
  - `ENSURE_IN_LOBBY` → `CLAIM_MAIL` → `DAILY_QUESTS` → `TODAY_GIFT` → `SNOWFIELD_EVENT` → `CHRISTMAS_EVENT` → `PLAY_PASS` → `SHOP_FREE_REWARDS` → `COMPLETED`.
- `workflows/harvest_flow.py`: `HarvestWorkflow` FSM (multi-account CSV + optional Combo Checkin):
  - `LOGIN_PROMPT` / `CHECKIN` → `LOGIN_METHODS` → `ZING_FORM` → `WAIT_AND_CLEAR_POPUPS` → `GO_HOME` → (`FARM_TUTORIAL`) → `WALK_INTO_HOUSE` → `HARVEST_AND_PLANT` → `LOGOUT`.
- `web_server.py`: Local HTTP server + `pywebview` native window, per-serial `TabSession`, thread-safe logs/CSV, startup `_cleanup_stale_mei_dirs()` for PyInstaller `_MEI*` temp folders.
- `web_ui/index.html`: Dark Mode **Obsidian Command** UI (Device tabs, Live Preview Pick/Drag-to-Crop, Feature cards with Pause/Resume, Per-Tab CSV & Failed Accounts viewer, Logs).
- `build_exe.py`: Packages `LDController.exe` (`PyInstaller --onefile --windowed`). Always delete temporary `build/` and `dist/` directories after verifying `LDController.exe`.
- `tests/test_vision_and_fsm.py`: Offline unit test suite (`34` tests covering Vision, Harvest FSM, Checkin FSM, Combo, Pause/Resume, Failed Accounts, Per-Tab CSV).

## 2. Battle-Tested FSM & OpenCV Rules

### A. Shared Resilience Patterns
- **Already-Logged-In Support**: Combo mode delegates entry straight to `CheckinWorkflow._state_ensure_in_lobby(acc)`; standalone Harvest falls through `LOGIN_PROMPT` into `WAIT_AND_CLEAR_POPUPS` (and returns `__NEED_LOGIN__` if login appears late).
- **Never Click Exit-Game OK**: When `icon_phone` is visible but dimmed (`brightness_ratio < 0.75`), NEVER click `btn_ok_blue` (could be *"Bạn có chắc muốn thoát trò chơi không?"*); always send `KEYCODE_BACK`.
- **Never Send ESC During Loading**: Only dismiss static popups after frame diff `< 1.5` for settle duration.
- **3-Minute Frozen App Recovery**: Waiting `>= 180s` without reaching Lobby raises `_GameFrozen` → `force_stop_app` + `launch_app`.
- **Self-Healing Lobby Re-Entry (`_reenter_panel_if_in_lobby`)**: Inside `DAILY_QUESTS`, `TODAY_GIFT`, `SNOWFIELD_EVENT`, `CHRISTMAS_EVENT`, `PLAY_PASS`, and `SHOP_FREE_REWARDS`, if the panel's own lobby icon appears bright (`>= 0.75`), immediately tap it to re-enter.
- **Pause & Resume (`pause_event`)**: Freezes timeout timers (`_consume_paused_sec()`), releases Joystick `touch_up` cleanly if paused mid-walk, resumes exact account & state.
- **ADB Disconnect Guard (`is_adb_disconnect_error`)**: Stops CSV loop immediately on `device offline` / `not found` / `OutOfMemoryError` instead of burning remaining CSV rows. Calls `gc.collect()` per account.

### B. Checkin Specifics
- **Daily Quests (`_state_daily_quests`)**: Default `quest_max_scrolls = 1` (wide swipe `0.80 -> 0.26`). Only retries empty refresh frame when `claimed_here > 0` / `tapped_vip_here > 0`, and only scrolls back to top if bottom had claims.
- **Optional Events (`icon_event` — `Giới hạn` tab)**:
  - `enable_snowfield_event`: Opens `event_snowfield_checkin` (top of list) → taps bright neon yellow-lime tile via `vision.find_snowfield_claimable_tile()` (`H 27..46, S 75..185, V >= 225, area >= 5500, raw_ratio >= 0.40`; ignores claimed gray tiles, locked cyan tiles, and small Day 6 yellow card pack). Keeps Event panel open if `enable_christmas_event` is also enabled!
  - `enable_christmas_event`: Scrolls left sidebar (`x ~ 14%`) → opens `event_christmas_calendar` → taps white-glowing today tile via `vision.find_christmas_glowing_tile()` (rejects purple diamond paid missed days).
- **Shop (`_state_shop_free_rewards`)**:
  - Scrolls strictly along **safe empty right margin (`x = 95%`)** so swiping never taps paid items.
  - Upper sections: Opens free boxes (`find_shop_purple_claim_buttons` → `_handle_shop_box_detail` `0/5 -> 5/5`; rejects top/bottom ROI-clipped banners & low-fill `499k` art), claims `Sản phẩm đặc biệt` (`btn_shop_special_plus`), and dismisses `BASIC` reward cards reliably (`vision.is_basic_reward_card_screen`).
  - Bottom currency section (`Sản phẩm tiền tệ`): As soon as `shop_free_diamond_3` is seen (nudging down slightly if cut off near bottom edge), claims **ONLY** the `+ Nhận phần thưởng` button strictly underneath the `3` Purple Diamond card and immediately exits Shop.

### C. Harvest Specifics
- **Farm Yard Direct `Nhà ta` (`_state_go_home`)**: Always checks `_find_clear_my_house()` (`btn_my_house`, threshold `max(0.72, thr - 0.08)`) on HUD **before** opening Phone — because when already in the Farm / Home yard, Phone has no `"Vào nhà"` (`btn_go_home`) button.
- **Farm Tutorial (`_state_farm_tutorial`)**: Multi-scale `vision.find_tutorial_hand` `(1.0, 0.88, 0.80, 1.08)` + `16px` closed-loop fingertip follow-up tap + Hough Circle Jump button detector `vision.has_walk_controls()` for background-invariant Joystick walking.
- **HUD-Overlap Dodge**: `_hud_overlap_zone()` avoids Jump `~(843, 426, r=74)` and Joystick `~(149, 403, r=68)`, nudging via `_dodge_hud_overlap` (`550ms`) when a pot/tick is occluded.

### D. Multi-Tab CSV & Failed Accounts
- Each LDPlayer tab (`serial`) can import its own CSV (`data/accounts_<serial>.csv`) persisted in `data/config.json` (`tab_csvs`), without touching other tabs or the shared `data/accounts.csv`.
- Failed / manual-check accounts auto-save to `data/failed_accounts.csv` (auto-removed once they succeed), with `"Chỉ chạy lại acc lỗi"` toggle (`use_failed_accounts`).
- Never expose passwords in UI, API responses, logs, or `results.csv`.

## 3. Standard Verification & Build Commands

Run from `C:\Users\ACER\Documents\Antigravity-study-app\ldplayer-controller`:

```powershell
# 1. Syntax check + full unit test suite
python -m py_compile adb_client.py vision.py web_server.py workflows/checkin_flow.py workflows/harvest_flow.py tests/test_vision_and_fsm.py
python -m unittest discover -s tests -v

# 2. Check LDController.exe is closed before rebuilding, then build & clean temp folders
Get-Process -Name LDController -ErrorAction SilentlyContinue
python build_exe.py
Remove-Item -Recurse -Force build, dist -ErrorAction SilentlyContinue
```
