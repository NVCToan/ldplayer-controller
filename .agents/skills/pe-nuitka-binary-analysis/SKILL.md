---
name: pe-nuitka-binary-analysis
description: >-
  Static analysis of Windows PE64 executables/DLLs (especially Nuitka-compiled
  Python binaries), x86-64 machine-code control-flow & constant reconstruction
  without external disassemblers, and Read-Only Windows VM process memory
  introspection via ctypes (VirtualQueryEx/ReadProcessMemory). Use when
  analyzing binary internals, Nuitka constant blobs, PE sections/.pdata/IAT,
  reconstructing state machines from compiled modules, or designing read-only
  memory sensors for Windows/emulator processes.
---

# PE64, Nuitka Binary Analysis & Read-Only Memory Introspection Skill

Battle-tested playbook for reading Windows x64 binaries (especially **Nuitka-compiled** Python `.exe`/`.dll`/`.pyd`) using pure Python (`struct` + `pefile`, zero IDA/Ghidra/capstone dependency), plus safe Read-Only Windows memory introspection.

> **Scope & Secret Hygiene**: Use strictly for technical architecture study, debugging, interoperability, and defensive systems understanding. Never extract, persist, log, or republish third-party private keys, credentials, tokens, or license-bypass logic.

---

## 1. PE64 Structural Mapping (Pure Python)

1. Parse PE headers (`e_lfanew` at `0x3C`, `ImageBase`, section table) to build an exact mapper between `VA`, `RVA`, and `FileOffset` for `.text`, `.rdata`, `.data`, `.pdata`, `.rsrc`.
2. **Exact Function Boundaries via `.pdata` (Windows x64 Exception Directory)**:
   - Even when all debug symbols are stripped, every non-leaf x64 function has a 12-byte entry `(BeginRVA, EndRVA, UnwindRVA)` in `.pdata`.
   - Use `.pdata` to isolate the exact byte range of any target function before tracing instructions.
3. **Import Address Table (IAT) Resolution**:
   - Parse `IMAGE_DIRECTORY_ENTRY_IMPORT` with `pefile` (`imp.address - ImageBase -> symbol_name`).
   - Any `FF 15 <disp32>` (`call qword ptr [rip + disp32]`) resolves directly to its Win32 or `python3XX.dll` API (`PyErr_Format`, `PyUnicode_FromWideChar`, `PyNumber_Add`, etc.).

---

## 2. Reconstructing Nuitka-Compiled Python Modules

Nuitka compiles each Python module into a C unit with a static `PyObject *mod_consts[N]` array in `.data` populated at runtime from a compressed/serialized constant blob inside `.rsrc`.

### Step A — Locate `modulecode_<ModuleName>` via `meta_path_loader_entries`
1. Find the ASCII module name in `.rdata` (without leading dot, e.g. `b"FishingService\x00"`).
2. Compute its virtual address `str_va = ImageBase + rdata_rva + offset` and search for `struct.pack("<Q", str_va)` in `.data` (or `.rdata`).
3. At `match + 8`, read the 8-byte function pointer → subtract `ImageBase` → that is the exact RVA of **`modulecode_<ModuleName>`**.
4. Nuitka emits all Python functions/methods of that module in `.text` **immediately before** `modulecode_<ModuleName>`. Use `.pdata` to list every function right preceding `modulecode_RVA`.

### Step B — Locate `mod_consts[]` Base Address
1. Inspect the first ~256 bytes of `modulecode_<ModuleName>` (or its first helper call `createModuleConstants`).
2. Look for `lea rdx, [rip + disp32]` (`48 8D 15 <disp32>`) passed into `loadConstantsBlob` (or `lea` into `.data` right before the blob loader call).
3. That `.data` RVA is `mod_consts_base`. Every subsequent `mov reg, [rip + disp32]` pointing to `mod_consts_base + idx * 8` accesses **`mod_consts[idx]`**.

### Step C — Parse Nuitka Constant Blobs (`.rsrc`) Accurately
1. Locate `b".<ModuleName>\x00"` inside `.rsrc`.
2. Immediately after the NUL byte: `<I blob_size` (4 bytes) + `<H const_count` (2 bytes), followed by sequential tagged items:
   - `a` / `u` / `c`: NUL-terminated ASCII / UTF-8 / raw `bytes`
   - `w`: single 1-byte ASCII char
   - `l` / `g`: positive / negative **LEB128 varint** (7 bits/byte, MSB `0x80` = continue)
   - `f`: IEEE-754 little-endian `double` (`<d`, 8 bytes)
   - `T` / `L` / `S` / `P`: 1-byte length + `N` nested items (tuple / list / set / frozenset)
   - `D`: 1-byte length + `N` `(key, value)` pairs
   - `O`: NUL-terminated builtin object name
   - `p` (`None`), `t` (`True`), `F` (`False`), `n` (`""`), `s` (sentinel/slice)
   - **CRITICAL GOTCHA (`0x71` / `'q'`)**: Tag `'q'` consumes **1 operand byte** (2 bytes total). Treating `'q'` as 0-operand causes a silent **+1 index shift** across every remaining `mod_consts[idx]` in the module! Always validate indices against known nearby string/method references.

### Step D — Decode Operators, Comparisons & Branch Logic Without a Disassembler
1. **Verify `BINARY_OPERATION_*` (`+` vs `-` vs `&`)**:
   - Never guess whether an offset is added or subtracted. Inspect the called helper (`E8 <disp32>`) and resolve every `lea` string in `.rdata` passed to `PyErr_Format`: e.g. `"unsupported operand type(s) for +: '%s' and '%s'"` proves `+` with 100% certainty.
2. **Verify `RICH_COMPARE_*` (`==`, `!=`, `<`, `>`)**:
   - Inspect `mov r8d, <imm32>` (`41 B8 <imm32>`) inside the compare helper: CPython `opid` values are `0=LT, 1=LE, 2=EQ, 3=NE, 4=GT, 5=GE`.
3. **Trace `if/elif` State Machines (`switch`-style chains)**:
   - Scan the target function's `.pdata` range chronologically for:
     - `48/4C 8B <modrm: (b & 0xC7) == 0x05> <disp32>` → resolve against `mod_consts_base` and global small-int slots (`const_int_0`, `+8 = const_int_1`, ...).
     - `E8 <disp32>` → identify calls to `RICH_COMPARE_EQ_CBOOL` and method invocations.
   - **Compiler-Layout Gotcha**: MSVC may place a preceding branch's label/cleanup near the next `CMP`, or invert `je`/`jne`. Always check the exact `mod_consts[idx]` immediately preceding each `call RICH_COMPARE_EQ_CBOOL` AND verify conditional jump direction (`0F 84/85` or `74/75`) when mapping enum integers to actions.

---

## 3. Read-Only Windows Process Memory Introspection (`ctypes`)

When building external read-only state sensors (e.g., reading emulator VM state from the Windows host):

1. **Least-Privilege Handle**:
   - Always use `OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)` (`0x0410`). Never request `PROCESS_VM_WRITE` or `PROCESS_ALL_ACCESS`.
   - Handle `WinError 5 (Access Denied)` gracefully (suggest matching elevation level and fall back cleanly).
2. **Deterministic Multi-Instance PID Mapping**:
   - Never rely solely on `CreationTime` sorting when multiple emulator tabs run in parallel.
   - Match ADB serial/port (`emulator-5554` → index `0`, `5556` → `1`) against VM headless process `CommandLine` with strict word boundaries (e.g. `leidian1\b` so `leidian1` never matches `leidian10`).
3. **Fast, Safe Pattern Scanning (`VirtualQueryEx` + `ReadProcessMemory`)**:
   - Scan only regions where `State == MEM_COMMIT (0x1000)`, `Type in (MEM_PRIVATE, MEM_MAPPED)` (skip `MEM_IMAGE`), and `Protect` is readable without `PAGE_NOACCESS | PAGE_GUARD`.
   - Read in `8 MB` chunks with `overlap = pattern_len - 1` so signatures spanning chunk boundaries are never missed; search chunks with compiled C-speed `re.compile(..., re.DOTALL)`.
4. **Dynamic Calibration & Resilience**:
   - When multiple signature hits exist, toggle a deterministic observable state (e.g. UI state `0 <-> 300`) to filter down to the single live struct address, always restoring the UI in a `finally:` block.
   - Externalize patterns and struct offsets to a JSON file (`data/*_offsets.json`) so target updates require editing 1 JSON field instead of recompiling.
   - Validate every read against the valid enum range; after `N` consecutive invalid reads (`is_stale`), invalidate the cached address and auto-recalibrate (and always invalidate after target app relaunch/crash).
