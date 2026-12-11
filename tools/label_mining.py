"""
Công cụ gán nhãn cục đá (YOLO format) siêu tốc trên trình duyệt cục bộ cho Chức năng B — Đập đá.
Cách chạy:
    python tools/label_mining.py                      # Mở kho chính mining_dataset/
    python tools/label_mining.py --dir hard_examples  # Mở ảnh mẫu khó tự gom mining_dataset/hard_examples/
Rồi mở http://127.0.0.1:8766 trên trình duyệt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--dir", dest="subdir", default="")
_known, _ = _parser.parse_known_args()

DATASET_DIR = os.path.join(ROOT, "mining_dataset", _known.subdir) if _known.subdir else os.path.join(ROOT, "mining_dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")
REVIEWED_JSON = os.path.join(DATASET_DIR, "reviewed.json")
PORT = 8766

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)


def list_images() -> list[str]:
    exts = (".jpg", ".jpeg", ".png")
    return sorted(f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(exts))


def load_reviewed() -> set[str]:
    if not os.path.isfile(REVIEWED_JSON):
        return set()
    try:
        with open(REVIEWED_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        return set(data) if isinstance(data, list) else set()
    except Exception:
        return set()


def save_reviewed(items: set[str]) -> None:
    with open(REVIEWED_JSON, "w", encoding="utf-8") as f:
        json.dump(sorted(items), f, ensure_ascii=False, indent=2)


def label_path_for(img_name: str) -> str:
    stem = os.path.splitext(img_name)[0]
    return os.path.join(LABELS_DIR, f"{stem}.txt")


def read_boxes(img_name: str) -> list[dict]:
    p = label_path_for(img_name)
    if not os.path.isfile(p):
        return []
    boxes = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
                boxes.append({"cls": cls_id, "cx": cx, "cy": cy, "w": bw, "h": bh})
    return boxes


def write_boxes(img_name: str, boxes: list[dict], mark_reviewed: bool = True) -> None:
    p = label_path_for(img_name)
    with open(p, "w", encoding="utf-8") as f:
        for b in boxes:
            cls_id = 1 if int(b.get("cls", 0)) == 1 else 0
            cx = max(0.0, min(1.0, float(b["cx"])))
            cy = max(0.0, min(1.0, float(b["cy"])))
            bw = max(0.002, min(1.0, float(b["w"])))
            bh = max(0.002, min(1.0, float(b["h"])))
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    if mark_reviewed:
        rev = load_reviewed()
        rev.add(img_name)
        save_reviewed(rev)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<title>Mining Rock Labeler — Gán nhãn cục đá YOLO</title>
<style>
  * { box-sizing: border-box; user-select: none; }
  body { margin: 0; background: #0d1117; color: #e6edf3; font-family: system-ui, -apple-system, sans-serif; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 10px 18px; background: #161b22; border-bottom: 1px solid #30363d; gap: 12px; flex-wrap: wrap; }
  .title { font-weight: 700; font-size: 15px; color: #58a6ff; }
  .stats { font-family: ui-monospace, monospace; font-size: 13px; color: #9ecbff; display: flex; gap: 16px; align-items: center; }
  .badge { background: #1f2937; border: 1px solid #374151; padding: 3px 10px; border-radius: 999px; }
  .badge.ok { color: #3fb950; border-color: #238636; background: #0f2918; }
  .toolbar { display: flex; gap: 8px; align-items: center; }
  button { background: #21262d; color: #e6edf3; border: 1px solid #30363d; padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; }
  button:hover { background: #30363d; }
  button.primary { background: #238636; border-color: #2ea043; color: #fff; }
  button.primary:hover { background: #2ea043; }
  button.danger { background: #6e1d20; border-color: #f85149; color: #ffdcd7; }
  button.danger:hover { background: #8c2226; }
  button.cls-far { border-color: #2ecc71; color: #7ee787; }
  button.cls-far.active { background: #196c2e; border-color: #3fb950; color: #fff; box-shadow: 0 0 0 2px rgba(46,204,113,0.45); }
  button.cls-hit { border-color: #ff5722; color: #ffa185; }
  button.cls-hit.active { background: #b93815; border-color: #ff7043; color: #fff; box-shadow: 0 0 0 2px rgba(255,87,34,0.5); }
  main { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 14px; overflow: hidden; gap: 10px; }
  .canvas-wrap { position: relative; border: 2px solid #30363d; border-radius: 10px; overflow: hidden; background: #000; box-shadow: 0 12px 40px rgba(0,0,0,0.6); }
  canvas { display: block; cursor: crosshair; max-width: 96vw; max-height: calc(100vh - 150px); }
  .hints { font-size: 12px; color: #8b949e; display: flex; gap: 16px; flex-wrap: wrap; justify-content: center; }
  kbd { background: #21262d; border: 1px solid #484f58; border-radius: 4px; padding: 1px 6px; color: #f0f6fc; font-family: ui-monospace, monospace; font-size: 11px; }
</style>
</head>
<body>
<header>
  <div class="title">⛏️ Gán nhãn cục đá — Chức năng B (YOLO Dataset)</div>
  <div class="stats">
    <span id="lbl-idx" class="badge">0 / 0</span>
    <span id="lbl-name" class="badge">—</span>
    <span id="lbl-progress" class="badge ok">Đã duyệt: 0 • Khung đá: 0</span>
  </div>
  <div class="toolbar">
    <button id="btn-cls-0" class="cls-far active" onclick="setActiveCls(0)">1: Đá xa (FAR)</button>
    <button id="btn-cls-1" class="cls-hit" onclick="setActiveCls(1)">2: Đá sát tầm đập (HIT)</button>
    <button onclick="go(-1)">← Trước (A)</button>
    <button onclick="undoBox()">Hoàn tác (Z)</button>
    <button onclick="clearBoxes()">Xóa hết khung (C)</button>
    <button class="danger" onclick="deleteImage()">Xóa ảnh rác (X)</button>
    <button onclick="jumpNextUnreviewed()">Ảnh chưa duyệt (N)</button>
    <button class="primary" onclick="saveAndNext()">Lưu & Tiếp (Space / D) →</button>
  </div>
</header>
<main>
  <div class="canvas-wrap">
    <canvas id="cv" width="960" height="540"></canvas>
  </div>
  <div class="hints">
    <span><kbd>1</kbd> Nhãn Xanh = Đá xa (chạy lại)</span>
    <span><kbd>2</kbd> Nhãn Đỏ = Đá SÁT TẦM ĐẬP 3D (đập trúng ngay!)</span>
    <span><kbd>E</kbd> (trỏ vào khung) Đổi nhanh FAR ⇄ HIT</span>
    <span><kbd>Kéo chuột trái</kbd> Khoanh đá</span>
    <span><kbd>Chuột phải</kbd> Xóa khung</span>
    <span><kbd>Space</kbd>/<kbd>D</kbd> Lưu & Tiếp</span>
    <span><kbd>X</kbd> Xóa ảnh rác/menu</span>
  </div>
</main>
<script>
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
let images = [];
let reviewed = new Set();
let totalBoxesAll = 0;
let totalFarAll = 0;
let totalHitAll = 0;
let idx = 0;
let boxes = [];
let activeCls = 0;
let imgObj = new Image();
let drawing = false;
let startX = 0, startY = 0, curX = 0, curY = 0;
let mouseX = -1, mouseY = -1;

function setActiveCls(c) {
  activeCls = c === 1 ? 1 : 0;
  document.getElementById('btn-cls-0').classList.toggle('active', activeCls === 0);
  document.getElementById('btn-cls-1').classList.toggle('active', activeCls === 1);
  redraw();
}

function findBoxUnderMouse() {
  if (mouseX < 0 || mouseY < 0) return -1;
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    const x1 = (b.cx - b.w / 2) * cv.width, x2 = (b.cx + b.w / 2) * cv.width;
    const y1 = (b.cy - b.h / 2) * cv.height, y2 = (b.cy + b.h / 2) * cv.height;
    if (mouseX >= x1 && mouseX <= x2 && mouseY >= y1 && mouseY <= y2) return i;
  }
  return -1;
}

async function fetchList(preserveIdx = false) {
  const r = await fetch('/api/list');
  const d = await r.json();
  images = d.images || [];
  reviewed = new Set(d.reviewed || []);
  totalBoxesAll = d.total_boxes || 0;
  totalFarAll = d.total_far || 0;
  totalHitAll = d.total_hit || 0;
  if (!preserveIdx) {
    const firstUn = images.findIndex(n => !reviewed.has(n));
    idx = firstUn >= 0 ? firstUn : 0;
  } else if (idx >= images.length) {
    idx = Math.max(0, images.length - 1);
  }
  await loadCurrent();
}

async function loadCurrent() {
  if (!images.length) {
    ctx.clearRect(0, 0, cv.width, cv.height);
    document.getElementById('lbl-idx').textContent = '0 / 0';
    return;
  }
  const name = images[idx];
  const r = await fetch('/api/labels?name=' + encodeURIComponent(name));
  const d = await r.json();
  boxes = d.boxes || [];
  imgObj = new Image();
  imgObj.onload = () => {
    cv.width = imgObj.naturalWidth || 960;
    cv.height = imgObj.naturalHeight || 540;
    redraw();
  };
  imgObj.src = '/images/' + encodeURIComponent(name) + '?t=' + Date.now();
  updateHeader();
}

function updateHeader() {
  const name = images[idx] || '—';
  const doneMark = reviewed.has(name) ? ' ✅' : '';
  const nFar = boxes.filter(b => (b.cls || 0) === 0).length;
  const nHit = boxes.filter(b => b.cls === 1).length;
  document.getElementById('lbl-idx').textContent = `${idx + 1} / ${images.length}`;
  document.getElementById('lbl-name').textContent = `${name}${doneMark} (FAR:${nFar} • HIT:${nHit})`;
  document.getElementById('lbl-progress').textContent = `Đã duyệt: ${reviewed.size}/${images.length} • FAR: ${totalFarAll} • HIT: ${totalHitAll}`;
}

function redraw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (imgObj.complete && imgObj.naturalWidth) {
    ctx.drawImage(imgObj, 0, 0, cv.width, cv.height);
  }
  // Vẽ các khung đã khoanh (0 = rock_far xanh lá, 1 = rock_hit đỏ-cam)
  boxes.forEach((b, i) => {
    const isHit = (b.cls === 1);
    const x = (b.cx - b.w / 2) * cv.width;
    const y = (b.cy - b.h / 2) * cv.height;
    const w = b.w * cv.width;
    const h = b.h * cv.height;
    ctx.fillStyle = isHit ? 'rgba(255, 87, 34, 0.22)' : 'rgba(46, 204, 113, 0.16)';
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = isHit ? '#ff5722' : '#2ecc71';
    ctx.lineWidth = isHit ? 3.2 : 2.5;
    ctx.strokeRect(x, y, w, h);
    const tagTxt = isHit ? `HIT #${i + 1}` : `FAR #${i + 1}`;
    ctx.fillStyle = isHit ? '#ff5722' : '#2ecc71';
    ctx.fillRect(x, Math.max(0, y - 18), 58, 18);
    ctx.fillStyle = isHit ? '#fff' : '#000';
    ctx.font = 'bold 12px monospace';
    ctx.fillText(tagTxt, x + 4, Math.max(13, y - 5));
  });
  // Vẽ khung đang kéo
  if (drawing) {
    const isHit = (activeCls === 1);
    const x = Math.min(startX, curX), y = Math.min(startY, curY);
    const w = Math.abs(curX - startX), h = Math.abs(curY - startY);
    ctx.fillStyle = isHit ? 'rgba(255, 87, 34, 0.25)' : 'rgba(255, 204, 0, 0.18)';
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = isHit ? '#ff7043' : '#ffcc00';
    ctx.lineWidth = 2.2;
    ctx.strokeRect(x, y, w, h);
  }
  // Đường gióng chữ thập
  if (mouseX >= 0 && mouseY >= 0) {
    ctx.strokeStyle = activeCls === 1 ? 'rgba(255,112,67,0.55)' : 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mouseX, 0); ctx.lineTo(mouseX, cv.height);
    ctx.moveTo(0, mouseY); ctx.lineTo(cv.width, mouseY);
    ctx.stroke();
  }
}

function getPos(e) {
  const rect = cv.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(cv.width, (e.clientX - rect.left) * (cv.width / rect.width))),
    y: Math.max(0, Math.min(cv.height, (e.clientY - rect.top) * (cv.height / rect.height))),
  };
}

cv.addEventListener('mousedown', (e) => {
  if (e.button === 0) {
    const p = getPos(e);
    drawing = true;
    startX = curX = p.x;
    startY = curY = p.y;
    redraw();
  }
});

cv.addEventListener('mousemove', (e) => {
  const p = getPos(e);
  mouseX = p.x; mouseY = p.y;
  if (drawing) { curX = p.x; curY = p.y; }
  redraw();
});

cv.addEventListener('mouseleave', () => { mouseX = -1; mouseY = -1; redraw(); });

window.addEventListener('mouseup', (e) => {
  if (!drawing || e.button !== 0) return;
  drawing = false;
  const x1 = Math.min(startX, curX), y1 = Math.min(startY, curY);
  const bw = Math.abs(curX - startX), bh = Math.abs(curY - startY);
  if (bw >= 10 && bh >= 10) {
    boxes.push({
      cls: activeCls,
      cx: (x1 + bw / 2) / cv.width,
      cy: (y1 + bh / 2) / cv.height,
      w: bw / cv.width,
      h: bh / cv.height,
    });
    saveCurrent(false);
  }
  redraw();
  updateHeader();
});

cv.addEventListener('contextmenu', (e) => {
  e.preventDefault();
  const p = getPos(e);
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    const x1 = (b.cx - b.w / 2) * cv.width, x2 = (b.cx + b.w / 2) * cv.width;
    const y1 = (b.cy - b.h / 2) * cv.height, y2 = (b.cy + b.h / 2) * cv.height;
    if (p.x >= x1 && p.x <= x2 && p.y >= y1 && p.y <= y2) {
      boxes.splice(i, 1);
      saveCurrent(false);
      redraw();
      updateHeader();
      return;
    }
  }
});

async function saveCurrent(markReviewed = true) {
  if (!images.length) return;
  const name = images[idx];
  const r = await fetch('/api/labels', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, boxes, mark_reviewed: markReviewed }),
  });
  const d = await r.json();
  if (d.reviewed) reviewed = new Set(d.reviewed);
  if (typeof d.total_boxes === 'number') totalBoxesAll = d.total_boxes;
  if (typeof d.total_far === 'number') totalFarAll = d.total_far;
  if (typeof d.total_hit === 'number') totalHitAll = d.total_hit;
  updateHeader();
}

async function saveAndNext() {
  await saveCurrent(true);
  if (idx < images.length - 1) {
    idx++;
    await loadCurrent();
  } else {
    alert(`Đã duyệt tới ảnh cuối (${reviewed.size}/${images.length} ảnh, ${totalBoxesAll} khung đá)! Quay lại báo tui để bắt đầu Train AI YOLO nhé!`);
  }
}

async function go(delta) {
  idx = Math.max(0, Math.min(images.length - 1, idx + delta));
  await loadCurrent();
}

function undoBox() {
  if (boxes.length) { boxes.pop(); saveCurrent(false); redraw(); updateHeader(); }
}

function clearBoxes() {
  boxes = []; saveCurrent(false); redraw(); updateHeader();
}

async function deleteImage() {
  if (!images.length) return;
  const name = images[idx];
  await fetch('/api/delete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  await fetchList(true);
}

async function jumpNextUnreviewed() {
  const next = images.findIndex((n, i) => i > idx && !reviewed.has(n));
  const any = next >= 0 ? next : images.findIndex(n => !reviewed.has(n));
  if (any >= 0) { idx = any; await loadCurrent(); }
  else alert('Tất cả ảnh đã được duyệt xong rồi!');
}

window.addEventListener('keydown', (e) => {
  if (e.key === '1') {
    e.preventDefault();
    const bi = findBoxUnderMouse();
    if (bi >= 0) { boxes[bi].cls = 0; saveCurrent(false); redraw(); updateHeader(); }
    else { setActiveCls(0); }
  } else if (e.key === '2') {
    e.preventDefault();
    const bi = findBoxUnderMouse();
    if (bi >= 0) { boxes[bi].cls = 1; saveCurrent(false); redraw(); updateHeader(); }
    else { setActiveCls(1); }
  } else if (e.key === 'e' || e.key === 'E') {
    e.preventDefault();
    const bi = findBoxUnderMouse();
    if (bi >= 0) { boxes[bi].cls = boxes[bi].cls === 1 ? 0 : 1; saveCurrent(false); redraw(); updateHeader(); }
    else { setActiveCls(activeCls === 1 ? 0 : 1); }
  } else if (e.code === 'Space' || e.key === 'd' || e.key === 'D' || e.key === 'ArrowRight') {
    e.preventDefault(); saveAndNext();
  } else if (e.key === 'a' || e.key === 'A' || e.key === 'ArrowLeft') {
    e.preventDefault(); go(-1);
  } else if (e.key === 'z' || e.key === 'Z') {
    e.preventDefault(); undoBox();
  } else if (e.key === 'c' || e.key === 'C') {
    e.preventDefault(); clearBoxes();
  } else if (e.key === 'x' || e.key === 'X') {
    e.preventDefault(); deleteImage();
  } else if (e.key === 'n' || e.key === 'N') {
    e.preventDefault(); jumpNextUnreviewed();
  }
});

fetchList();
</script>
</body>
</html>
"""


def _count_boxes_by_class() -> tuple[int, int, int]:
    far_n = 0
    hit_n = 0
    for fn in os.listdir(LABELS_DIR):
        if fn.endswith(".txt"):
            with open(os.path.join(LABELS_DIR, fn), "r", encoding="utf-8") as f:
                for ln in f:
                    parts = ln.strip().split()
                    if len(parts) == 5:
                        if int(float(parts[0])) == 1:
                            hit_n += 1
                        else:
                            far_n += 1
    return far_n + hit_n, far_n, hit_n


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, status=HTTPStatus.OK):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if parsed.path == "/api/list":
            tot_b, far_b, hit_b = _count_boxes_by_class()
            self._send_json({
                "images": list_images(),
                "reviewed": sorted(load_reviewed()),
                "total_boxes": tot_b,
                "total_far": far_b,
                "total_hit": hit_b,
            })
            return
        if parsed.path == "/api/labels":
            qs = parse_qs(parsed.query)
            name = os.path.basename((qs.get("name") or [""])[0])
            self._send_json({"name": name, "boxes": read_boxes(name)})
            return
        if parsed.path.startswith("/images/"):
            name = os.path.basename(parsed.path[len("/images/"):])
            p = os.path.join(IMAGES_DIR, name)
            if not os.path.isfile(p):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            with open(p, "rb") as f:
                raw = f.read()
            ctype = "image/png" if name.lower().endswith(".png") else "image/jpeg"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if parsed.path == "/api/labels":
            name = os.path.basename(str(body.get("name", "")))
            boxes = body.get("boxes") or []
            mark_rev = bool(body.get("mark_reviewed", True))
            write_boxes(name, boxes, mark_reviewed=mark_rev)
            tot_b, far_b, hit_b = _count_boxes_by_class()
            self._send_json({
                "ok": True,
                "reviewed": sorted(load_reviewed()),
                "total_boxes": tot_b,
                "total_far": far_b,
                "total_hit": hit_b,
            })
            return
        if parsed.path == "/api/delete":
            name = os.path.basename(str(body.get("name", "")))
            ip = os.path.join(IMAGES_DIR, name)
            lp = label_path_for(name)
            if os.path.isfile(ip):
                os.remove(ip)
            if os.path.isfile(lp):
                os.remove(lp)
            rev = load_reviewed()
            rev.discard(name)
            save_reviewed(rev)
            self._send_json({"ok": True})
            return
        self.send_error(HTTPStatus.NOT_FOUND)


if __name__ == "__main__":
    print(f"Mining Labeler dang chay tai: http://127.0.0.1:{PORT} (Images: {len(list_images())})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
