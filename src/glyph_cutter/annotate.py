"""Lightweight local web tool for judging and annotating page/border/inner-area layouts.

Launch via:
    glyph-cutter annotate path/to/images_or_jsonl --out annotations.jsonl --port 8765

Pre-fills every page with `layout.analyze(image)` so a reviewer can accept good predictions with
one keypress (`Enter`/`A`), drag handles to correct `page_box`, `gutter_box` or `inner_areas`, or
flag failures with a note. Every save writes directly to `annotations.jsonl`.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from . import layout
from .schema import Box

MAX_DISPLAY_SIDE = 1400


@dataclass(frozen=True)
class Sample:
    id: str
    title: str
    image_path: Path


def _page_ids(files: list[Path], root: Path) -> list[str]:
    """Each file's path below `root` without its suffix, or with it where two files would share an id."""
    stems = [path.relative_to(root).with_suffix("").as_posix() for path in files]
    count = Counter(stems)
    return [
        stem if count[stem] == 1 else path.relative_to(root).as_posix()
        for stem, path in zip(stems, files, strict=True)
    ]


def _distinct(samples: list[Sample]) -> list[Sample]:
    """The samples, once no two are known to share an id."""
    repeated = [sid for sid, count in Counter(sample.id for sample in samples).items() if count > 1]
    if repeated:
        raise ValueError(f"several pages have the id {repeated[0]!r}")
    return samples


def load_samples(source: Path, *, limit: int = 40, diverse: bool = True) -> list[Sample]:
    """Load pages from a directory of images or a benchmark JSONL listing."""
    if source.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
        files = sorted(p for p in source.rglob("*") if p.suffix.lower() in exts)
        samples = [
            Sample(id=sid, title=p.parent.name, image_path=p)
            for sid, p in zip(_page_ids(files, source), files, strict=True)
        ]
        return _distinct(samples[:limit])

    if source.suffix.lower() == ".jsonl":
        base = source.parent
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        if diverse:
            by_book: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                by_book[r.get("title", r.get("document", "unknown"))].append(r)
            picked: list[dict] = []
            # Round-robin across books for maximum layout diversity.
            books = sorted(by_book)
            idx = 0
            while len(picked) < limit and any(idx < len(by_book[b]) for b in books):
                for b in books:
                    if idx < len(by_book[b]) and len(picked) < limit:
                        picked.append(by_book[b][idx])
                idx += 1
            rows = picked
        else:
            rows = rows[:limit]
        return _distinct(
            [
                Sample(
                    id=str(r["id"]),
                    title=str(r.get("title", "")),
                    image_path=(base / r["image"]).resolve(),
                )
                for r in rows
                if (base / r["image"]).exists()
            ]
        )

    if source.is_file():
        return [Sample(id=source.stem, title=source.parent.name, image_path=source)]

    raise FileNotFoundError(f"Source not found: {source}")


def _box_to_list(box: Box) -> list[int]:
    return list(box.rounded())


class AnnotationStore:
    """Thread-safe JSONL store for layout annotations."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.records: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.records[row["id"]] = row

    def save(self, record: dict) -> None:
        with self._lock:
            records = {**self.records, record["id"]: record}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".part")
            with tmp.open("w", encoding="utf-8") as fh:
                for key in sorted(records):
                    fh.write(json.dumps(records[key], ensure_ascii=False) + "\n")
            tmp.replace(self.path)
            self.records = records


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>glyph-cutter layout annotator</title>
<style>
  :root {
    --bg: #111318; --panel: #1a1d24; --border: #2c313d; --text: #e6e9ef; --muted: #9aa2b1;
    --blue: #3b82f6; --green: #22c55e; --purple: #a855f7; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font: 14px/1.4 system-ui, -apple-system, sans-serif; background: var(--bg);
    color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; align-items: center; gap: 10px; padding: 8px 14px;
    background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  header .title { font-weight: 600; margin-right: 6px; }
  header .meta { color: var(--muted); font-size: 13px; }
  header .spacer { flex: 1; }
  button, select, input[type=text] {
    background: #232732; color: var(--text); border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 10px; font: inherit; cursor: pointer;
  }
  button:hover { background: #2d3240; }
  button.active { outline: 2px solid var(--text); }
  button.ok { background: #15803d; border-color: #16a34a; }
  button.ok:hover { background: #16a34a; }
  button.bad { background: #991b1b; border-color: #dc2626; }
  button.bad:hover { background: #b91c1c; }
  main { flex: 1; display: flex; min-height: 0; }
  .stage {
    flex: 1; display: flex; align-items: center; justify-content: center;
    overflow: hidden; position: relative; padding: 12px;
  }
  canvas {
    max-width: 100%; max-height: 100%; cursor: crosshair; box-shadow: 0 8px 28px rgba(0,0,0,.5);
  }
  aside {
    width: 290px; background: var(--panel); border-left: 1px solid var(--border);
    padding: 12px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto;
  }
  .group {
    display: flex; flex-direction: column; gap: 6px; padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .group h3 {
    margin: 0; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
  }
  .row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .pill { font-size: 12px; padding: 4px 8px; border-radius: 999px; border: 1px solid var(--border); }
  .pill.page { border-color: var(--blue); color: #93c5fd; }
  .pill.inner { border-color: var(--green); color: #86efac; }
  .pill.gutter { border-color: var(--purple); color: #d8b4fe; }
  .status-badge { font-size: 12px; padding: 2px 8px; border-radius: 999px; background: #2a2f3a; }
  .status-badge.accepted { background: #14532d; color: #86efac; }
  .status-badge.corrected { background: #78350f; color: #fde68a; }
  .status-badge.rejected { background: #7f1d1d; color: #fca5a5; }
  .problem { color: #fca5a5; font-size: 13px; }
  kbd { background: #2c313d; padding: 1px 5px; border-radius: 4px; font-size: 11px; }
  .keys { font-size: 12px; color: var(--muted); line-height: 1.7; }
</style>
</head>
<body>
<header>
  <span class="title">glyph-cutter layout</span>
  <button id="prevBtn">&larr;</button>
  <span id="counter" class="meta">0 / 0</span>
  <button id="nextBtn">&rarr;</button>
  <select id="filterSel">
    <option value="all">All</option>
    <option value="unreviewed">Unreviewed</option>
    <option value="flagged">Flagged / Corrected</option>
  </select>
  <span id="bookTitle" class="meta"></span>
  <span id="statusBadge" class="status-badge">unreviewed</span>
  <span id="problem" class="problem" role="alert"></span>
  <span class="spacer"></span>
  <span id="progress" class="meta"></span>
</header>
<main>
  <div class="stage"><canvas id="cv"></canvas></div>
  <aside>
    <div class="group">
      <h3>Active box (drag edges or redraw)</h3>
      <div class="row" id="layerButtons"></div>
      <div class="row">
        <button id="addInnerBtn">+ Inner</button>
        <button id="delInnerBtn">&minus; Inner</button>
        <button id="spreadBtn">Spread (S)</button>
        <button id="resetBtn">Reset (R)</button>
      </div>
    </div>
    <div class="group">
      <h3>Flags &amp; note</h3>
      <label><input type="checkbox" id="hasBorderChk"> Has woodblock border</label>
      <input type="text" id="noteInp" placeholder="Note (e.g. missed right border)">
    </div>
    <div class="group">
      <h3>Verdict</h3>
      <div class="row">
        <button id="acceptBtn" class="ok">Accept / Save (Enter)</button>
        <button id="flagBtn" class="bad">Flag bad (X)</button>
      </div>
    </div>
    <div class="group keys">
      <h3>Shortcuts</h3>
      <div><kbd>Enter</kbd> / <kbd>A</kbd> Save &amp; next</div>
      <div><kbd>X</kbd> Flag bad &amp; next</div>
      <div>
        <kbd>1</kbd> Page &nbsp;<kbd>2</kbd> Inner R &nbsp;<kbd>3</kbd> Inner L
      </div>
      <div><kbd>S</kbd> Toggle spread &nbsp;<kbd>R</kbd> Reset auto</div>
      <div><kbd>&larr;</kbd> / <kbd>&rarr;</kbd> Prev / Next</div>
    </div>
  </aside>
</main>
<script>
let items = [], filtered = [], cur = 0;
let state = null; // {page_size, page_box, gutter_box, inner_areas, has_border, is_spread, note, dirty}
let activeLayer = "inner0";
let img = new Image(), imgLoaded = false;
let loading = 0; // counts page loads, so that a late answer to an earlier one is dropped
let drag = null; // {mode: 'move'|'handle'|'draw', handle, startX, startY, origBox}

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

function showProblem(text) {
  document.getElementById("problem").textContent = text;
}

async function request(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function init() {
  const res = await fetch("/api/items");
  items = await res.json();
  applyFilter();
  if (filtered.length) loadItem(0);
}

function applyFilter() {
  const f = document.getElementById("filterSel").value;
  filtered = items.filter(it => {
    if (f === "unreviewed") return !it.status;
    if (f === "flagged") return it.status === "rejected" || it.status === "corrected";
    return true;
  });
  updateProgress();
}

function updateProgress() {
  const done = items.filter(i => i.status).length;
  const ok = items.filter(i => i.status === "accepted").length;
  const cor = items.filter(i => i.status === "corrected").length;
  const bad = items.filter(i => i.status === "rejected").length;
  const summary = `${done}/${items.length} (ok:${ok} cor:${cor} bad:${bad})`;
  document.getElementById("progress").textContent = summary;
}

async function loadItem(idx) {
  if (!filtered.length) return;
  cur = Math.max(0, Math.min(filtered.length - 1, idx));
  const it = filtered[cur];
  document.getElementById("counter").textContent = `${cur + 1} / ${filtered.length}`;
  document.getElementById("bookTitle").textContent = `${it.title} (${it.id})`;
  const badge = document.getElementById("statusBadge");
  badge.textContent = it.status || "unreviewed";
  badge.className = "status-badge " + (it.status || "");

  const load = ++loading;
  state = null;
  drag = null;
  imgLoaded = false;
  showProblem("");
  let data;
  try {
    data = await request(`/api/item/${encodeURIComponent(it.id)}`);
  } catch (error) {
    if (load === loading) showProblem(`Page not loaded: ${error.message}`);
    return;
  }
  if (load !== loading) return;
  state = {
    id: data.id,
    title: data.title,
    image_path: data.image_path,
    page_size: data.page_size,
    page_box: [...data.page_box],
    gutter_box: data.gutter_box ? [...data.gutter_box] : null,
    inner_areas: data.inner_areas.map(b => [...b]),
    has_border: !!data.has_border,
    is_spread: !!data.is_spread,
    note: data.note || "",
    auto: data.auto,
    dirty: false,
  };
  document.getElementById("hasBorderChk").checked = state.has_border;
  document.getElementById("noteInp").value = state.note;
  activeLayer = "inner0";
  rebuildLayerButtons();

  const scan = new Image();
  scan.onload = () => {
    if (load !== loading) return;
    img = scan;
    cv.width = scan.naturalWidth;
    cv.height = scan.naturalHeight;
    imgLoaded = true;
    render();
  };
  scan.onerror = () => { if (load === loading) showProblem("Image not loaded"); };
  scan.src = `/api/image/${encodeURIComponent(it.id)}`;
}

function innerLabel(i) {
  const n = state.inner_areas.length;
  if (n === 1) return "Inner";
  if (n === 2) {
    const a = state.inner_areas[0], b = state.inner_areas[1];
    const ax = a[0] + a[2] / 2, bx = b[0] + b[2] / 2;
    if (Math.abs(ax - bx) > Math.min(a[2], b[2]) * 0.4) {
      const isRight = (i === 0) ? (ax >= bx) : (bx > ax);
      return isRight ? "Inner R (1st)" : "Inner L (2nd)";
    }
  }
  return `Inner #${i + 1}`;
}

// Inner boxes in V-RTL reading order (rightmost first).
function readingOrder() {
  return state.inner_areas.map((_, i) => i).sort((i, j) => {
    const a = state.inner_areas[i], b = state.inner_areas[j];
    return (b[0] + b[2] / 2) - (a[0] + a[2] / 2);
  });
}

function selectLayer(key) {
  activeLayer = key;
  rebuildLayerButtons();
  render();
}

function rebuildLayerButtons() {
  const wrap = document.getElementById("layerButtons");
  wrap.innerHTML = "";
  const layers = [["page", "1: Page", "page"]];
  readingOrder().forEach((i, rank) => {
    const key = rank < 8 ? `${rank + 2}: ` : "";
    layers.push([`inner${i}`, `${key}${innerLabel(i)}`, "inner"]);
  });
  for (const [key, label, cls] of layers) {
    const b = document.createElement("button");
    b.textContent = label;
    b.className = `pill ${cls}` + (activeLayer === key ? " active" : "");
    b.onclick = () => { if (state) selectLayer(key); };
    wrap.appendChild(b);
  }
}

function getBox(key) {
  if (key === "page") return state.page_box;
  if (key === "gutter") return state.gutter_box;
  if (key.startsWith("inner")) return state.inner_areas[Number(key.slice(5))] || null;
  return null;
}

function setBox(key, b) {
  const clamped = [
    Math.max(0, Math.round(b[0])),
    Math.max(0, Math.round(b[1])),
    Math.max(10, Math.round(b[2])),
    Math.max(10, Math.round(b[3])),
  ];
  if (key === "page") state.page_box = clamped;
  else if (key === "gutter") state.gutter_box = clamped;
  else if (key.startsWith("inner")) state.inner_areas[Number(key.slice(5))] = clamped;
  state.dirty = true;
}

function toImgCoords(e) {
  const r = cv.getBoundingClientRect();
  const sx = state.page_size[0] / r.width;
  const sy = state.page_size[1] / r.height;
  return [(e.clientX - r.left) * sx, (e.clientY - r.top) * sy];
}

function drawBox(b, color, lw, selected, label) {
  if (!b) return;
  const sx = cv.width / state.page_size[0];
  const sy = cv.height / state.page_size[1];
  const [x, y, w, h] = [b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy];
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = selected ? lw + 2 : lw;
  ctx.strokeRect(x, y, w, h);
  if (label) {
    ctx.font = "bold 13px system-ui, sans-serif";
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = color;
    ctx.fillRect(x, Math.max(0, y - 20), tw, 20);
    ctx.fillStyle = "#0b0e14";
    ctx.fillText(label, x + 5, Math.max(14, y - 6));
  }
  if (selected) {
    ctx.fillStyle = color;
    const hs = 9;
    for (const [hx, hy] of [[x,y],[x+w,y],[x,y+h],[x+w,y+h],[x+w/2,y],[x+w/2,y+h],[x,y+h/2],[x+w,y+h/2]]) {
      ctx.fillRect(hx - hs/2, hy - hs/2, hs, hs);
    }
  }
  ctx.restore();
}

function render() {
  if (!imgLoaded || !state) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(img, 0, 0);
  // Shade outside page_box
  const sx = cv.width / state.page_size[0];
  const sy = cv.height / state.page_size[1];
  const [px, py, pw, ph] = [
    state.page_box[0]*sx, state.page_box[1]*sy, state.page_box[2]*sx, state.page_box[3]*sy
  ];
  ctx.fillStyle = "rgba(10,12,18,0.45)";
  ctx.fillRect(0, 0, cv.width, py);
  ctx.fillRect(0, py+ph, cv.width, cv.height-(py+ph));
  ctx.fillRect(0, py, px, ph);
  ctx.fillRect(px+pw, py, cv.width-(px+pw), ph);

  drawBox(state.page_box, "#3b82f6", 3, activeLayer === "page", "Page");
  state.inner_areas.forEach((b, i) => drawBox(b, "#22c55e", 3, activeLayer === `inner${i}`, innerLabel(i)));
}

function hitHandle(b, mx, my) {
  if (!b) return null;
  const tol = Math.max(18, state.page_size[0] * 0.018);
  const [x, y, w, h] = b;
  const nearL = Math.abs(mx - x) < tol, nearR = Math.abs(mx - (x+w)) < tol;
  const nearT = Math.abs(my - y) < tol, nearB = Math.abs(my - (y+h)) < tol;
  if (nearL && nearT) return "nw";
  if (nearR && nearT) return "ne";
  if (nearL && nearB) return "sw";
  if (nearR && nearB) return "se";
  if (nearL && my >= y && my <= y+h) return "w";
  if (nearR && my >= y && my <= y+h) return "e";
  if (nearT && mx >= x && mx <= x+w) return "n";
  if (nearB && mx >= x && mx <= x+w) return "s";
  return null;
}

cv.addEventListener("mousedown", e => {
  if (!state) return;
  const [mx, my] = toImgCoords(e);
  const b = getBox(activeLayer);
  const h = hitHandle(b, mx, my);
  if (h) {
    drag = { mode: "handle", handle: h, startX: mx, startY: my, orig: [...b] };
    return;
  }
  // Click directly on another inner box's edge/interior to select it effortlessly.
  for (let i = 0; i < state.inner_areas.length; i++) {
    const key = `inner${i}`;
    if (key === activeLayer) continue;
    const ib = state.inner_areas[i];
    const ih = hitHandle(ib, mx, my);
    if (ih || (mx >= ib[0] && mx <= ib[0] + ib[2] && my >= ib[1] && my <= ib[1] + ib[3])) {
      activeLayer = key;
      rebuildLayerButtons();
      render();
      if (ih) drag = { mode: "handle", handle: ih, startX: mx, startY: my, orig: [...ib] };
      return;
    }
  }
  drag = { mode: "draw", startX: mx, startY: my };
});

window.addEventListener("mousemove", e => {
  if (!drag || !state) return;
  const [mx, my] = toImgCoords(e);
  if (drag.mode === "draw") {
    const x = Math.min(drag.startX, mx), y = Math.min(drag.startY, my);
    setBox(activeLayer, [x, y, Math.abs(mx - drag.startX), Math.abs(my - drag.startY)]);
  } else if (drag.mode === "handle") {
    let [x, y, w, h] = drag.orig;
    let x2 = x + w, y2 = y + h;
    const dh = drag.handle;
    if (dh.includes("w")) x = Math.min(mx, x2 - 20);
    if (dh.includes("e")) x2 = Math.max(mx, x + 20);
    if (dh.includes("n")) y = Math.min(my, y2 - 20);
    if (dh.includes("s")) y2 = Math.max(my, y + 20);
    setBox(activeLayer, [x, y, x2 - x, y2 - y]);
  }
  render();
});

window.addEventListener("mouseup", () => { drag = null; });

async function saveVerdict(kind) {
  if (!state) return;
  const saved = state;
  const status = kind === "rejected" ? "rejected" : (state.dirty ? "corrected" : "accepted");
  const payload = {
    id: state.id,
    title: state.title,
    image_path: state.image_path,
    page_size: state.page_size,
    status,
    page_box: state.page_box,
    gutter_box: state.gutter_box,
    inner_areas: state.inner_areas,
    has_border: document.getElementById("hasBorderChk").checked,
    is_spread: state.inner_areas.length > 1,
    note: document.getElementById("noteInp").value.trim(),
  };
  showProblem("");
  try {
    await request("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (error) {
    showProblem(`${saved.id} not saved: ${error.message}`);
    return;
  }
  const found = items.find(i => i.id === saved.id);
  if (found) found.status = status;
  updateProgress();
  if (state !== saved) return; // The reviewer has moved to another page.
  if (cur + 1 < filtered.length) loadItem(cur + 1);
  else loadItem(cur);
}

function toggleSpread() {
  if (!state) return;
  const [px, py, pw, ph] = state.page_box;
  if (state.inner_areas.length <= 1) {
    const mid = Math.round(px + pw / 2);
    state.gutter_box = [mid - 12, py, 24, ph];
    state.inner_areas = [
      [px + 20, py + 20, Math.max(40, mid - px - 36), Math.max(40, ph - 40)],
      [mid + 16, py + 20, Math.max(40, px + pw - mid - 36), Math.max(40, ph - 40)],
    ];
    state.is_spread = true;
  } else {
    state.gutter_box = null;
    state.inner_areas = [[px + 20, py + 20, Math.max(40, pw - 40), Math.max(40, ph - 40)]];
    state.is_spread = false;
    activeLayer = "inner0";
  }
  state.dirty = true;
  rebuildLayerButtons();
  render();
}

function resetAuto() {
  if (!state || !state.auto) return;
  state.page_box = [...state.auto.page_box];
  state.gutter_box = state.auto.gutter_box ? [...state.auto.gutter_box] : null;
  state.inner_areas = state.auto.inner_areas.map(b => [...b]);
  state.has_border = !!state.auto.has_border;
  state.is_spread = !!state.auto.is_spread;
  state.dirty = false;
  document.getElementById("hasBorderChk").checked = state.has_border;
  activeLayer = "inner0";
  rebuildLayerButtons();
  render();
}

document.getElementById("prevBtn").onclick = () => loadItem(cur - 1);
document.getElementById("nextBtn").onclick = () => loadItem(cur + 1);
document.getElementById("filterSel").onchange = () => { applyFilter(); if (filtered.length) loadItem(0); };
document.getElementById("acceptBtn").onclick = () => saveVerdict("accepted");
document.getElementById("flagBtn").onclick = () => saveVerdict("rejected");
document.getElementById("addInnerBtn").onclick = () => {
  if (!state) return;
  const [px, py, pw, ph] = state.page_box;
  const nw = Math.round(pw * 0.4), nh = Math.round(ph * 0.7);
  state.inner_areas.push([Math.round(px + pw * 0.3), Math.round(py + ph * 0.15), nw, nh]);
  activeLayer = `inner${state.inner_areas.length - 1}`;
  state.dirty = true;
  rebuildLayerButtons();
  render();
};
document.getElementById("delInnerBtn").onclick = () => {
  if (!state || !activeLayer.startsWith("inner") || state.inner_areas.length <= 1) return;
  const idx = Number(activeLayer.slice(5));
  state.inner_areas.splice(idx, 1);
  activeLayer = "inner0";
  state.dirty = true;
  rebuildLayerButtons();
  render();
};
document.getElementById("spreadBtn").onclick = toggleSpread;
document.getElementById("resetBtn").onclick = resetAuto;
document.getElementById("hasBorderChk").onchange = () => { if (state) state.dirty = true; };

window.addEventListener("keydown", e => {
  if (document.activeElement.tagName === "INPUT") {
    if (e.key === "Enter") { e.preventDefault(); saveVerdict("accepted"); }
    return;
  }
  if (e.key === "Enter" || e.key === "a" || e.key === "A") { e.preventDefault(); saveVerdict("accepted"); }
  else if (e.key === "x" || e.key === "X") { e.preventDefault(); saveVerdict("rejected"); }
  else if (e.key === "ArrowRight") loadItem(cur + 1);
  else if (e.key === "ArrowLeft") loadItem(cur - 1);
  else if (e.key === "s" || e.key === "S") toggleSpread();
  else if (e.key === "r" || e.key === "R") resetAuto();
  else if (!state) return;
  else if (e.key === "1") selectLayer("page");
  else if (/^[2-9]$/.test(e.key)) {
    const inner = readingOrder()[Number(e.key) - 2];
    if (inner !== undefined) selectLayer(`inner${inner}`);
    else if (e.key === "4" && state.gutter_box) selectLayer("gutter");
  }
});

init();
</script>
</body>
</html>
"""


def serve(
    source: Path,
    out: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    limit: int = 40,
    diverse: bool = True,
) -> None:
    """Start the local layout annotation server."""
    samples = load_samples(source, limit=limit, diverse=diverse)
    by_id = {s.id: s for s in samples}
    store = AnnotationStore(out)
    auto_cache: dict[str, dict] = {}
    img_cache: dict[str, bytes] = {}

    def get_auto(sample: Sample) -> dict:
        if sample.id not in auto_cache:
            with Image.open(sample.image_path) as handle:
                image = handle.convert("RGB")
                res = layout.analyze(image)
            auto_cache[sample.id] = {
                "page_size": list(res.page_size),
                "page_box": _box_to_list(res.page_box),
                "gutter_box": _box_to_list(res.gutter_box) if res.gutter_box else None,
                "inner_areas": [_box_to_list(b) for b in res.inner_areas],
                "has_border": res.has_border,
                "is_spread": res.is_spread,
            }
        return auto_cache[sample.id]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _json(self, data, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/items":
                out_list = [
                    {
                        "id": s.id,
                        "title": s.title,
                        "status": store.records.get(s.id, {}).get("status", ""),
                    }
                    for s in samples
                ]
                self._json(out_list)
                return
            if path.startswith("/api/item/"):
                sid = urllib.parse.unquote(path[len("/api/item/") :])
                sample = by_id.get(sid)
                if sample is None:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    return
                auto = get_auto(sample)
                saved = store.records.get(sid)
                base = saved if saved is not None else auto
                self._json(
                    {
                        "id": sample.id,
                        "title": sample.title,
                        "image_path": str(sample.image_path),
                        "page_size": base["page_size"],
                        "page_box": base["page_box"],
                        "gutter_box": base.get("gutter_box"),
                        "inner_areas": base["inner_areas"],
                        "has_border": base.get("has_border", False),
                        "is_spread": base.get("is_spread", False),
                        "note": saved.get("note", "") if saved else "",
                        "auto": auto,
                    }
                )
                return
            if path.startswith("/api/image/"):
                sid = urllib.parse.unquote(path[len("/api/image/") :])
                sample = by_id.get(sid)
                if sample is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if sid not in img_cache:
                    with Image.open(sample.image_path) as handle:
                        im = handle.convert("RGB")
                        im.thumbnail((MAX_DISPLAY_SIDE, MAX_DISPLAY_SIDE), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        im.save(buf, format="JPEG", quality=88)
                        img_cache[sid] = buf.getvalue()
                raw = img_cache[sid]
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                store.save(payload)
            except OSError as error:
                self._json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._json({"ok": True})

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Annotating {len(samples)} pages -> {out}")
    print(f"Open http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
