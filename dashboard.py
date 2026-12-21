#!/usr/bin/env python3
"""Training dashboard: one self-contained HTML page (no network) from the
nightly records.

    python dashboard.py                         # -> D:/Nami/pages/nami-lm-dashboard.html
    python dashboard.py --root <checkout> --out page.html

Reads (all optional, under --root):
    runs/history.jsonl   one row per nightly run (label, verdict, exam, stable,
                         strict, bpb, fluency_new, log path, ...)
    logs/<run log>       per-epoch "ep N | loss=... | ... | 12.3s" lines ->
                         loss curve and seconds per epoch
    experiments.jsonl    train.py's row per training run (elapsed, params);
                         matched to a history row by timestamp
    runs/fluency.jsonl   checkpoint scores from `fluency.py --record`

The page shows: loss vs epoch per run, and per run: exam v1, exam v2,
held-out, stable, strict, fluency, seconds/epoch, bpb, with KEEP/REVERT
markers, a label filter, and a table view. Light and dark follow the OS.
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = Path("D:/Nami/pages/nami-lm-dashboard.html")
EP_LINE = re.compile(r"^\s*ep\s+(\d+)\s*\|\s*loss=([\d.]+)\s*\|\s*bpb=([\d.]+).*?\|\s*([\d.]+)s\s*$")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return rows


def parse_log(path: Path) -> dict:
    """Epoch curve from a nightly/train log: [[epoch, loss, bpb, seconds], ...]."""
    pts = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = EP_LINE.match(line)
                if m:
                    pts.append([int(m.group(1)), float(m.group(2)),
                                float(m.group(3)), float(m.group(4))])
    except OSError:
        return {"curve": [], "sec_per_epoch": None}
    spe = None
    if len(pts) >= 2 and pts[-1][0] > pts[0][0]:
        spe = (pts[-1][3] - pts[0][3]) / (pts[-1][0] - pts[0][0])
    return {"curve": [p[:3] for p in pts], "sec_per_epoch": spe}


def _ts(s: str | None):
    if s is None:   # strptime(None) -> TypeError -> None below; same result
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except (TypeError, ValueError):
            pass
    return None


def match_experiment(row: dict, exps: list[dict]) -> dict | None:
    """train.py row logged during this nightly run (between start and end)."""
    t0 = _ts(row.get("ts"))
    if not t0:
        return None
    t1 = t0 + timedelta(minutes=(row.get("minutes") or row.get("budget_min") or 0) + 5)
    for e in exps:
        te = _ts(e.get("timestamp"))
        if te and t0 <= te <= t1 and e.get("epochs") == row.get("epochs", e.get("epochs")):
            return e
    return None


def pair(v, i=0):
    return v[i] if isinstance(v, (list, tuple)) and len(v) > i else None


def collect(root: Path, fluency_log: Path | None = None) -> dict:
    hist = read_jsonl(root / "runs" / "history.jsonl")
    exps = read_jsonl(root / "experiments.jsonl")
    used = set()
    runs = []
    for i, r in enumerate(hist):
        log = parse_log(root / r["log"].replace("\\", "/")) if r.get("log") else \
            {"curve": [], "sec_per_epoch": None}
        e = match_experiment(r, exps)
        if e is not None:
            used.add(id(e))
        spe = log["sec_per_epoch"]
        if spe is None and e and e.get("epochs"):
            spe = e["elapsed_s"] / e["epochs"]
        runs.append({
            "id": i, "ts": r.get("ts"), "label": r.get("label", "?"),
            "verdict": r.get("verdict"), "keep_rule": r.get("keep_rule"),
            "exam": pair(r.get("exam_new")), "exam_all": pair(r.get("exam_new"), 1),
            "exam2": pair(r.get("exam2_new")), "exam2_all": pair(r.get("exam2_new"), 1),
            "holdout": pair(r.get("exam_new_holdout")),
            "holdout_all": pair(r.get("exam_new_holdout"), 1),
            "stable": r.get("stable_total"), "stable_all": r.get("stable_all"),
            "strict": r.get("strict_total"), "strict_all": r.get("all_total"),
            "fluency": r.get("fluency_new"), "bpb": r.get("bpb"), "loss": r.get("loss"),
            "epochs": r.get("epochs"), "minutes": r.get("minutes"),
            "sec_per_epoch": round(spe, 2) if spe else None,
            "params": (e or {}).get("config", {}).get("params"),
            "vocab": r.get("vocab"), "seed": r.get("seed"),
            "note": r.get("note"), "curve": log["curve"],
        })
    # train.py runs that no nightly row claims (manual / staged runs)
    for e in exps:
        if id(e) in used:
            continue
        runs.append({
            "id": len(runs), "ts": e.get("timestamp", "")[:16],
            "label": f"train.py {e.get('timestamp', '')[5:16]}", "verdict": None,
            "bpb": e.get("final_bpb"), "loss": e.get("final_loss"),
            "epochs": e.get("epochs"), "minutes": round(e.get("elapsed_s", 0) / 60, 1),
            "sec_per_epoch": round(e["elapsed_s"] / e["epochs"], 2) if e.get("epochs") else None,
            "params": e.get("config", {}).get("params"), "curve": [], "train_only": True,
        })
    runs.sort(key=lambda r: r.get("ts") or "")
    for i, r in enumerate(runs):
        r["id"] = i
    best = {}
    try:
        best = json.loads((root / "runs" / "best" / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {"runs": runs, "best": {k: best.get(k) for k in
                                    ("ts", "label", "exam_new", "exam_new_holdout",
                                     "stable_total", "stable_all", "strict_total",
                                     "all_total", "bpb", "fluency_new")},
            "fluency": read_jsonl(fluency_log or root / "runs" / "fluency.jsonl"),
            "generated": time.strftime("%Y-%m-%d %H:%M"), "root": str(root.resolve())}


PAGE = r"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>nami-lm training dashboard</title>
<style>
.viz-root{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;
 --grid:#e7e7e7;--axis:#c2c2c2;--ring:rgba(11,11,11,.10);--good:#0aac23;--older:#c9c9c9;
 --s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;
 --ring:rgba(255,255,255,.10);--older:#4a4a4a;
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;
 --ink2:#9c9c9c;--grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);--older:#4a4a4a;
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263}
html,body{margin:0}
.viz-root{background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI","Microsoft JhengHei",sans-serif;min-height:100vh;padding:20px 28px;box-sizing:border-box}
h1{font-size:20px;margin:0 0 2px}h2{font-size:15px;margin:0 0 8px}
.sub{color:var(--ink2);font-size:12px}
.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:14px 0}
.bar input[type=search]{font:inherit;padding:5px 9px;border:1px solid var(--axis);border-radius:6px;background:var(--surface);color:var(--ink);min-width:240px}
.bar label{color:var(--ink2);font-size:13px;display:flex;gap:5px;align-items:center}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
.tile,.card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:12px 14px}
.tile .k{color:var(--ink2);font-size:12px}.tile .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .v small{font-size:13px;color:var(--ink2);font-weight:400}
.card{margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px}
.grid .card{margin:0}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}
.gl{stroke:var(--grid);stroke-width:1}.ax{stroke:var(--axis);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--ink2);margin-top:6px}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
.legend .dot{width:9px;height:9px;border-radius:50%}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--ring);
 box-shadow:0 4px 14px rgba(0,0,0,.15);border-radius:8px;padding:7px 10px;font-size:12px;display:none;z-index:9;max-width:340px}
#tip b{font-weight:600}#tip .r{color:var(--ink2)}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th,td{padding:4px 7px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--ink2);font-weight:500;position:sticky;top:0;background:var(--surface)}
td.l,th.l{text-align:left}
.tw{max-height:420px;overflow:auto}
.keep{color:var(--good);font-weight:600}.rev{color:var(--ink2)}
.empty{color:var(--ink2);font-size:12px;padding:30px 0;text-align:center}
</style></head>
<body><div class="viz-root">
<h1>nami-lm training dashboard</h1>
<div class="sub" id="gen"></div>
<div class="bar">
 <input type="search" id="q" placeholder="filter by label (e.g. e6, nightly, -smoke)" aria-label="filter runs by label">
 <label><input type="checkbox" id="keeponly"> KEEP only</label>
 <label><input type="checkbox" id="trainonly" checked> include train.py-only runs</label>
 <span class="sub" id="count"></span>
</div>
<div class="tiles" id="tiles"></div>
<div class="card"><h2>Training loss vs epoch</h2><div class="sub">log scale; the 8 most recent runs in colour, older runs grey; hover for values</div>
 <div id="loss"></div><div class="legend" id="losslegend"></div></div>
<div class="legend" style="margin:0 0 8px"><span><i class="dot" style="background:var(--good)"></i>✓ KEEP</span>
 <span><i class="dot" style="border:2px solid var(--ink2);box-sizing:border-box"></i>✗ REVERT</span>
 <span><i class="dot" style="background:var(--ink2);opacity:.45"></i>no verdict (train.py only)</span></div>
<div class="grid" id="small"></div>
<div class="card" style="margin-top:14px"><h2>Checkpoint fluency (fluency.py --record)</h2><div id="flu"></div></div>
<div class="card"><h2>All runs</h2><div class="tw" id="table"></div></div>
<div id="tip" role="tooltip"></div>
</div>
<script>
const DATA = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const tip = document.getElementById("tip");
const RECENT = DATA.runs.filter(r => r.curve && r.curve.length).slice(-8).map(r => r.id);
const colorOf = id => { const k = RECENT.indexOf(id); return k < 0 ? "var(--older)" : `var(--s${k+1})`; };
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function txt(parent, x, y, s, anchor){ const t = el("text", {x, y, "text-anchor": anchor || "start"}, parent); t.textContent = s; return t; }
function showTip(ev, lines){ tip.replaceChildren(); lines.forEach((l, i) => { const d = document.createElement("div");
  if (i === 0) { const b = document.createElement("b"); b.textContent = l; d.appendChild(b); } else { d.className = "r"; d.textContent = l; }
  tip.appendChild(d); }); tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(ev.clientX + 14, innerWidth - w - 8) + "px";
  tip.style.top = Math.min(ev.clientY + 14, innerHeight - h - 8) + "px"; }
function hideTip(){ tip.style.display = "none"; }
function ticks(lo, hi, n){ const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out; }
const fmt = v => v == null ? "–" : Number.isInteger(v) ? String(v) : (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(Math.abs(v) >= 1 ? 2 : 3));

function visible(){
  const q = document.getElementById("q").value.trim().toLowerCase();
  const terms = q.split(/\s+/).filter(Boolean);
  return DATA.runs.filter(r => {
    if (document.getElementById("keeponly").checked && r.verdict !== "KEEP") return false;
    if (!document.getElementById("trainonly").checked && r.train_only) return false;
    const L = (r.label || "").toLowerCase();
    return terms.every(t => t.startsWith("-") ? (t.length < 2 || !L.includes(t.slice(1))) : L.includes(t));
  });
}

function lossChart(runs){
  const host = document.getElementById("loss"); host.replaceChildren();
  const leg = document.getElementById("losslegend"); leg.replaceChildren();
  const rs = runs.filter(r => r.curve && r.curve.length);
  if (!rs.length) { host.innerHTML = '<div class="empty">no per-epoch log lines for the selected runs</div>'; return; }
  const W = 900, H = 300, m = {l: 48, r: 16, t: 10, b: 28};
  let xmax = 1, ymin = Infinity, ymax = 0;
  rs.forEach(r => r.curve.forEach(p => { xmax = Math.max(xmax, p[0]); ymin = Math.min(ymin, p[1]); ymax = Math.max(ymax, p[1]); }));
  ymin = Math.max(ymin, 1e-3);
  const ly0 = Math.floor(Math.log10(ymin) * 2) / 2, ly1 = Math.ceil(Math.log10(ymax) * 2) / 2;
  const X = v => m.l + v / xmax * (W - m.l - m.r), Y = v => H - m.b - (Math.log10(Math.max(v, 1e-3)) - ly0) / (ly1 - ly0 || 1) * (H - m.t - m.b);
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "training loss per epoch, one line per run"}, host);
  [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10].filter(v => Math.log10(v) >= ly0 - 1e-9 && Math.log10(v) <= ly1 + 1e-9).forEach(v => {
    el("line", {x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gl"}, svg); txt(svg, m.l - 6, Y(v) + 4, v, "end"); });
  ticks(0, xmax, 8).forEach(v => { txt(svg, X(v), H - m.b + 16, v, "middle"); });
  el("line", {x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "ax"}, svg);
  txt(svg, W - m.r, H - 2, "epoch", "end"); txt(svg, 4, m.t + 4, "loss");
  const order = rs.slice().sort((a, b) => (RECENT.includes(a.id) ? 1 : 0) - (RECENT.includes(b.id) ? 1 : 0));
  order.forEach(r => { el("polyline", {points: r.curve.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" "),
    fill: "none", stroke: colorOf(r.id), "stroke-width": RECENT.includes(r.id) ? 2 : 1.2, "stroke-linejoin": "round", "data-id": r.id}, svg); });
  const hair = el("line", {y1: m.t, y2: H - m.b, class: "ax", visibility: "hidden"}, svg);
  const hit = el("rect", {x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent"}, svg);
  hit.addEventListener("pointermove", ev => {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const ep = (p.x - m.l) / (W - m.l - m.r) * xmax;
    const rows = []; let snap = null;
    rs.slice().reverse().forEach(r => { let best = null;
      r.curve.forEach(c => { if (!best || Math.abs(c[0] - ep) < Math.abs(best[0] - ep)) best = c; });
      if (best && Math.abs(best[0] - ep) <= Math.max(6, xmax / 40)) { snap = snap ?? best[0]; rows.push(`${r.label}: loss ${fmt(best[1])} · bpb ${fmt(best[2])} (ep ${best[0]})`); } });
    if (!rows.length) { hideTip(); hair.setAttribute("visibility", "hidden"); return; }
    hair.setAttribute("x1", X(snap)); hair.setAttribute("x2", X(snap)); hair.setAttribute("visibility", "visible");
    showTip(ev, [`epoch ≈ ${snap}`, ...rows.slice(0, 12), ...(rows.length > 12 ? [`… ${rows.length - 12} more`] : [])]);
  });
  hit.addEventListener("pointerleave", () => { hideTip(); hair.setAttribute("visibility", "hidden"); });
  rs.filter(r => RECENT.includes(r.id)).forEach(r => { const s = document.createElement("span");
    const i = document.createElement("i"); i.style.background = colorOf(r.id); s.appendChild(i);
    s.appendChild(document.createTextNode(`${r.label} (${r.ts})`)); leg.appendChild(s); });
  if (rs.some(r => !RECENT.includes(r.id))) { const s = document.createElement("span"); const i = document.createElement("i");
    i.style.background = "var(--older)"; s.appendChild(i); s.appendChild(document.createTextNode("older runs")); leg.appendChild(s); }
}

const METRICS = [
  ["exam", "Exam v1 (hits)", "exam_all", "higher is better"],
  ["exam2", "Exam v2 (hits)", "exam2_all", "higher is better"],
  ["holdout", "Held-out paraphrases", "holdout_all", "higher is better"],
  ["fluency", "Fluency (0-100)", null, "free writing, fluency.py"],
  ["stable", "Stable", "stable_all", "eval.py decision axis"],
  ["strict", "Strict", "strict_all", "eval.py"],
  ["sec_per_epoch", "Seconds per epoch", null, "lower is faster"],
  ["bpb", "Final bpb", null, "lower is better"],
];
function smallCharts(runs){
  const host = document.getElementById("small"); host.replaceChildren();
  METRICS.forEach(([key, title, allKey, note]) => {
    const card = document.createElement("div"); card.className = "card";
    const h = document.createElement("h2"); h.textContent = title; card.appendChild(h);
    const sub = document.createElement("div"); sub.className = "sub"; sub.textContent = note; card.appendChild(sub);
    host.appendChild(card);
    const pts = runs.filter(r => r[key] != null);
    if (!pts.length) { const e = document.createElement("div"); e.className = "empty"; e.textContent = "no data yet"; card.appendChild(e); return; }
    const W = 420, H = 170, m = {l: 40, r: 10, t: 10, b: 22};
    let lo = Math.min(...pts.map(r => r[key])), hi = Math.max(...pts.map(r => r[key]));
    if (lo === hi) { lo -= 1; hi += 1; } const pad = (hi - lo) * .12; lo -= pad; hi += pad;
    const n = runs.length, X = i => m.l + (n <= 1 ? .5 : i / (n - 1)) * (W - m.l - m.r), Y = v => H - m.b - (v - lo) / (hi - lo) * (H - m.t - m.b);
    const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title} per run`}, card);
    ticks(lo, hi, 4).forEach(v => { el("line", {x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gl"}, svg); txt(svg, m.l - 5, Y(v) + 4, fmt(v), "end"); });
    el("line", {x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "ax"}, svg);
    txt(svg, m.l, H - 5, runs[0].ts.slice(5, 10)); txt(svg, W - m.r, H - 5, runs[n - 1].ts.slice(5, 10), "end");
    const idx = new Map(runs.map((r, i) => [r.id, i]));
    el("polyline", {points: pts.map(r => `${X(idx.get(r.id)).toFixed(1)},${Y(r[key]).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--axis)", "stroke-width": 1.5}, svg);
    pts.forEach(r => { const x = X(idx.get(r.id)), y = Y(r[key]);
      const keep = r.verdict === "KEEP", rev = r.verdict === "REVERT";
      el("circle", {cx: x, cy: y, r: 4.5, fill: keep ? "var(--good)" : rev ? "var(--surface)" : "var(--ink2)",
        "fill-opacity": keep || rev ? 1 : .45, stroke: keep ? "var(--surface)" : "var(--ink2)", "stroke-width": keep ? 2 : 1.5}, svg);
      const hit = el("circle", {cx: x, cy: y, r: 11, fill: "transparent", tabindex: 0}, svg);
      const lines = () => [r.label, `${r.ts} · ${r.verdict ? (keep ? "✓ KEEP" : "✗ REVERT") + (r.keep_rule ? ` (${r.keep_rule})` : "") : "train.py only"}`,
        `${title}: ${fmt(r[key])}${allKey && r[allKey] ? " / " + r[allKey] : ""}`];
      hit.addEventListener("pointermove", ev => showTip(ev, lines()));
      hit.addEventListener("focus", () => { const b = hit.getBoundingClientRect(); showTip({clientX: b.right, clientY: b.bottom}, lines()); });
      hit.addEventListener("pointerleave", hideTip); hit.addEventListener("blur", hideTip);
    });
  });
}

function tiles(){
  const b = DATA.best || {}, host = document.getElementById("tiles"); host.replaceChildren();
  const last = DATA.runs.filter(r => r.verdict).slice(-1)[0] || {};
  const bestFlu = DATA.fluency.filter(f => f.name === "best").slice(-1)[0];
  const T = [["runs/best", b.label || "–", b.ts || ""],
    ["best exam v1", b.exam_new ? b.exam_new[0] : "–", b.exam_new ? "/ " + b.exam_new[1] : ""],
    ["best held-out", b.exam_new_holdout ? b.exam_new_holdout[0] : "–", b.exam_new_holdout ? "/ " + b.exam_new_holdout[1] : ""],
    ["best stable / strict", b.stable_total != null ? `${b.stable_total} / ${b.strict_total}` : "–", ""],
    ["best fluency", b.fluency_new ?? (bestFlu ? bestFlu.fluency : "–"), b.fluency_new == null && bestFlu ? `fluency.py ${bestFlu.ts}` : ""],
    ["last run", last.label || "–", last.verdict ? (last.verdict === "KEEP" ? "✓ KEEP" : "✗ REVERT") : ""]];
  T.forEach(([k, v, s]) => { const d = document.createElement("div"); d.className = "tile";
    const a = document.createElement("div"); a.className = "k"; a.textContent = k;
    const c = document.createElement("div"); c.className = "v"; c.textContent = v + " ";
    const sm = document.createElement("small"); sm.textContent = s; c.appendChild(sm);
    d.appendChild(a); d.appendChild(c); host.appendChild(d); });
}

function table(host, cols, rows){
  host.replaceChildren(); if (!rows.length) { host.innerHTML = '<div class="empty">no rows</div>'; return; }
  const t = document.createElement("table"), hr = t.createTHead().insertRow();
  cols.forEach(([k, name, cls]) => { const th = document.createElement("th"); th.textContent = name; if (cls) th.className = cls; hr.appendChild(th); });
  const tb = t.createTBody();
  rows.forEach(r => { const tr = tb.insertRow(); cols.forEach(([k, , cls, f]) => { const td = tr.insertCell(); if (cls) td.className = cls;
    const v = f ? f(r) : r[k]; td.textContent = v == null ? "–" : (typeof v === "number" ? fmt(v) : v);
    if (k === "verdict") td.className = v && v.startsWith("✓") ? "keep" : "rev"; }); });
  host.appendChild(t);
}
const frac = (a, b) => r => r[a] == null ? null : `${r[a]}/${r[b] ?? "?"}`;
function render(){
  const runs = visible();
  document.getElementById("count").textContent = `${runs.length} of ${DATA.runs.length} runs`;
  lossChart(runs); smallCharts(runs);
  table(document.getElementById("table"), [
    ["ts", "time", "l"], ["label", "label", "l"],
    ["verdict", "verdict", "l", r => r.verdict ? (r.verdict === "KEEP" ? "✓ KEEP" : "✗ REVERT") + (r.keep_rule ? ` (${r.keep_rule})` : "") : null],
    ["exam", "exam v1", "", frac("exam", "exam_all")], ["exam2", "exam v2", "", frac("exam2", "exam2_all")],
    ["holdout", "held-out", "", frac("holdout", "holdout_all")], ["stable", "stable", "", frac("stable", "stable_all")],
    ["strict", "strict", "", frac("strict", "strict_all")], ["fluency", "fluency"], ["bpb", "bpb"], ["loss", "loss"],
    ["epochs", "epochs"], ["sec_per_epoch", "s/epoch"], ["minutes", "min"], ["params", "params"], ["seed", "seed"],
    ["note", "note", "l"]], runs.slice().reverse());
}
document.getElementById("gen").textContent = `generated ${DATA.generated} from ${DATA.root} · ${DATA.runs.length} runs`;
tiles();
table(document.getElementById("flu"), [["ts", "time", "l"], ["name", "checkpoint", "l"], ["fluency", "fluency"], ["ppl", "ppl"],
  ["distinct2", "distinct-2"], ["rep", "repetition"], ["punct", "ends with punct."], ["n_samples", "samples"]], DATA.fluency.slice().reverse());
["q", "keeponly", "trainonly"].forEach(id => document.getElementById(id).addEventListener("input", render));
render();
</script></body></html>
"""


def render(data: dict) -> str:
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("__DATA__", blob)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    ap = argparse.ArgumentParser(description="nami-lm training dashboard (HTML)")
    ap.add_argument("--root", default=str(HERE), help="checkout with runs/, logs/, experiments.jsonl")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--fluency-log", default=None, help="default <root>/runs/fluency.jsonl")
    a = ap.parse_args()
    data = collect(Path(a.root), Path(a.fluency_log) if a.fluency_log else None)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(render(data), encoding="utf-8")
    tmp.replace(out)
    print(f"dashboard: {len(data['runs'])} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
