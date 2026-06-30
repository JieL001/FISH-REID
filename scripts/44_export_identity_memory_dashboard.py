from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json


def _resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.exists():
        return path
    candidate = ROOT / path
    if candidate.exists():
        return candidate
    return path


def _fmt(value: Any, ndigits: int = 2) -> str:
    if value is None or value == "":
        return "-"
    try:
        return f"{float(value):.{ndigits}f}"
    except (TypeError, ValueError):
        return html.escape(str(value))


def _svg_line(points: list[dict[str, Any]], field: str, color: str) -> str:
    clean = [(p.get("frame_id"), p.get(field)) for p in points if p.get("frame_id") is not None and p.get(field) is not None]
    if len(clean) < 2:
        return "<div class='empty-chart'>not enough points</div>"
    xs = [float(x) for x, _ in clean]
    ys = [float(y) for _, y in clean]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_max == x_min:
        x_max += 1.0
    if y_max == y_min:
        y_max += 1.0
        y_min -= 1.0
    width, height = 360, 120
    pad_l, pad_r, pad_t, pad_b = 32, 12, 14, 24

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * (width - pad_l - pad_r)

    def sy(y: float) -> float:
        return pad_t + (y_max - y) / (y_max - y_min) * (height - pad_t - pad_b)

    path = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in clean)
    circles = "".join(f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='2.8'/>" for x, y in clean)
    return f"""
<svg class="chart" viewBox="0 0 {width} {height}" role="img">
  <line x1="{pad_l}" y1="{height-pad_b}" x2="{width-pad_r}" y2="{height-pad_b}" class="axis"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height-pad_b}" class="axis"/>
  <text x="{pad_l}" y="{height-6}" class="tick">f{int(x_min)}</text>
  <text x="{width-pad_r-36}" y="{height-6}" class="tick">f{int(x_max)}</text>
  <text x="2" y="{sy(y_max)+4:.1f}" class="tick">{y_max:.1f}</text>
  <text x="2" y="{sy(y_min)+4:.1f}" class="tick">{y_min:.1f}</text>
  <polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
  <g fill="{color}">{circles}</g>
</svg>
"""


def _copy_crop(crop_path: str, assets_dir: Path) -> str:
    if not crop_path:
        return ""
    src = _resolve_path(crop_path)
    if not src.exists():
        return ""
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / src.name
    if not target.exists():
        shutil.copy2(src, target)
    return f"assets/{target.name}"


def export_identity_memory_dashboard(memory: str | Path, output: str | Path) -> dict[str, Any]:
    memory_path = Path(memory)
    payload = read_json(memory_path)
    output = Path(output)
    assets_dir = output / "assets"
    output.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    summary = payload.get("summary", {})
    identity_cards = []
    for fish_id, record in sorted(payload.get("identities", {}).items()):
        traits = record.get("traits_cm", {})
        tl = traits.get("total_length_cm", {})
        bh = traits.get("body_height_cm", {})
        new_badge = "<span class='badge new'>new</span>" if record.get("is_new_identity_from_latest_update") else "<span class='badge'>active</span>"
        crop_imgs = []
        for obs in record.get("latest_observations", [])[-4:]:
            rel = _copy_crop(str(obs.get("crop", "")), assets_dir)
            if rel:
                crop_imgs.append(f"<img src='{html.escape(rel)}' alt='{html.escape(fish_id)} crop'>")
        crops_html = "".join(crop_imgs) if crop_imgs else "<div class='empty-crops'>no crop preview</div>"
        identity_cards.append(
            f"""
<section class="identity-card">
  <div class="identity-head">
    <div><h2>{html.escape(fish_id)} {new_badge}</h2><p>{record.get('observations')} observations; frames {record.get('frame_range', {}).get('first_frame')}-{record.get('frame_range', {}).get('last_frame')}</p></div>
    <div class="score">avg score<br><strong>{_fmt(record.get('avg_reid_score'), 4)}</strong></div>
  </div>
  <div class="metrics">
    <div><span>TL mean</span><strong>{_fmt(tl.get('mean'))} cm</strong></div>
    <div><span>TL latest</span><strong>{_fmt(tl.get('latest'))} cm</strong></div>
    <div><span>BH mean</span><strong>{_fmt(bh.get('mean'))} cm</strong></div>
    <div><span>Gallery samples</span><strong>{record.get('gallery_samples')}</strong></div>
  </div>
  <div class="charts">
    <div><h3>Total length</h3>{_svg_line(record.get('time_series', []), 'total_length_cm', '#2563eb')}</div>
    <div><h3>Body height</h3>{_svg_line(record.get('time_series', []), 'body_height_cm', '#0f766e')}</div>
  </div>
  <div class="crop-strip">{crops_html}</div>
</section>
"""
        )

    events = []
    for event in payload.get("events", [])[-12:]:
        events.append(
            "<li>"
            f"<span>{html.escape(str(event.get('type', 'event')))}</span>"
            f"<code>{html.escape(json.dumps(event, ensure_ascii=False))}</code>"
            "</li>"
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Lifelong Fish Identity Memory</title>
  <style>
    :root {{ --ink:#132033; --muted:#687386; --line:#dde6ef; --bg:#f3f7fb; --panel:#ffffff; --teal:#0f766e; --blue:#2563eb; --amber:#b45309; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; color: var(--ink); background: radial-gradient(circle at top left, #dff4ef 0, transparent 34rem), var(--bg); }}
    header {{ padding: 34px 42px 22px; border-bottom: 1px solid var(--line); background: rgba(255,255,255,.72); backdrop-filter: blur(8px); }}
    h1 {{ margin: 0 0 8px; font-size: 30px; }}
    .subtitle {{ color: var(--muted); }}
    .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; padding: 24px 42px; }}
    .summary-card, .identity-card, .events {{ background: var(--panel); border: 1px solid var(--line); border-radius: 18px; box-shadow: 0 14px 34px rgba(15, 23, 42, .07); }}
    .summary-card {{ padding: 18px; }}
    .summary-card span {{ color: var(--muted); display:block; margin-bottom:6px; }}
    .summary-card strong {{ font-size: 28px; }}
    main {{ padding: 0 42px 42px; display: grid; gap: 18px; }}
    .identity-card {{ padding: 20px; }}
    .identity-head {{ display:flex; justify-content:space-between; gap:16px; border-bottom:1px solid var(--line); padding-bottom:14px; }}
    h2 {{ margin:0; font-size:23px; }}
    h3 {{ margin:0 0 8px; font-size:14px; color:var(--muted); font-weight:600; }}
    p {{ margin:6px 0 0; color:var(--muted); }}
    .badge {{ display:inline-block; vertical-align:middle; margin-left:8px; padding:3px 8px; border-radius:999px; background:#e6f4f1; color:var(--teal); font-size:12px; font-weight:700; }}
    .badge.new {{ background:#fff2d8; color:var(--amber); }}
    .score {{ text-align:right; color:var(--muted); }}
    .score strong {{ color:var(--ink); font-size:20px; }}
    .metrics {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap:10px; margin:16px 0; }}
    .metrics div {{ border:1px solid var(--line); border-radius:14px; padding:11px 12px; background:#fbfdff; }}
    .metrics span {{ color:var(--muted); display:block; font-size:12px; }}
    .metrics strong {{ font-size:18px; }}
    .charts {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap:18px; }}
    .chart {{ width:100%; max-width:440px; background:#fbfdff; border:1px solid var(--line); border-radius:12px; }}
    .axis {{ stroke:#94a3b8; stroke-width:1; }}
    .tick {{ fill:#64748b; font-size:10px; }}
    .empty-chart, .empty-crops {{ color:var(--muted); padding:20px; border:1px dashed var(--line); border-radius:12px; }}
    .crop-strip {{ display:flex; gap:10px; flex-wrap:wrap; margin-top:16px; }}
    .crop-strip img {{ width:112px; height:70px; object-fit:cover; border-radius:12px; border:1px solid var(--line); }}
    .events {{ padding:20px; }}
    .events ul {{ list-style:none; padding:0; margin:0; display:grid; gap:10px; }}
    .events li {{ display:grid; gap:4px; }}
    .events span {{ font-weight:700; color:var(--teal); }}
    code {{ white-space:pre-wrap; font-size:12px; color:#334155; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:8px; display:block; }}
  </style>
</head>
<body>
  <header>
    <h1>Lifelong Fish Identity Memory</h1>
    <div class="subtitle">Source: {html.escape(str(memory_path))}</div>
  </header>
  <section class="summary">
    <div class="summary-card"><span>Identities</span><strong>{summary.get('identities')}</strong></div>
    <div class="summary-card"><span>Observations</span><strong>{summary.get('observations')}</strong></div>
    <div class="summary-card"><span>Known</span><strong>{summary.get('known_observations')}</strong></div>
    <div class="summary-card"><span>Unknown</span><strong>{summary.get('unknown_observations')}</strong></div>
    <div class="summary-card"><span>New IDs</span><strong>{html.escape(', '.join(summary.get('new_identities_from_latest_update', [])) or 'none')}</strong></div>
  </section>
  <main>
    {''.join(identity_cards)}
    <section class="events"><h2>Recent Events</h2><ul>{''.join(events)}</ul></section>
  </main>
</body>
</html>
"""
    (output / "index.html").write_text(html_text, encoding="utf-8")
    return {"dashboard": str(output / "index.html"), "identities": len(payload.get("identities", {})), "assets": len(list(assets_dir.glob("*")))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a static dashboard for the lifelong fish identity memory.")
    parser.add_argument("--memory", default=str(ROOT / "outputs/identity_memory/identity_memory.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/identity_memory_dashboard"))
    args = parser.parse_args()
    print(json.dumps(export_identity_memory_dashboard(args.memory, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
