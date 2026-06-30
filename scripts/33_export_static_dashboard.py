from __future__ import annotations

import argparse
import html
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.utils import read_json


def export_dashboard(run_dir: str | Path, output: str | Path) -> dict:
    run_dir = Path(run_dir)
    output = Path(output)
    assets = output / "assets"
    output.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)

    rows = []
    counts = Counter()
    lengths = defaultdict(list)
    for result_path in sorted((run_dir / "results").glob("*.json")):
        payload = read_json(result_path)
        image_name = payload.get("image", result_path.with_suffix(".jpg").name)
        vis_src = run_dir / "visualizations" / image_name
        vis_name = image_name
        if vis_src.exists():
            shutil.copy2(vis_src, assets / vis_name)
        for inst in payload.get("instances", []):
            fish_id = str(inst.get("predicted_id", "UNKNOWN"))
            counts[fish_id] += 1
            if inst.get("length_cm") is not None:
                lengths[fish_id].append(float(inst["length_cm"]))
            rows.append(
                {
                    "image": image_name,
                    "visualization": vis_name if vis_src.exists() else "",
                    "fish_id": fish_id,
                    "score": inst.get("score"),
                    "length_cm": inst.get("length_cm"),
                    "width_cm": inst.get("width_cm"),
                }
            )

    cards = []
    for fish_id, count in counts.most_common():
        avg_len = sum(lengths[fish_id]) / len(lengths[fish_id]) if lengths[fish_id] else 0.0
        cards.append(
            f"<div class='card'><div class='id'>{html.escape(fish_id)}</div>"
            f"<div>{count} observations</div><div>{avg_len:.2f} cm avg length</div></div>"
        )

    table_rows = []
    for row in rows[:500]:
        link = (
            f"<a href='assets/{html.escape(row['visualization'])}' target='_blank'>view</a>"
            if row["visualization"]
            else ""
        )
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(row['image'])}</td>"
            f"<td>{html.escape(row['fish_id'])}</td>"
            f"<td>{row['score']}</td>"
            f"<td>{row['length_cm']}</td>"
            f"<td>{row['width_cm']}</td>"
            f"<td>{link}</td>"
            "</tr>"
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Fish Measurement + ReID Dashboard</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #12202f; background: #f6f8fb; }}
    h1 {{ margin-bottom: 4px; }}
    .subtitle {{ color: #5b6778; margin-bottom: 24px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .card {{ background: white; border: 1px solid #dbe3ef; border-radius: 14px; padding: 14px 16px; box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06); }}
    .id {{ font-weight: 700; font-size: 18px; color: #0f766e; margin-bottom: 8px; }}
    table {{ width: 100%; border-collapse: collapse; background: white; border-radius: 14px; overflow: hidden; }}
    th, td {{ padding: 9px 12px; border-bottom: 1px solid #e8eef6; text-align: left; font-size: 14px; }}
    th {{ background: #102033; color: white; }}
    a {{ color: #0f766e; font-weight: 600; }}
  </style>
</head>
<body>
  <h1>Fish Measurement + ReID Dashboard</h1>
  <div class="subtitle">Run directory: {html.escape(str(run_dir))}; observations: {len(rows)}</div>
  <div class="cards">{''.join(cards)}</div>
  <table>
    <thead><tr><th>image</th><th>ID</th><th>score</th><th>length cm</th><th>width cm</th><th>visualization</th></tr></thead>
    <tbody>{''.join(table_rows)}</tbody>
  </table>
</body>
</html>
"""
    (output / "index.html").write_text(html_text, encoding="utf-8")
    return {"dashboard": str(output / "index.html"), "observations": len(rows), "identities": len(counts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(ROOT / "outputs/deploy_inference"))
    parser.add_argument("--output", default=str(ROOT / "outputs/dashboard"))
    args = parser.parse_args()
    print(export_dashboard(args.run_dir, args.output))


if __name__ == "__main__":
    main()
