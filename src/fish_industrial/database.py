from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .utils import read_json


SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image TEXT NOT NULL,
    frame_id INTEGER,
    instance_id INTEGER,
    camera_id TEXT,
    predicted_id TEXT,
    score REAL,
    length_cm REAL,
    width_cm REAL,
    geometry_json TEXT,
    bbox_json TEXT,
    crop TEXT,
    result_file TEXT
);
CREATE INDEX IF NOT EXISTS idx_observations_predicted_id ON observations(predicted_id);
CREATE INDEX IF NOT EXISTS idx_observations_frame ON observations(frame_id);
"""


def init_db(db_path: str | Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def ingest_results(results_dir: str | Path, db_path: str | Path, reset: bool = True) -> dict:
    results_dir = Path(results_dir)
    conn = init_db(db_path)
    if reset:
        conn.execute("DELETE FROM observations")
    inserted = 0
    for result_file in sorted(results_dir.glob("*.json")):
        payload = read_json(result_file)
        for inst in payload.get("instances", []):
            conn.execute(
                """
                INSERT INTO observations (
                    image, frame_id, instance_id, camera_id, predicted_id, score,
                    length_cm, width_cm, geometry_json, bbox_json, crop, result_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inst.get("image", payload.get("image")),
                    inst.get("frame_id"),
                    inst.get("instance_id"),
                    inst.get("camera_id"),
                    inst.get("predicted_id"),
                    inst.get("score"),
                    inst.get("length_cm"),
                    inst.get("width_cm"),
                    json.dumps(inst.get("geometry", {}), ensure_ascii=False),
                    json.dumps(inst.get("bbox_xyxy", []), ensure_ascii=False),
                    inst.get("crop"),
                    str(result_file),
                ),
            )
            inserted += 1
    conn.commit()
    identity_rows = conn.execute(
        "SELECT predicted_id, COUNT(*), AVG(length_cm), AVG(width_cm) "
        "FROM observations GROUP BY predicted_id ORDER BY COUNT(*) DESC"
    ).fetchall()
    conn.close()
    return {
        "db_path": str(db_path),
        "results_dir": str(results_dir),
        "observations": inserted,
        "identity_summary": [
            {
                "predicted_id": row[0],
                "count": row[1],
                "avg_length_cm": round(float(row[2] or 0.0), 2),
                "avg_width_cm": round(float(row[3] or 0.0), 2),
            }
            for row in identity_rows
        ],
    }
