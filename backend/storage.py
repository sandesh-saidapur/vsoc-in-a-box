"""SQLite storage for alerts and telemetry. Stdlib only, so the container stays small."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from backend.schemas import Alert, Telemetry

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    alert_id       TEXT PRIMARY KEY,
    car_id         TEXT NOT NULL,
    vehicle_model  TEXT NOT NULL,
    region         TEXT NOT NULL,
    severity       TEXT NOT NULL,
    max_score      REAL NOT NULL,
    episode_start  REAL NOT NULL,
    episode_end    REAL NOT NULL,
    payload        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_car ON alerts(car_id);
CREATE INDEX IF NOT EXISTS idx_alerts_episode ON alerts(episode_start);

CREATE TABLE IF NOT EXISTS telemetry (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    car_id       TEXT NOT NULL,
    window_end   REAL NOT NULL,
    payload      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_telemetry_car ON telemetry(car_id);
"""


class Store:
    """Thread-safe wrapper; FastAPI runs sync endpoints in a thread pool."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)

    def insert_alerts(self, alerts: list[Alert]) -> int:
        """Idempotent on alert_id. Returns the number of rows actually inserted."""
        rows = [
            (a.alert_id, a.car_id, a.vehicle_model, a.region, a.severity, a.max_score,
             a.episode_start, a.episode_end, a.model_dump_json())
            for a in alerts
        ]
        with self._lock, self._conn:
            before = self._conn.total_changes
            self._conn.executemany(
                "INSERT OR IGNORE INTO alerts VALUES (?,?,?,?,?,?,?,?,?)", rows
            )
            return self._conn.total_changes - before

    def insert_telemetry(self, records: list[Telemetry]) -> int:
        rows = [(r.car_id, r.window_end, r.model_dump_json()) for r in records]
        with self._lock, self._conn:
            self._conn.executemany("INSERT INTO telemetry (car_id, window_end, payload) VALUES (?,?,?)", rows)
        return len(rows)

    def get_alert(self, alert_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT payload FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def list_alerts(
        self, *, car_id: str | None, severity: str | None, limit: int, offset: int
    ) -> list[dict[str, Any]]:
        clauses, params = [], []
        if car_id:
            clauses.append("car_id = ?")
            params.append(car_id)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT payload FROM alerts {where} ORDER BY episode_start DESC LIMIT ? OFFSET ?"
        with self._lock:
            rows = self._conn.execute(sql, (*params, limit, offset)).fetchall()
        return [json.loads(r["payload"]) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            c = self._conn
            total = c.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            cars = c.execute("SELECT COUNT(DISTINCT car_id) FROM alerts").fetchone()[0]
            peak = c.execute("SELECT AVG(max_score) FROM alerts").fetchone()[0]
            by_sev = dict(c.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity").fetchall())
            by_region = dict(c.execute("SELECT region, COUNT(*) FROM alerts GROUP BY region").fetchall())
            by_model = dict(c.execute("SELECT vehicle_model, COUNT(*) FROM alerts GROUP BY vehicle_model").fetchall())
            telem = c.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
            cars_seen = c.execute("SELECT COUNT(DISTINCT car_id) FROM telemetry").fetchone()[0]
        return {
            "alerts_total": total,
            "cars_with_alerts": cars,
            "mean_max_score": float(peak) if peak is not None else None,
            "alerts_by_severity": by_sev,
            "alerts_by_region": by_region,
            "alerts_by_vehicle_model": by_model,
            "telemetry_records": telem,
            "cars_reporting_telemetry": cars_seen,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
