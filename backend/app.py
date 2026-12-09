"""FastAPI alert service: receives alerts and telemetry from the fleet, serves them to dashboards.

Run locally:
    ALERT_DB=data/alerts.db uv run uvicorn backend.app:create_app --factory --port 8000
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from backend.schemas import AlertBatch, TelemetryBatch
from backend.storage import Store

API_VERSION = "0.3.0"


def create_app(db_path: str | None = None) -> FastAPI:
    store = Store(db_path or os.environ.get("ALERT_DB", "data/alerts.db"))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        store.close()

    app = FastAPI(title="VSOC-in-a-Box alert service", version=API_VERSION, lifespan=lifespan)
    app.state.store = store

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": API_VERSION}

    @app.post("/alerts", status_code=202)
    def ingest_alerts(batch: AlertBatch) -> dict[str, int]:
        inserted = store.insert_alerts(batch.alerts)
        return {"received": len(batch.alerts), "inserted": inserted, "duplicates": len(batch.alerts) - inserted}

    @app.get("/alerts")
    def list_alerts(
        car_id: str | None = None,
        severity: str | None = Query(default=None, pattern="^(low|medium|high|critical)$"),
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict[str, Any]]:
        return store.list_alerts(car_id=car_id, severity=severity, limit=limit, offset=offset)

    @app.get("/alerts/{alert_id}")
    def get_alert(alert_id: str) -> dict[str, Any]:
        alert = store.get_alert(alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail="alert not found")
        return alert

    @app.post("/telemetry", status_code=202)
    def ingest_telemetry(batch: TelemetryBatch) -> dict[str, int]:
        return {"inserted": store.insert_telemetry(batch.records)}

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return store.stats()

    return app
