"""Tests for the Week-3 alert service and the fleet simulator (synthetic captures, no real data needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import create_app
from backend.schemas import Alert, Telemetry, severity_for
from fleet_sim.capture import load_capture
from fleet_sim.simulate import (
    SegmentSampler,
    episodes_from_mask,
    make_fleet,
    simulate,
    write_outputs,
)
from ids_model.cnn import IdsCNN, export_onnx
from ids_model.features import SEQ_WINDOW
from ids_model.synth import write_synthetic_hcrl


def make_alert(**overrides) -> dict:
    base = dict(
        alert_id="CAR-00001-1700000000000",
        car_id="CAR-00001",
        vehicle_model="Sedan-B",
        region="DE",
        model_version="ids_cnn@abcd1234",
        threshold=0.5,
        detected_at=1_700_000_000.5,
        episode_start=1_700_000_000.0,
        episode_end=1_700_000_000.4,
        n_windows=3,
        max_score=0.97,
        severity="medium",
    )
    base.update(overrides)
    return base


@pytest.fixture
def client(tmp_path):
    app = create_app(str(tmp_path / "alerts.db"))
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


def test_severity_bands():
    assert severity_for(0.9999) == "critical"
    assert severity_for(0.995) == "high"
    assert severity_for(0.95) == "medium"
    assert severity_for(0.6) == "low"


def test_alert_rejects_out_of_range_score():
    with pytest.raises(ValidationError):
        Alert(**make_alert(max_score=1.5))


def test_telemetry_rejects_negative_counts():
    with pytest.raises(ValidationError):
        Telemetry(car_id="c", vehicle_model="m", region="DE", window_start=0, window_end=1,
                  messages=-1, windows_scored=0, alerts=0, bus_rate_hz=1.0)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ingest_alerts_is_idempotent(client):
    body = {"alerts": [make_alert(), make_alert(alert_id="CAR-00002-1", car_id="CAR-00002")]}
    r = client.post("/alerts", json=body)
    assert r.status_code == 202
    assert r.json() == {"received": 2, "inserted": 2, "duplicates": 0}
    r = client.post("/alerts", json=body)
    assert r.json() == {"received": 2, "inserted": 0, "duplicates": 2}


def test_get_and_filter_alerts(client):
    client.post("/alerts", json={"alerts": [
        make_alert(),
        make_alert(alert_id="CAR-00002-1", car_id="CAR-00002", severity="critical", max_score=0.9995,
                   episode_start=1_700_000_100.0),
    ]})
    assert client.get("/alerts/CAR-00001-1700000000000").json()["car_id"] == "CAR-00001"
    assert client.get("/alerts/missing").status_code == 404

    all_alerts = client.get("/alerts").json()
    assert [a["car_id"] for a in all_alerts] == ["CAR-00002", "CAR-00001"]  # newest first
    crit = client.get("/alerts", params={"severity": "critical"}).json()
    assert len(crit) == 1 and crit[0]["car_id"] == "CAR-00002"
    assert client.get("/alerts", params={"car_id": "CAR-00001"}).json()[0]["severity"] == "medium"
    assert client.get("/alerts", params={"severity": "bogus"}).status_code == 422


def test_invalid_alert_payload_rejected(client):
    r = client.post("/alerts", json={"alerts": [make_alert(max_score=3.0)]})
    assert r.status_code == 422


def test_telemetry_and_stats(client):
    tel = {"records": [dict(car_id="CAR-00001", vehicle_model="SUV-C", region="FR", window_start=0.0,
                            window_end=1.0, messages=3200, windows_scored=400, alerts=0, bus_rate_hz=2500.0)]}
    assert client.post("/telemetry", json=tel).json() == {"inserted": 1}
    client.post("/alerts", json={"alerts": [make_alert()]})
    s = client.get("/stats").json()
    assert s["alerts_total"] == 1
    assert s["cars_with_alerts"] == 1
    assert s["telemetry_records"] == 1
    assert s["alerts_by_region"] == {"DE": 1}


def test_alerts_persist_across_app_restarts(tmp_path):
    db = str(tmp_path / "persist.db")
    with TestClient(create_app(db)) as c:
        c.post("/alerts", json={"alerts": [make_alert()]})
    with TestClient(create_app(db)) as c:
        assert c.get("/stats").json()["alerts_total"] == 1


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


def test_episodes_merge_small_gaps():
    mask = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    assert episodes_from_mask(mask, gap=0) == [(0, 1), (4, 4), (9, 9)]
    assert episodes_from_mask(mask, gap=2) == [(0, 4), (9, 9)]
    assert episodes_from_mask(np.zeros(5, dtype=bool), gap=2) == []


def test_fleet_size_and_attack_share():
    cars = make_fleet(1000, 0.25, np.random.default_rng(0))
    assert len(cars) == 1000
    assert len({c.car_id for c in cars}) == 1000
    assert sum(c.attacked for c in cars) == 250


@pytest.fixture
def synthetic_world(tmp_path):
    """Two synthetic captures plus an untrained (random) ONNX model. Enough to exercise the pipeline."""
    data = tmp_path / "data"
    data.mkdir()
    cache = tmp_path / "cache"
    pool = {}
    for name, attack_id, seed in [("DoS", 0x000, 0), ("Fuzzy", 0x1F0, 1)]:
        p = write_synthetic_hcrl(data / f"{name}.csv", n_normal=3000, n_attack=1000,
                                 attack_id=attack_id, n_blocks=20, seed=seed)
        pool[name] = load_capture(name, p, cache)
    torch.manual_seed(0)
    onnx_path = export_onnx(IdsCNN().eval(), tmp_path / "m.onnx")
    return pool, onnx_path, tmp_path


def test_segment_sampler_respects_attack_flag(synthetic_world):
    pool, _, _ = synthetic_world
    cars = make_fleet(40, 0.5, np.random.default_rng(3))
    sampler = SegmentSampler(pool, 100)
    rng = np.random.default_rng(4)
    for car in cars:
        seg = sampler.sample(car, rng)
        labels = seg.capture.label[seg.start : seg.end]
        assert seg.start >= seg.capture.test_start
        assert (labels.sum() > 0) == car.attacked


def test_simulation_end_to_end(synthetic_world):
    pool, onnx_path, tmp_path = synthetic_world
    cars = make_fleet(30, 0.5, np.random.default_rng(5))
    result = simulate(pool, cars, onnx_path, threshold=0.5, segment_len=100, seed=5, chunk=10)

    assert len(result.telemetry) == 30
    assert len(result.alerts) == result.metrics["alert_episodes"]
    for a in result.alerts:  # every alert is valid wire format
        Alert.model_validate_json(a.model_dump_json())
    assert result.metrics["attacked_cars"] == 15
    assert result.metrics["attack_episodes"] >= 1

    out = tmp_path / "out"
    write_outputs(result, out)
    lines = (out / "alerts.ndjson").read_text().splitlines()
    assert len(lines) == len(result.alerts)
    assert json.loads((out / "eval.json").read_text())["cars"] == 30
    # ground truth must not leak into the alert wire format
    assert "attack_type" not in lines[0] if lines else True
