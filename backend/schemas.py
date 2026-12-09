"""Wire format shared by the fleet simulator and the alert service.

An Alert is one *episode*: a run of consecutive CAN windows whose attack probability
reached the threshold on one car. One incident gives one alert, not one per window.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["low", "medium", "high", "critical"]


def severity_for(max_score: float) -> Severity:
    """Map the peak attack probability of an episode to a severity band."""
    if max_score >= 0.999:
        return "critical"
    if max_score >= 0.99:
        return "high"
    if max_score >= 0.9:
        return "medium"
    return "low"


class Alert(BaseModel):
    alert_id: str = Field(description="Deterministic: <car_id>-<episode_start in ms>")
    car_id: str
    vehicle_model: str
    region: str
    detector: str = "ids_cnn"
    model_version: str
    threshold: float = Field(ge=0.0, le=1.0)
    detected_at: float = Field(description="Unix time of the first window that crossed the threshold")
    episode_start: float = Field(description="Unix time of the first alerting window's last message")
    episode_end: float = Field(description="Unix time of the last alerting window's last message")
    n_windows: int = Field(ge=1)
    max_score: float = Field(ge=0.0, le=1.0)
    severity: Severity


class Telemetry(BaseModel):
    car_id: str
    vehicle_model: str
    region: str
    window_start: float
    window_end: float
    messages: int = Field(ge=0)
    windows_scored: int = Field(ge=0)
    alerts: int = Field(ge=0)
    bus_rate_hz: float = Field(ge=0.0)


class AlertBatch(BaseModel):
    alerts: list[Alert] = Field(max_length=5000)


class TelemetryBatch(BaseModel):
    records: list[Telemetry] = Field(max_length=5000)
