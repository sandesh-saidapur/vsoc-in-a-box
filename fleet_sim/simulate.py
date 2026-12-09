"""Fleet simulator: thousands of virtual cars replay real HCRL traffic through the CNN.

Each car replays one segment of traffic taken from the held-out tail of a real capture:
  * attacked cars get a segment that contains an injection burst (ground-truth attack);
  * the rest get an injection-free segment (normal driving).
Traffic is rebased onto a shared fleet clock, scored by the exported ONNX model with the
same feature pipeline as training, and turned into alert episodes and per-car telemetry.

Outputs (in --out):
    alerts.ndjson       one Alert per episode (the wire format the API ingests)
    telemetry.ndjson    one Telemetry record per car
    ground_truth.json   injected-attack episodes per car (evaluation only, never sent to the API)
    eval.json           detection metrics computed against ground truth

Usage:
    uv run python -m fleet_sim.simulate --data-dir data/raw --model models/ids_cnn.onnx \
        --cars 1200 --out fleet_out
    # optionally push to a running alert service:
    uv run python -m fleet_sim.simulate ... --api-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.schemas import Alert, Telemetry, severity_for
from fleet_sim.capture import Capture, load_pool
from ids_model.features import SEQ_STEP, SEQ_WINDOW, add_message_features, make_sequences

VEHICLE_MODELS = ["Compact-A", "Sedan-B", "SUV-C"]
REGIONS = ["DE", "FR", "SE", "IT", "ES", "NL", "PL"]
REGION_WEIGHTS = [0.26, 0.2, 0.08, 0.14, 0.12, 0.08, 0.12]
T_BASE = 1_700_000_000.0  # fleet clock origin (unix seconds)
FLEET_SPAN_S = 3600.0     # cars start their snapshot at random times within this hour
SEGMENT_MESSAGES = 3200   # ~400 windows per car
GAP_WINDOWS = 2           # alert episodes separated by <= this many windows are merged


@dataclass
class Car:
    car_id: str
    vehicle_model: str
    region: str
    t0: float
    attacked: bool


@dataclass
class Segment:
    car: Car
    capture: Capture
    start: int
    end: int


# ---------------------------------------------------------------------------
# Fleet and segment sampling
# ---------------------------------------------------------------------------


def make_fleet(n_cars: int, attack_share: float, rng: np.random.Generator) -> list[Car]:
    n_attacked = int(round(n_cars * attack_share))
    attacked = np.zeros(n_cars, dtype=bool)
    attacked[rng.choice(n_cars, size=n_attacked, replace=False)] = True
    cars = []
    for i in range(n_cars):
        cars.append(
            Car(
                car_id=f"CAR-{i + 1:05d}",
                vehicle_model=VEHICLE_MODELS[int(rng.integers(len(VEHICLE_MODELS)))],
                region=str(rng.choice(REGIONS, p=REGION_WEIGHTS)),
                t0=T_BASE + float(rng.uniform(0, FLEET_SPAN_S)),
                attacked=bool(attacked[i]),
            )
        )
    return cars


class SegmentSampler:
    """Draws segments from the test tail of each capture."""

    def __init__(self, pool: dict[str, Capture], length: int):
        self.pool = pool
        self.length = length
        self._clean_starts: dict[str, np.ndarray] = {}
        for name, cap in pool.items():
            cs = np.concatenate([[0], np.cumsum(cap.label, dtype=np.int64)])
            starts = np.arange(cap.test_start, cap.n - length + 1)
            clean = (cs[starts + length] - cs[starts]) == 0
            self._clean_starts[name] = starts[clean]

    def sample(self, car: Car, rng: np.random.Generator) -> Segment:
        names = list(self.pool)
        name = names[int(rng.integers(len(names)))]
        cap = self.pool[name]
        if car.attacked:
            injected = np.flatnonzero(cap.label[cap.test_start :]) + cap.test_start
            if len(injected) == 0:
                raise ValueError(f"{name}: no injected frames in test tail")
            i = int(injected[rng.integers(len(injected))])
            # place the burst somewhere inside the segment, keeping it within the capture
            start = i - int(rng.integers(self.length // 4, 3 * self.length // 4))
            start = int(np.clip(start, cap.test_start, cap.n - self.length))
        else:
            clean = self._clean_starts[name]
            if len(clean) == 0:
                raise ValueError(f"{name}: no injection-free segment of length {self.length} in test tail")
            start = int(clean[rng.integers(len(clean))])
        return Segment(car=car, capture=cap, start=start, end=start + self.length)


# ---------------------------------------------------------------------------
# Scoring and episode logic
# ---------------------------------------------------------------------------


def episodes_from_mask(mask: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Inclusive (start, end) index runs of True, merging runs separated by <= gap windows."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    runs = []
    start = prev = int(idx[0])
    for k in idx[1:]:
        k = int(k)
        if k - prev > gap + 1:
            runs.append((start, prev))
            start = k
        prev = k
    runs.append((start, prev))
    return runs


def model_version(onnx_path: Path) -> str:
    digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:8]
    return f"ids_cnn@{digest}"


def make_session(onnx_path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def score_windows(sess, X: np.ndarray, batch: int = 8192) -> np.ndarray:
    out = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), batch):
        out[s : s + batch] = sess.run(None, {"window": X[s : s + batch]})[0].reshape(-1)
    return out


def build_windows(seg: Segment):
    """Features and windows for one car's segment, through the training pipeline."""
    df = seg.capture.slice_frame(seg.start, seg.end, seg.car.t0)
    df = add_message_features(df)
    X, y, t_end = make_sequences(df, SEQ_WINDOW, SEQ_STEP)
    return X, y, t_end, df["timestamp"].to_numpy()


# ---------------------------------------------------------------------------
# Simulation run
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    alerts: list[Alert]
    telemetry: list[Telemetry]
    truth: list[dict]
    metrics: dict


def simulate(
    pool: dict[str, Capture],
    cars: list[Car],
    onnx_path: Path,
    threshold: float,
    segment_len: int,
    seed: int,
    chunk: int = 100,
) -> RunResult:
    rng = np.random.default_rng(seed + 1)
    sampler = SegmentSampler(pool, segment_len)
    sess = make_session(onnx_path)
    version = model_version(onnx_path)

    alerts: list[Alert] = []
    telemetry: list[Telemetry] = []
    cm = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    truth_eps: list[dict] = []
    alert_eps: list[dict] = []

    for c0 in range(0, len(cars), chunk):
        group = cars[c0 : c0 + chunk]
        segs = [sampler.sample(car, rng) for car in group]
        built = [build_windows(seg) for seg in segs]
        X_all = np.concatenate([b[0] for b in built])
        probs_all = score_windows(sess, X_all)

        pos = 0
        for seg, (X, y, t_end, t_msgs) in zip(segs, built):
            probs = probs_all[pos : pos + len(X)]
            pos += len(X)
            car = seg.car
            flagged = probs >= threshold

            # ground truth: contiguous injected windows (evaluation only)
            for s, e in episodes_from_mask(y.astype(bool), gap=0):
                truth_eps.append({"car_id": car.car_id, "attack_type": seg.capture.name,
                                  "start_s": float(t_end[s]), "end_s": float(t_end[e]),
                                  "start_w": s, "end_w": e})

            # alerts: episodes of flagged windows
            car_alerts = 0
            for s, e in episodes_from_mask(flagged, gap=GAP_WINDOWS):
                peak = float(probs[s : e + 1].max())
                first = s + int(np.flatnonzero(flagged[s : e + 1])[0])
                ep_start, ep_end = float(t_end[s]), float(t_end[e])
                alert = Alert(
                    alert_id=f"{car.car_id}-{int(round(ep_start * 1000))}",
                    car_id=car.car_id,
                    vehicle_model=car.vehicle_model,
                    region=car.region,
                    model_version=version,
                    threshold=threshold,
                    detected_at=float(t_end[first]),
                    episode_start=ep_start,
                    episode_end=ep_end,
                    n_windows=int(flagged[s : e + 1].sum()),
                    max_score=min(max(peak, 0.0), 1.0),
                    severity=severity_for(min(max(peak, 0.0), 1.0)),
                )
                alerts.append(alert)
                alert_eps.append({"car_id": car.car_id, "start_w": s, "end_w": e,
                                  "start_s": ep_start, "end_s": ep_end})
                car_alerts += 1

            # window-level confusion matrix
            cm["tp"] += int(np.sum(flagged & (y == 1)))
            cm["fp"] += int(np.sum(flagged & (y == 0)))
            cm["fn"] += int(np.sum(~flagged & (y == 1)))
            cm["tn"] += int(np.sum(~flagged & (y == 0)))

            duration = float(t_msgs[-1] - t_msgs[0]) or 1.0
            telemetry.append(
                Telemetry(
                    car_id=car.car_id,
                    vehicle_model=car.vehicle_model,
                    region=car.region,
                    window_start=float(t_msgs[0]),
                    window_end=float(t_msgs[-1]),
                    messages=seg.end - seg.start,
                    windows_scored=len(X),
                    alerts=car_alerts,
                    bus_rate_hz=round((seg.end - seg.start) / duration, 2),
                )
            )

    metrics = evaluate(truth_eps, alert_eps, cm, cars, segment_len)
    metrics.update({"threshold": threshold, "model_version": version, "cars": len(cars),
                    "segment_messages": segment_len, "seed": seed})
    return RunResult(alerts=alerts, telemetry=telemetry, truth=truth_eps, metrics=metrics)


def _overlaps(a: dict, t: dict) -> bool:
    return a["start_w"] <= t["end_w"] and a["end_w"] >= t["start_w"]


def evaluate(truth_eps, alert_eps, cm, cars, segment_len) -> dict:
    """Episode-level detection against ground truth, plus window-level scores.

    An attack episode counts as detected if an alert episode on the same car overlaps it.
    Time to detect = time from the attack's first window to the first alerting window
    (0 if an alert was already active when the attack began).
    A false alarm is an alert episode that overlaps no attack episode on its car.
    """
    truth_by_car: dict[str, list[dict]] = {}
    for t in truth_eps:
        truth_by_car.setdefault(t["car_id"], []).append(t)
    alerts_by_car: dict[str, list[dict]] = {}
    for a in alert_eps:
        alerts_by_car.setdefault(a["car_id"], []).append(a)

    detected, delays, per_attack = 0, [], {}
    for t in truth_eps:
        stats = per_attack.setdefault(t["attack_type"], {"episodes": 0, "detected": 0})
        stats["episodes"] += 1
        overlapping = [a for a in alerts_by_car.get(t["car_id"], []) if _overlaps(a, t)]
        if overlapping:
            detected += 1
            stats["detected"] += 1
            first = min(overlapping, key=lambda a: a["start_s"])
            delays.append(max(0.0, first["start_s"] - t["start_s"]))

    false_alarms = 0
    for a in alert_eps:
        if not any(_overlaps(a, t) for t in truth_by_car.get(a["car_id"], [])):
            false_alarms += 1

    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    normal_windows = tn + fp
    return {
        "attacked_cars": sum(c.attacked for c in cars),
        "attack_episodes": len(truth_eps),
        "attack_episodes_detected": detected,
        "episode_recall": detected / len(truth_eps) if truth_eps else None,
        "median_time_to_detect_s": statistics.median(delays) if delays else None,
        "mean_time_to_detect_s": statistics.mean(delays) if delays else None,
        "alert_episodes": len(alert_eps),
        "false_alarm_episodes": false_alarms,
        "false_alarm_episodes_per_1000_normal_windows":
            1000.0 * false_alarms / normal_windows if normal_windows else None,
        "window_precision": precision,
        "window_recall": recall,
        "window_f1": f1,
        "window_confusion": cm,
        "per_attack_episode_recall": {k: v["detected"] / v["episodes"] for k, v in per_attack.items()},
    }


# ---------------------------------------------------------------------------
# Output and delivery
# ---------------------------------------------------------------------------


def write_outputs(result: RunResult, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "alerts.ndjson", "w") as f:
        for a in result.alerts:
            f.write(a.model_dump_json() + "\n")
    with open(out / "telemetry.ndjson", "w") as f:
        for t in result.telemetry:
            f.write(t.model_dump_json() + "\n")
    (out / "ground_truth.json").write_text(json.dumps(result.truth, indent=1))
    (out / "eval.json").write_text(json.dumps(result.metrics, indent=2))


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def deliver(result: RunResult, api_url: str, batch: int = 500) -> dict:
    api_url = api_url.rstrip("/")
    sent = {"alerts_inserted": 0, "telemetry_inserted": 0}
    for i in range(0, len(result.alerts), batch):
        chunk = [a.model_dump() for a in result.alerts[i : i + batch]]
        sent["alerts_inserted"] += post_json(f"{api_url}/alerts", {"alerts": chunk})["inserted"]
    for i in range(0, len(result.telemetry), batch):
        chunk = [t.model_dump() for t in result.telemetry[i : i + batch]]
        sent["telemetry_inserted"] += post_json(f"{api_url}/telemetry", {"records": chunk})["inserted"]
    return sent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--model", type=Path, default=Path("models/ids_cnn.onnx"))
    p.add_argument("--out", type=Path, default=Path("fleet_out"))
    p.add_argument("--cars", type=int, default=1200)
    p.add_argument("--attack-share", type=float, default=0.25)
    p.add_argument("--segment-messages", type=int, default=SEGMENT_MESSAGES)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--api-url", default=None, help="if set, POST alerts and telemetry to this service")
    args = p.parse_args()

    t0 = time.perf_counter()
    pool = load_pool(args.data_dir, args.cache_dir)
    rng = np.random.default_rng(args.seed)
    cars = make_fleet(args.cars, args.attack_share, rng)
    result = simulate(pool, cars, args.model, args.threshold, args.segment_messages, args.seed)
    write_outputs(result, args.out)

    m = result.metrics
    print(f"cars={m['cars']} attacked={m['attacked_cars']} alerts={m['alert_episodes']} "
          f"attack_episodes={m['attack_episodes']} detected={m['attack_episodes_detected']} "
          f"episode_recall={m['episode_recall']:.3f} window_f1={m['window_f1']:.4f}")
    print(f"median time-to-detect={m['median_time_to_detect_s']} s, "
          f"false-alarm episodes={m['false_alarm_episodes']}  ({time.perf_counter() - t0:.1f}s)")
    print(f"wrote {args.out}/alerts.ndjson, telemetry.ndjson, ground_truth.json, eval.json")

    if args.api_url:
        print("delivered:", deliver(result, args.api_url))


if __name__ == "__main__":
    main()
