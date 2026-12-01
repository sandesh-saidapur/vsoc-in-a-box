"""Synthetic HCRL-format CAN logs for tests and benchmarks.

The real HCRL files are not in the repo (data/raw is gitignored). This generates
traffic with the same CSV layout: a periodic normal bus, and injected flood frames
flagged 'T' that are interleaved across the whole capture, as in real attack captures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

NORMAL_PERIODS = {0x316: 0.010, 0x540: 0.020, 0x2A0: 0.015}


def write_synthetic_hcrl(
    path: str | Path,
    n_normal: int = 3000,
    n_attack: int = 1000,
    attack_id: int = 0x000,
    n_blocks: int = 20,
    seed: int = 0,
) -> Path:
    path = Path(path)
    rng = np.random.default_rng(seed)
    ids = list(NORMAL_PERIODS)
    t = 1478198376.0
    normal_per_block = n_normal // n_blocks
    attack_per_block = n_attack // n_blocks
    i = 0
    lines = []
    for _ in range(n_blocks):
        for _ in range(normal_per_block):
            cid = ids[i % len(ids)]
            i += 1
            t += NORMAL_PERIODS[cid] / len(ids) + rng.normal(0, 1e-4)
            data = rng.integers(0, 40, size=8)  # low-entropy payload
            lines.append(_row(t, cid, data, "R"))
        for _ in range(attack_per_block):
            t += 0.0003
            data = rng.integers(0, 256, size=8)  # random payload
            lines.append(_row(t, attack_id, data, "T"))
    path.write_text("".join(lines))
    return path


def _row(t: float, cid: int, data, flag: str) -> str:
    bytes_hex = ",".join(f"{b:02X}" for b in data)
    return f"{t:.6f},{cid:04X},8,{bytes_hex},{flag}\n"


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Write a synthetic HCRL-format CAN log.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--normal", type=int, default=200_000)
    parser.add_argument("--attack", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_synthetic_hcrl(args.out, n_normal=args.normal, n_attack=args.attack, n_blocks=100, seed=args.seed)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    _cli()
