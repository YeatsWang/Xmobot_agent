#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read the latest XMOBOT training run from TensorBoard logs.

Tool:
    FetchRunData(logdir, series=False) -> D_r
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from statistics import pstdev


# Scalar tags used by the downstream diagnosis pipeline.
TAG_MEAN_RETURN = "Train/mean_reward"
TAG_MEAN_EP_LEN = "Train/mean_episode_length"
TAG_SUCCESS = "Episode_Termination/get_goal"

TAG_TERM = {
    "get_goal": "Episode_Termination/get_goal",
    "base_contact": "Episode_Termination/base_contact",
    "time_out": "Episode_Termination/time_out",
}

TAG_REWARD_TERMS = {
    "goal_success_bonus": "Episode_Reward/goal_success_bonus",
    "position_tracking": "Episode_Reward/position_tracking",
    "orientation_tracking": "Episode_Reward/orientation_tracking",
    "obstacle_clearance": "Episode_Reward/obstacle_clearance",
    "lateral_movement": "Episode_Reward/lateral_movement",
    "action_rate_l1": "Episode_Reward/action_rate_l1",
    "episode_termination": "Episode_Reward/episode_termination",
}

TREND_TAG = TAG_SUCCESS
TREND_WINDOW = 50

def find_event_files(root: Path) -> List[Path]:
    return sorted(root.rglob("events.out.tfevents*"))


def pick_latest(files: List[Path]) -> Path:
    if not files:
        raise FileNotFoundError("No TensorBoard event files found (events.out.tfevents*).")
    return max(files, key=lambda p: p.stat().st_mtime)


def pick_latest_run_dir(logdir: Path) -> Path:
    # Use event-file timestamps so auxiliary JSON files do not affect run selection.
    event_files = list(logdir.rglob("events.out.tfevents*"))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found under logdir: {logdir}")

    latest_event = max(event_files, key=lambda p: p.stat().st_mtime)
    return latest_event.parent


def load_event_accumulator(event_file: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as e:
        raise RuntimeError(
            "Failed to import tensorboard. Install it in your env, e.g.\n"
            "  pip install tensorboard\n"
            f"Original error: {e}"
        )
    ea = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    ea.Reload()
    return ea


def get_scalar_series(ea, tag: str) -> Tuple[List[int], List[float]]:
    try:
        events = ea.Scalars(tag)
    except KeyError:
        return [], []
    if not events:
        return [], []
    return [int(ev.step) for ev in events], [float(ev.value) for ev in events]


def pack_last(ea, tag: str) -> Dict[str, Any]:
    steps, vals = get_scalar_series(ea, tag)
    if not steps:
        return {"step": None, "value": None}
    return {"step": steps[-1], "value": vals[-1]}


def pack_series(ea, tag: str) -> Dict[str, Any]:
    steps, vals = get_scalar_series(ea, tag)
    return {"steps": steps, "values": vals}


def _slope_index(values: List[float], window: int = TREND_WINDOW) -> float:
    """Estimate the recent trend with a least-squares slope over the last window."""
    if len(values) < 3:
        return 0.0
    w = min(window, len(values))
    ys = values[-w:]
    xbar = (w - 1) / 2.0
    ybar = sum(ys) / w
    num = sum((i - xbar) * (y - ybar) for i, y in enumerate(ys))
    den = sum((i - xbar) ** 2 for i in range(w)) + 1e-12
    return float(num / den)


def _std(values: List[float], window: int = TREND_WINDOW) -> float:
    if len(values) < 3:
        return 0.0
    w = min(window, len(values))
    seg = values[-w:]
    return float(pstdev(seg)) if len(seg) >= 3 else 0.0


def _pack_trend(ea, tag: str) -> Dict[str, Any]:
    """Return a compact trend summary for one scalar tag."""
    steps, vals = get_scalar_series(ea, tag)
    if not steps:
        return {
            "tag": tag,
            "step": None,
            "value": None,
            "value_slope": 0.0,
            "value_std": 0.0,
            "window": TREND_WINDOW,
            "n": 0,
        }

    # Skip invalid scalar points so later summaries stay predictable.
    clean_steps: List[int] = []
    clean_vals: List[float] = []
    for s, v in zip(steps, vals):
        if v is None:
            continue
        if math.isnan(v) or math.isinf(v):
            continue
        clean_steps.append(int(s))
        clean_vals.append(float(v))

    if not clean_steps:
        return {
            "tag": tag,
            "step": None,
            "value": None,
            "value_slope": 0.0,
            "value_std": 0.0,
            "window": TREND_WINDOW,
            "n": 0,
        }

    slope = _slope_index(clean_vals, window=TREND_WINDOW)
    std = _std(clean_vals, window=TREND_WINDOW)

    return {
        "tag": tag,
        "step": clean_steps[-1],
        "value": clean_vals[-1],
        "value_slope": float(slope),
        "value_std": float(std),
        "window": TREND_WINDOW,
        "n": int(min(TREND_WINDOW, len(clean_vals))),
    }


def fetch_from_event_file(event_file: Path, run_id: str, series: bool) -> Dict[str, Any]:
    ea = load_event_accumulator(event_file)
    pack = pack_series if series else pack_last

    core = {
        "mean_return": pack(ea, TAG_MEAN_RETURN),
        "mean_episode_length": pack(ea, TAG_MEAN_EP_LEN),
        "success_rate": pack(ea, TAG_SUCCESS),
        "trend": _pack_trend(ea, TREND_TAG),
    }
    termination = {k: pack(ea, tag) for k, tag in TAG_TERM.items()}
    reward_terms = {k: pack(ea, tag) for k, tag in TAG_REWARD_TERMS.items()}

    return {
        "run_id": run_id,
        "core": core,
        "termination": termination,
        "reward_terms": reward_terms,
    }


def fetch_run_data_tool(logdir: str, series: bool = False) -> Dict[str, Any]:
    logdir_p = Path(logdir).expanduser().resolve()
    if not logdir_p.exists():
        raise FileNotFoundError(f"logdir not found: {logdir_p}")

    run_dir = pick_latest_run_dir(logdir_p)
    event_file = pick_latest(find_event_files(run_dir))
    return fetch_from_event_file(event_file, run_id=run_dir.name, series=series)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True, help="Experiment directory, e.g., .../logs/rsl_rl/nav_xmobot")
    ap.add_argument("--series", action="store_true", help="Output full time series (default: last).")
    ap.add_argument("--out", type=str, default=None, help="Write JSON to file (default: stdout).")
    args = ap.parse_args()

    out = fetch_run_data_tool(args.logdir, series=args.series)
    s = json.dumps(out, indent=2, ensure_ascii=False)

    if args.out:
        Path(args.out).expanduser().write_text(s, encoding="utf-8")
        print(f"Wrote: {args.out}")
    else:
        print(s)


if __name__ == "__main__":
    main()
