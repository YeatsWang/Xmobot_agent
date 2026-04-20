#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Summarize run-level learning analytics for a single XMOBOT experiment directory.

Expected layout:
  --logdir/
    <run_id>/events.out.tfevents...
    <run_id>/events.out.tfevents...

Outputs written to --outdir:
- run_metrics.csv
- quality_distribution.csv
- instructor_report.md
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python scripts/learning_analytics.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import time
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List, Optional, Tuple

from xmobot_agent.tools.fetch_run_data import find_event_files, fetch_from_event_file
from xmobot_agent.tools.assess_run_quality import assess_run_quality_tool


# -----------------------------
# Small utilities
# -----------------------------
def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(x)
    except Exception:
        return default


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def list_run_dirs(logdir: Path) -> List[Path]:
    return sorted([p for p in logdir.iterdir() if p.is_dir()])


def pick_latest_event_file(run_dir: Path) -> Optional[Path]:
    files = find_event_files(run_dir)
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def series_max(values: List[float]) -> float:
    return float(max(values)) if values else float("nan")


def first_crossing_step(steps: List[int], values: List[float], threshold: float) -> Optional[int]:
    for s, v in zip(steps, values):
        if float(v) >= threshold:
            return int(s)
    return None


def auc_trapezoid(steps: List[int], values: List[float]) -> float:
    """
    Trapezoidal AUC over steps for success curve.
    If steps are not strictly increasing, we still compute on given order.
    """
    if len(steps) < 2 or len(values) < 2:
        return float("nan")
    area = 0.0
    for i in range(1, len(steps)):
        x0, x1 = float(steps[i - 1]), float(steps[i])
        y0, y1 = float(values[i - 1]), float(values[i])
        dx = max(0.0, x1 - x0)
        area += 0.5 * (y0 + y1) * dx
    return float(area)


def time_in_threshold(values: List[float], threshold: float) -> float:
    """
    Fraction of checkpoints with success >= threshold.
    """
    if not values:
        return float("nan")
    cnt = sum(1 for v in values if float(v) >= threshold)
    return float(cnt / max(1, len(values)))


# -----------------------------
# Data row
# -----------------------------
@dataclass
class RunRow:
    run_id: str
    run_dir: str
    event_file: str
    mtime: float

    final_success: float
    final_timeout: float
    final_violation: float
    final_return: float
    final_ep_len: float

    # Trend (optional, depending on FetchRunData enhancement)
    trend_slope: float
    trend_std: float

    # Quality assessment
    quality_score: float
    primary_quality: str

    # Optional series metrics
    Smax: float
    TFS_step: Optional[int]
    success_auc: float
    time_in_good: float


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True, help="Experiment directory, e.g., .../logs/rsl_rl/nav_xmobot")
    ap.add_argument("--outdir", required=True, help="Output directory for analytics artifacts")
    ap.add_argument("--threshold", type=float, default=0.6, help="Success threshold used for TFS_step and time_in_good")
    ap.add_argument("--series", action="store_true", help="Compute Smax/TFS_step/AUC/time_in_good from full success series (slower)")
    args = ap.parse_args()

    logdir = Path(args.logdir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not logdir.exists():
        raise SystemExit(f"logdir not found: {logdir}")

    run_dirs = list_run_dirs(logdir)
    if not run_dirs:
        raise SystemExit(f"No run directories found under: {logdir}")

    rows: List[RunRow] = []
    quality_counts: Dict[str, int] = {}

    # One row per run dir: pick latest event file in that run
    for rd in run_dirs:
        ef = pick_latest_event_file(rd)
        if ef is None:
            continue

        run_id = rd.name
        mtime = ef.stat().st_mtime

        try:
            # Always fetch last snapshot for fast batch analytics
            D_last = fetch_from_event_file(ef, run_id=run_id, series=False)

            # Final core metrics (may be NaN if missing)
            final_success = safe_float(D_last.get("termination", {}).get("get_goal", {}).get("value"))
            if str(final_success) == "nan":
                # fallback to core.success_rate if termination/get_goal absent
                final_success = safe_float(D_last.get("core", {}).get("success_rate", {}).get("value"))

            final_timeout = safe_float(D_last.get("termination", {}).get("time_out", {}).get("value"))
            final_violation = safe_float(D_last.get("termination", {}).get("base_contact", {}).get("value"))
            final_return = safe_float(D_last.get("core", {}).get("mean_return", {}).get("value"))
            final_ep_len = safe_float(D_last.get("core", {}).get("mean_episode_length", {}).get("value"))

            trend = D_last.get("core", {}).get("trend", {})
            trend_slope = safe_float(trend.get("value_slope"))
            trend_std = safe_float(trend.get("value_std"))

            # Quality assessment (Mamdani; primary by centroid->label membership)
            qa = assess_run_quality_tool(D_last)
            primary_quality = str(qa.get("primary") or "Unknown")
            quality_score = safe_float(qa.get("quality", {}).get("score"))

            quality_counts[primary_quality] = quality_counts.get(primary_quality, 0) + 1

            # Optional series analytics
            Smax = float("nan")
            TFS_step = None
            success_auc = float("nan")
            time_in_good = float("nan")

            if args.series:
                D_series = fetch_from_event_file(ef, run_id=run_id, series=True)

                # Prefer termination/get_goal series; fallback to core/success_rate
                s_pack = D_series.get("termination", {}).get("get_goal", {})
                s_steps = s_pack.get("steps", [])
                s_vals = s_pack.get("values", [])

                if not s_steps or not s_vals:
                    s_pack = D_series.get("core", {}).get("success_rate", {})
                    s_steps = s_pack.get("steps", [])
                    s_vals = s_pack.get("values", [])

                s_steps_i = [int(x) for x in s_steps] if isinstance(s_steps, list) else []
                s_vals_f = [float(v) for v in s_vals] if isinstance(s_vals, list) else []

                Smax = series_max(s_vals_f)
                TFS_step = first_crossing_step(s_steps_i, s_vals_f, threshold=args.threshold)
                success_auc = auc_trapezoid(s_steps_i, s_vals_f)
                time_in_good = time_in_threshold(s_vals_f, threshold=args.threshold)

            rows.append(RunRow(
                run_id=run_id,
                run_dir=str(rd),
                event_file=str(ef),
                mtime=mtime,

                final_success=final_success,
                final_timeout=final_timeout,
                final_violation=final_violation,
                final_return=final_return,
                final_ep_len=final_ep_len,

                trend_slope=trend_slope,
                trend_std=trend_std,

                quality_score=quality_score,
                primary_quality=primary_quality,

                Smax=Smax,
                TFS_step=TFS_step,
                success_auc=success_auc,
                time_in_good=time_in_good,
            ))

        except Exception:
            # Robust batch analytics: skip broken runs
            continue

    # Sort by mtime for time-ordered analysis
    rows.sort(key=lambda r: r.mtime)

    # -----------------------------
    # run_metrics.csv
    # -----------------------------
    run_rows: List[Dict[str, Any]] = []
    for r in rows:
        run_rows.append({
            "run_id": r.run_id,
            "mtime": r.mtime,
            "primary_quality": r.primary_quality,
            "quality_score": r.quality_score,

            "final_success": r.final_success,
            "final_timeout": r.final_timeout,
            "final_violation": r.final_violation,
            "final_return": r.final_return,
            "final_episode_length": r.final_ep_len,

            "trend_slope": r.trend_slope,
            "trend_std": r.trend_std,

            "Smax": r.Smax if args.series else "",
            "TFS_step": r.TFS_step if (args.series and r.TFS_step is not None) else "",
            "success_auc": r.success_auc if args.series else "",
            "time_in_good": r.time_in_good if args.series else "",

            "run_dir": r.run_dir,
            "event_file": r.event_file,
        })

    write_csv(outdir / "run_metrics.csv", run_rows)

    # -----------------------------
    # quality_distribution.csv
    # -----------------------------
    q_rows = [{"quality_label": k, "count": v}
              for k, v in sorted(quality_counts.items(), key=lambda kv: kv[1], reverse=True)]
    write_csv(outdir / "quality_distribution.csv", q_rows)

    # -----------------------------
    # instructor_report.md
    # -----------------------------
    dom = q_rows[0]["quality_label"] if q_rows else "N/A"
    n = len(rows)

    def _nan_filter(xs: List[float]) -> List[float]:
        out = []
        for x in xs:
            try:
                fx = float(x)
                if fx == fx:  # not NaN
                    out.append(fx)
            except Exception:
                pass
        return out

    succs = _nan_filter([r.final_success for r in rows])
    qscores = _nan_filter([r.quality_score for r in rows])
    rets = _nan_filter([r.final_return for r in rows])

    tfs = _nan_filter([float(r.TFS_step) for r in rows if r.TFS_step is not None]) if args.series else []
    time_good = _nan_filter([r.time_in_good for r in rows]) if args.series else []

    report: List[str] = []
    report.append("# Instructor Report (XMOBOT, quality analytics)\n\n")
    report.append(f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    report.append(f"- Logdir: `{logdir}`\n")
    report.append(f"- Runs analyzed: **{n}**\n")
    report.append(f"- Dominant quality label (by count): **{dom}**\n\n")

    if qscores:
        report.append("## Overall summary\n")
        report.append(f"- Median quality score: **{median(qscores):.2f}** (0..100)\n")
        report.append(f"- Mean quality score: **{mean(qscores):.2f}** (0..100)\n")
        if succs:
            report.append(f"- Median final success: **{median(succs):.3f}**\n")
            report.append(f"- Mean final success: **{mean(succs):.3f}**\n")
        if rets:
            report.append(f"- Median final return: **{median(rets):.3f}**\n")
            report.append(f"- Mean final return: **{mean(rets):.3f}**\n")
        report.append("\n")

    report.append("## Quality distribution\n")
    for r in q_rows:
        report.append(f"- {r['quality_label']}: {r['count']}\n")
    report.append("\n")

    if args.series:
        report.append("## Series-based learning speed / stability (enabled by --series)\n")
        report.append(f"- Success threshold used: **{args.threshold:.2f}**\n")
        if tfs:
            report.append(f"- Median TFS_step: **{int(median(tfs))}**\n")
            report.append(f"- Mean TFS_step: **{mean(tfs):.2f}**\n")
        if time_good:
            report.append(f"- Median time_in_good: **{median(time_good):.3f}**\n")
            report.append(f"- Mean time_in_good: **{mean(time_good):.3f}**\n")
        report.append("\n")

    report.append("## Notes\n")
    report.append("- `run_metrics.csv` contains one row per run (latest event file per run directory).\n")
    report.append("- `quality_distribution.csv` counts primary quality labels across runs.\n")
    report.append("- Use different `--outdir` names to keep reports for different experiments separated.\n")

    (outdir / "instructor_report.md").write_text("".join(report), encoding="utf-8")

    print(f"[OK] Wrote analytics artifacts to: {outdir}")
    print(f"[OK] Runs analyzed: {n}")


if __name__ == "__main__":
    main()
