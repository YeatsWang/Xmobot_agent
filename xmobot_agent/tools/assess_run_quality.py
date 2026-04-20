#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AssessRunQuality(D_r) -> Mamdani fuzzy inference over quality spectrum + quality memberships.

Tool entrypoint:
    assess_run_quality_tool(D_r: Dict[str, Any]) -> Dict[str, Any]

Inputs (fuzzy features):
  S     = last(get_goal) or last(success_rate)        in [0,1]
  T     = last(time_out)                             in [0,1]
  V     = last(base_contact)                         in [0,1]
  dW    = D_r["core"]["trend"]["value_slope"]         (trend slope over a selected scalar signal W; default tag may be success)
  stdW  = D_r["core"]["trend"]["value_std"]           (trend variability over W)

Output (quality universe):
  q in [0,100], with quality categories:
    Healthy, Good, Suboptimal, Unstable, Divergence
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


# =========================
# Config (tune here)
# =========================

# Success rate S in [0,1]
S_LOW = (0.00, 0.00, 0.15, 0.30)      # trap
S_MID = (0.20, 0.40, 0.55)            # tri
S_HIGH = (0.50, 0.65, 0.85, 1.00)     # trap

# Timeout T in [0,1]
T_LOW = (0.00, 0.00, 0.15, 0.30)      # trap
T_MID = (0.20, 0.40, 0.60)            # tri
T_HIGH = (0.50, 0.70, 0.90, 1.00)     # trap

# Violation V in [0,1]
V_LOW = (0.00, 0.00, 0.05, 0.15)      # trap
V_MID = (0.10, 0.30, 0.50)            # tri
V_HIGH = (0.40, 0.50, 0.80, 1.00)     # trap

# dW: slope (per-index step) on selected W
DW_NEG = (-0.010, -0.004, -0.001)     # tri
DW_FLAT = (-0.0015, 0.0, 0.0015)      # tri
DW_POS = (0.001, 0.004, 0.010)        # tri

# stdW: variability on selected W
STDW_LOW = (0.0, 0.0, 0.02, 0.05)      # trap
STDW_MID = (0.03, 0.07, 0.12)          # tri
STDW_HIGH = (0.10, 0.20, 0.40, 1.00)   # trap

# Output universe q ∈ [0, 100]
Q_MIN, Q_MAX = 0.0, 100.0
Q_STEP = 1.0  # Δq (explicitly used in area)


# Output membership functions on q ∈ [0,100]
OUT_DIVERGENCE = (0.0, 0.0, 10.0, 25.0)         # trap
OUT_UNSTABLE = (15.0, 30.0, 45.0)               # tri
OUT_SUBOPTIMAL = (35.0, 50.0, 65.0)             # tri
OUT_GOOD = (60.0, 72.0, 84.0)                   # tri
OUT_HEALTHY = (78.0, 88.0, 95.0, 100.0)         # trap

QUALITY_ORDER = ["Healthy", "Good", "Suboptimal", "Unstable", "Divergence"]


# =========================
# Helpers (robust parsing)
# =========================
def _to_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def _last(pack: Any) -> float | None:
    """
    Accepts:
      - {"value": x}
      - {"values": [...]}  (series mode)
    Returns last numeric value if available.
    """
    if not isinstance(pack, dict):
        return None
    if "values" in pack and isinstance(pack["values"], list) and pack["values"]:
        return _to_float(pack["values"][-1])
    if "value" in pack:
        return _to_float(pack.get("value"))
    return None


def _get_trend(core: Dict[str, Any]) -> Tuple[float, float]:
    """
    Prefer core.trend.value_slope / value_std.
    If missing, fall back conservatively to (0, 0).
    """
    trend = core.get("trend")
    if isinstance(trend, dict):
        dW = _to_float(trend.get("value_slope"))
        stdW = _to_float(trend.get("value_std"))
        return float(dW if dW is not None else 0.0), float(stdW if stdW is not None else 0.0)
    return 0.0, 0.0


# =========================
# Fuzzy membership primitives
# =========================
def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else x


def tri(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a + 1e-12)
    return (c - x) / (c - b + 1e-12)


def trap(x: float, a: float, b: float, c: float, d: float) -> float:
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a + 1e-12)
    return (d - x) / (d - c + 1e-12)


def AND(*xs: float) -> float:
    return min(xs) if xs else 0.0


def OR(*xs: float) -> float:
    return max(xs) if xs else 0.0


def NOT(x: float) -> float:
    return 1.0 - _clamp01(x)


# =========================
# Memberships + rules
# =========================
def _input_memberships(S: float, T: float, V: float, dW: float, stdW: float) -> Dict[str, float]:
    return {
        "S_low": trap(S, *S_LOW),
        "S_mid": tri(S, *S_MID),
        "S_high": trap(S, *S_HIGH),

        "T_low": trap(T, *T_LOW),
        "T_mid": tri(T, *T_MID),
        "T_high": trap(T, *T_HIGH),

        "V_low": trap(V, *V_LOW),
        "V_mid": tri(V, *V_MID),
        "V_high": trap(V, *V_HIGH),

        "dW_neg": tri(dW, *DW_NEG),
        "dW_flat": tri(dW, *DW_FLAT),
        "dW_pos": tri(dW, *DW_POS),

        "stdW_low": trap(stdW, *STDW_LOW),
        "stdW_mid": tri(stdW, *STDW_MID),
        "stdW_high": trap(stdW, *STDW_HIGH),
    }


def _rule_strengths(S: float, T: float, V: float, dW: float, stdW: float) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Returns:
      - strengths: quality -> strength in [0,1]
      - debug_inputs: the input membership degrees
    """
    m = _input_memberships(S, T, V, dW, stdW)

    # unpack
    S_low, S_mid, S_high = m["S_low"], m["S_mid"], m["S_high"]
    T_low, T_mid, T_high = m["T_low"], m["T_mid"], m["T_high"]
    V_low, V_mid, V_high = m["V_low"], m["V_mid"], m["V_high"]
    dW_neg, dW_flat, dW_pos = m["dW_neg"], m["dW_flat"], m["dW_pos"]
    stdW_low, stdW_mid, stdW_high = m["stdW_low"], m["stdW_mid"], m["stdW_high"]

    # -------------------------
    # Divergence (2 rules)
    # -------------------------
    div_r1 = AND(dW_neg, OR(S_low, S_mid))
    div_r2 = AND(S_low, OR(T_high, V_high))
    divergence = OR(div_r1, div_r2)

    # -------------------------
    # Unstable (2 rules)
    # -------------------------
    uns_r1 = AND(stdW_high, OR(S_low, S_mid))          # oscillation + not-high success
    uns_r2 = AND(stdW_high, OR(T_high, V_high))        # oscillation + risky terminations
    unstable = OR(uns_r1, uns_r2)

    # -------------------------
    # Healthy (2 rules)
    # -------------------------
    hea_r1 = AND(S_high, T_low, V_low, stdW_low)
    hea_r2 = AND(S_high, T_low, V_low, stdW_mid, dW_pos)
    healthy = OR(hea_r1, hea_r2)

    # -------------------------
    # Good (2 rules; relaxed)
    # -------------------------
    goo_r1 = AND(
        S_high,
        OR(V_low, T_low),
        OR(stdW_low, stdW_mid),
        OR(dW_flat, dW_pos),
    )
    goo_r2 = AND(S_high, V_low, T_low, OR(stdW_low, stdW_mid))
    good = OR(goo_r1, goo_r2)

    # -------------------------
    # Suboptimal (2 rules + gating)
    # -------------------------
    sub_r1 = S_mid
    sub_r2 = AND(S_high, OR(T_mid, V_mid, stdW_mid))
    sub_candidate = OR(sub_r1, sub_r2)

    gate = AND(NOT(divergence), NOT(unstable))
    suboptimal = AND(sub_candidate, gate)

    strengths = {
        "Healthy": _clamp01(healthy),
        "Good": _clamp01(good),
        "Suboptimal": _clamp01(suboptimal),
        "Unstable": _clamp01(unstable),
        "Divergence": _clamp01(divergence),
    }
    return strengths, m


# =========================
# Output memberships on q ∈ [0,100]
# =========================
def _out_mu(label: str, q: float) -> float:
    if label == "Healthy":
        return trap(q, *OUT_HEALTHY)
    if label == "Good":
        return tri(q, *OUT_GOOD)
    if label == "Suboptimal":
        return tri(q, *OUT_SUBOPTIMAL)
    if label == "Unstable":
        return tri(q, *OUT_UNSTABLE)
    if label == "Divergence":
        return trap(q, *OUT_DIVERGENCE)
    return 0.0


def _aggregate_output(strengths: Dict[str, float]) -> Tuple[List[float], List[float]]:
    """
    Mamdani aggregation:
      μ_agg(q) = max_label min( strength[label], μ_label(q) )
    Returns sampled xs and agg membership ys.
    """
    xs: List[float] = []
    ys: List[float] = []
    q = Q_MIN
    while q <= Q_MAX + 1e-9:
        mu = 0.0
        for label, s in strengths.items():
            mu = max(mu, min(float(s), _out_mu(label, q)))
        xs.append(float(q))
        ys.append(float(mu))
        q += Q_STEP
    return xs, ys


def _defuzzify_centroid(xs: List[float], ys: List[float]) -> Tuple[float | None, float]:
    """
    centroid = Σ q*μ(q)*Δq / Σ μ(q)*Δq
    area     = Σ μ(q)*Δq
    """
    dq = float(Q_STEP)
    area = sum(mu * dq for mu in ys)
    if area <= 1e-12:
        return None, 0.0
    moment = sum(x * mu * dq for x, mu in zip(xs, ys))
    return float(moment / area), float(area)


def _primary_from_centroid(q_star: float | None) -> Dict[str, Any]:
    """
    primary is chosen by evaluating output memberships at centroid:
      primary = argmax_label μ_label(q_star)
    """
    if q_star is None:
        return {"primary": None, "centroid_memberships": {}}

    mus = {lab: float(_out_mu(lab, q_star)) for lab in QUALITY_ORDER}
    # Tie-break: prefer better quality if equal (Healthy > Good > Suboptimal > Unstable > Divergence)
    order = {"Healthy": 5, "Good": 4, "Suboptimal": 3, "Unstable": 2, "Divergence": 1}
    primary = max(mus.items(), key=lambda kv: (kv[1], order.get(kv[0], 0)))[0]
    return {"primary": primary, "centroid_memberships": mus}


# =========================
# Tool entrypoint
# =========================
def assess_run_quality_tool(D_r: Dict[str, Any]) -> Dict[str, Any]:
    core = D_r.get("core", {}) if isinstance(D_r.get("core", {}), dict) else {}
    term = D_r.get("termination", {}) if isinstance(D_r.get("termination", {}), dict) else {}

    # S: prefer termination.get_goal else core.success_rate
    s_pack = term.get("get_goal")
    if not isinstance(s_pack, dict):
        s_pack = core.get("success_rate", {})

    S_raw = _last(s_pack)
    T_raw = _last(term.get("time_out", {}))
    V_raw = _last(term.get("base_contact", {}))

    # Trend summary on selected W (default may be success in FetchRunData)
    dW, stdW = _get_trend(core)

    S = float(S_raw) if S_raw is not None else 0.0
    T = float(T_raw) if T_raw is not None else 0.0
    V = float(V_raw) if V_raw is not None else 0.0

    strengths, debug_inputs = _rule_strengths(S, T, V, dW, stdW)

    # Provide scores in paper order (not sorted by strength)
    scores = [{"f": k, "s": float(strengths.get(k, 0.0))} for k in QUALITY_ORDER]
    taxonomy = list(QUALITY_ORDER)

    xs, ys = _aggregate_output(strengths)
    centroid, area = _defuzzify_centroid(xs, ys)

    p = _primary_from_centroid(centroid)

    return {
        "taxonomy": taxonomy,
        "scores": scores,
        "primary": p["primary"],
        "evidence": {
            "success_last": float(S_raw) if S_raw is not None else None,
            "timeout_last": float(T_raw) if T_raw is not None else None,
            "violation_last": float(V_raw) if V_raw is not None else None,
            "dW": float(dW),
            "stdW": float(stdW),
        },
        "quality": {
            "universe": [int(Q_MIN), int(Q_MAX)],
            "step": float(Q_STEP),
            "score": float(centroid) if centroid is not None else None,
            "memberships_at_score": p["centroid_memberships"],
            "aggregated_area": float(area),
        },
        # Uncomment for debugging if needed:
        # "debug_memberships": {
        #     "inputs": debug_inputs,
        #     "output_strengths": strengths,
        # },
    }


# =========================
# CLI
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input D_r JSON (from FetchRunData).")
    ap.add_argument("--out", default=None, help="Write output JSON to file.")
    args = ap.parse_args()

    D_r = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    out = assess_run_quality_tool(D_r)

    s = json.dumps(out, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(s, encoding="utf-8")
        print(f"Wrote: {args.out}")
    else:
        print(s)


if __name__ == "__main__":
    main()