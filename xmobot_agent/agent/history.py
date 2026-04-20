#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

AGENT_RESULT_NAME = "agent_result.json"


def _safe_get(d: Any, path: str, default=None):
    cur = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _as_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _as_str(x: Any) -> str:
    return "" if x is None else str(x)


@dataclass
class HistoryItem:
    run_id: str
    path: str
    mtime: float

    quality_score: Optional[float]
    quality_primary: str

    success: Optional[float]
    timeout: Optional[float]
    violation: Optional[float]

    backup_path: str
    edits_terms: List[str]
    edits_ops: List[str]


def _parse_agent_result(p: Path) -> Optional[HistoryItem]:
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

    run_id = p.parent.name
    mtime = p.stat().st_mtime

    q_score = _as_float(_safe_get(obj, "diagnosis.quality_assessment.quality.score"))
    q_primary = _as_str(_safe_get(obj, "diagnosis.quality_assessment.primary", ""))

    success = _as_float(_safe_get(obj, "diagnosis.evidence.termination.get_goal.value"))
    timeout = _as_float(_safe_get(obj, "diagnosis.evidence.termination.time_out.value"))
    violation = _as_float(_safe_get(obj, "diagnosis.evidence.termination.base_contact.value"))

    backup_path = _as_str(_safe_get(obj, "execution.reward_yaml_backup.path", ""))

    edits = _safe_get(obj, "execution.apply_plan_result.edits_applied", []) or []
    edits_terms: List[str] = []
    edits_ops: List[str] = []
    if isinstance(edits, list):
        for e in edits:
            if not isinstance(e, dict):
                continue
            term = _as_str(e.get("term", ""))
            op = _as_str(e.get("op", ""))
            if term:
                edits_terms.append(term)
                edits_ops.append(op)

    return HistoryItem(
        run_id=run_id,
        path=str(p),
        mtime=mtime,
        quality_score=q_score,
        quality_primary=q_primary,
        success=success,
        timeout=timeout,
        violation=violation,
        backup_path=backup_path,
        edits_terms=edits_terms,
        edits_ops=edits_ops,
    )


def load_recent_history(logdir: str, k: int = 5, exclude_run_id: Optional[str] = None) -> List[HistoryItem]:
    root = Path(logdir).expanduser().resolve()
    if not root.exists():
        return []

    files = sorted(root.rglob(AGENT_RESULT_NAME), key=lambda p: p.stat().st_mtime, reverse=True)

    items: List[HistoryItem] = []
    for f in files:
        run_id = f.parent.name
        if exclude_run_id and run_id == exclude_run_id:
            continue
        it = _parse_agent_result(f)
        if it is None:
            continue
        items.append(it)
        if len(items) >= k:
            break
    return items


def pick_best_history_item(items: List[HistoryItem]) -> Optional[HistoryItem]:
    if not items:
        return None

    def key(it: HistoryItem):
        q = it.quality_score if it.quality_score is not None else -1e9
        s = it.success if it.success is not None else -1e9
        v = it.violation if it.violation is not None else 1e9
        t = it.timeout if it.timeout is not None else 1e9
        return (q, s, -(v + t), it.mtime)

    return max(items, key=key)


def summarize_history(
    items: List[HistoryItem],
    best: Optional[HistoryItem],
    recent_n: Optional[int] = None,
    avoid_last_n: int = 2,
) -> Dict[str, Any]:
    """
    Compact JSON-able summary for LLM:
      - best anchor (score, metrics, backup)
      - recent list (old->new) with deltas
      - avoid_terms from last avoid_last_n edits only
    Design:
      - items are newest-first (as returned by load_recent_history)
      - we present recent in chronological order for deltas
    """
    out: Dict[str, Any] = {
        "k": int(len(items)),
        "best": None,
        "recent": [],
        "avoid_terms": [],
    }

    if best is not None:
        out["best"] = {
            "run_id": best.run_id,
            "quality_score": best.quality_score,
            "quality_primary": best.quality_primary,
            "success": best.success,
            "timeout": best.timeout,
            "violation": best.violation,
            "reward_yaml_backup_path": best.backup_path,
            "edited_terms": best.edits_terms,
            "edited_ops": best.edits_ops,
        }

    # choose how many recent to include
    use_n = len(items) if recent_n is None else max(0, min(int(recent_n), len(items)))
    subset_newest_first = items[:use_n]
    rec = list(reversed(subset_newest_first))  # old -> new

    prev_q: Optional[float] = None
    prev_s: Optional[float] = None

    for it in rec:
        dq = (it.quality_score - prev_q) if (prev_q is not None and it.quality_score is not None) else None
        ds = (it.success - prev_s) if (prev_s is not None and it.success is not None) else None

        out["recent"].append({
            "run_id": it.run_id,
            "quality_score": it.quality_score,
            "quality_primary": it.quality_primary,
            "success": it.success,
            "timeout": it.timeout,
            "violation": it.violation,
            "delta_quality": dq,
            "delta_success": ds,
            "edited_terms": it.edits_terms,
            "edited_ops": it.edits_ops,
        })

        if it.quality_score is not None:
            prev_q = it.quality_score
        if it.success is not None:
            prev_s = it.success

    # avoid_terms from last avoid_last_n runs (newest-first)
    avoid_terms: List[str] = []
    for it in subset_newest_first[:max(0, avoid_last_n)]:
        for term in it.edits_terms:
            if term and term not in avoid_terms:
                avoid_terms.append(term)
    out["avoid_terms"] = avoid_terms

    return out


def should_revert_to_best(
    current_score: Optional[float],
    best_score: Optional[float],
    recent: List[HistoryItem],
    margin: float = 5.0,
) -> bool:
    """
    Robust trigger:
      A) If best exists and current_score <= best_score - margin -> revert.
      B) If last two completed history items show decreasing quality -> revert.
         (recent is newest-first, excludes current run)
    """
    if best_score is None or current_score is None:
        return False

    if current_score <= best_score - margin:
        return True

    # need at least 2 past items to see a trend
    if len(recent) >= 2:
        q0 = recent[0].quality_score
        q1 = recent[1].quality_score
        if q0 is not None and q1 is not None and q0 < q1:
            # one drop; check if there was another drop before that (3 items)
            if len(recent) >= 3:
                q2 = recent[2].quality_score
                if q2 is not None and q1 < q2:
                    return True
            # otherwise: single dip -> no revert
    return False