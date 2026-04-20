#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from xmobot_agent.agent.policy_ollama import OllamaPolicy
from xmobot_agent.agent.schemas import Constraints
from xmobot_agent.agent.orchestrator import run_agentic_loop
from xmobot_agent.agent.utils import pick_latest_run


AGENT_RESULT_NAME = "agent_result.json"


def _get(d: Dict[str, Any], path: List[Any], default=None):
    cur: Any = d
    for k in path:
        if isinstance(k, int):
            if not isinstance(cur, list) or k < 0 or k >= len(cur):
                return default
            cur = cur[k]
            continue
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _pack_value(x: Any) -> Optional[float]:
    """
    Accepts:
      - {"step":..., "value":...}
      - numeric
      - None
    """
    if isinstance(x, dict):
        v = x.get("value", None)
        try:
            return float(v) if v is not None else None
        except Exception:
            return None
    try:
        return float(x)
    except Exception:
        return None


def _fmt_pct(x: Optional[float]) -> str:
    if x is None:
        return "N/A"
    return f"{x * 100:.2f}%"


def _fmt_float(x: Optional[float], nd: int = 2) -> str:
    if x is None:
        return "N/A"
    return f"{x:.{nd}f}"


def _fmt_dir(direction: str) -> str:
    if direction == "up":
        return "↑"
    if direction == "down":
        return "↓"
    return direction


def render_student_report(out: Dict[str, Any]) -> str:
    """
    Student-facing view:
    - concise diagnosis (quality + evidence)
    - plan edits + hypothesis
    - expected metric changes + validation protocol
    - next steps
    - minimal provenance (backup path if exists)
    """
    # --- run info ---
    run_id = _get(out, ["debug", "trace", 0, "run_id"], None) or _get(
        out, ["diagnosis", "evidence", "core", "success_rate", "step"], None
    )
    run_id_str = str(run_id) if run_id is not None else "latest"

    # --- evidence ---
    ev = _get(out, ["diagnosis", "evidence"], {}) or {}

    mean_return = _pack_value(_get(ev, ["core", "mean_return"], None))
    success = _pack_value(_get(ev, ["termination", "get_goal"], None))
    if success is None:
        success = _pack_value(_get(ev, ["core", "success_rate"], None))

    timeout = _pack_value(_get(ev, ["termination", "time_out"], None))
    violation = _pack_value(_get(ev, ["termination", "base_contact"], None))

    # --- quality ---
    qa = _get(out, ["diagnosis", "quality_assessment"], {}) or {}
    primary = _get(qa, ["primary"], None)
    q_score = _pack_value(_get(qa, ["quality", "score"], None))

    # --- plan ---
    plan = _get(out, ["plan"], {}) or {}
    edits = plan.get("edits", []) if isinstance(plan.get("edits", []), list) else []
    hypothesis = plan.get("hypothesis", "")
    expected = plan.get("expected_changes", []) if isinstance(plan.get("expected_changes", []), list) else []
    validation_protocol = _get(plan, ["validation", "protocol"], "")

    # --- learner guidance ---
    guidance = _get(out, ["learner_guidance"], {}) or {}
    summary = guidance.get("summary", "")

    # --- execution / backup ---
    backup_path = _get(out, ["execution", "reward_yaml_backup", "path"], None)
    reward_yaml = _get(out, ["execution", "reward_yaml"], None)
    next_steps = _get(out, ["execution", "student_next_steps"], []) or []
    if not isinstance(next_steps, list):
        next_steps = []

    # --- build text ---
    lines: List[str] = []
    lines.append(f"Run: {run_id_str}")

    if primary is not None and q_score is not None:
        lines.append(f"Quality: {primary} (score={_fmt_float(q_score, 1)}/100)")
    elif primary is not None:
        lines.append(f"Quality: {primary}")
    else:
        fm_primary = _get(out, ["diagnosis", "failure_modes", "primary"], None)
        if fm_primary:
            lines.append(f"Diagnosis: {fm_primary}")

    lines.append(
        "Evidence: "
        f"success={_fmt_pct(success)}, timeout={_fmt_pct(timeout)}, violation={_fmt_pct(violation)}, "
        f"mean_return={_fmt_float(mean_return, 2)}"
    )

    if isinstance(summary, str) and summary.strip():
        lines.append("")
        lines.append("Agent summary:")
        lines.append(f"- {summary.strip()}")

    lines.append("")
    lines.append("Plan (reward edits):")
    if not edits:
        lines.append("- (no edits proposed)")
    else:
        for e in edits:
            if not isinstance(e, dict):
                continue
            param = e.get("param", "")
            op = e.get("op", "")
            rel = e.get("rel", "")
            lines.append(f"- {param}: {op} (rel={rel})")

    if isinstance(hypothesis, str) and hypothesis.strip():
        lines.append("")
        lines.append("Hypothesis:")
        lines.append(f"- {hypothesis.strip()}")

    if expected:
        lines.append("")
        lines.append("Expected metric changes:")
        for ex in expected:
            if not isinstance(ex, dict):
                continue
            metric = ex.get("metric", "")
            direction = _fmt_dir(str(ex.get("direction", "")))
            reason = ex.get("reason", "")
            if reason:
                lines.append(f"- {metric} {direction}: {reason}")
            else:
                lines.append(f"- {metric} {direction}")

    if isinstance(validation_protocol, str) and validation_protocol.strip():
        lines.append("")
        lines.append("How to validate (do this after training):")
        lines.append(f"- {validation_protocol.strip()}")

    if backup_path:
        lines.append("")
        lines.append("Config snapshot (for reproducibility):")
        lines.append(f"- reward_weights before edit: {backup_path}")
    elif reward_yaml:
        lines.append("")
        lines.append("Reward config path:")
        lines.append(f"- {reward_yaml}")

    if next_steps:
        lines.append("")
        lines.append("Next steps:")
        for s in next_steps:
            lines.append(f"- {s}")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True, help="Experiment directory, e.g., .../logs/rsl_rl/nav_xmobot")
    ap.add_argument("--cfgdir", required=True, help="Config directory containing rewards/reward_weights.yaml")
    ap.add_argument("--ollama-model", default="deepseek-r1:14b")
    ap.add_argument("--ollama-host", default="http://localhost:11434")
    ap.add_argument("--debug", action="store_true", help="Print full debug output (developer view).")
    ap.add_argument("--force", action="store_true", help="Re-run even if agent_result.json exists (will apply edits again).")
    args = ap.parse_args()

    logdir = Path(args.logdir).expanduser().resolve()
    if not logdir.exists():
        raise SystemExit(f"logdir not found: {logdir}")

    cfgdir = Path(args.cfgdir).expanduser().resolve()
    if not cfgdir.exists():
        raise SystemExit(f"cfgdir not found: {cfgdir}")

    # ---- Idempotency gate: check latest run folder for agent_result.json ----
    run_dir = pick_latest_run(logdir)
    if run_dir is None:
        raise SystemExit(f"No run directories under logdir: {logdir}")

    result_path = run_dir / AGENT_RESULT_NAME
    if result_path.exists() and not args.force:
        print(f"[OK] {AGENT_RESULT_NAME} already exists for latest run. Skip to avoid repeated edits.")
        print(f"Path: {result_path}")
        print("Tip: use --force to re-run (will re-apply reward edits).")
        return

    # ---- Run agent loop ----
    C = Constraints().to_dict()
    policy = OllamaPolicy(model=args.ollama_model, host=args.ollama_host)

    out = run_agentic_loop(
        policy=policy,
        logdir=str(logdir),
        cfgdir=str(cfgdir),
        C=C,
    )

    if args.debug:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(render_student_report(out))


if __name__ == "__main__":
    main()