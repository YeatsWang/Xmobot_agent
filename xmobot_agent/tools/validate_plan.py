#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ValidatePlan(P_r, C) -> (ok, violations)

Tool entrypoint:
    validate_plan_tool(P_r: dict, C: dict) -> dict  # {"ok": bool, "violations": [str]}

Optional CLI:
    python -m xmobot_agent.tools.validate_plan --plan plan.json --constraints constraints.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def validate_plan_tool(P_r: Dict[str, Any], C: Dict[str, Any]) -> Dict[str, Any]:
    violations: List[str] = []

    max_edits = int(C.get("max_edits", 2))
    allowed_prefix = str(C.get("allowed_prefix", "reward_weight."))
    allowed_terms = set(C.get("allowed_terms", []))  # optional
    rel_bounds = C.get("rel_bounds", [0.0, 0.30])

    edits = P_r.get("edits", None)
    if not isinstance(edits, list) or len(edits) == 0:
        violations.append("plan.edits must be a non-empty list.")
        return {"ok": False, "violations": violations}

    if len(edits) > max_edits:
        violations.append(f"edit budget exceeded: {len(edits)} > {max_edits}")

    for i, e in enumerate(edits):
        if not isinstance(e, dict):
            violations.append(f"each edit must be an object (at index {i})")
            continue

        # required keys
        if "param" not in e:
            violations.append(f"missing param in edit[{i}]")
        if "op" not in e:
            violations.append(f"missing op in edit[{i}]")
        if "rel" not in e:
            violations.append(f"missing rel in edit[{i}]")

        param = str(e.get("param", ""))
        op = str(e.get("op", ""))
        rel = e.get("rel", None)

        if not param.startswith(allowed_prefix):
            violations.append(f"param not allowed (prefix): {param}")

        term = param.split(".", 1)[1] if "." in param else param
        if allowed_terms and term not in allowed_terms:
            violations.append(f"param term not in allowed_terms: {term}")

        if rel is None:
            violations.append(f"missing rel for {param}")
        else:
            try:
                relf = float(rel)
                if relf < float(rel_bounds[0]) or relf > float(rel_bounds[1]):
                    violations.append(f"rel out of bounds for {param}: {relf} not in {rel_bounds}")
            except Exception:
                violations.append(f"rel not numeric for {param}: {rel}")

        if op not in ("increase", "decrease", "increase_penalty", "decrease_penalty"):
            violations.append(f"unknown op for {param}: {op}")

    # Required validation protocol block
    vobj = P_r.get("validation", None)
    if not isinstance(vobj, dict):
        violations.append("missing validation object in plan")
    else:
        if not isinstance(vobj.get("protocol", None), str) or not vobj.get("protocol"):
            violations.append("missing validation.protocol in plan")

    ok = len(violations) == 0
    return {"ok": ok, "violations": violations}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="plan.json")
    ap.add_argument("--constraints", default=None, help="constraints.json (optional)")
    args = ap.parse_args()

    P_r = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    C = json.loads(Path(args.constraints).read_text(encoding="utf-8")) if args.constraints else {}
    out = validate_plan_tool(P_r, C)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
