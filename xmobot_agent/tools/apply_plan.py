#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Apply reward-weight edits to cfgdir/rewards/reward_weights.yaml.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _sha1_file(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_yaml(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {}
    out: Dict[str, float] = {}
    for k, v in data.items():
        try:
            out[str(k)] = float(v)
        except Exception:
            pass
    return out


def _save_yaml(path: Path, data: Dict[str, float]) -> None:
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        dict(sorted(data.items(), key=lambda kv: kv[0])),
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )
    path.write_text(text, encoding="utf-8")


def _normalize_term(param: str) -> str:
    # reward_weight.goal_success_bonus -> goal_success_bonus
    return param.split(".", 1)[1] if param.startswith("reward_weight.") else param


def _apply_edits(weights: Dict[str, float], edits: List[dict]) -> Tuple[Dict[str, float], List[dict]]:
    change_log: List[dict] = []
    for e in edits:
        if not isinstance(e, dict):
            continue
        param = e.get("param")
        op = str(e.get("op", ""))
        rel = e.get("rel", None)
        if not param or rel is None:
            continue

        term = _normalize_term(str(param))
        old = float(weights.get(term, 0.0))
        relf = float(rel)

        # The planner expresses edits as relative multipliers on the current weight.
        if op in ("increase", "increase_penalty"):
            new = old * (1.0 + relf)
        elif op in ("decrease", "decrease_penalty"):
            new = old * (1.0 - relf)
        else:
            new = old

        weights[term] = float(new)
        change_log.append({"term": term, "old": old, "new": float(new), "op": op, "rel": relf})
    return weights, change_log


def apply_plan_tool(P_r: Dict[str, Any], cfgdir: str) -> Dict[str, Any]:
    cfgdir_p = Path(cfgdir).expanduser().resolve()
    yaml_path = cfgdir_p / "rewards" / "reward_weights.yaml"

    edits = P_r.get("edits", [])
    if not isinstance(edits, list) or not edits:
        return {"ok": False, "error": "plan.edits must be a non-empty list", "yaml_path": str(yaml_path)}

    try:
        import yaml  # noqa: F401
    except Exception:
        return {"ok": False, "error": "PyYAML required: pip install pyyaml", "yaml_path": str(yaml_path)}

    sha_before = _sha1_file(yaml_path)
    weights_before = _load_yaml(yaml_path)
    weights_after = dict(weights_before)

    weights_after, change_log = _apply_edits(weights_after, edits)
    _save_yaml(yaml_path, weights_after)
    sha_after = _sha1_file(yaml_path)

    return {
        "ok": True,
        "yaml_path": str(yaml_path),
        "yaml_sha1_before": sha_before,
        "yaml_sha1_after": sha_after,
        "edits_applied": change_log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="plan.json")
    ap.add_argument("--cfgdir", required=True, help="config dir containing rewards/reward_weights.yaml")
    args = ap.parse_args()

    P_r = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    out = apply_plan_tool(P_r=P_r, cfgdir=args.cfgdir)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
