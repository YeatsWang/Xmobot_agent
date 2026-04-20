#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import hashlib
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from xmobot_agent.agent.errors import ToolError
from xmobot_agent.agent.schemas import make_final, minimal_evidence_snapshot
from xmobot_agent.agent.policy_ollama import OllamaPolicy
from xmobot_agent.agent.history import load_recent_history, summarize_history
from xmobot_agent.tools.tool_registry import TOOLS
from xmobot_agent.tools.tool_runtime import run_tool


# -----------------------------
# Prompts
# -----------------------------
PLAN_SYSTEM = r"""
You are an assistant that proposes a structured next-experiment plan for reward shaping.
You MUST output ONLY one JSON object.

Output schema (MUST follow exactly):
{
  "type": "plan",
  "edits": [
    {"param":"reward_weight.<term>", "op":"increase|decrease|increase_penalty|decrease_penalty", "rel": <float>}
  ],
  "hypothesis": "<one sentence>",
  "validation": {
    "protocol": "<string>",
    "metrics": {
      "success": "Episode_Termination/get_goal",
      "termination": ["Episode_Termination/base_contact","Episode_Termination/time_out"],
      "return": "Train/mean_reward"
    }
  },
  "expected_changes": [
    {"metric":"Episode_Termination/get_goal|Episode_Termination/time_out|Episode_Termination/base_contact|Train/mean_reward",
     "direction":"up|down", "reason":"<short>"}
  ],
  "next_if_no_improvement": {
    "trigger": "<condition WITHOUT numeric thresholds>",
    "fallback_edits": [
      {"param":"reward_weight.<term>", "op":"increase|decrease|increase_penalty|decrease_penalty", "rel": <float>}
    ]
  }
}

History-aware planning requirements (MUST follow):
- If a history.best exists, treat it as an anchor. Prefer edits that are different from the most recent run’s edits unless there is a clear reason to repeat.
- Use history.recent deltas to justify direction: 
  * If recent delta_quality or delta_success indicates degradation after an edit, avoid repeating the same term with the same op direction.
  * If recent deltas indicate improvement, you may continue in the same direction, but do not apply the same (term, op) more than twice in a row.
- If history.avoid_terms is non-empty, do not choose terms in avoid_terms unless you explicitly explain why they are necessary in the hypothesis (one sentence).
- If the current evidence is worse than history.best (lower quality_score or lower success), prefer a conservative plan: limit to 1 edit (still within C.max_edits) and target the dominant issue suggested by evidence (success/timeout/violation) rather than broad changes.
- Your hypothesis must mention (i) the key current evidence values and (ii) at least one comparison to history (best or recent trend) in plain words, without inventing any numbers.
- Output is invalid if the hypothesis does not reference either history.best or history.recent (e.g., “compared to best run …” / “recent iterations show …”).
"""

GUIDANCE_SYSTEM = r"""
You are an AI teaching assistant for robotics reinforcement learning.
You MUST output ONLY one JSON object.

Output schema:
{
  "type":"guidance",
  "summary":"<2-3 sentences using evidence values>",
  "explanation":[ "<why this happened (use evidence)>", "..."],
  "why_edits_make_sense":[ "<reward shaping rationale>", "..."],
  "expected_metric_changes":[ {"metric":"...", "direction":"up|down", "reason":"..."}, ...],
  "next_if_no_improvement":{
    "trigger":"<no numeric thresholds>",
    "what_to_try_next":[ "...", "..."]
  }
}

Rules:
- MUST reference the provided evidence values (success/timeout/violation/mean_return). Use those exact numbers.
- Do NOT introduce any new numbers.
- Keep it concise and actionable for students.
"""


# -----------------------------
# Small helpers
# -----------------------------
def _as_value(x: Any) -> Optional[float]:
    if isinstance(x, dict):
        v = x.get("value", None)
        return float(v) if v is not None else None
    try:
        return float(x)
    except Exception:
        return None


def _safe_get(d: Any, path: str, default=None):
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict):
            if k not in cur:
                return default
            cur = cur[k]
        else:
            # object style
            if not hasattr(cur, k):
                return default
            cur = getattr(cur, k)
    return cur


def _tool_error_nl(e: ToolError) -> str:
    tool = e.tool
    msg = e.message
    if tool == "FetchRunData":
        hint = "Check that --logdir points to the experiment folder and it contains TensorBoard event files under run subfolders."
    elif tool == "ValidatePlan":
        hint = "Plan likely violated constraints or missed required fields (e.g., validation)."
    elif tool == "ApplyPlan":
        hint = "Check that cfgdir/rewards/reward_weights.yaml exists and is writable."
    else:
        hint = "Inspect debug.traceback and tool args."
    return f"Tool error in {tool}: {msg}. Hint: {hint}"


def _validate_plan_schema_locally(plan: Dict[str, Any]) -> Tuple[bool, str]:
    if plan.get("type") != "plan":
        return False, "Missing or invalid plan.type (expected 'plan')."

    edits = plan.get("edits")
    if not isinstance(edits, list) or not edits:
        return False, "Plan.edits must be a non-empty list."
    for e in edits:
        if not isinstance(e, dict):
            return False, "Each edit must be an object."
        if not isinstance(e.get("param"), str) or not isinstance(e.get("op"), str):
            return False, "Each edit needs param(str) and op(str)."
        if e.get("rel") is None:
            return False, "Each edit needs rel."

    v = plan.get("validation")
    if not isinstance(v, dict):
        return False, "missing validation object in plan"
    if not isinstance(v.get("protocol"), str) or not v.get("protocol"):
        return False, "plan.validation.protocol must be a non-empty string"
    m = v.get("metrics")
    if not isinstance(m, dict):
        return False, "plan.validation.metrics must be an object"
    if m.get("success") != "Episode_Termination/get_goal":
        return False, "plan.validation.metrics.success must be Episode_Termination/get_goal"
    if not isinstance(m.get("termination"), list) or not m["termination"]:
        return False, "plan.validation.metrics.termination must be a non-empty list"
    if m.get("return") != "Train/mean_reward":
        return False, "plan.validation.metrics.return must be Train/mean_reward"

    return True, ""


def backup_reward_yaml(cfgdir: str, logdir: str, run_id: str) -> Dict[str, Any]:
    src = Path(cfgdir).expanduser().resolve() / "rewards" / "reward_weights.yaml"
    if not src.exists():
        return {"ok": False, "error": f"missing: {src}"}

    run_dir = Path(logdir).expanduser().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    h = hashlib.sha1()
    with src.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    sha1 = h.hexdigest()

    dst = run_dir / f"reward_weights.before.{sha1[:8]}.yaml"
    try:
        shutil.copy2(src, dst)
        return {"ok": True, "path": str(dst), "sha1": sha1}
    except Exception as e:
        return {"ok": False, "error": str(e), "path": str(dst)}


def restore_reward_yaml(cfgdir: str, backup_path: str) -> Dict[str, Any]:
    src = Path(backup_path).expanduser().resolve()
    dst = Path(cfgdir).expanduser().resolve() / "rewards" / "reward_weights.yaml"
    if not src.exists():
        return {"ok": False, "error": f"backup not found: {src}"}
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return {"ok": True, "backup_used": str(src), "restored_to": str(dst)}
    except Exception as e:
        return {"ok": False, "error": str(e), "backup_used": str(src), "restored_to": str(dst)}


def _save_agent_result(logdir: str, run_id: str, out: Dict[str, Any]) -> Dict[str, Any]:
    try:
        run_dir = Path(logdir).expanduser().resolve() / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        p = run_dir / "agent_result.json"
        payload = dict(out)
        payload["run_id"] = run_id
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "path": str(p)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _extract_quality_score(hist_item: Any) -> Optional[float]:
    return _as_value(_safe_get(hist_item, "diagnosis.quality_assessment.quality.score"))


def _extract_success(hist_item: Any) -> Optional[float]:
    return _as_value(_safe_get(hist_item, "diagnosis.evidence.termination.get_goal.value"))


def _extract_backup_path(hist_item: Any) -> str:
    return str(_safe_get(hist_item, "execution.reward_yaml_backup.path", "") or "")


def _extract_recent_edit_signatures(hist_items: List[Any], n: int = 3) -> Dict[str, Any]:
    """
    Return:
      - avoid_terms: list[str] (recently edited reward terms)
      - recent_signatures: list[str] like "term:op"
      - repeat_count: dict["term:op"] -> consecutive count (newest-first)
    """
    avoid_terms: List[str] = []
    sigs: List[str] = []
    repeat_count: Dict[str, int] = {}

    # hist_items expected newest-first (your loader usually does)
    for it in hist_items[:n]:
        edits = _safe_get(it, "execution.apply_plan_result.edits_applied", []) or []
        if not isinstance(edits, list):
            continue
        for e in edits:
            if not isinstance(e, dict):
                continue
            term = str(e.get("term", "") or "")
            op = str(e.get("op", "") or "")
            if term:
                if term not in avoid_terms:
                    avoid_terms.append(term)
                sig = f"{term}:{op}"
                sigs.append(sig)

    # consecutive repeat count (term:op) from newest backward
    last_sig = None
    for it in hist_items:
        edits = _safe_get(it, "execution.apply_plan_result.edits_applied", []) or []
        if not isinstance(edits, list) or not edits:
            break
        # only track first edit for "direction repeat" simplicity (minimal)
        e0 = edits[0] if isinstance(edits[0], dict) else None
        if not e0:
            break
        term = str(e0.get("term", "") or "")
        op = str(e0.get("op", "") or "")
        sig = f"{term}:{op}"
        if last_sig is None:
            last_sig = sig
            repeat_count[sig] = 1
        else:
            if sig == last_sig:
                repeat_count[sig] = repeat_count.get(sig, 1) + 1
            else:
                break

    return {
        "avoid_terms": avoid_terms,
        "recent_signatures": sigs,
        "repeat_count": repeat_count,
    }


def _pick_best(hist_items: List[Any]) -> Optional[Any]:
    """
    Best-so-far selection:
      maximize quality score, tie-break by success, then by minimal (violation+timeout), then newest.
    Minimal and robust enough for teaching runs.
    """
    if not hist_items:
        return None

    def key(it: Any):
        q = _extract_quality_score(it)
        s = _extract_success(it)
        vio = _as_value(_safe_get(it, "diagnosis.evidence.termination.base_contact.value"))
        to = _as_value(_safe_get(it, "diagnosis.evidence.termination.time_out.value"))
        qv = q if q is not None else -1e9
        sv = s if s is not None else -1e9
        rv = (-( (vio if vio is not None else 1e9) + (to if to is not None else 1e9) ))
        # mtime: try to use file time saved in history object; fallback 0
        mt = _as_value(_safe_get(it, "mtime")) or 0.0
        return (qv, sv, rv, mt)

    return max(hist_items, key=key)


def _should_revert(cur_score: Optional[float], best_score: Optional[float], hist_items: List[Any]) -> bool:
    if cur_score is None or best_score is None:
        return False
    # strong drop from best
    if cur_score < best_score - 3.0:
        return True

    # optional: if last two are decreasing (newest-first)
    if len(hist_items) >= 3:
        q0 = _extract_quality_score(hist_items[0])
        q1 = _extract_quality_score(hist_items[1])
        q2 = _extract_quality_score(hist_items[2])
        if q0 is not None and q1 is not None and q2 is not None:
            if q0 < q1 and q1 < q2:
                return True
    return False


# -----------------------------
# Main agent loop
# -----------------------------
def run_agentic_loop(
    policy: OllamaPolicy,
    logdir: str,
    cfgdir: str,
    C: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Orchestrator (logdir-only, latest run):
      FetchRunData -> AssessRunQuality -> load history -> (optional revert-to-best)
      -> LLM Plan -> ValidatePlan -> ApplyPlan -> LLM Guidance -> Final -> save agent_result.json
    """
    trace: List[Dict[str, Any]] = []

    reward_yaml_path = str(Path(cfgdir).expanduser().resolve() / "rewards" / "reward_weights.yaml")

    try:
        # 1) Evidence
        D_r = run_tool(TOOLS["FetchRunData"], {"logdir": logdir, "series": False})
        run_id = str(D_r.get("run_id") or "unknown_run")
        trace.append({"tool": "FetchRunData", "ok": True, "logdir": logdir, "run_id": run_id})

        # 1.5) Backup YAML before edits
        backup = backup_reward_yaml(cfgdir=cfgdir, logdir=logdir, run_id=run_id)
        trace.append({"stage": "backup_reward_yaml", "ok": bool(backup.get("ok")), "detail": backup})

        # 2) Quality assessment (deterministic)
        q = run_tool(TOOLS["AssessRunQuality"], {"D_r": D_r})
        trace.append({"tool": "AssessRunQuality", "ok": True, "primary": q.get("primary")})

        evidence = minimal_evidence_snapshot(D_r)
        cur_score = _as_value(_safe_get(q, "quality.score"))

        # 2.5) Load history (exclude current run)
        hist_items = load_recent_history(logdir=logdir, k=8, exclude_run_id=run_id)
        best_item = _pick_best(hist_items) if hist_items else None
        hist_summary = summarize_history(hist_items, best_item) if hist_items is not None else {"k": 0}
        best_score = _extract_quality_score(best_item) if best_item is not None else None
        best_backup = _extract_backup_path(best_item) if best_item is not None else ""

        iter_meta = _extract_recent_edit_signatures(hist_items or [], n=3)

        trace.append({"stage": "history_loaded", "ok": True,"k": int(hist_summary.get("k", 0))})

        # 2.6) Optional: revert to best (robustness)
        reverted = None
        if best_item is not None and best_backup:
            if _should_revert(cur_score, best_score, hist_items or []):
                reverted = restore_reward_yaml(cfgdir=cfgdir, backup_path=best_backup)
                trace.append({"stage": "revert_to_best", "ok": bool(reverted.get("ok")), "detail": reverted})

        # 3) LLM plan (inject history + best + avoid)
        plan_payload = {
            "constraints": C,
            "quality_assessment": q,
            "evidence": evidence,
            "history": hist_summary,                # keep your existing summary
            "iteration_meta": iter_meta,            # avoid terms / repeats
            "best_so_far": {
                "quality_score": best_score,
                "reward_yaml_backup_path": best_backup,
            },
            "reverted_to_best": reverted,
        }

        plan_messages = [
            {"role": "system", "content": PLAN_SYSTEM},
            {"role": "user", "content": json.dumps(plan_payload, ensure_ascii=False)},
        ]
        try:
            plan_obj = policy.chat_json(plan_messages, temperature=0.0)
        except Exception:
            plan_obj = policy.repair_json(plan_messages)

        ok, reason = _validate_plan_schema_locally(plan_obj)
        if not ok:
            plan_messages.append(
                {"role": "user",
                 "content": json.dumps(
                     {"schema_error": reason,
                      "instruction": "Revise output to strictly match the schema including the required validation object. Output ONLY JSON."},
                     ensure_ascii=False)}
            )
            plan_obj = policy.repair_json(plan_messages)

        trace.append({"stage": "LLM_plan", "ok": True})

        # 4) Validate plan
        val = run_tool(TOOLS["ValidatePlan"], {"P_r": plan_obj, "C": C})
        trace.append({"tool": "ValidatePlan", "ok": True, "validation": val})

        max_fix = 2
        fix_count = 0
        while not bool(val.get("ok", False)) and fix_count < max_fix:
            fix_count += 1
            plan_messages.append(
                {"role": "user",
                 "content": json.dumps(
                     {"violations": val.get("violations", []),
                      "instruction": "Revise the plan to satisfy constraints. Keep schema unchanged. Output ONLY JSON."},
                     ensure_ascii=False)}
            )
            plan_obj = policy.repair_json(plan_messages)
            val = run_tool(TOOLS["ValidatePlan"], {"P_r": plan_obj, "C": C})
            trace.append({"tool": "ValidatePlan", "ok": True, "validation_retry": val, "retry": fix_count})

        if not bool(val.get("ok", False)):
            out = make_final(
                diagnosis={"evidence": evidence, "quality_assessment": q},
                plan=plan_obj,
                learner_guidance={},
                execution={"reward_yaml": reward_yaml_path},
                debug={"error": "Plan validation failed after retries.", "trace": trace, "violations": val.get("violations", [])},
            )
            save_res = _save_agent_result(logdir=logdir, run_id=run_id, out=out)
            trace.append({"stage": "save_agent_result", "ok": bool(save_res.get("ok")), "detail": save_res})
            out["debug"]["trace"] = trace
            return out

        # 5) Apply plan
        exec_res = run_tool(TOOLS["ApplyPlan"], {"P_r": plan_obj, "cfgdir": cfgdir})
        trace.append({"tool": "ApplyPlan", "ok": True, "execution": exec_res})

        # 6) Guidance
        guide_messages = [
            {"role": "system", "content": GUIDANCE_SYSTEM},
            {"role": "user", "content": json.dumps({
                "quality_assessment": q,
                "evidence": evidence,
                "plan": plan_obj,
                "history": hist_summary,
                "iteration_meta": iter_meta,
                "note": "Use ONLY the evidence values provided. Do NOT introduce any new numbers.",
            }, ensure_ascii=False)},
        ]
        try:
            guidance = policy.chat_json(guide_messages, temperature=0.2)
        except Exception:
            guidance = policy.repair_json(guide_messages)

        if not isinstance(guidance, dict) or guidance.get("type") != "guidance":
            s = _as_value(evidence["termination"]["get_goal"])
            t = _as_value(evidence["termination"]["time_out"])
            v = _as_value(evidence["termination"]["base_contact"])
            r = _as_value(evidence["core"]["mean_return"])
            guidance = {
                "type": "guidance",
                "summary": f"Evidence: success={s:.3f}, timeout={t:.3f}, violation={v:.3f}, mean_return={r:.3f}. Apply edits, retrain, and re-check the same metrics.",
                "explanation": [],
                "why_edits_make_sense": [],
                "expected_metric_changes": plan_obj.get("expected_changes", []),
                "next_if_no_improvement": {"trigger": "If metrics do not improve.", "what_to_try_next": []},
            }

        diagnosis = {"evidence": evidence, "quality_assessment": q}
        execution = {
            "reward_yaml": reward_yaml_path,
            "reward_yaml_backup": backup,
            "reverted_to_best": reverted,
            "apply_plan_result": exec_res,
            "student_next_steps": [
                "Run training with IsaacLab (manual): python ./scripts/rsl_rl/train.py --task Xmobot-Navigation-v0",
                "After sufficient iterations, re-run this agent to iterate on reward weights.",
            ],
        }
        debug = {"trace": trace}

        out = make_final(
            diagnosis=diagnosis,
            plan=plan_obj,
            learner_guidance=guidance,
            execution=execution,
            debug=debug,
        )

        # Save for history
        save_res = _save_agent_result(logdir=logdir, run_id=run_id, out=out)
        trace.append({"stage": "save_agent_result", "ok": bool(save_res.get("ok")), "detail": save_res})
        out["debug"]["trace"] = trace
        return out

    except ToolError as e:
        out = make_final(
            diagnosis={},
            plan={},
            learner_guidance={},
            execution={"reward_yaml": reward_yaml_path},
            debug={"error": _tool_error_nl(e), "tool_error": e.to_dict(), "trace": trace},
        )
        # best-effort save
        rid = "unknown_run"
        try:
            rid = str((trace[-1] or {}).get("run_id") or rid)
        except Exception:
            pass
        _save_agent_result(logdir=logdir, run_id=rid, out=out)
        return out

    except Exception as e:
        out = make_final(
            diagnosis={},
            plan={},
            learner_guidance={},
            execution={"reward_yaml": reward_yaml_path},
            debug={"error": f"Unexpected crash: {e}", "trace": trace},
        )
        rid = "unknown_run"
        try:
            rid = str((trace[-1] or {}).get("run_id") or rid)
        except Exception:
            pass
        _save_agent_result(logdir=logdir, run_id=rid, out=out)
        return out
