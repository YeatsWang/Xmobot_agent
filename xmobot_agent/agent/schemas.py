from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass
class Constraints:
    max_edits: int = 2
    rel_step: float = 0.15
    rel_bounds: Tuple[float, float] = (0.0, 0.30)
    allowed_prefix: str = "reward_weight."
    allowed_terms: Tuple[str, ...] = (
        "goal_success_bonus",
        "position_tracking",
        "orientation_tracking",
        "obstacle_clearance",
        "lateral_movement",
        "action_rate_l1",
        "episode_termination",
    )
    eval_protocol: str = (
        "Run standard evaluation; compare get_goal/base_contact/time_out and mean_reward."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_edits": self.max_edits,
            "rel_step": self.rel_step,
            "rel_bounds": [self.rel_bounds[0], self.rel_bounds[1]],
            "allowed_prefix": self.allowed_prefix,
            "allowed_terms": list(self.allowed_terms),
            "eval_protocol": self.eval_protocol,
        }


def make_final(
    diagnosis: Dict[str, Any],
    plan: Dict[str, Any],
    learner_guidance: Dict[str, Any],
    execution: Dict[str, Any],
    debug: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "type": "final",
        "diagnosis": diagnosis,
        "plan": plan,
        "learner_guidance": learner_guidance,
        "execution": execution,
        "debug": debug,
    }


def minimal_evidence_snapshot(D_r: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the evidence fields that planning and guidance depend on."""
    core = D_r.get("core", {}) or {}
    term = D_r.get("termination", {}) or {}

    # Prefer the current schema, but keep the older path for compatibility.
    reward_terms = D_r.get("reward_terms", None)
    if not isinstance(reward_terms, dict):
        reward_terms = (D_r.get("traces", {}) or {}).get("reward_terms", {})
        if not isinstance(reward_terms, dict):
            reward_terms = {}

    return {
        "core": {
            "mean_return": core.get("mean_return"),
            "mean_episode_length": core.get("mean_episode_length"),
            "success_rate": core.get("success_rate"),
        },
        "termination": {
            "get_goal": term.get("get_goal"),
            "base_contact": term.get("base_contact"),
            "time_out": term.get("time_out"),
        },
        "reward_terms": reward_terms,
    }
