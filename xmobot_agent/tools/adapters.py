from __future__ import annotations

from typing import Any, Dict, List, Optional

from xmobot_agent.tools.fetch_run_data import fetch_run_data_tool
from xmobot_agent.tools.assess_run_quality import assess_run_quality_tool
from xmobot_agent.tools.validate_plan import validate_plan_tool
from xmobot_agent.tools.apply_plan import apply_plan_tool


def FetchRunData(logdir: str, series: bool = False) -> Dict[str, Any]:
    """
    FetchRunData(logdir, series) -> D_r
    """
    return fetch_run_data_tool(logdir=logdir, series=series)


def AssessRunQuality(D_r: Dict[str, Any]) -> Dict[str, Any]:
    """
    AssessRunQuality(D_r) -> quality scores + evidence
    """
    return assess_run_quality_tool(D_r=D_r)


def ValidatePlan(P_r: Dict[str, Any], C: Dict[str, Any]) -> Dict[str, Any]:
    """
    ValidatePlan(P_r, C) -> {"ok": bool, "violations": [...]}
    """
    return validate_plan_tool(P_r=P_r, C=C)


def ApplyPlan(P_r: Dict[str, Any], cfgdir: str) -> Dict[str, Any]:
    """Apply the validated reward edits to the target config directory."""
    return apply_plan_tool(P_r=P_r, cfgdir=cfgdir)
