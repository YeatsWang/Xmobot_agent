from __future__ import annotations

from typing import Dict

from xmobot_agent.tools.tool_specs import ToolSpec
from xmobot_agent.tools import adapters as A


TOOLS: Dict[str, ToolSpec] = {
    "FetchRunData": ToolSpec(
        name="FetchRunData",
        fn=A.FetchRunData,
        required_args=("logdir",),  # series is optional
        arg_types={"logdir": str, "series": bool},
    ),
    "AssessRunQuality": ToolSpec(
        name="AssessRunQuality",
        fn=A.AssessRunQuality,
        required_args=("D_r",),
        arg_types={"D_r": dict},
    ),
    "ValidatePlan": ToolSpec(
        name="ValidatePlan",
        fn=A.ValidatePlan,
        required_args=("P_r", "C"),
        arg_types={"P_r": dict, "C": dict},
    ),
    "ApplyPlan": ToolSpec(
        name="ApplyPlan",
        fn=A.ApplyPlan,
        required_args=("P_r", "cfgdir"),
        arg_types={"P_r": dict, "cfgdir": str},
    ),
}
