from __future__ import annotations
import traceback
from typing import Any, Dict

from xmobot_agent.agent.errors import ToolError
from xmobot_agent.tools.tool_specs import ToolSpec


def run_tool(spec: ToolSpec, args: Dict[str, Any]) -> Any:
    ok, reason = spec.validate_args(args)
    if not ok:
        raise ToolError(spec.name, f"Tool arg validation failed: {reason}", {"args": args})

    try:
        return spec.fn(**args)
    except ToolError:
        raise
    except Exception as e:
        tb = traceback.format_exc(limit=10)
        raise ToolError(spec.name, f"Tool crashed: {e}", {"traceback": tb, "args": args})
