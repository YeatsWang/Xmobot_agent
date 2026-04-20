from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    required_args: Tuple[str, ...] = ()
    arg_types: Optional[Dict[str, type]] = None

    def validate_args(self, args: Dict[str, Any]) -> Tuple[bool, str]:
        for k in self.required_args:
            if k not in args:
                return False, f"Missing required arg: {k}"
        if self.arg_types:
            for k, t in self.arg_types.items():
                if k in args and not isinstance(args[k], t):
                    return False, f"Arg '{k}' must be {t.__name__}"
        return True, ""

