from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def extract_single_json(text: str) -> Dict[str, Any]:
    text = (text or "").strip()

    # strip code fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Model did not output JSON: {text[:200]}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Extracted JSON is not an object.")
    return obj


def find_run_dirs(logdir: Path) -> List[Path]:
    if not logdir.exists():
        return []
    runs = [p for p in logdir.iterdir() if p.is_dir()]
    runs.sort(key=lambda p: p.stat().st_mtime)
    return runs


def pick_latest_run(logdir: Path) -> Optional[Path]:
    runs = find_run_dirs(logdir)
    return runs[-1] if runs else None
