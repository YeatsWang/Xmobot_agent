from __future__ import annotations
import json
import requests
from typing import Any, Dict, List

from xmobot_agent.agent.utils import extract_single_json


class OllamaPolicy:
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def chat_json(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> Dict[str, Any]:
        url = self.host + "/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature},
        }
        r = requests.post(url, json=payload, timeout=300)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        return extract_single_json(content)

    def repair_json(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        # Retry once with an explicit schema reminder when the first response is malformed.
        repair = {
            "role": "user",
            "content": json.dumps(
                {
                    "repair": True,
                    "instruction": "Output ONLY ONE valid JSON object. No prose, no markdown. Do NOT include extra keys beyond the requested schema.",
                },
                ensure_ascii=False,
            ),
        }
        return self.chat_json(messages + [repair], temperature=0.0)
