from typing import Any, Dict, Type

from src.prompting.base import Prompting
from src.prompting.zero_shot import ZeroShotPrompting
from src.prompting.cot import CoTPrompting, CoTJSONPrompting
from src.prompting.multi_turn import MultiTurnPrompting

PROMPT_REGISTRY: Dict[str, Type[Prompting]] = {
    "zero_shot": ZeroShotPrompting,
    "zero-shot": ZeroShotPrompting,
    "cot": CoTPrompting,
    "cot_json": CoTJSONPrompting,
    "cot-json": CoTJSONPrompting,
    "multi_turn": MultiTurnPrompting,
    "multi-turn": MultiTurnPrompting,
}

def build_prompting(prompting_config: Dict[str, Any]) -> Prompting:
    name = prompting_config.get("strategy")
    prompting_cls = PROMPT_REGISTRY.get(name)
    if not prompting_cls:
        raise ValueError(f"Unknown prompting strategy '{name}'. Registered: {list(PROMPT_REGISTRY.keys())}")
    return prompting_cls(prompting_config)