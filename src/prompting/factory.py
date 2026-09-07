from typing import Dict

from zero_shot import ZeroShotPrompting
from cot import CoTPrompting
from multi_turn import MultiTurnPrompting
from cot import CoTJSONPrompting

dict = {
    "zero_shot": ZeroShotPrompting,
    "cot": CoTPrompting,
    "multi-turn": MultiTurnPrompting,
    "cot-json": CoTJSONPrompting,
}

def build_prompting(prompting_config: Dict):
    name = prompting_config.get("strategy")
    prompting_cls = dict.get(name)
    if not prompting_cls:
        raise ValueError(f"Unknown prompting name '{name}'. Registered: {list(dict.keys())}")
    return prompting_cls(prompting_config)