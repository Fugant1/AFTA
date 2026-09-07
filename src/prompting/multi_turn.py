from typing import Dict

from src.prompting.base import Prompting


class MultiTurnPrompting(Prompting):
    def __init__(self, prompt_config: Dict):
        super().__init__(prompt_config)

    def build(self):
        return