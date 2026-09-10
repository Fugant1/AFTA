from abc import abstractmethod
from typing import Dict

class Prompting:
    def __init__(self, prompt_config: Dict):
        self.system = prompt_config.get("system", "")
        self.instruction = prompt_config.get("instruction", "")
        self.output_format = prompt_config.get("output", "")

    @abstractmethod
    def build(self, *args, **kwargs):
        pass