from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.prompting.base import Prompting


@dataclass
class TurnMessage:
    """Represents a single message turn in the dialogue."""
    role: str
    content: str


class MultiTurnPrompting(Prompting):
    """
    Manages multi-turn reasoning and conversational prompts for Audio-LLM evaluation.

    Provides clean state transitions and formatting for:
    1. Turn-by-turn prompt construction for iterative acoustic reasoning.
    2. Conversational context aggregation (e.g. prior dialogue utterances in MELD/IEMOCAP).
    3. Standardized chat message sequences compatible with vLLM / HuggingFace chat templates.
    4. Ablation turn control (e.g. evaluate classification performance at turn 1 vs turn 2).
    """

    def __init__(self, prompt_config: Dict[str, Any]):
        super().__init__(prompt_config)
        self.raw_turns: List[Dict[str, Any]] = prompt_config.get("turns", [])
        self.output_cfg: Dict[str, Any] = prompt_config.get("output", {})
        self.allowed_labels: Optional[List[str]] = self.output_cfg.get("allowed_labels")
        self.ablation_cfg: Dict[str, Any] = prompt_config.get("ablation", {})
        self.turn_counts: List[int] = self.ablation_cfg.get(
            "turn_counts", [len(self.raw_turns)] if self.raw_turns else [1]
        )

    @property
    def total_turns(self) -> int:
        """Returns the total number of configured turns."""
        return len(self.raw_turns)

    def get_turn(self, turn_idx: int) -> Dict[str, Any]:
        """
        Retrieves turn specification by 0-based index.
        Raises IndexError if turn_idx is outside bounds.
        """
        if turn_idx < 0 or turn_idx >= len(self.raw_turns):
            raise IndexError(
                f"Turn index {turn_idx} is out of bounds for configured turns (0 to {len(self.raw_turns) - 1})."
            )
        return self.raw_turns[turn_idx]

    def build_turn_instruction(
        self,
        turn_idx: int,
        allowed_labels: Optional[List[str]] = None,
        context: Optional[str] = None,
    ) -> str:
        """
        Constructs the user instruction for a specific turn, appending allowed
        labels on the final turn and injecting prior dialogue context on turn 0.
        """
        turn = self.get_turn(turn_idx)
        instruction = turn.get("instruction", "").strip()

        # Inject conversational history context (prior dialogue turns) on initial turn
        if context and turn_idx == 0:
            instruction = f"Dialogue Context:\n{context}\n\nTask:\n{instruction}"

        # If this is the final turn, append allowed label constraints
        labels = allowed_labels or self.allowed_labels
        if turn_idx == len(self.raw_turns) - 1 and labels:
            labels_str = ", ".join(labels)
            instruction += f"\nAllowed emotion labels: [{labels_str}]."

        return instruction

    def build(
        self,
        history: Optional[List[Dict[str, str]]] = None,
        turn_idx: int = 0,
        allowed_labels: Optional[List[str]] = None,
        context: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Builds the complete message history up to the current turn.

        Args:
            history: Preceding dialogue turns [{'role': 'user'|'assistant', 'content': '...'}]
            turn_idx: Current turn index (0-based)
            allowed_labels: Optional emotion label set overriding defaults
            context: Optional prior conversation utterances (from MELD/IEMOCAP)

        Returns:
            List of chat messages ready for chat templating.
        """
        messages: List[Dict[str, str]] = []

        # 1. System prompt (if configured)
        if self.system:
            messages.append({"role": "system", "content": self.system.strip()})

        # 2. Append prior history if already accumulated
        if history:
            messages.extend(history)

        # 3. Append current turn's user instruction
        current_instruction = self.build_turn_instruction(
            turn_idx=turn_idx,
            allowed_labels=allowed_labels,
            context=context,
        )
        messages.append({"role": "user", "content": current_instruction})

        return messages