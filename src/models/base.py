from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class GenerationResult:
    predictions: List[str]
    total_latency_ms: float
    per_sample_latency_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseModel(ABC):
    def __init__(self, model_config: dict):
        self.model_config = model_config
        self.device = model_config.get("device", "cuda")
        self.generation_cfg = model_config.get("generation", {})
        self.llm = None
        self.default_sampling_params = None
        self.sampling_params_cls = None

    @abstractmethod
    def load(self):
        """Loads model weights, tokenizer/processor, or vLLM engine."""
        pass

    @abstractmethod
    def batch_generate(
        self,
        audio_paths: List[str],
        prompts: Union[str, List[str]],
        batch_size: int = 16,
        **kwargs,
    ) -> GenerationResult:
        """Runs batch inference over a list of audio file paths and prompts."""
        pass

    def _normalize_prompts(
        self, prompts: Union[str, List[str]], count: int
    ) -> List[str]:
        """Ensures prompts is a list matching the number of audio paths."""
        if isinstance(prompts, str):
            return [prompts] * count
        if len(prompts) != count:
            raise ValueError(
                f"Number of prompts ({len(prompts)}) does not match number of audio paths ({count})"
            )
        return prompts

    @staticmethod
    def load_audio_waveform(
        audio_path: str, target_sr: int = 16000, gain_db: float = 2.0
    ) -> Tuple[np.ndarray, int]:
        """Loads preprocessed audio from disk, applies +2 dB gain adjustment, and returns numpy array."""
        try:
            try:
                import torchaudio
                waveform_tensor, sr = torchaudio.load(audio_path)
                waveform = waveform_tensor.squeeze().cpu().numpy()
            except Exception:
                from scipy.io import wavfile
                sr, data = wavfile.read(audio_path)
                if data.dtype == np.int16:
                    waveform = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    waveform = data.astype(np.float32) / 2147483648.0
                elif data.dtype == np.uint8:
                    waveform = (data.astype(np.float32) - 128.0) / 128.0
                else:
                    waveform = data.astype(np.float32)

            if waveform.ndim > 1:
                waveform = waveform.mean(axis=0 if waveform.shape[0] < waveform.shape[1] else -1)

            # Apply +2 dB gain: 10^(2/20) ≈ 1.2589254
            if gain_db != 0.0:
                gain_linear = 10.0 ** (gain_db / 20.0)
                waveform = np.clip(waveform * gain_linear, -1.0, 1.0)

            return waveform.squeeze(), sr
        except Exception as e:
            raise RuntimeError(f"Failed loading audio file '{audio_path}': {e}") from e