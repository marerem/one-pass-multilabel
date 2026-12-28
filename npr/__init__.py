"""NPR (Negative-Prefilled Readout): zero-shot multi-label classification in one forward pass."""
from .npr import DEFAULT_TASK, NPR, answer_tokens, build_input, load, npr_scores

__all__ = ["load", "NPR", "npr_scores", "build_input", "answer_tokens", "DEFAULT_TASK"]
__version__ = "0.1.0"
