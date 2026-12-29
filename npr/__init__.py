"""NPR (Negative-Prefilled Readout): zero-shot multi-label classification with any LLM in one forward pass.

    import npr
    clf = npr.load("Qwen/Qwen3-4B-Instruct-2507")
    clf.scores("The central bank raised interest rates again.", ["economy", "sports", "politics"])
"""
from . import calibrate
from .calibrate import Calibration
from .classifier import NPR, load, npr_scores
from .core import DEFAULT_TASK, answer_tokens, per_label_input, sheet_input

build_input = sheet_input                          # name used by version 0.1.0

__all__ = ["load", "NPR", "Calibration", "calibrate", "npr_scores", "sheet_input", "per_label_input", "build_input", "answer_tokens", "DEFAULT_TASK"]
__version__ = "0.3.1"
