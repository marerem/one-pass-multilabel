import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("HF_HUB_OFFLINE", "1")         # tests use cached tokenizers / models only

TOKENIZERS = ["Qwen/Qwen3-4B-Instruct-2507", "meta-llama/Llama-3.2-3B-Instruct", "google/gemma-3-4b-it"]


def cached_tokenizer(mid):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(mid)
    except Exception:
        pytest.skip(f"tokenizer {mid} not cached")


class FakeBackend:
    """deterministic log-odds: +3 for labels whose name appears in the text, -3 otherwise"""
    name = "fake"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.stats = {"passes": 0, "tokens": 0, "bounded": 0}

    def readout(self, items, yes, no):
        import numpy as np
        out = []
        for ids, pos in items:
            text = self.tokenizer.decode(ids)
            body = text.split("Text:\n", 1)[1].split("\n\n", 1)[0]
            labels = [self.tokenizer.decode(ids[max(0, p - 8):p + 1]).split("\n")[-1].rstrip(":").strip() for p in pos]
            out.append(np.array([3.0 if l in body else -3.0 for l in labels]))
            self.stats["passes"] += 1
        return out
