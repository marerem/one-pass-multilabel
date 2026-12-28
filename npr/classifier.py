"""The NPR classifier: the same calls whatever backend runs the model."""
from __future__ import annotations

import warnings

from .backends import HFBackend, LlamaCppBackend, RemoteBackend, VLLMBackend, sigmoid
from .core import DEFAULT_TASK, answer_tokens, check_labels, per_label_input, sheet_input


class NPR:
    """one-pass multi-label classifier

        clf.scores(text, labels)          -> {label: P(yes)}            one forward pass
        clf.scores_batch(texts, labels)   -> [{label: P(yes)}, ...]     one pass per text, batched where possible
        clf.predict(text, labels)         -> [labels with P(yes) >= threshold]
        clf.per_label_scores(text, labels)-> {label: P(yes)}            the K-prompt baseline, for comparison
    """

    def __init__(self, backend, *, system=None, task=DEFAULT_TASK):
        self.backend, self.tokenizer = backend, backend.tokenizer
        self.system, self.task = system, task
        self.yes, self.no = answer_tokens(self.tokenizer)

    def scores_batch(self, texts, labels, *, task=None, descriptions=None):
        labels = check_labels(labels)
        items = [sheet_input(self.tokenizer, t, labels, task=task or self.task, descriptions=descriptions,
                             system=self.system) for t in texts]
        return [dict(zip(labels, sigmoid(lo).tolist())) for lo in self._readout(items)]

    def scores(self, text, labels, *, task=None, descriptions=None):
        return self.scores_batch([text], labels, task=task, descriptions=descriptions)[0]

    def predict(self, text, labels, *, threshold=0.5, **kw):
        return [l for l, p in self.scores(text, labels, **kw).items() if p >= threshold]

    def per_label_scores(self, text, labels, *, task=None, descriptions=None):
        labels = check_labels(labels)
        items = [per_label_input(self.tokenizer, text, l, task=task or self.task, descriptions=descriptions,
                                 system=self.system) for l in labels]
        return {l: float(sigmoid(lo[0])) for l, lo in zip(labels, self._readout(items))}

    def _readout(self, items):
        before = self.backend.stats["bounded"]
        out = self.backend.readout(items, self.yes, self.no)
        if self.backend.stats["bounded"] > before:
            warnings.warn(f"{self.backend.stats['bounded'] - before} label(s) had ' yes' outside the server's top-k "
                          "log-probabilities; their P(yes) is an upper bound (tiny). Raise top_k for exact values.")
        return out

    __call__ = scores


def load(model, tokenizer=None, *, backend=None, base_url=None, api_key=None, system=None, task=DEFAULT_TASK,
         **backend_kwargs):
    """an NPR classifier around any chat model

        load("Qwen/Qwen3-4B-Instruct-2507")                                   Hugging Face, local (default)
        load(model, tokenizer)                                                an already loaded HF model
        load("Qwen/Qwen3-4B-Instruct-2507", backend="vllm")                   vLLM, local GPU
        load("model.gguf", tokenizer="Qwen/Qwen3-4B-Instruct-2507")           llama.cpp (GGUF)
        load("Qwen/Qwen3-4B-Instruct-2507", base_url="http://host:8000/v1", api_key="...")   remote vLLM server
    """
    if base_url:
        b = RemoteBackend(base_url, model, api_key=api_key, tokenizer=tokenizer, **backend_kwargs)
    elif backend == "llamacpp" or (backend is None and isinstance(model, str) and model.endswith(".gguf")):
        if tokenizer is None:
            raise ValueError("llama.cpp: pass tokenizer=<Hugging Face model id> so the chat prompt matches the model")
        b = LlamaCppBackend(model, tokenizer, **backend_kwargs)
    elif backend == "vllm":
        b = VLLMBackend(model, tokenizer, **backend_kwargs)
    elif backend in (None, "hf"):
        b = HFBackend(model, tokenizer, **backend_kwargs)
    else:
        raise ValueError(f"unknown backend {backend!r}: use 'hf', 'vllm', 'llamacpp', or base_url= for a server")
    return NPR(b, system=system, task=task)


def npr_scores(model, tokenizer, text, labels, **kw):
    """{label: P(yes)} for one text with an already loaded Hugging Face model"""
    sys_, task = kw.pop("system", None), kw.pop("task", DEFAULT_TASK)
    return NPR(HFBackend(model, tokenizer), system=sys_, task=task).scores(text, labels, **kw)
