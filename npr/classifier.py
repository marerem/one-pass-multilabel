"""The NPR classifier: the same calls whatever backend runs the model."""
from __future__ import annotations

import os
import warnings

from .backends import HFBackend, LlamaCppBackend, RemoteBackend, VLLMBackend, sigmoid
from .calibrate import Calibration
from .core import DEFAULT_TASK, answer_tokens, check_labels, per_label_input, sheet_input


class NPR:
    """one-pass multi-label classifier

        clf.scores(text, labels)          -> {label: P(yes)}            one forward pass
        clf.scores_batch(texts, labels)   -> [{label: P(yes)}, ...]     one pass per text, batched where possible
        clf.predict(text, labels)         -> [labels with P(yes) >= cut-off]   0.5, or the fitted calibration
        clf.calibrate(texts, gold, labels, fraction=0.2) -> report          fit a cut-off on labelled documents
        clf.per_label_scores(text, labels)-> {label: P(yes)}            the K-prompt baseline, for comparison
    """

    def __init__(self, backend, *, system=None, task=DEFAULT_TASK, calibration=None):
        self.backend, self.tokenizer = backend, backend.tokenizer
        self.system, self.task = system, task
        self.yes, self.no = answer_tokens(self.tokenizer)
        self.calibration = Calibration.load(calibration) if isinstance(calibration, (str, os.PathLike)) else calibration

    def scores_batch(self, texts, labels, *, task=None, descriptions=None):
        labels = check_labels(labels)
        items = [sheet_input(self.tokenizer, t, labels, task=task or self.task, descriptions=descriptions,
                             system=self.system) for t in texts]
        return [dict(zip(labels, sigmoid(lo).tolist())) for lo in self._readout(items)]

    def scores(self, text, labels, *, task=None, descriptions=None):
        return self.scores_batch([text], labels, task=task, descriptions=descriptions)[0]

    def decide(self, scores, threshold=None):
        """labels predicted from {label: P(yes)}: an explicit threshold, else the calibration, else 0.5"""
        if threshold is None and self.calibration is not None:
            return self.calibration.decide(scores)
        t = 0.5 if threshold is None else threshold
        return [l for l, p in scores.items() if p >= t]

    def predict(self, text, labels, *, threshold=None, **kw):
        return self.decide(self.scores(text, labels, **kw), threshold)

    def calibrate(self, texts, gold, labels, *, fraction=None, seed=0, task=None, descriptions=None, batch_size=8, **kw):
        """fit how scores become decisions, from labelled documents (gold = [[labels]] per text); see npr.calibrate.
        fraction=None: fit on all of them and return the Calibration. fraction=0.2: fit on 20% and return a report
        on the other 80% (F1 at 0.5 vs calibrated), so you can see whether it helps. Either way self.calibration
        is set, and predict() uses it."""
        from . import calibrate as cal_mod
        scores = []
        for i in range(0, len(texts), batch_size):
            scores += self.scores_batch(texts[i:i + batch_size], labels, task=task, descriptions=descriptions)
        if fraction is None:
            self.calibration = cal_mod.fit(scores, gold, labels, **kw)
            return self.calibration
        self.calibration, report = cal_mod.split_fit(scores, gold, labels, fraction=fraction, seed=seed, **kw)
        return report

    def per_label_scores(self, text, labels, *, task=None, descriptions=None):
        labels = check_labels(labels)
        items = [per_label_input(self.tokenizer, text, l, task=task or self.task, descriptions=descriptions,
                                 system=self.system) for l in labels]
        return {l: float(sigmoid(lo[0])) for l, lo in zip(labels, self._readout(items))}

    def _readout(self, items):
        before = self.backend.stats["bounded"]
        out = self.backend.readout(items, self.yes, self.no)
        if self.backend.stats["bounded"] > before:
            warnings.warn(f"{self.backend.stats['bounded'] - before} label(s) did not get both ' yes' and ' no' "
                          "log-probabilities from vLLM; their P(yes) is a bound (near 0 or 1), not exact. With "
                          "mode='prompt_logprobs', raise top_k; with mode='exact', check that the server supports "
                          "allowed_token_ids.")
        return out

    __call__ = scores


def load(model, tokenizer=None, *, backend=None, base_url=None, api_key=None, system=None, task=DEFAULT_TASK,
         calibration=None, **backend_kwargs):
    """an NPR classifier around any chat model

        load("Qwen/Qwen3-4B-Instruct-2507")                                   Hugging Face, local (default)
        load(model, tokenizer)                                                an already loaded HF model
        load("Qwen/Qwen3-4B-Instruct-2507", backend="vllm")                   vLLM, local GPU
        load("model.gguf", tokenizer="Qwen/Qwen3-4B-Instruct-2507")           llama.cpp (GGUF)
        load("Qwen/Qwen3-4B-Instruct-2507", base_url="http://host:8000/v1", api_key="...")   remote vLLM server
    calibration: a Calibration or the path of a saved one (JSON), used by predict()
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
    return NPR(b, system=system, task=task, calibration=calibration)


def npr_scores(model, tokenizer, text, labels, **kw):
    """{label: P(yes)} for one text with an already loaded Hugging Face model"""
    sys_, task = kw.pop("system", None), kw.pop("task", DEFAULT_TASK)
    return NPR(HFBackend(model, tokenizer), system=sys_, task=task).scores(text, labels, **kw)
