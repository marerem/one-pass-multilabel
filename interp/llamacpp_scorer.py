"""Jevify HFScorer whose forward pass is llama.cpp (from local_jevbench_qwen36.ipynb, section 0)."""
import ctypes, math, time
import numpy as np
import llama_cpp
from llama_cpp import Llama
from transformers import AutoTokenizer
from jevify.engine.readout import HFScorer, Tokenized

N_CTX = 6144


class LlamaCppScorer(HFScorer):
    """HFScorer's tokeniser / identifier logic on top of a llama.cpp forward pass."""

    def __init__(self, gguf_path: str, model_id: str, n_ctx: int = N_CTX) -> None:
        # HFScorer.__init__ is skipped on purpose: it would load the bf16 torch model
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.max_prefix_tokens = n_ctx - 64
        self._identifiers, self._identifiers_by_context = None, {}
        self._bos = self.tokenizer.bos_token_id
        self.device = "llama.cpp"
        self.stats = {"items": 0, "forward_s": 0.0, "prompt_tokens": 0}
        self.llm = Llama(model_path=gguf_path, n_gpu_layers=-1,   # everything on the Metal GPU
                         n_ctx=n_ctx, n_batch=2048, n_ubatch=2048, flash_attn=True, n_threads=8, logits_all=False, verbose=False)
        self.n_vocab = self.llm.n_vocab()

    # -- reading logits ----------------------------------------------------------
    def _logp_now(self) -> np.ndarray:
        """log-softmax over the full vocabulary for the last token of the last decode.
        (llama-cpp-python >= 0.3 no longer fills `llm.scores` unless logits_all=True, so read the C buffer directly.)"""
        ptr = self.llm._ctx.get_logits_ith(-1)
        logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).astype(np.float64)
        m = logits.max()
        return logits - (m + math.log(np.exp(logits - m).sum()))

    def _last_logp(self, ids: list[int]) -> np.ndarray:
        """log P(token | ids) for every token in the vocabulary, at the position after `ids`."""
        t0 = time.perf_counter()
        self.llm.reset(); self.llm.eval(ids)
        self.stats["forward_s"] += time.perf_counter() - t0; self.stats["prompt_tokens"] += len(ids)
        return self._logp_now()

    # -- KV state snapshot (label mode): the low-level call, not Llama.save_state, which copies a 3.7 GB logits array
    def _snapshot(self):
        ctx = self.llm._ctx.ctx
        size = llama_cpp.llama_state_get_size(ctx)
        buf = (ctypes.c_uint8 * int(size))()
        n = int(llama_cpp.llama_state_get_data(ctx, buf, size))
        return buf, n, self.llm.n_tokens

    def _restore(self, snap) -> None:
        buf, n, n_tokens = snap
        assert int(llama_cpp.llama_state_set_data(self.llm._ctx.ctx, buf, n)) == n
        self.llm.n_tokens = n_tokens

    # -- scoring -----------------------------------------------------------------
    def _score(self, t: Tokenized) -> list[float]:
        lp0 = self._last_logp(t.prefix_ids)                  # one pass over the prompt
        if t.single_token:                                   # index mode: yes/no, digits, identifiers -> one gather
            return [float(lp0[c[0]]) for c in t.cand_ids]
        # label mode: option names are several tokens. Teacher-force each candidate from the saved prompt state,
        # summing log P(token_j | prompt, token_<j); the prompt itself is never recomputed.
        snap = self._snapshot()
        scores = []
        for c in t.cand_ids:
            total = float(lp0[c[0]])
            if len(c) > 1:
                self._restore(snap)
                for j in range(1, len(c)):
                    self.llm.eval([c[j - 1]])
                    total += float(self._logp_now()[c[j]])
            scores.append(total)
        return scores

    def score_many(self, items, *, naive: bool = False) -> list[list[float]]:
        out = [self._score(self.tokenize(p, c)) for p, c in items]
        self.stats["items"] += len(items)
        return out
