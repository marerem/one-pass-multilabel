"""Where the model runs. Every backend has the same method:

    readout(items, yes, no) -> [log-odds per position]    items = [(token ids, positions)], one forward pass per item
                                                           log-odds = log p(yes) - log p(no) at each position

    HFBackend        Hugging Face transformers, local (CUDA / Apple MPS / CPU); batches several inputs per pass
    LlamaCppBackend  llama.cpp, local GGUF files (laptops, quantised models)
    VLLMBackend      vLLM, local GPU (checked with vLLM 0.36, CPU build)
    RemoteBackend    an OpenAI-compatible vLLM server you host or rent, with base_url + api_key (checked with vllm serve)

HF and llama.cpp read the full next-token distribution, so their scores are exact. vLLM (local or remote) is exact in its
default mode="exact" (prefix cache + allowed_token_ids, as jevify; servers: --logprobs-mode processed_logprobs). In mode="prompt_logprobs" it returns only the
top_k log-probabilities at each input position: the pre-filled " no" is always among them; if " yes" is not, its
log-probability is below the smallest returned one, and we use that bound (an upper bound on P(yes), then tiny).
`stats["bounded"]` counts these positions.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class HFBackend:
    name = "hf"

    def __init__(self, model, tokenizer=None, *, device=None, dtype="bfloat16", batch_size=8, max_logits_gb=2.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        if isinstance(model, str):
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(model)
            dt = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            model = AutoModelForCausalLM.from_pretrained(model, dtype=dt).to(device or _device())
        elif tokenizer is None:
            raise ValueError("pass the tokenizer together with a loaded model")
        elif isinstance(tokenizer, str):
            tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        self.model, self.tokenizer = model.eval(), tokenizer
        self.batch_size, self.max_logits = batch_size, max_logits_gb * 1e9
        self.vocab = model.get_output_embeddings().weight.shape[0]
        self.stats = {"passes": 0, "tokens": 0, "bounded": 0}

    def readout(self, items, yes, no):
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))   # similar lengths share a batch
        out, i = [None] * len(items), 0
        while i < len(order):
            rows = [order[i]]
            while (i + len(rows) < len(order) and len(rows) < self.batch_size and
                   self._bytes(rows + [order[i + len(rows)]], items) <= self.max_logits):
                rows.append(order[i + len(rows)])
            for r, lo in zip(rows, self._batch([items[r] for r in rows], yes, no)):
                out[r] = lo
            i += len(rows)
        return out

    def _bytes(self, rows, items):
        keep = set().union(*(items[r][1] for r in rows))
        return len(rows) * len(keep) * self.vocab * 2

    def _batch(self, batch, yes, no):
        torch, dev = self.torch, next(self.model.parameters()).device
        keep = sorted(set().union(*(pos for _, pos in batch)))
        col = {p: j for j, p in enumerate(keep)}
        with torch.no_grad():
            if len(batch) == 1:                      # single input: no padding, no mask
                x, mask = torch.tensor([batch[0][0]], device=dev), None
            else:                                    # right padding keeps every stored position valid
                pad = self.tokenizer.pad_token_id
                pad = pad if pad is not None else (self.tokenizer.eos_token_id or 0)
                L = max(len(ids) for ids, _ in batch)
                x = torch.full((len(batch), L), pad, device=dev)
                mask = torch.zeros((len(batch), L), dtype=torch.long, device=dev)
                for r, (ids, _) in enumerate(batch):
                    x[r, :len(ids)] = torch.tensor(ids, device=dev)
                    mask[r, :len(ids)] = 1
            k = torch.tensor(keep, device=dev)
            try:                                     # the output layer runs only at the stored positions
                logits = self.model(input_ids=x, attention_mask=mask, logits_to_keep=k).logits
            except TypeError:                        # models without logits_to_keep
                logits = self.model(input_ids=x, attention_mask=mask).logits[:, k]
            lo = (logits[..., yes].float() - logits[..., no].float()).cpu().double().numpy()
        self.stats["passes"] += 1; self.stats["tokens"] += int(x.numel())
        return [lo[r, [col[p] for p in pos]] for r, (_, pos) in enumerate(batch)]


class LlamaCppBackend:
    """a GGUF model through llama-cpp-python; the Hugging Face tokenizer (`tokenizer`, a model id) builds the prompt"""
    name = "llamacpp"

    def __init__(self, gguf_path, tokenizer, *, n_ctx=8192, n_gpu_layers=-1, n_batch=2048, n_threads=None):
        from llama_cpp import Llama
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer) if isinstance(tokenizer, str) else tokenizer
        self.llm = Llama(model_path=str(gguf_path), n_gpu_layers=n_gpu_layers, n_ctx=n_ctx, n_batch=n_batch,
                         n_ubatch=n_batch, flash_attn=True, n_threads=n_threads, logits_all=False, verbose=False)
        self.n_vocab = self.llm.n_vocab()
        self.stats = {"passes": 0, "tokens": 0, "bounded": 0}

    def readout(self, items, yes, no):
        return [self._one(ids, pos, yes, no) for ids, pos in items]

    def _one(self, ids, pos, yes, no):
        llm, nb = self.llm, self.llm.n_batch
        if len(ids) > llm.n_ctx():
            raise ValueError(f"input has {len(ids)} tokens, more than n_ctx={llm.n_ctx()}")
        llm.reset(); llm._ctx.kv_cache_seq_rm(-1, 0, -1)
        out = {}
        for s in range(0, len(ids), nb):             # one KV sequence, decoded in n_batch chunks
            rs = [j for j in pos if s <= j < s + nb]
            llm._batch.set_batch(batch=ids[s:s + nb], n_past=s, logits_all=False)
            for j in rs:
                llm._batch.batch.logits[j - s] = True
            llm._ctx.decode(llm._batch)
            for j in rs:                             # read before the next chunk overwrites the buffer
                x = np.ctypeslib.as_array(llm._ctx.get_logits_ith(j - s), shape=(self.n_vocab,))
                out[j] = float(x[yes]) - float(x[no])
        llm.n_tokens = len(ids)
        self.stats["passes"] += 1; self.stats["tokens"] += len(ids)
        return np.array([out[j] for j in pos])


def logodds_from_top(entry, yes, no):
    """log p(yes) - log p(no) from one position's top-k log-probabilities ({token id: logprob or object with
    .logprob}, keys may be strings); returns (log-odds, bounded). " yes" missing -> bounded by the smallest value."""
    lp = {}
    for k, v in (entry or {}).items():
        v = v.logprob if hasattr(v, "logprob") else v["logprob"] if isinstance(v, dict) else v
        lp[int(k)] = float(v)
    if no not in lp:
        raise ValueError("the pre-filled ' no' is missing from the returned log-probabilities; check the token ids")
    if yes in lp:
        return lp[yes] - lp[no], False
    return min(lp.values()) - lp[no], True


# neutral sampling for the read: a server fills unset fields from the model's generation_config (e.g. top_p 0.8,
# top_k 20), which would cut " yes" or " no" out of processed log-probs. -1 disables top_k in old and new vLLM.
NEUTRAL = dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0,
               frequency_penalty=0.0)


def _exact_prompts(items):
    """for the exact mode: every label's prompt, cut right after its colon -> [(item index, token ids)]"""
    return [(i, ids[:p + 1]) for i, (ids, pos) in enumerate(items) for p in pos]


def _logodds_pair(lp, yes, no):
    """log p(yes) - log p(no) from the returned {token id: logprob}; (value, bounded).
    With processed log-probs (after the allowed_token_ids mask) both are always there. With raw log-probs (vLLM's
    default) they are the top-k of the full distribution: a missing answer is below the smallest returned value."""
    if yes in lp and no in lp:
        return lp[yes] - lp[no], False
    if no in lp:                                     # yes below the top-k: an upper bound (P(yes) tiny)
        return min(lp.values()) - lp[no], True
    if yes in lp:                                    # no below the top-k: a lower bound (P(yes) near 1)
        return lp[yes] - min(lp.values()), True
    raise ValueError("neither ' yes' nor ' no' was returned; the engine ignored allowed_token_ids")


class VLLMBackend:
    """vLLM on a local GPU (checked with vLLM 0.36's CPU build; not yet on an NVIDIA GPU).

    mode="exact" (default, as jevify's vLLM path): first each full input runs once, so vLLM's prefix cache holds it;
    then every label's prompt, cut right after its colon, runs with allowed_token_ids=[" yes", " no"]. These prompts
    share the cached prefix (each re-reads at most one cache block), and P(yes) is exact.
    block_size: vLLM's KV-cache block (default: 32 on CPU, vLLM's own on GPU; block_size=16 lowers the exact mode's cost
    where the attention backend supports it). Verified with vLLM 0.36 (CPU build, Apple M4 Pro): exact mode matches
    Hugging Face float32 (mean |log-odds difference| .047 in float16), no bounded positions.
    mode="prompt_logprobs": one request per input with prompt_logprobs=top_k at every position; cheaper in requests,
    but " yes" is exact only when it is among the top_k (otherwise a tiny upper bound, counted in stats["bounded"]).
    """
    name = "vllm"

    def __init__(self, model, tokenizer=None, *, mode="exact", top_k=20, dtype="bfloat16", enable_prefix_caching=True,
                 gpu_memory_utilization=0.6, max_model_len=8192, docs_per_call=8, block_size=None, **llm_kwargs):
        from vllm import LLM
        from transformers import AutoTokenizer
        if mode not in ("exact", "prompt_logprobs"):
            raise ValueError("mode is 'exact' or 'prompt_logprobs'")
        kw = dict(model=model, tokenizer=tokenizer or model, dtype=dtype, enable_prefix_caching=enable_prefix_caching,
                  gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                  max_logprobs=max(top_k, 2), **llm_kwargs)
        if block_size is None and mode == "exact":
            import torch                                 # each label re-reads at most one cache block: keep blocks small.
            block_size = None if torch.cuda.is_available() else 32      # CPU kernels need multiples of 32
        if block_size:
            kw["block_size"] = block_size
        try:
            self.llm = LLM(logprobs_mode="processed_logprobs", **kw)
        except TypeError:                            # older vLLM without logprobs_mode: raw log-probs, same difference
            self.llm = LLM(**kw)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer or model)
        self.mode, self.top_k, self.docs_per_call = mode, top_k, docs_per_call
        self.stats = {"passes": 0, "tokens": 0, "bounded": 0, "requests": 0}

    def readout(self, items, yes, no):
        out = []
        for c in range(0, len(items), self.docs_per_call):
            chunk = items[c:c + self.docs_per_call]
            out += self._exact(chunk, yes, no) if self.mode == "exact" else self._prompt_logprobs(chunk, yes, no)
        return out

    def _exact(self, items, yes, no):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in items],          # warm the prefix cache
                          SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
        reqs = _exact_prompts(items)
        params = SamplingParams(max_tokens=1, logprobs=self.top_k, allowed_token_ids=[yes, no], **NEUTRAL)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids in reqs], params, use_tqdm=False)
        vals = [[] for _ in items]
        for (i, _), o in zip(reqs, outs):
            lps = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            v, b = _logodds_pair({int(k): float(getattr(x, "logprob", x)) for k, x in lps.items()}, yes, no)
            vals[i].append(v); self.stats["bounded"] += b
        self.stats["requests"] += len(items) + len(reqs)
        for ids, _ in items:
            self.stats["passes"] += 1; self.stats["tokens"] += len(ids)
        return [np.array(v) for v in vals]

    def _prompt_logprobs(self, items, yes, no):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=self.top_k)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in items], params, use_tqdm=False)
        res = []
        for (ids, pos), o in zip(items, outs):
            vals = []
            for p in pos:                            # prompt_logprobs[t] = distribution of token t given tokens < t
                v, b = logodds_from_top(o.prompt_logprobs[p + 1], yes, no)
                vals.append(v); self.stats["bounded"] += b
            res.append(np.array(vals))
            self.stats["passes"] += 1; self.stats["tokens"] += len(ids); self.stats["requests"] += 1
        return res


class RemoteBackend:
    """an OpenAI-compatible vLLM server (`vllm serve <model> --logprobs-mode processed_logprobs`), self-hosted or rented. The prompt is
    built here with the model's tokenizer and sent as token ids to /completions. Not OpenAI / Anthropic / Gemini: they
    accept neither token-id prompts with allowed_token_ids nor prompt_logprobs.

    mode="exact" (default): per document, one request with the full input (it fills the server's prefix cache), then
    one batched request with every label's prompt cut after its colon, allowed_token_ids=[" yes", " no"] and
    logprobs=top_k (vLLM extensions). Exact when the server runs with --logprobs-mode processed_logprobs (both answers
    always returned); with vLLM's default raw log-probs, exact whenever both answers are in the top_k, else a bound
    (counted in stats["bounded"]). Cost close to one pass.
    mode="prompt_logprobs": one request per document with prompt_logprobs=top_k (start the server with
    --max-logprobs >= top_k); " yes" outside the top_k gives a tiny upper bound."""
    name = "remote"

    def __init__(self, base_url, model, *, api_key=None, tokenizer=None, mode="exact", top_k=20, timeout=600, workers=8):
        from transformers import AutoTokenizer
        if mode not in ("exact", "prompt_logprobs"):
            raise ValueError("mode is 'exact' or 'prompt_logprobs'")
        self.url = base_url.rstrip("/") + "/completions"
        self.model, self.api_key, self.mode, self.top_k = model, api_key, mode, top_k
        self.timeout, self.workers = timeout, workers
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer or model) if not hasattr(tokenizer, "encode") else tokenizer
        self.stats = {"passes": 0, "tokens": 0, "bounded": 0, "requests": 0}

    def _post(self, payload):
        body = json.dumps({"model": self.model, "max_tokens": 1, **payload}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        self.stats["requests"] += 1
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"server returned {e.code}: {e.read()[:500]!r}") from None

    def _one(self, item, yes, no):
        ids, pos = item
        if self.mode == "prompt_logprobs":
            r = self._post({"prompt": ids, "temperature": 0, "prompt_logprobs": self.top_k})
            plp = r["choices"][0].get("prompt_logprobs")
            if plp is None:
                raise RuntimeError("the server returned no prompt_logprobs: NPR needs a vLLM server (OpenAI-compatible "
                                   "/completions with prompt_logprobs), started with --max-logprobs >= top_k")
            return [logodds_from_top(plp[p + 1], yes, no) for p in pos]
        self._post({"prompt": ids, "temperature": 0})                                   # fills the prefix cache
        r = self._post({"prompt": [ids[:p + 1] for p in pos], **NEUTRAL, "logprobs": self.top_k,
                        "allowed_token_ids": [yes, no], "return_tokens_as_token_ids": True})
        out = []
        for ch in sorted(r["choices"], key=lambda c: c.get("index", 0)):
            top = ((ch.get("logprobs") or {}).get("top_logprobs") or [None])[0]
            if top is None:
                raise RuntimeError("the server returned no logprobs: NPR's exact mode needs a vLLM server "
                                   "(allowed_token_ids, return_tokens_as_token_ids); or use mode='prompt_logprobs'")
            lp = {int(str(k).rsplit(":", 1)[-1]): float(v) for k, v in top.items() if str(k).rsplit(":", 1)[-1].isdigit()}
            out.append(_logodds_pair(lp, yes, no))
        if len(out) != len(pos):
            raise RuntimeError(f"expected {len(pos)} answers from the server, got {len(out)}")
        return out

    def readout(self, items, yes, no):
        with ThreadPoolExecutor(self.workers) as ex:
            resps = list(ex.map(lambda it: self._one(it, yes, no), items))
        res = []
        for (ids, _), r in zip(items, resps):
            res.append(np.array([v for v, _ in r])); self.stats["bounded"] += sum(b for _, b in r)
            self.stats["passes"] += 1; self.stats["tokens"] += len(ids)
        return res


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x))))


__all__ = ["HFBackend", "LlamaCppBackend", "VLLMBackend", "RemoteBackend", "logodds_from_top", "sigmoid"]
