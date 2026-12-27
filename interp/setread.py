"""One-pass `set` readout (B-no and variants), backend-neutral, for the multi-label study.

    sheet(tok, text, labels, placeholder=" no")  -> ids, read     the prompt + one `label:` line per label
    Backend.logp_at(ids, read, want)              -> array          log P(want[t]) at each read position, one pass
    set_readout(backend, text, labels)            -> {label: P(yes)}
    jacobi(backend, text, labels)                 -> ({label: P(yes)}, passes)   fixed point = line-by-line greedy

Two backends with the same interface, so Mac (llama.cpp GGUF / transformers on MPS) and GPU (transformers on CUDA)
results are directly comparable:
    LlamaCppBackend(scorer)     wraps interp/llamacpp_scorer.LlamaCppScorer; decodes in n_batch chunks over one KV
                                sequence, so any number of labels works (FLOPs are still one pass)
    HFBackend(model_id)         transformers causal LM; `logits_to_keep` = the read positions, so the output head runs
                                only there
"""
import copy, math, os, re, time
import numpy as np
from jevify.engine.template import SYSTEM_PROMPT

TASK = "Which labels apply to the text?"
SYSTEM = os.environ.get("SET_SYSTEM", "jev")                 # jev: Jev's SYSTEM_PROMPT as system message; none: no system message
assert SYSTEM in ("jev", "none"), SYSTEM


def chat(tok, user):
    """the chat prompt (system message per SET_SYSTEM), thinking off where the template has the switch"""
    msgs = ([{"role": "system", "content": SYSTEM_PROMPT}] if SYSTEM == "jev" else []) + [{"role": "user", "content": user}]
    kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def enc(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def answer_tokens(tok, codes=(" yes", " no")):
    yes, no = enc(tok, codes[0]), enc(tok, codes[1])
    assert len(yes) == len(no) == 1, (yes, no)
    return yes[0], no[0]


def sheet(tok, text, labels, *, task=TASK, descriptions=None, placeholder=" no", answers=None, lines=True, note=False,
          codes=None, label_list=True):
    """chat prompt + the answer sheet. Line i is `label_i:` followed by answers[i] (token id), or by the placeholder
    token for every line (placeholder=None: blank lines, nothing after the colon). read[i] = position of line i's ':'.
    Generic wording: no task-specific nouns, labels as a bullet list (with descriptions when given).
    lines=False: the prompt only, for free generation. note=True: the instructions also say that the pre-filled
    placeholder is not an answer (the placeholder test, interp/set_note.py). codes=(" A", " B"): the instructions
    define these answer codes in place of yes / no (the answer-code test, interp/set_note.py). label_list=False: the
    prompt does not list the labels; they appear only on the sheet (the no-list test, interp/set_note.py)."""
    opts = [f"- {l} — {descriptions[l]}" if descriptions and descriptions.get(l) else f"- {l}" for l in labels]
    if not label_list:
        assert codes is None and not note and lines
        user = (f"Text:\n{text}\n\nTask: {task}\n\n"
                "Answer for each label on its own line whether it applies, as `label: yes` or `label: no`.")
    else:
        user = (f"Text:\n{text}\n\nTask: {task}\nLabels:\n" + "\n".join(opts) +
            "\n\nFor each label, answer whether it applies. " +
            ("Answer every label on its own line, in this order, as `label: yes` or `label: no`." if codes is None else
             f"Answer every label on its own line, in this order, as `label: {codes[0].strip()}` if it applies "
             f"or `label: {codes[1].strip()}` if it does not.") +
            (f" The answer lines are pre-filled with `{placeholder.strip()}` as a placeholder; "
             f"a pre-filled `{placeholder.strip()}` is not an answer." if note else ""))
    ids = enc(tok, chat(tok, user))
    fill = None if placeholder is None else enc(tok, placeholder)
    if fill is not None:
        assert len(fill) == 1, f"placeholder {placeholder!r} is {len(fill)} tokens"
    read = []
    for i, lab in enumerate(labels if lines else []):
        ids += enc(tok, ("" if i == 0 else "\n") + f"{lab}:")
        read.append(len(ids) - 1)
        if answers is not None:
            ids.append(answers[i])
        elif fill is not None:
            ids.append(fill[0])
    return ids, read


def set_readout(backend, text, labels, **kw):
    """{label: P(yes)}, P(yes) = renormalised over {" yes", " no"} (or the two `codes`), from ONE pass"""
    yes, no = answer_tokens(backend.tok, kw.get("codes") or (" yes", " no"))
    ids, read = sheet(backend.tok, text, labels, **kw)
    lp = backend.logp_at(ids, read, [yes, no])
    return {l: 1 / (1 + math.exp(n - y)) for l, (y, n) in zip(labels, lp)}


def jacobi(backend, text, labels, *, max_passes=None, **kw):
    """re-read with the model's own yes/no filled in until nothing changes; returns (P(yes), passes)"""
    yes, no = answer_tokens(backend.tok)
    answers, n = [no] * len(labels), 0
    while True:
        p = set_readout(backend, text, labels, answers=answers, **kw); n += 1
        new = [yes if p[l] >= 0.5 else no for l in labels]
        if new == answers or n >= (max_passes or len(labels) + 1):
            return p, n
        answers = new


def _gather(logits, want):
    """log-softmax over the vocabulary at one position, gathered at `want`"""
    x = logits.astype(np.float64)
    m = x.max()
    return x[want] - (m + math.log(np.exp(x - m).sum()))


class LlamaCppBackend:
    def __init__(self, scorer):
        self.scorer, self.llm, self.tok = scorer, scorer.llm, scorer.tokenizer
        self.stats = {"passes": 0, "tokens": 0}

    def logp_at(self, ids, read, want):
        llm, nb = self.llm, self.llm.n_batch
        assert len(ids) <= llm.n_ctx(), f"{len(ids)} tokens > n_ctx {llm.n_ctx()}"
        llm.reset(); llm._ctx.kv_cache_seq_rm(-1, 0, -1)
        out = {}
        for s in range(0, len(ids), nb):                     # one KV sequence, decoded in n_batch chunks
            rs = [j for j in read if s <= j < s + nb]
            llm._batch.set_batch(batch=ids[s:s + nb], n_past=s, logits_all=False)
            for j in rs:
                llm._batch.batch.logits[j - s] = True
            llm._ctx.decode(llm._batch)
            for j in rs:                                     # read before the next chunk overwrites the buffer
                x = np.ctypeslib.as_array(llm._ctx.get_logits_ith(j - s), shape=(self.scorer.n_vocab,))
                out[j] = _gather(x, want)
        llm.n_tokens = len(ids)
        self.stats["passes"] += 1; self.stats["tokens"] += len(ids)
        return [out[j] for j in read]

    def _eval(self, ids):
        """decode `ids` on top of the current state, n_batch tokens at a time; logits of the last token only"""
        self.llm.eval(ids)

    def shared_prefix(self, seqs, want, rows=None):
        """like HFBackend.shared_prefix: the common prefix runs once, its state (KV + recurrent state of the linear
        layers) is snapshotted, and each remainder runs on a restored copy; log P(want) after each sequence"""
        n = 0
        while n < min(map(len, seqs)) - 1 and all(s[n] == seqs[0][n] for s in seqs):
            n += 1
        sc, res = self.scorer, []
        self.llm.reset(); self.llm._ctx.kv_cache_seq_rm(-1, 0, -1)
        self._eval(seqs[0][:n]); snap = sc._snapshot()
        for s in seqs:
            sc._restore(snap); self._eval(s[n:])
            res.append(sc._logp_now()[want])
        self.stats["passes"] += len(seqs); self.stats["tokens"] += n + sum(len(s) - n for s in seqs)
        return res

    def generate(self, ids, max_new_tokens):
        """greedy decoding until an end token"""
        tok, stop = self.tok, {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        self.llm.reset(); self.llm._ctx.kv_cache_seq_rm(-1, 0, -1)
        self._eval(ids); new = []
        while len(new) < max_new_tokens:
            t = int(np.argmax(self.scorer._logp_now()))
            if t in stop:
                break
            new.append(t); self._eval([t])
        self.stats["passes"] += 1; self.stats["tokens"] += len(ids) + len(new)
        return tok.decode(new, skip_special_tokens=True), len(new)


def per_label(tok, text, label, *, task=TASK, descriptions=None):
    """one separate yes/no question about one label (the usual per-label baseline); read at the end.
    With descriptions, the label's description follows its name in the question."""
    d = f" ({descriptions[label]})" if descriptions and descriptions.get(label) else ""
    user = f"Text:\n{text}\n\nQuestion: {task} Does the label “{label}”{d} apply to the text? Answer yes or no."
    return enc(tok, chat(tok, user) + "Answer:")


def parse_lines(out, labels):
    """`label: yes|no` lines from generated text -> {label: 1.0/0.0}; labels the model skipped are missing"""
    low = {l.lower(): l for l in labels}
    got = {}
    for line in out.splitlines():
        m = re.match(r"\s*[-*]?\s*(.+?)\s*:\s*\**\s*(yes|no)\b", line, re.I)
        if m and m.group(1).strip().lower() in low:
            got.setdefault(low[m.group(1).strip().lower()], 1.0 if m.group(2).lower() == "yes" else 0.0)
    return got


class HFBackend:
    def __init__(self, model_id, *, device=None, dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(self.device).eval()
        self.stats = {"passes": 0, "tokens": 0}

    def logp_at(self, ids, read, want):
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor([ids], device=self.device)
            keep = torch.tensor(read, device=self.device)
            logits = self.model(input_ids=x, logits_to_keep=keep).logits[0].float()
            lp = logits.log_softmax(-1)[:, want].cpu().double().numpy()
        self.stats["passes"] += 1; self.stats["tokens"] += len(ids)
        return list(lp)

    def shared_prefix(self, seqs, want, rows=8):
        """sequences sharing a prefix: the prefix runs once (KV kept), the remainders run as padded batches on top of
        it. log P(want) after each sequence's last token. Exact = separate passes with prefix caching; also the
        isolated-lines ablation (each line sees the prompt but no other line)."""
        torch = self.torch
        n = 0
        while n < min(map(len, seqs)) - 1 and all(s[n] == seqs[0][n] for s in seqs):
            n += 1
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        res = []
        with torch.no_grad():
            base = self.model(input_ids=torch.tensor([seqs[0][:n]], device=self.device), use_cache=True, logits_to_keep=1).past_key_values
            for c in range(0, len(seqs), rows):
                rest = [s[n:] for s in seqs[c:c + rows]]
                R, L = len(rest), max(map(len, rest))
                x = torch.full((R, L), pad, device=self.device)
                att = torch.zeros((R, n + L), dtype=torch.long, device=self.device); att[:, :n] = 1
                for i, s in enumerate(rest):
                    x[i, :len(s)] = torch.tensor(s, device=self.device); att[i, n:n + len(s)] = 1
                cache = copy.deepcopy(base); cache.batch_repeat_interleave(R)
                pos = torch.arange(n, n + L, device=self.device).expand(R, L)
                logits = self.model(input_ids=x, attention_mask=att, position_ids=pos, past_key_values=cache).logits
                last = torch.tensor([len(s) - 1 for s in rest], device=self.device)
                res += list(logits[torch.arange(R, device=self.device), last].float().log_softmax(-1)[:, want].cpu().double().numpy())
        self.stats["passes"] += len(seqs); self.stats["tokens"] += n + sum(len(s) - n for s in seqs)
        return res

    def generate(self, ids, max_new_tokens):
        torch = self.torch
        with torch.no_grad():
            out = self.model.generate(input_ids=torch.tensor([ids], device=self.device), attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device=self.device),
                                      max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
        new = out[0, len(ids):].tolist()
        self.stats["passes"] += 1; self.stats["tokens"] += len(ids) + len(new)
        return self.tok.decode(new, skip_special_tokens=True), len(new)
