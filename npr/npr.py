"""NPR (Negative-Prefilled Readout): zero-shot multi-label classification in one forward pass.

The prompt (text, task, label list, instruction) is followed by one answer line per label, `label: no`, pre-filled by us.
While building the input we store the position of every colon; one forward pass then gives, at each stored colon, the
model's next-token prediction, read as

    P(label | text) = sigmoid( log p(" yes") - log p(" no") )

Works with any Hugging Face causal LM that has a chat template. Raw probabilities, no calibration.

    import npr
    clf = npr.load("Qwen/Qwen3-4B-Instruct-2507")
    clf.scores("The central bank raised interest rates again.", ["economy", "sports", "politics"])
"""
from __future__ import annotations

import warnings

import torch

DEFAULT_TASK = "Which labels apply to the text?"


def build_input(tokenizer, text, labels, *, task=DEFAULT_TASK, descriptions=None, system=None):
    """token ids of the prompt + answer sheet, and the position of every label's colon (one per label)"""
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique")
    opts = [f"- {l} — {descriptions[l]}" if descriptions and descriptions.get(l) else f"- {l}" for l in labels]
    user = (f"Text:\n{text}\n\nTask: {task}\nLabels:\n" + "\n".join(opts) +
            "\n\nFor each label, answer whether it applies. "
            "Answer every label on its own line, in this order, as `label: yes` or `label: no`.")
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    kw = {"enable_thinking": False} if "enable_thinking" in (tokenizer.chat_template or "") else {}
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
    yes, no = answer_tokens(tokenizer)
    ids, colons = enc(prompt), []
    for i, label in enumerate(labels):
        ids += enc(("\n" if i else "") + f"{label}:")
        colons.append(len(ids) - 1)                  # the colon: its next-token prediction is this label's answer
        ids.append(no)                               # pre-filled " no": context for the lines below, never read itself
    return ids, colons


def answer_tokens(tokenizer):
    """token ids of " yes" and " no" (the answers after `label:`)"""
    yes = tokenizer(" yes", add_special_tokens=False)["input_ids"]
    no = tokenizer(" no", add_special_tokens=False)["input_ids"]
    if len(yes) != 1 or len(no) != 1:
        warnings.warn(f"' yes' / ' no' are not single tokens for this tokenizer ({yes}, {no}); using the first token of each")
    if yes[0] == no[0]:
        raise ValueError("' yes' and ' no' start with the same token; NPR needs two distinct answer tokens")
    return yes[0], no[0]


@torch.no_grad()
def npr_scores(model, tokenizer, text, labels, *, task=DEFAULT_TASK, descriptions=None, system=None):
    """{label: P(yes)} for one text, from one forward pass of an already loaded model"""
    labels = list(labels)
    ids, colons = build_input(tokenizer, text, labels, task=task, descriptions=descriptions, system=system)
    limit = getattr(model.config, "max_position_embeddings", None)
    if limit and len(ids) > limit:
        warnings.warn(f"input has {len(ids)} tokens, more than the model's {limit}; shorten the text or the label set")
    yes, no = answer_tokens(tokenizer)
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    keep = torch.tensor(colons, device=device)
    try:                                             # run the output layer only at the K colons
        logits = model(input_ids=x, logits_to_keep=keep).logits[0]
    except TypeError:                                # older models without logits_to_keep
        logits = model(input_ids=x).logits[0, keep]
    logits = logits.float()
    p = torch.sigmoid(logits[:, yes] - logits[:, no])   # = sigmoid(log p(yes) - log p(no)); the softmax cancels
    return dict(zip(labels, p.tolist()))


class NPR:
    """one-pass multi-label classifier around any Hugging Face chat model

        clf = NPR("meta-llama/Llama-3.2-3B-Instruct")
        clf.scores(text, labels)              -> {label: P(yes)}   (rank labels or documents with these)
        clf.predict(text, labels)             -> [labels with P(yes) >= threshold]
    """

    def __init__(self, model, tokenizer=None, *, device=None, dtype=torch.bfloat16, system=None, task=DEFAULT_TASK):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if isinstance(model, str):
            device = device or ("cuda" if torch.cuda.is_available() else
                                "mps" if torch.backends.mps.is_available() else "cpu")
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(model)
            model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(device)
        if tokenizer is None:
            raise ValueError("pass the tokenizer together with a loaded model")
        self.model, self.tokenizer = model.eval(), tokenizer
        self.system, self.task = system, task

    def scores(self, text, labels, *, task=None, descriptions=None):
        return npr_scores(self.model, self.tokenizer, text, labels, task=task or self.task,
                          descriptions=descriptions, system=self.system)

    def predict(self, text, labels, *, threshold=0.5, **kw):
        return [l for l, p in self.scores(text, labels, **kw).items() if p >= threshold]

    __call__ = scores


def load(model, tokenizer=None, **kw):
    """load any Hugging Face chat model (id or loaded model + tokenizer) as an NPR classifier"""
    return NPR(model, tokenizer, **kw)
