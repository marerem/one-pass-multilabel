"""Building the NPR input: the prompt, the answer sheet (`label: no` per label) and the positions we read.

    ids, colons = sheet_input(tokenizer, text, labels)        # one input, one colon position per label
    P(label | text) = sigmoid( log p(" yes") - log p(" no") )  at each colon, from one forward pass

The per-label baseline (one yes/no question per label, read at the end) is here too, for comparisons.
"""
from __future__ import annotations

import warnings

DEFAULT_TASK = "Which labels apply to the text?"


def check_labels(labels):
    labels = list(labels)
    if not labels:
        raise ValueError("labels is empty")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique")
    for l in labels:
        if not isinstance(l, str) or not l.strip() or "\n" in l:
            raise ValueError(f"bad label {l!r}: labels must be non-empty strings without line breaks")
    return labels


def _enc(tokenizer, s):
    return tokenizer(s, add_special_tokens=False)["input_ids"]


def chat_prompt(tokenizer, user, system=None):
    """the model's chat template around one user message (thinking switched off where the template has the switch)"""
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("NPR needs a chat (instruction-tuned) model: this tokenizer has no chat template")
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    kw = {"enable_thinking": False} if "enable_thinking" in tokenizer.chat_template else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def answer_tokens(tokenizer):
    """token ids of " yes" and " no", the answers that follow `label:`"""
    yes, no = _enc(tokenizer, " yes"), _enc(tokenizer, " no")
    if len(yes) != 1 or len(no) != 1:
        warnings.warn(f"' yes' / ' no' are not single tokens for this tokenizer ({yes}, {no}); using the first token of each")
    if yes[0] == no[0]:
        raise ValueError("' yes' and ' no' start with the same token; NPR needs two distinct answer tokens")
    return yes[0], no[0]


def sheet_input(tokenizer, text, labels, *, task=DEFAULT_TASK, descriptions=None, system=None):
    """token ids of prompt + answer sheet, and the position of every label's colon (one per label, in order).
    The prompt lists the labels (needed: without the list, accuracy drops); each answer line repeats the label name,
    then `: no`. The pre-filled " no" is never read for its own line, only as context for the lines below it."""
    labels = check_labels(labels)
    opts = [f"- {l} — {descriptions[l]}" if descriptions and descriptions.get(l) else f"- {l}" for l in labels]
    user = (f"Text:\n{text}\n\nTask: {task}\nLabels:\n" + "\n".join(opts) +
            "\n\nFor each label, answer whether it applies. "
            "Answer every label on its own line, in this order, as `label: yes` or `label: no`.")
    _, no = answer_tokens(tokenizer)
    ids, colons = _enc(tokenizer, chat_prompt(tokenizer, user, system)), []
    for i, label in enumerate(labels):
        ids += _enc(tokenizer, ("\n" if i else "") + f"{label}:")
        colons.append(len(ids) - 1)                  # next-token prediction here = this label's answer
        ids.append(no)                               # pre-filled " no"
    return ids, colons


def per_label_input(tokenizer, text, label, *, task=DEFAULT_TASK, descriptions=None, system=None):
    """the usual baseline: one yes/no question about one label (never shows the label list), read at the end"""
    d = f" ({descriptions[label]})" if descriptions and descriptions.get(label) else ""
    user = f"Text:\n{text}\n\nQuestion: {task} Does the label “{label}”{d} apply to the text? Answer yes or no."
    ids = _enc(tokenizer, chat_prompt(tokenizer, user, system) + "Answer:")
    return ids, [len(ids) - 1]
