<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo_dark.svg">
    <img src="docs/logo_light.svg" alt="NPR: Negative-Prefilled Readout" width="520">
  </picture>
</p>

# One-pass multi-label classification with a pre-filled answer sheet

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25722032.svg)](https://doi.org/10.5281/zenodo.25722032)

Code, model outputs and LaTeX source for the paper
**"Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet"** (preprint on Zenodo: [doi.org/10.5281/zenodo.25722032](https://doi.org/10.5281/zenodo.25722032)).

Zero-shot multi-label classification with a language model usually asks one yes/no question per label, so the cost
grows with the number of labels *K*. **NPR** (Negative-Prefilled Readout) answers all *K* labels in **one forward pass**.

## The idea

<p align="center"><img src="docs/npr_idea.svg" alt="NPR: the prompt is followed by one answer line per label, pre-filled with 'no'; the index of every colon is stored, and after one forward pass P(yes) is read at each stored colon" width="100%"></p>

1. **Build one input:** the prompt (text, task, label list, instruction), then one answer line per label, `label: no`, written by us.
2. **Remember where the colons are:** while building the input, store the token index of every `:`.
3. **Run the model once.** A causal LM predicts the next token at *every* position, so at each stored colon it predicts the answer for that label.
4. **Read the answer** at each colon with a sigmoid over the two answer tokens: `P(yes) = σ(log p("yes") − log p("no"))`.

```python
# sketch (Hugging Face transformers); the full implementation is interp/setread.py
YES, NO = (tok(w, add_special_tokens=False)["input_ids"][0] for w in (" yes", " no"))
chat = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
ids = tok(chat, add_special_tokens=False)["input_ids"]
colons = []
for i, label in enumerate(labels):
    ids += tok(("\n" if i else "") + f"{label}:", add_special_tokens=False)["input_ids"]
    colons.append(len(ids) - 1)                          # index of this label's ':'
    ids.append(NO)                                       # pre-filled answer " no"
logits = model(torch.tensor([ids])).logits[0, colons]   # one forward pass, K positions
p_yes = torch.sigmoid(logits[:, YES] - logits[:, NO])   # = σ(log p(yes) − log p(no))
```

The pre-filled `no` is never read as the answer to its own line; it is only context for the lines below it. Nothing is
generated, and only the *K* stored positions are needed from the output layer.

## Use NPR with any model

```bash
pip install git+https://github.com/marerem/one-pass-multilabel
```

```python
import npr

clf = npr.load("Qwen/Qwen3-4B-Instruct-2507")        # any Hugging Face chat model
labels = ["economy", "politics", "sports", "technology"]
text = "The central bank raised interest rates for the third time this year."

clf.scores(text, labels)    # {label: P(yes)} for every label, from ONE forward pass
clf.predict(text, labels)   # labels with P(yes) >= 0.5
```

- `task=` sets the question (default: "Which labels apply to the text?"), e.g. `task="Which topics is the news article about?"`.
- `descriptions={label: "..."}` adds a description to each label in the list.
- Already loaded a model? `npr.load(model, tokenizer)` or `npr.npr_scores(model, tokenizer, text, labels)`.
- The scores are raw probabilities, without calibration. They rank well (macro AUC); on long label lists
  (hundreds of labels) the 0.5 threshold is conservative, so rank by score or pick a threshold for your use.
- The package uses no system message by default (in the paper, removing it changed mean AUC by +.001). With
  `system=` you can pass one; with the `jevify` system message it reproduces the paper's scores exactly.

`npr/npr.py` is one file (~100 lines, needs only `torch` and `transformers`); a runnable example is in
[`examples/quickstart.py`](examples/quickstart.py).

## Repository layout

| Path | Contents |
|---|---|
| `npr/` | The installable package: NPR for any Hugging Face chat model |
| `interp/setread.py` | The method: builds the sheet, stores the colon positions, reads P(yes) (NPR, placeholders, Jacobi, isolated lines, per-label prompts) |
| `interp/setdata.py` | Dataset loading (SemEval-2018 E-c, GoEmotions, Reuters-21578, EUR-LEX/LexGLUE, MultiEURLEX levels 1–3, arXiv cs) |
| `interp/set_bench.py` | Main benchmark runner (Qwen3.6-35B-A3B via llama.cpp, small models via Hugging Face) |
| `interp/set_baselines.py` | Zero-shot NLI (DeBERTa-v3-large) and embedding-similarity (BGE) baselines |
| `interp/set_order.py`, `interp/set_note.py` | Label-order, placeholder-note, A/B-code and no-label-list experiments |
| `interp/set_promptcmp.py` | System-prompt check (rule fixed in advance on held-out documents) |
| `interp/set_rank.py` | Per-document label ranking (LRAP), label coverage, Jacobi vs NPR agreement (from saved outputs) |
| `interp/set_distract.py` | The same 21 labels scored on sheets of 21, 127 and 567 labels (label granularity held fixed) |
| `interp/set_cascade.py` | Forcing one early "yes" on the model's own (Jacobi) sheet and on the NPR sheet |
| `interp/set_quant.py` | Quantisation check: Qwen3-4B in bf16, Q8_0 and IQ3_XXS |
| `interp/set_tables.py`, `interp/set_figures.py` | All paper tables (`paper/tables/`) and figures (`paper/figures/`) from the raw outputs, plus `paper/numbers.json` |
| `interp/fetch_arxiv.py` | Collects the arXiv cs test set (papers submitted 1–20 November 2026) |
| `interp/llamacpp_scorer.py` | llama.cpp wrapper that returns logits at chosen input positions |
| `runs/set_bench_full/` | Raw model outputs (one JSON line per document and method) used for every number in the paper |
| `runs/set_bench_nosys_full/` | Raw outputs of the run without the system message |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`, `tables/`, `figures/`, ACL style files) |

## Output format

Each line of `runs/set_bench_full/<model>/<dataset>.jsonl` is one document and one method:

```json
{"id": "...", "method": "bno", "gold": ["sadness"], "p": {"admiration": 0.0059, "...": 0.0}, "tokens": 337, "s": 0.6}
```

`p` holds the raw P(yes) for every label (no calibration), `gold` the gold labels, `tokens` and `s` the tokens processed
and seconds per document.

## Reproducing the tables and figures

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python interp/set_tables.py      # tables + paper/numbers.json from runs/ (the bootstrap at K=567 takes > 10 min)
.venv/bin/python interp/set_figures.py     # figures
cd paper && tectonic -Z search-path=acl main.tex
```

Re-running the models needs the datasets (downloaded by `interp/setdata.py` from Hugging Face) and, for the main model,
the GGUF file `unsloth/Qwen3.6-35B-A3B-GGUF` (`Qwen3.6-35B-A3B-UD-IQ3_S.gguf`). All runs used an Apple M4 Pro laptop
(24 GB).

## Acknowledgement

The system message used in all LLM prompts comes from the open-source
[`jevify`](https://pypi.org/project/jevify/) package (v0.0.1, Apache-2.0), the starting point of this work.

## Status

Work in progress: the paper and outputs are updated as experiments finish.

## License

The code is released under the [Apache License 2.0](LICENSE). The paper is available on Zenodo under CC BY 4.0. The
datasets keep their own licences.

## Citation

```bibtex
@misc{eremina2026npr,
  title     = {Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet},
  author    = {Eremina, Mariia},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25722032},
  url       = {https://doi.org/10.5281/zenodo.25722032}
}
```
