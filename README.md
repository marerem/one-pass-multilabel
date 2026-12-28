# One-pass multi-label classification with a pre-filled answer sheet

Code, model outputs and LaTeX source for the paper
**"Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet"** (paper draft: [`paper/main.pdf`](paper/main.pdf)).

## The method in one paragraph

Zero-shot multi-label classification with a language model usually asks one yes/no question per label, so the cost grows
with the number of labels *K*. **NPR** (Negative-Prefilled Readout) answers all *K* labels in one forward pass: the prompt (text, question, label
list, instruction) is followed by one answer line per label, `label: no`, which we write ourselves. While building the
input we store the position of every colon. One forward pass gives the next-token distribution at every position; at
each stored colon we read

```
P(label | text) = sigmoid( log p("yes") - log p("no") )
```

Nothing is generated, and only the *K* stored positions are needed from the output layer.

## Repository layout

| Path | Contents |
|---|---|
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
