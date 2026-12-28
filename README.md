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
# sketch (Hugging Face transformers); the package implementation is npr/core.py + npr/backends.py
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
pip install "npr-readout[serve,bench] @ git+https://github.com/marerem/one-pass-multilabel"
```

```python
import npr

clf = npr.load("Qwen/Qwen3-4B-Instruct-2507")        # any Hugging Face chat model
labels = ["economy", "politics", "sports", "technology"]

clf.scores("The central bank raised interest rates again.", labels)   # {label: P(yes)}, ONE forward pass
clf.predict("The central bank raised interest rates again.", labels)  # labels with P(yes) >= 0.5
clf.scores_batch(list_of_texts, labels)                                # many texts, batched
```

You only pass the text and the labels. NPR builds the prompt, adds the pre-filled `label: no` lines, stores the colon
positions and reads every answer from one pass.

**Where the model runs**: choose once in `npr.load`, everything else stays the same.

| Where | Call | Status |
|---|---|---|
| Your machine, Hugging Face (CUDA / Apple MPS / CPU) | `npr.load("Qwen/Qwen3-4B-Instruct-2507")` | tested: reproduces the paper's scores |
| Your machine, llama.cpp (GGUF, laptops) | `npr.load("model.gguf", tokenizer="Qwen/Qwen3-4B-Instruct-2507")` (`pip install "npr-readout[llamacpp] @ git+…"`) | tested: reproduces the paper's scores |
| Your GPU, vLLM | `npr.load("Qwen/Qwen3-4B-Instruct-2507", backend="vllm")` (`[vllm]`) | experimental: not yet run on a GPU |
| A vLLM server you host or rent | `npr.load("Qwen/Qwen3-4B-Instruct-2507", base_url="http://host:8000/v1", api_key="...")` | experimental: tested against a simulated server |

For the server, start vLLM with `vllm serve <model> --max-logprobs 20`. NPR needs the model's probabilities at
positions *inside* the input, which vLLM returns as the top 20 per position; when " yes" is not among them, P(yes) is
bounded by the smallest returned value (tiny) and a warning says so. Hosted APIs such as OpenAI, Anthropic or Gemini
cannot run NPR: they return no probabilities at input positions.

**Options**: `task=` sets the question (default "Which labels apply to the text?"), `descriptions={label: "..."}`
adds a description to each label in the list, `system=` adds a system message (default: none; in the paper removing
it changed mean AUC by +.001). `clf.per_label_scores(text, labels)` runs the usual K-prompt baseline for comparison.

**Notes.** Scores are raw probabilities, without calibration. They rank well (macro AUC); on long label lists
(hundreds of labels) the 0.5 threshold is conservative, so rank by score or choose a threshold for your use.
In bf16, batching rounds differently from single passes (both are equally far from float32); use `batch_size=1` to
reproduce the paper's numbers to the last digit.

### Command line

```bash
npr-classify texts.txt --labels labels.txt --model Qwen/Qwen3-4B-Instruct-2507 > scores.jsonl
```

`texts.txt` holds one text per line (or `.jsonl` with a `text` field); `--labels` is a file with one label per line or
a comma-separated list. The same `--backend`, `--tokenizer`, `--base-url`, `--task` and `--system` options work for all
three commands.

### HTTP API

```bash
npr-serve --model Qwen/Qwen3-4B-Instruct-2507 --api-keys keys.txt          # [serve]; keys: one per line
curl -X POST localhost:8000/v1/classify -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
     -d '{"text": "Apple released a new chip.", "labels": ["economy", "sports", "technology"]}'
# {"model": "...", "results": [{"scores": {"economy": 0.00, "sports": 0.00, "technology": 1.00}, "predicted": ["technology"]}]}
```

Send `"texts": [...]` for several texts. The server binds to 127.0.0.1 by default, rejects requests without a valid
key (when keys are set), and never logs request texts.

### Benchmark

```bash
npr-bench --model meta-llama/Llama-3.2-3B-Instruct                      # [bench]
```

Runs NPR and per-label prompts on the paper's SemEval, GoEmotions and Reuters samples (downloaded from Hugging Face)
and prints macro AUC with 95% bootstrap intervals, LRAP, precision / recall at 0.5, seconds per document and the paired
difference. With `--model Qwen/Qwen3-4B-Instruct-2507 --system jevify` it reproduces the paper (SemEval: NPR .841,
per-label .786 vs .785 in the paper). The EUR-LEX / MultiEURLEX sets need EuroVoc label names that are not on
Hugging Face; they are run with the research scripts below.

### Tests

```bash
pytest                    # fast tests (cached tokenizers, simulated vLLM server, HTTP API)
pytest -m slow            # loads Qwen3-4B (HF and llama.cpp) and checks the paper's saved scores
```

## Repository layout

| Path | Contents |
|---|---|
| `npr/` | The installable package: `core.py` (prompt and answer sheet), `backends.py` (HF, llama.cpp, vLLM, remote server), `classifier.py`, `server.py`, `bench.py`, `cli.py` |
| `tests/` | Package tests (fast and `-m slow`) |
| `examples/` | `quickstart.py` |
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
