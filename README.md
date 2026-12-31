<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/marerem/one-pass-multilabel/main/docs/logo_dark.svg">
    <img src="https://raw.githubusercontent.com/marerem/one-pass-multilabel/main/docs/logo_light.svg" alt="NPR: Negative-Prefilled Readout" width="520">
  </picture>
</p>

# One-pass multi-label classification with a pre-filled answer sheet

[![arXiv](https://img.shields.io/badge/arXiv-2612.47496-b31b1b.svg)](https://arxiv.org/abs/2612.47496)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25722032.svg)](https://doi.org/10.5281/zenodo.25722032)
[![PyPI](https://img.shields.io/pypi/v/npr-readout.svg)](https://pypi.org/project/npr-readout/)

Code, model outputs and LaTeX source for the paper
**"Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet"** ([arXiv:2612.47496](https://arxiv.org/abs/2612.47496); first version on Zenodo: [doi.org/10.5281/zenodo.25722032](https://doi.org/10.5281/zenodo.25722032)).

Zero-shot multi-label classification with a language model usually asks one yes/no question per label, so the cost
grows with the number of labels *K*. **NPR** (Negative-Prefilled Readout) answers all *K* labels in **one forward pass**.

## The idea

<p align="center"><img src="https://raw.githubusercontent.com/marerem/one-pass-multilabel/main/docs/npr_idea.svg" alt="NPR: the prompt is followed by one answer line per label, pre-filled with 'no'; the index of every colon is stored, and after one forward pass P(yes) is read at each stored colon" width="100%"></p>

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
pip install "npr-readout[serve,bench]"        # or the latest code: "npr-readout[serve,bench] @ git+https://github.com/marerem/one-pass-multilabel"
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
| Your machine, llama.cpp (GGUF, laptops) | `npr.load("model.gguf", tokenizer="Qwen/Qwen3-4B-Instruct-2507")` (`pip install "npr-readout[llamacpp]"`) | tested: reproduces the paper's scores |
| Your GPU, vLLM | `npr.load("Qwen/Qwen3-4B-Instruct-2507", backend="vllm")` (`[vllm]`) | checked with vLLM 0.36 (CPU build) against Hugging Face; not yet on an NVIDIA GPU |
| A vLLM server you host or rent | `npr.load("Qwen/Qwen3-4B-Instruct-2507", base_url="http://host:8000/v1", api_key="...")` | checked with a local `vllm serve` (0.36, API key) |

**vLLM** (local or a server) has two modes. The default `mode="exact"` works like jevify's vLLM path: each input
runs once to fill vLLM's prefix cache, then every label's prompt, cut right after its colon, runs with
`allowed_token_ids=[" yes", " no"]`; the prompts reuse the cached prefix. `mode="prompt_logprobs"` sends one request
per input and reads vLLM's top-20 log-probabilities at every position; if " yes" is not among them, P(yes) is a bound
(tiny) and a warning says so.

Checked with vLLM 0.36 (CPU build on an Apple M4 Pro, Qwen3-4B in float16, 8 documents with 11 and 90 labels, 325
scores), against Hugging Face in float32:

| | exact, local | exact, `vllm serve` | prompt_logprobs |
|---|---|---|---|
| scores that are bounds, not exact | 0 | 0 (with `--logprobs-mode processed_logprobs`) | 3 of 325 |
| mean difference to HF float32 (log-odds) | .047 | .047 | .047 |
| yes/no decisions equal to HF | 99.7% | 99.7% | 99.7% |
| time (CPU) | 200 s | 111 s | 90 s |

The exact mode costs more than one pass, because each label re-reads up to one cache block; NPR uses 32-token blocks
on CPU (vLLM's default is 64, which took 480 s), and on a GPU `block_size=16` lowers it further. For a server, start
`vllm serve <model> --logprobs-mode processed_logprobs` (with vLLM's default raw log-probs the exact mode is exact
whenever both answers are in the top 20, else a bound, as in `prompt_logprobs`). Not yet run on an NVIDIA GPU.
Hosted APIs such as OpenAI, Anthropic or Gemini cannot run NPR: they give no probabilities at chosen input positions.

**Speed.** NPR scores all K labels in one forward pass. Against per-label prompts run one after another (llama.cpp on
a laptop) it was 3-7x faster; against a well-tuned GPU server that batches per-label prompts over a cached prefix, the
gain is moderate (2.2x in our vLLM test). The stronger advantages are simplicity (one ordinary forward pass, any
engine), no dependence on a prefix cache, and low latency for single messages: one request, one prefill, no decoding.

**Options**: `task=` sets the question (default "Which labels apply to the text?"), `descriptions={label: "..."}`
adds a description to each label in the list, `system=` adds a system message (default: none; in the paper removing
it changed mean AUC by +.001). `clf.per_label_scores(text, labels)` runs the usual K-prompt baseline for comparison.

**Notes.** Scores are raw probabilities, without calibration. They rank well (macro AUC); on long label lists
(hundreds of labels) the 0.5 cut-off is conservative, so rank by score or fit a cut-off (next section).
In bf16, batching rounds differently from single passes (both are equally far from float32); use `batch_size=1` to
reproduce the paper's numbers to the last digit.

### Calibration: a better cut-off from a few labelled documents

`predict` uses P >= 0.5 by default. If you have some labelled documents, NPR can choose the cut-off for you. In the
paper's experiment, a cut-off chosen on **20 labelled documents** was within .02 F1 of one chosen on 300-400; with
the cut-off from held-out documents, NPR beat a generated list of labels in 9 of 19 settings and lost in none.

```python
report = clf.calibrate(texts, gold, labels, fraction=0.2)   # gold: list of label lists, one per text
print(report["raw_0_5"]["f1"], report["calibrated"]["f1"])  # fitted on 20%, checked on the other 80%
clf.predict(text, labels)                                   # now uses the fitted cut-off
clf.calibration.save("cutoff.json")                         # reuse: npr.load(..., calibration="cutoff.json")
```

`fraction=0.2` fits on 20% of your documents and reports precision / recall / F1 on the rest, at 0.5 and at the fitted
cut-off, so you see whether it helps before you rely on it (it does not always: for small models on SemEval, 0.5 was
already as good). Without `fraction`, it fits on all documents. Choices:

| Option | Meaning |
|---|---|
| `metric="micro_f1"` (default), `"macro_f1"` | the F1 to maximise |
| `metric=("precision", 0.9)` / `("recall", 0.8)` | keep precision (or recall) at least this high, maximise the other; warns if the target cannot be met |
| `per_label=True` | an own cut-off for each label with at least `min_positives=5` positive documents, the shared one for the rest; needs more labelled documents than one shared cut-off |
| `platt=True` | also rescale the probabilities so they match observed frequencies; the ranking (and AUC) does not change |

Calibration changes only how scores become decisions, never which label ranks above which. A cut-off file belongs to
one model, label list and prompt (task, system message): fitted cut-offs in the paper range from .005 to .9999, so
refit when any of these changes.

### Command line

```bash
npr-classify texts.txt --labels labels.txt --model Qwen/Qwen3-4B-Instruct-2507 > scores.jsonl
```

`texts.txt` holds one text per line (or `.jsonl` with a `text` field); `--labels` is a file with one label per line or
a comma-separated list. The same `--backend`, `--tokenizer`, `--base-url`, `--vllm-mode`, `--task`, `--system` and `--calibration`
options work for all commands.

```bash
npr-calibrate labelled.jsonl --labels labels.txt --model Qwen/Qwen3-4B-Instruct-2507 --fraction 0.2 --out cutoff.json
npr-classify texts.txt --labels labels.txt --model Qwen/Qwen3-4B-Instruct-2507 --calibration cutoff.json
```

`labelled.jsonl` holds one `{"text": ..., "labels": [...]}` per line; `npr-calibrate` also takes `--metric precision=0.9`,
`--per-label` and `--platt`.

### HTTP API

```bash
npr-serve --model Qwen/Qwen3-4B-Instruct-2507 --api-keys keys.txt          # [serve]; keys: one per line
curl -X POST localhost:8000/v1/classify -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
     -d '{"text": "Apple released a new chip.", "labels": ["economy", "sports", "technology"]}'
# {"model": "...", "results": [{"scores": {"economy": 0.00, "sports": 0.00, "technology": 1.00}, "predicted": ["technology"]}]}
```

Send `"texts": [...]` for several texts. With `npr-serve --calibration cutoff.json`, `predicted` uses the fitted cut-off
(a `"threshold"` in the request overrides it). The server binds to 127.0.0.1 by default, rejects requests without a valid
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
| `npr/` | The installable package: `core.py` (prompt and answer sheet), `backends.py` (HF, llama.cpp, vLLM, remote server), `classifier.py`, `calibrate.py`, `server.py`, `bench.py`, `cli.py` |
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
| `interp/set_extra.py` | Compare-to-None baseline (Ma et al. 2025) and shortlist-then-score (BGE top-k, then NPR or per-label prompts) |
| `interp/set_list.py` | Generated-list baseline (the model writes the labels that apply, parsed strictly) and the cut-off chosen on n labelled documents |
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
  year          = {2026},
  eprint        = {2612.47496},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.47496}
}
```
