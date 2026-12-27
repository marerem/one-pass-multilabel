"""Phase D (short): cheap non-LLM baselines for the set-readout study, on the ablation documents of interp/set_bench.py
(semeval/goemotions first 200, reuters/eurlex first 100), compared with the LLM readouts on the same documents.

    nli   zero-shot NLI (MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli): premise = text, hypothesis =
          "This text {verb} {label}."; P(yes) = softmax over (entailment, contradiction), as in the HF zero-shot
          pipeline with multi_label=True. K pairs per document.
    emb   embedding similarity (BAAI/bge-large-en-v1.5, CLS, normalised): cosine(text, hypothesis). A score, not a
          probability, so only AUC is reported for it.
Records: runs/set_bench/baselines/<dataset>.jsonl (resumable). The comparison table gives macro AUC with a 95%
bootstrap interval over documents, micro-F1 at 0.5 and set size; raw outputs, no calibration.

    .venv/bin/python -u interp/set_baselines.py
"""
import json, os, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from setdata import descriptions, load

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "runs" / "set_bench"
OUT = BENCH / "baselines"; OUT.mkdir(parents=True, exist_ok=True)
N = {"semeval": 200, "goemotions": 200, "reuters": 100, "eurlex": 100, "meurlex21": 100, "meurlex127": 100, "meurlex567": 100,
     "arxiv": 200, "arxivdesc": 200}
if "N_DOCS" in os.environ:
    N = dict.fromkeys(N, int(os.environ["N_DOCS"]))
VERB = {"semeval": "expresses", "goemotions": "expresses", "reuters": "is about", "eurlex": "is about",
        "meurlex21": "is about", "meurlex127": "is about", "meurlex567": "is about", "arxiv": "is about", "arxivdesc": "is about"}
if "DATASETS" in os.environ:
    N = {k: N[k] for k in os.environ["DATASETS"].split(",")}
NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
EMB = "BAAI/bge-large-en-v1.5"
LLMS = ["Llama-3.2-3B-Instruct", "Qwen3-4B-Instruct-2507", "gemma-3-4b-it", "Qwen3.6-35B-A3B-UD-IQ3_S"]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
B = 16


class Nli:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(NLI)
        self.m = AutoModelForSequenceClassification.from_pretrained(NLI).to(DEV).eval()
        lab = {v: int(k) for k, v in self.m.config.id2label.items()}
        self.ent, self.con = lab["entailment"], lab["contradiction"]

    @torch.no_grad()
    def __call__(self, text, hyps):
        out = []
        for c in range(0, len(hyps), B):
            x = self.tok([text] * len(hyps[c:c + B]), hyps[c:c + B], truncation="only_first", max_length=512,
                         padding=True, return_tensors="pt").to(DEV)
            lg = self.m(**x).logits.float()[:, [self.ent, self.con]]
            out += lg.softmax(-1)[:, 0].tolist()
        return out


class Emb:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(EMB)
        self.m = AutoModel.from_pretrained(EMB).to(DEV).eval()

    @torch.no_grad()
    def enc(self, s):
        v = []
        for c in range(0, len(s), B):
            x = self.tok(s[c:c + B], truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEV)
            v.append(torch.nn.functional.normalize(self.m(**x).last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(v)

    def __call__(self, text, hyps, cache={}):
        key = tuple(hyps)
        if key not in cache:                                  # hypotheses are the same for every document
            cache[key] = self.enc(hyps)
        return (self.enc([text]) @ cache[key].T)[0].tolist()


def run():
    nli, emb = Nli(), Emb()
    for ds in N:
        labels, docs = load(ds)
        desc = descriptions(ds) or {}
        hyps = [f"This text {VERB[ds]} {l}" + (f" ({desc[l]})." if l in desc else ".") for l in labels]
        path = OUT / f"{ds}.jsonl"
        done = {(d["id"], d["method"]) for d in map(json.loads, open(path))} if path.exists() else set()
        log, t0 = open(path, "a"), time.time()
        for i, doc in enumerate(docs[:N[ds]]):
            for meth, f in (("nli", nli), ("emb", emb)):
                if (doc["id"], meth) in done:
                    continue
                t = time.time(); s = f(doc["text"], hyps)
                log.write(json.dumps(dict(id=doc["id"], method=meth, gold=doc["gold"], p=dict(zip(labels, s)),
                                          s=round(time.time() - t, 3), passes=len(labels) if meth == "nli" else 1)) + "\n"); log.flush()
            if (i + 1) % 25 == 0:
                print(f"{ds:11s} {i + 1:4d}/{N[ds]}  {(time.time() - t0) / 60:5.1f} min", flush=True)
        log.close()


# -- comparison ------------------------------------------------------------------------------------------------------
def ranks(s):
    """average ranks (ties share), 1-based, along the last axis"""
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    top = np.cumsum(cnt)
    return ((top - cnt + 1 + top) / 2)[inv]


def macro_auc(Y, S, rows=None):
    """mean over labels with both classes of the rank AUC; Y, S: docs x labels"""
    if rows is not None:
        Y, S = Y[rows], S[rows]
    a = []
    for j in range(Y.shape[1]):
        y = Y[:, j]; n1 = y.sum(); n0 = len(y) - n1
        if n1 and n0:
            a.append((ranks(S[:, j])[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return np.mean(a)


def compare(reps=300):
    rng = np.random.default_rng(0)
    for ds in N:
        labels, docs = load(ds)
        ids = [d["id"] for d in docs[:N[ds]]]
        gold = {d["id"]: set(d["gold"]) for d in docs[:N[ds]]}
        Y = np.array([[l in gold[i] for l in labels] for i in ids])
        boot = [rng.integers(0, len(ids), len(ids)) for _ in range(reps)]       # same resamples for every method
        rows = []
        R = defaultdict(dict)
        for d in map(json.loads, open(OUT / f"{ds}.jsonl")):
            R[("baseline", d["method"])][d["id"]] = d["p"]
        for m in LLMS:
            if not (BENCH / m / f"{ds}.jsonl").exists():
                continue
            for d in map(json.loads, open(BENCH / m / f"{ds}.jsonl")):
                if d["method"] in ("bno", "perlabel"):
                    R[(m, d["method"])][d["id"]] = d["p"]
        print(f"\n{ds}  K={len(labels)}  {len(ids)} docs   (macro AUC over labels with a positive and a negative in the sample)")
        print(f"  {'model':24s} {'method':9s} {'macroAUC':>9s} {'95% CI':>15s} {'micro-F1':>9s} {'set':>6s} {'gold':>5s} {'passes':>7s}")
        for (m, meth), P in R.items():
            if not all(i in P for i in ids):
                print(f"  {m:24s} {meth:9s} incomplete ({sum(i in P for i in ids)}/{len(ids)})"); continue
            S = np.array([[P[i][l] for l in labels] for i in ids])
            a = macro_auc(Y, S); lo, hi = np.percentile([macro_auc(Y, S, b) for b in boot], [2.5, 97.5])
            if meth == "emb":
                f1 = size = float("nan")
            else:
                Pr = S >= 0.5; tp = (Pr & Y).sum()
                f1 = 2 * tp / max(Pr.sum() + Y.sum(), 1); size = Pr.sum(1).mean()
            passes = 1 if meth in ("bno", "emb") else len(labels)
            print(f"  {m:24s} {meth:9s} {a:9.3f}   [{lo:.3f}, {hi:.3f}] {f1:9.3f} {size:6.2f} {Y.sum(1).mean():5.2f} {passes:7d}")


if __name__ == "__main__":
    run()
    compare()
