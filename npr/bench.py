"""npr-bench: the paper's benchmark for any model. NPR vs per-label prompts on the same documents.

    npr-bench --model meta-llama/Llama-3.2-3B-Instruct
    npr-bench --model Qwen/Qwen3-4B-Instruct-2507 --datasets semeval,reuters --methods npr --out results.json

Label sets (downloaded from Hugging Face; documents shuffled with Random(0), the first n are the paper's sample):
    semeval     SemEval-2018 E-c, 11 emotions, tweets                 (200 documents)
    goemotions  GoEmotions (simplified), 28 labels, Reddit comments   (200)
    reuters     Reuters-21578 ModApte, 90 topics, news (first 300 words) (100)
The paper's EUR-LEX / MultiEURLEX sets need EuroVoc label names that are not on Hugging Face; see the repository.

Metrics (raw scores, no calibration): macro ROC AUC over the labels that occur in the sample, LRAP (ranking of the
labels within each document), micro precision / recall at P >= 0.5; 95% percentile bootstrap intervals over 1000
document resamples; paired difference NPR - per-label prompts on the same resamples.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time

import numpy as np

TASKS = {"semeval": "Which emotions does the tweet express?",
         "goemotions": "Which emotions does the comment express?",
         "reuters": "Which topics is the news article about?"}
N_DOCS = {"semeval": 200, "goemotions": 200, "reuters": 100}
MAX_WORDS = 300


def _parquet(repo, path):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset", revision="refs/convert/parquet"))


def _cut(text, n=MAX_WORDS):
    w = text.split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def load_dataset(name):
    """(labels, docs), docs = [{"id", "text", "gold"}], in the paper's order"""
    from huggingface_hub import hf_hub_download
    if name == "semeval":
        df = _parquet("SemEvalWorkshop/sem_eval_2018_task_1", "subtask5.english/test/0000.parquet")
        labels = [c for c in df.columns if c not in ("ID", "Tweet")]
        docs = [dict(id=r.ID, text=r.Tweet, gold=[l for l in labels if getattr(r, l)]) for r in df.itertuples()]
    elif name == "goemotions":
        df = _parquet("google-research-datasets/go_emotions", "simplified/test/0000.parquet")
        meta = open(hf_hub_download("google-research-datasets/go_emotions", "README.md", repo_type="dataset")).read()
        labels = [n for _, n in re.findall(r"'(\d+)': (\w+)", meta[meta.find("config_name: simplified"):])[:28]]
        docs = [dict(id=r.id, text=r.text, gold=[labels[i] for i in r.labels]) for r in df.itertuples()]
    elif name == "reuters":
        tr = _parquet("ucirvine/reuters21578", "ModApte/train/0000.parquet")
        te = _parquet("ucirvine/reuters21578", "ModApte/test/0000.parquet")
        both = {t for ts in tr.topics for t in ts} & {t for ts in te.topics for t in ts}
        labels = sorted(both)
        docs = [dict(id=str(r.new_id), text=_cut(f"{r.title}\n{r.text}".strip()), gold=[t for t in r.topics if t in both])
                for r in te.itertuples() if any(t in both for t in r.topics)]
    else:
        raise KeyError(f"unknown dataset {name!r}; choose from {', '.join(TASKS)}")
    random.Random(0).shuffle(docs)
    return labels, docs


def _ranks(s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    top = np.cumsum(cnt)
    return ((top - cnt + 1 + top) / 2)[inv]


def macro_auc(Y, S):
    """mean over labels with both classes of the rank AUC (ties count half)"""
    a = []
    for j in range(Y.shape[1]):
        y = Y[:, j]; n1 = y.sum(); n0 = len(y) - n1
        if n1 and n0:
            a.append((_ranks(S[:, j])[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(a)) if a else float("nan")


def lrap(Y, S):
    """label ranking average precision per document with >= 1 gold label (ties count against the method)"""
    out = []
    for y, s in zip(Y, S):
        g = np.flatnonzero(y)
        if len(g):
            rank = np.array([(s >= s[j]).sum() for j in g])
            hits = np.array([(s[g] >= s[j]).sum() for j in g])
            out.append(float(np.mean(hits / rank)))
    return float(np.mean(out)) if out else float("nan")


def micro_pr(Y, S, t=0.5):
    P = S >= t; tp = (P & Y).sum()
    return float(tp / max(P.sum(), 1)), float(tp / max(Y.sum(), 1))


def evaluate(Y, scores, *, reps=1000, seed=0):
    """{method: metrics with 95% intervals}, plus paired differences npr - perlabel when both are present"""
    rng = np.random.default_rng(seed)
    boot = [rng.integers(0, len(Y), len(Y)) for _ in range(reps)]
    res, bs = {}, {}
    for m, S in scores.items():
        bs[m] = np.array([macro_auc(Y[ix], S[ix]) for ix in boot])
        p, r = micro_pr(Y, S)
        res[m] = dict(auc=macro_auc(Y, S), auc_ci=list(np.percentile(bs[m], [2.5, 97.5])), lrap=lrap(Y, S),
                      precision=p, recall=r, set_size=float((S >= 0.5).sum(1).mean()))
    if "npr" in scores and "perlabel" in scores:
        d = bs["npr"] - bs["perlabel"]
        res["npr_minus_perlabel"] = dict(auc=res["npr"]["auc"] - res["perlabel"]["auc"],
                                         auc_ci=list(np.percentile(d, [2.5, 97.5])))
    return res


def main(argv=None):
    from .cli import add_model_args, model_from_args
    ap = argparse.ArgumentParser(prog="npr-bench", description="the NPR paper's benchmark for any model")
    ap.add_argument("--datasets", default=",".join(TASKS))
    ap.add_argument("--methods", default="npr,perlabel", help="npr, perlabel, or both")
    ap.add_argument("--docs", type=int, help="documents per dataset (default: the paper's 200 / 200 / 100)")
    ap.add_argument("--out", help="write results (and raw scores) as JSON")
    add_model_args(ap)
    args = ap.parse_args(argv)
    if args.task != ap.get_default("task"):
        print("npr-bench: --task is ignored, every dataset has its own question", file=sys.stderr)
    clf = model_from_args(args)
    methods = [m.strip() for m in args.methods.split(",")]
    report = {"model": args.model, "system": args.system, "datasets": {}}
    for ds in [d.strip() for d in args.datasets.split(",")]:
        labels, docs = load_dataset(ds)
        docs = docs[:args.docs or N_DOCS[ds]]
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        scores, secs = {}, {}
        for m in methods:
            t0, S = time.time(), []
            for i in range(0, len(docs), args.batch_size):
                chunk = docs[i:i + args.batch_size]
                if m == "npr":
                    S += clf.scores_batch([d["text"] for d in chunk], labels, task=TASKS[ds])
                else:
                    S += [clf.per_label_scores(d["text"], labels, task=TASKS[ds]) for d in chunk]
                print(f"\r{ds:10s} {m:8s} {min(i + args.batch_size, len(docs))}/{len(docs)}", end="", file=sys.stderr)
            print(file=sys.stderr)
            scores[m] = np.array([[s[l] for l in labels] for s in S])
            secs[m] = (time.time() - t0) / len(docs)
        res = evaluate(Y, scores)
        for m in methods:
            res[m]["sec_per_doc"] = secs[m]
        report["datasets"][ds] = dict(K=len(labels), docs=len(docs), results=res,
                                      ids=[d["id"] for d in docs], scores={m: S.tolist() for m, S in scores.items()})
        print(f"\n{ds} (K={len(labels)}, {len(docs)} documents)")
        for m in methods:
            r = res[m]
            print(f"  {m:9s} macro AUC {r['auc']:.3f} [{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}]  LRAP {r['lrap']:.3f}  "
                  f"P {r['precision']:.2f}  R {r['recall']:.2f}  {r['sec_per_doc']:.2f} s/doc")
        if "npr_minus_perlabel" in res:
            d = res["npr_minus_perlabel"]
            print(f"  NPR - per-label: {d['auc']:+.3f} [{d['auc_ci'][0]:+.3f}, {d['auc_ci'][1]:+.3f}]")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
