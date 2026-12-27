"""Phase B report: reads runs/set_bench_full/<model>/<dataset>.jsonl (written by interp/set_bench.py), raw outputs only.

    quality   per method: micro-F1 / macro-F1 at P(yes) >= 0.5, macro AUC (labels with both classes in the sample),
              mean predicted set size vs gold. Every method is compared on the same documents (the first N_ABL);
              B-no is also shown on all N_MAIN documents.
    placeholder  decisions that differ from Jacobi (= line-by-line greedy); B-no vs Jacobi agreement, mean passes
    position  P(yes) >= 0.5 rate at slot 1 vs the other slots, labels shuffled per document (`order`), so the
              label mix is the same at every slot (dLLM-SetScore found slot 1 positive in 99-100% of cases)
    gen       free generation: lines parsed, agreement with Jacobi
    cost      passes, tokens and seconds per document (Mac, bf16, MPS)

    .venv/bin/python interp/set_report.py            # all models found
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from setdata import load

REPO = Path(__file__).resolve().parent.parent
MIN_DOCS = 100                                                # skip models still running
OUT = REPO / "runs" / "set_bench_full"                    # full precision (runs/set_bench rounded P(yes) to 5 decimals)
DATASETS = ["semeval", "goemotions", "reuters", "eurlex", "meurlex21", "meurlex127", "meurlex567"]
METHODS = ["bno", "jacobi", "ph_unknown", "ph_q", "ph_yes", "blank", "order", "iso", "perlabel", "gen"]


def auc(y, s):
    """rank AUC (ties count half); None if only one class"""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if not n1 or not n0:
        return None
    order = s.argsort(kind="mergesort"); r = np.empty(len(s)); sv = s[order]
    i = 0
    while i < len(s):                                         # average ranks over ties
        j = i
        while j + 1 < len(s) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def scores(recs, labels):
    gold = [set(d["gold"]) for d in recs]
    pred = [{l for l, v in d["p"].items() if v >= 0.5} for d in recs]
    tp = sum(len(p & g) for p, g in zip(pred, gold)); fp = sum(len(p - g) for p, g in zip(pred, gold)); fn = sum(len(g - p) for p, g in zip(pred, gold))
    micro = 2 * tp / max(2 * tp + fp + fn, 1)
    f1s, aucs = [], []
    for l in labels:
        y = [l in g for g in gold]
        if not any(y):                                        # macro over labels present in the sample
            continue
        a, b = sum(l in p and l in g for p, g in zip(pred, gold)), sum(l in p for p in pred) + sum(y)
        f1s.append(2 * a / b)
        a = auc(y, [d["p"][l] for d in recs])
        if a is not None:
            aucs.append(a)
    return dict(micro=micro, macro=np.mean(f1s), auc=np.mean(aucs) if aucs else float("nan"), nl=len(aucs),
                size=np.mean([len(p) for p in pred]), gsize=np.mean([len(g) for g in gold]))


def main():
    models = [p.name for p in sorted(OUT.iterdir()) if p.is_dir() and any(p.glob("*.jsonl"))]
    for ds in DATASETS:
        labels, docs = load(ds)
        K = len(labels)
        print(f"\n{'=' * 118}\n{ds}  K={K} labels")
        for m in models:
            path = OUT / m / f"{ds}.jsonl"
            if not path.exists() or sum(1 for line in open(path) if '"method": "bno"' in line) < MIN_DOCS:
                continue
            R = defaultdict(dict)
            for d in map(json.loads, open(path)):
                R[d["method"]][d["id"]] = d
            ab = [i for i in R["jacobi"] if all(i in R[x] for x in ("bno", "iso", "perlabel"))]       # common ablation docs
            print(f"\n  {m}   B-no on {len(R['bno'])} docs, ablations on {len(ab)}, gen on {len(R['gen'])}")
            print(f"  {'method':12s} {'docs':>5s} {'micro-F1':>9s} {'macro-F1':>9s} {'macroAUC':>9s} {'#lab':>5s} {'set':>6s} {'gold':>5s} | "
                  f"{'≠Jacobi':>8s} {'passes':>7s} {'tokens':>8s} {'s/doc':>7s}")
            row = lambda name, recs, jac=None: print(
                f"  {name:12s} {len(recs):5d} " + "{micro:9.3f} {macro:9.3f} {auc:9.3f} {nl:5d} {size:6.2f} {gsize:5.2f}".format(**scores(recs, labels)) +
                f" | {'' if jac is None else f'{jac:8.3f}':>8s} {np.mean([d['passes'] for d in recs]):7.2f} "
                f"{np.mean([d['tokens'] for d in recs]):8.0f} {np.mean([d['s'] for d in recs]):7.2f}")
            row("bno (all)", list(R["bno"].values()))
            J = R["jacobi"]
            dis = lambda d: np.mean([(d["p"][l] >= .5) != (J[d["id"]]["p"][l] >= .5) for l in labels])
            for meth in METHODS:
                ids = [i for i in ab if i in R[meth]] if meth != "gen" else [i for i in R["gen"] if i in J]
                if not ids:
                    continue
                recs = [R[meth][i] for i in ids]
                row(meth, recs, np.mean([dis(d) for d in recs]))
            if R["gen"]:
                g = list(R["gen"].values())
                print(f"  gen: all {K} lines parsed in {np.mean([d['parsed'] == K for d in g]):.0%} of docs, "
                      f"mean lines parsed {np.mean([d['parsed'] for d in g]):.1f}, new tokens {np.mean([d['new_tokens'] for d in g]):.0f}")
                full = [d for d in g if d["parsed"] == K and d["id"] in J]
                if full:
                    print(f"  gen ≠ Jacobi on fully parsed docs ({len(full)}): {np.mean([dis(d) for d in full]):.3f} of decisions; "
                          f"gen set size {np.mean([sum(v >= .5 for v in d['p'].values()) for d in full]):.2f} vs Jacobi "
                          f"{np.mean([sum(v >= .5 for v in J[d['id']]['p'].values()) for d in full]):.2f}  (gen scores are 0/1: its AUC is not a ranking)")
            same = [np.mean([(R['bno'][i]['p'][l] >= .5) == (J[i]['p'][l] >= .5) for l in labels]) for i in ab]
            exact = np.mean([all((R['bno'][i]['p'][l] >= .5) == (J[i]['p'][l] >= .5) for l in labels) for i in ab])
            print(f"  B-no = Jacobi: {np.mean(same):.1%} of decisions, whole set identical in {exact:.0%} of docs; "
                  f"Jacobi passes mean {np.mean([J[i]['iters'] for i in ab]):.2f}, max {max(J[i]['iters'] for i in ab)}")
            o = list(R["order"].values())
            if o:
                pos = defaultdict(list)
                for d in o:
                    for k, l in enumerate(d["order"]):
                        pos[k].append(d["p"][l] >= .5)
                rest = np.mean([v for k in pos if k for v in pos[k]])
                tail = np.mean([v for k in pos if k >= K - max(1, K // 10) for v in pos[k]])
                print(f"  position (labels shuffled): yes-rate slot 1 {np.mean(pos[0]):.3f}, slots 2..K {rest:.3f}, last 10% {tail:.3f}")


if __name__ == "__main__":
    main()
