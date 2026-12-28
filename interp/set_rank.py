"""Reviewer checks from the saved outputs (no model runs), -> paper/numbers.json["rank"].

  1. per-document label ranking: LRAP (label ranking average precision) and R-Precision (precision in the top |gold|),
     mean over documents with >= 1 gold label; paired bootstrap difference vs B-no (same resamples for every method).
     Macro AUC ranks documents per label; these rank labels per document, which the position effect could hurt.
  2. label coverage: labels with >= 1 and >= 5 gold documents in the sample; macro AUC over labels with >= 5.
  3. Jacobi vs B-no decisions at 0.5: raw agreement, Cohen's kappa, Jaccard overlap of the two yes-sets.
  4. label order (Qwen3.6, MultiEURLEX L2/L3): LRAP / R-Precision for the dataset, alphabetical and reversed orders.

    .venv/bin/python interp/set_rank.py
"""
import json
import numpy as np
from set_tables import BENCH, BIG, DATASETS, N, NAME, PAPER, label_aucs, records
from setdata import load

REPS = 1000
METHODS = [(BIG, "bno"), (BIG, "iso"), (BIG, "jacobi"), (BIG, "perlabel"), (BIG, "ph_unknown"), ("baseline", "nli"), ("baseline", "emb")]


def lrap_rprec(Y, S):
    """per-document LRAP and R-Precision (ties count against the method, as in sklearn's LRAP)"""
    lr, rp = [], []
    for y, s in zip(Y, S):
        g = np.flatnonzero(y)
        if not len(g):
            lr.append(np.nan); rp.append(np.nan); continue
        rank = np.array([(s >= s[j]).sum() for j in g])
        hits = np.array([(s[g] >= s[j]).sum() for j in g])
        lr.append(float(np.mean(hits / rank)))
        top = np.argsort(-s, kind="mergesort")[:len(g)]
        rp.append(float(y[top].mean()))
    return np.array(lr), np.array(rp)


def kappa(a, b):
    a, b = a.ravel(), b.ravel()
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float(po), float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main():
    rng = np.random.default_rng(0)
    out = {"datasets": {}, "order": {}}
    for ds in DATASETS:
        labels, docs = load(ds); docs = docs[:N[ds]]; ids = [d["id"] for d in docs]
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        has = Y.sum(1) > 0
        boot = [rng.integers(0, has.sum(), has.sum()) for _ in range(REPS)]
        R = records(ds)
        res, per = {}, {}
        for m, meth in METHODS:
            P = R.get((m, meth), {})
            if not all(i in P for i in ids):
                continue
            S = np.array([[P[i]["p"][l] for l in labels] for i in ids])
            lr, rp = lrap_rprec(Y, S)
            per[meth] = (lr[has], rp[has], S)
            res[meth] = dict(lrap=float(lr[has].mean()), rprec=float(rp[has].mean()))
        for meth, (lr, rp, S) in per.items():
            if meth == "bno":
                continue
            b_lr, b_rp = per["bno"][0], per["bno"][1]
            d_lr = [float((b_lr[ix] - lr[ix]).mean()) for ix in boot]
            d_rp = [float((b_rp[ix] - rp[ix]).mean()) for ix in boot]
            res[meth].update(bno_minus_lrap=float(b_lr.mean() - lr.mean()), bno_minus_lrap_ci=list(np.percentile(d_lr, [2.5, 97.5])),
                             bno_minus_rprec=float(b_rp.mean() - rp.mean()), bno_minus_rprec_ci=list(np.percentile(d_rp, [2.5, 97.5])))
        pos = Y.sum(0); m5 = pos >= 5
        cov = dict(K=len(labels), n_pos1=int((pos > 0).sum()), n_pos5=int(m5.sum()))
        for meth in ("bno", "perlabel", "iso", "jacobi"):
            if meth in per:
                a = label_aucs(Y, per[meth][2])
                cov[f"auc5_{meth}"] = float(np.nanmean(a[m5])) if m5.any() else None
        agree = None
        if "jacobi" in per:
            A, B = per["bno"][2] >= 0.5, per["jacobi"][2] >= 0.5
            po, k = kappa(A, B)
            inter, union = (A & B).sum(), (A | B).sum()
            agree = dict(agree=po, kappa=k, jaccard_yes=float(inter / max(union, 1)))
        out["datasets"][ds] = dict(res=res, coverage=cov, jacobi_vs_bno=agree)
        print(f"\n{NAME[ds]} (K={len(labels)}; labels with >=1 / >=5 gold docs: {cov['n_pos1']} / {cov['n_pos5']})")
        for meth, r in res.items():
            ci = f"  B-no minus: LRAP {r['bno_minus_lrap']:+.3f} [{r['bno_minus_lrap_ci'][0]:+.3f},{r['bno_minus_lrap_ci'][1]:+.3f}]" if "bno_minus_lrap" in r else ""
            print(f"  {meth:11s} LRAP {r['lrap']:.3f}  R-Prec {r['rprec']:.3f}{ci}")
        if agree:
            print(f"  Jacobi vs B-no at 0.5: agreement {agree['agree']:.3f}, kappa {agree['kappa']:.2f}, Jaccard of yes-sets {agree['jaccard_yes']:.2f}")
        print("  AUC over labels with >=5 gold docs: " + ", ".join(f"{k[5:]} {v:.3f}" for k, v in cov.items() if k.startswith("auc5_") and v is not None))
    for ds in ("meurlex127", "meurlex567"):
        labels, docs = load(ds); docs = docs[:N[ds]]; ids = [d["id"] for d in docs]
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs]); has = Y.sum(1) > 0
        src = {}
        for f, ren in ((f"{ds}.jsonl", {"bno": "dataset"}), (f"{ds}_order.jsonl", None)):
            for d in map(json.loads, open(BENCH / BIG / f)):
                k = ren.get(d["method"]) if ren else d["method"]
                if k:
                    src.setdefault(k, {})[d["id"]] = d["p"]
        o = {}
        for k in ("dataset", "alpha", "rev"):
            if k in src and all(i in src[k] for i in ids):
                S = np.array([[src[k][i][l] for l in labels] for i in ids])
                lr, rp = lrap_rprec(Y, S)
                o[k] = dict(lrap=float(lr[has].mean()), rprec=float(rp[has].mean()))
        out["order"][ds] = o
        print(f"\n{NAME[ds]} label order: " + ", ".join(f"{k} LRAP {v['lrap']:.3f} R-Prec {v['rprec']:.3f}" for k, v in o.items()))
    num = json.load(open(PAPER / "numbers.json")); num["rank"] = out
    json.dump(num, open(PAPER / "numbers.json", "w"), indent=1)
    rank_table(out)


def rank_table(out):
    """tables/rank.tex: LRAP per method (bold = best), with * where B-no differs significantly (paired bootstrap), and
    label coverage (labels with >= 1 / >= 5 gold documents)"""
    cols = [("bno", "\\bno{}"), ("iso", "Isolated lines"), ("jacobi", "Jacobi"), ("perlabel", "Per-label prompts"),
            ("nli", "Zero-shot NLI"), ("emb", "Embedding sim.")]
    L = ["\\begin{tabular}{lc" + "c" * len(cols) + "}", "\\toprule",
         "Label set ($K$) & Labels ($\\ge$1 / $\\ge$5) & " + " & ".join(l for _, l in cols) + " \\\\", "\\midrule"]
    for ds in DATASETS:
        d = out["datasets"][ds]; r = d["res"]; c = d["coverage"]
        best = max(v["lrap"] for v in r.values())
        cells = []
        for m, _ in cols:
            if m not in r:
                cells.append("--"); continue
            v = f"{r[m]['lrap']:.3f}"
            if "bno_minus_lrap_ci" in r[m]:
                lo, hi = r[m]["bno_minus_lrap_ci"]
                if lo > 0 or hi < 0:
                    v += "$^{*}$"
            cells.append(f"\\textbf{{{v}}}" if abs(r[m]["lrap"] - best) < 1e-9 else v)
        L.append(f"{NAME[ds]} ({c['K']}) & {c['n_pos1']} / {c['n_pos5']} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(PAPER / "tables" / "rank.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["table"]:
        rank_table(json.load(open(PAPER / "numbers.json"))["rank"])
    else:
        main()
