"""K-scaling with label granularity held fixed (reviewer request): on the same MultiEURLEX documents (first 100), always
score the same EVAL labels (21 EuroVoc level-3 concepts, each with >= 1 gold document in the sample) and grow the sheet
around them with other level-3 concepts: K = 21 (eval labels only), 127 (eval + 106 random others), 567 (all; the
existing set_bench run). Labels keep the dataset's own order. Per-label prompts never see other labels, so their scores do
not depend on K and are taken from the existing run. Three random draws (seeds) of the eval / distractor labels.

Records: runs/set_bench_full/<model>/meurlex567_distract.jsonl  (id, method in {bno, iso}, seed, K, p over the sheet).

    MODELS=gguf .venv/bin/python -u interp/set_distract.py            # run (resumable), then report
    .venv/bin/python interp/set_distract.py report
"""
import gc, json, os, random, sys, time
from pathlib import Path
import numpy as np
from setdata import TASKS, load
from setread import answer_tokens, set_readout, sheet

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / "set_bench_full"
DS, N, N_EVAL, KS, SEEDS = "meurlex567", 100, 21, (21, 127), (0, 1, 2)
GGUF_NAME = "Qwen3.6-35B-A3B-UD-IQ3_S"


def draws(labels, docs):
    """seed -> (eval labels, {K: sheet labels in dataset order})"""
    pos = {l for d in docs for l in d["gold"]}
    cand = [l for l in labels if l in pos]
    out = {}
    for s in SEEDS:
        r = random.Random(s)
        ev = set(r.sample(cand, N_EVAL))
        others = [l for l in labels if l not in ev]
        extra = set(r.sample(others, max(KS) - N_EVAL))
        out[s] = (sorted(ev, key=labels.index),
                  {21: [l for l in labels if l in ev], 127: [l for l in labels if l in ev or l in extra]})
    return out


def lp_to_p(lps):
    return [1 / (1 + np.exp(n - y)) for y, n in lps]


def run():
    labels, docs = load(DS); docs = docs[:N]
    D = draws(labels, docs)
    from set_bench import backend
    b = backend("gguf")[0]
    yes, no = answer_tokens(b.tok)
    path = OUT / GGUF_NAME / f"{DS}_distract.jsonl"
    done = {(d["id"], d["method"], d["seed"], d["K"]) for d in map(json.loads, open(path))} if path.exists() else set()
    log = open(path, "a")
    total, n_done, t0 = len(SEEDS) * len(KS) * N, 0, time.time()
    for s in SEEDS:
        for K in KS:
            lab = D[s][1][K]
            for i, doc in enumerate(docs):
                text = doc["text"]
                for method in ("bno", "iso"):
                    if (doc["id"], method, s, K) in done:
                        continue
                    t1, s0 = time.time(), dict(b.stats)
                    if method == "bno":
                        p = set_readout(b, text, lab, task=TASKS[DS])
                    else:                                  # each line sees the prompt (full sheet list) but no other line
                        ids, read = sheet(b.tok, text, lab, task=TASKS[DS])
                        head = ids[:read[0] + 1 - len(b.tok(lab[0] + ":", add_special_tokens=False)["input_ids"])]
                        seqs = [head + b.tok(f"{l}:", add_special_tokens=False)["input_ids"] for l in lab]
                        p = dict(zip(lab, lp_to_p(b.shared_prefix(seqs, [yes, no]))))
                    log.write(json.dumps(dict(id=doc["id"], method=method, seed=s, K=K, gold=doc["gold"], p={l: float(p[l]) for l in lab},
                                              s=round(time.time() - t1, 3), tokens=b.stats["tokens"] - s0["tokens"])) + "\n")
                    log.flush()
                n_done += 1
                if n_done % 25 == 0:
                    el = time.time() - t0
                    print(f"seed {s} K={K:3d}  {i + 1:3d}/{N}   overall {n_done}/{total}   {el / 60:5.1f} min"
                          f"   ~{el / n_done * (total - n_done) / 60:4.0f} min left", flush=True)
    log.close()
    del b; gc.collect()


def auc1(y, s):
    y = np.asarray(y, bool); n1, n0 = y.sum(), (~y).sum()
    if not n1 or not n0:
        return np.nan
    r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort") + 1.0
    for v in np.unique(s):                                 # average ranks over ties
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def scores(Y, S):
    a = float(np.nanmean([auc1(Y[:, j], S[:, j]) for j in range(Y.shape[1])]))
    P = S >= 0.5; tp = (P & Y).sum()
    return a, float(tp / max(P.sum(), 1)), float(tp / max(Y.sum(), 1))


def report():
    labels, docs = load(DS); docs = docs[:N]
    D = draws(labels, docs)
    ids = [d["id"] for d in docs]
    full = {}
    for d in map(json.loads, open(OUT / GGUF_NAME / f"{DS}.jsonl")):
        if d["method"] in ("bno", "iso", "perlabel"):
            full.setdefault(d["method"], {})[d["id"]] = d["p"]
    new = {}
    for d in map(json.loads, open(OUT / GGUF_NAME / f"{DS}_distract.jsonl")):
        new.setdefault((d["method"], d["seed"], d["K"]), {})[d["id"]] = d["p"]
    rows = {}
    for s in SEEDS:
        ev = D[s][0]
        Y = np.array([[l in set(d["gold"]) for l in ev] for d in docs])
        for (meth, K), src in [((m, K), new.get((m, s, K), {})) for m in ("bno", "iso") for K in KS] + \
                              [((m, 567), full[m]) for m in ("bno", "iso")] + [(("perlabel", K), full["perlabel"]) for K in (21, 127, 567)]:
            if not all(i in src for i in ids):
                continue
            S = np.array([[src[i][l] for l in ev] for i in ids])
            rows.setdefault((meth, K), []).append(scores(Y, S))
    print(f"{DS}: {N} docs, {N_EVAL} eval labels per draw, {len(SEEDS)} draws; mean over draws (AUC / precision / recall at 0.5)")
    out = {}
    for (meth, K), v in sorted(rows.items(), key=lambda x: (x[0][0], x[0][1])):
        a = np.array(v)
        print(f"  {meth:9s} K={K:3d}  draws={len(v)}  AUC {a[:, 0].mean():.3f} (min {a[:, 0].min():.3f}, max {a[:, 0].max():.3f})"
              f"   P {a[:, 1].mean():.2f}   R {a[:, 2].mean():.2f}")
        out[f"{meth}|{K}"] = dict(auc=float(a[:, 0].mean()), auc_draws=a[:, 0].tolist(), prec=float(a[:, 1].mean()), rec=float(a[:, 2].mean()))
    num_p = REPO / "paper" / "numbers.json"
    num = json.load(open(num_p)); num["distract"] = out
    json.dump(num, open(num_p, "w"), indent=1)
    table(out)


def table(out):
    """tables/distract.tex: AUC (range over draws), precision and recall at 0.5 of the same eval labels, per sheet size"""
    names = [("bno", "\\bno{}"), ("iso", "Isolated lines"), ("perlabel", "Per-label prompts")]
    L = ["\\begin{tabular}{l" + "ccc" * 3 + "}", "\\toprule",
         "& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$K$={K}}}" for K in (21, 127, 567)) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3)),
         "Method & " + " & ".join(["AUC", "P", "R"] * 3) + " \\\\", "\\midrule"]
    for m, name in names:
        cells = []
        for K in (21, 127, 567):
            r = out[f"{m}|{K}"]
            cells += [f"{r['auc']:.3f}", f"{r['prec']:.2f}", f"{r['rec']:.2f}"]
        L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(REPO / "paper" / "tables" / "distract.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table(json.load(open(REPO / "paper" / "numbers.json"))["distract"]); sys.exit()
    if sys.argv[1:] != ["report"]:
        run()
    report()
