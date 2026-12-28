"""Quantisation check (reviewer request; the 35B main model cannot run unquantised on a 24 GB laptop): does 3-bit
quantisation change the conclusions? Qwen3-4B-Instruct-2507 in three precisions on the same documents:
  bf16      existing Hugging Face runs (runs/set_bench_full/Qwen3-4B-Instruct-2507)
  Q8_0      llama.cpp, near-lossless 8-bit (separates the inference engine from quantisation)
  IQ3_XXS   llama.cpp, Unsloth dynamic 3-bit, harsher than the main model's IQ3_S
Methods: B-no and per-label prompts, on SemEval / GoEmotions (200 docs) and Reuters / EUR-LEX (100 docs).

Records: runs/set_bench_full/Qwen3-4B-Instruct-2507-<quant>/<dataset>.jsonl (same format as set_bench).

    .venv/bin/python -u interp/set_quant.py          # run (resumable), then report
    .venv/bin/python interp/set_quant.py report
"""
import gc, json, os, sys, time
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_download
from setdata import TASKS, load
from setread import LlamaCppBackend, answer_tokens, per_label, set_readout

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / "set_bench_full"
GGUF_REPO, TOK = "unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen/Qwen3-4B-Instruct-2507"
QUANTS = {"Q8_0": "Qwen3-4B-Instruct-2507-Q8_0.gguf", "IQ3_XXS": "Qwen3-4B-Instruct-2507-UD-IQ3_XXS.gguf"}
N = {"semeval": 200, "goemotions": 200, "reuters": 100, "eurlex": 100}


def lp_to_p(lps):
    return [1 / (1 + np.exp(n - y)) for y, n in lps]


def run():
    from llamacpp_scorer import LlamaCppScorer
    for q, fn in QUANTS.items():
        path_gguf = hf_hub_download(GGUF_REPO, fn)
        b = LlamaCppBackend(LlamaCppScorer(path_gguf, TOK, n_ctx=8192)); yes, no = answer_tokens(b.tok)
        for ds, n in N.items():
            labels, docs = load(ds); docs = docs[:n]
            path = OUT / f"Qwen3-4B-Instruct-2507-{q}" / f"{ds}.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
            done = {(d["id"], d["method"]) for d in map(json.loads, open(path))} if path.exists() else set()
            log = open(path, "a"); t0 = time.time()
            for i, doc in enumerate(docs):
                for m in ("bno", "perlabel"):
                    if (doc["id"], m) in done:
                        continue
                    t1, s0 = time.time(), dict(b.stats)
                    if m == "bno":
                        p = set_readout(b, doc["text"], labels, task=TASKS[ds])
                    else:
                        p = dict(zip(labels, lp_to_p(b.shared_prefix([per_label(b.tok, doc["text"], l, task=TASKS[ds]) for l in labels], [yes, no]))))
                    log.write(json.dumps(dict(id=doc["id"], method=m, gold=doc["gold"], p={l: float(p[l]) for l in labels},
                                              s=round(time.time() - t1, 3), tokens=b.stats["tokens"] - s0["tokens"])) + "\n"); log.flush()
                if (i + 1) % 50 == 0:
                    print(f"{q:8s} {ds:10s} {i + 1:3d}/{n}  {(time.time() - t0) / 60:5.1f} min", flush=True)
            log.close()
        del b; gc.collect()


def report():
    from set_tables import macro_auc
    rng = np.random.default_rng(0); out = {}
    for ds, n in N.items():
        labels, docs = load(ds); docs = docs[:n]; ids = [d["id"] for d in docs]
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        boot = [rng.integers(0, n, n) for _ in range(300)]
        S = {}
        for q in ("bf16",) + tuple(QUANTS):
            f = OUT / ("Qwen3-4B-Instruct-2507" if q == "bf16" else f"Qwen3-4B-Instruct-2507-{q}") / f"{ds}.jsonl"
            if not f.exists():
                continue
            R = {}
            for d in map(json.loads, open(f)):
                if d["method"] in ("bno", "perlabel"):
                    R.setdefault(d["method"], {})[d["id"]] = d["p"]
            for m, P in R.items():
                if all(i in P for i in ids):
                    S[(q, m)] = np.array([[P[i][l] for l in labels] for i in ids])
        row = {}
        for (q, m), X in S.items():
            row[f"{q}|{m}"] = dict(auc=macro_auc(Y, X))
        for q in ("bf16",) + tuple(QUANTS):
            if (q, "bno") in S and (q, "perlabel") in S:
                d = [macro_auc(Y[ix], S[(q, "bno")][ix]) - macro_auc(Y[ix], S[(q, "perlabel")][ix]) for ix in boot]
                row[f"{q}|bno_minus_perlabel"] = dict(d=row[f"{q}|bno"]["auc"] - row[f"{q}|perlabel"]["auc"], ci=list(np.percentile(d, [2.5, 97.5])))
        out[ds] = row
        print(ds, "  ".join(f"{k} {v['auc']:.3f}" for k, v in row.items() if "auc" in v),
              "  | B-no minus per-label: " + ", ".join(f"{k.split('|')[0]} {v['d']:+.3f}" for k, v in row.items() if k.endswith("minus_perlabel")))
    num_p = REPO / "paper" / "numbers.json"
    num = json.load(open(num_p)); num["quant"] = out
    json.dump(num, open(num_p, "w"), indent=1)
    table(out)


def table(out):
    """tables/quant.tex: macro AUC of B-no and per-label prompts per precision, and B-no minus per-label"""
    qs = ("bf16",) + tuple(QUANTS)
    nm = {"semeval": "SemEval E-c", "goemotions": "GoEmotions", "reuters": "Reuters", "eurlex": "EUR-LEX"}
    L = ["\\begin{tabular}{l" + "ccc" * len(qs) + "}", "\\toprule",
         "& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{q.replace('_', '\\_')}}}" for q in qs) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(qs))),
         "Dataset & " + " & ".join(["\\bno{}", "Per-label", "$\\Delta$"] * len(qs)) + " \\\\", "\\midrule"]
    for ds, r in out.items():
        cells = []
        for q in qs:
            d = r[f"{q}|bno_minus_perlabel"]
            sig = "$^{*}$" if "ci" in d and (d["ci"][0] > 0 or d["ci"][1] < 0) else ""
            cells += [f"{r[q + '|bno']['auc']:.3f}", f"{r[q + '|perlabel']['auc']:.3f}", f"{d['d']:+.3f}{sig}"]
        L.append(nm[ds] + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(REPO / "paper" / "tables" / "quant.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table(json.load(open(REPO / "paper" / "numbers.json"))["quant"]); sys.exit()
    if sys.argv[1:] != ["report"]:
        run()
    report()
