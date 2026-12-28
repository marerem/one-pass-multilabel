"""Cascade intervention (reviewer request): does one early "yes" cause later "yes" answers?

For each document, take the model's own Jacobi sheet (fixed point from the existing run: answer = P(yes) >= 0.5) and pick
an early line j (first line at or after 10% of the list whose own answer is "no" and whose label is not gold), i.e. a
line where a "yes" would be a mistake. Then:
  jacobi_forced   force "yes" at line j, keep re-reading the other lines with the model's own answers until nothing
                  changes (line j stays "yes"), and count "yes" answers on the lines after j;
  bno_forced      the B-no sheet ("no" everywhere) with "yes" at line j, one pass, count P(yes) >= 0.5 after j;
compared with the unforced Jacobi sheet and the unforced B-no sheet on the same lines.

Records: runs/set_bench_full/<model>/<dataset>_cascade.jsonl.

    MODELS=meta-llama/Llama-3.2-3B-Instruct,Qwen/Qwen3-4B-Instruct-2507 .venv/bin/python -u interp/set_cascade.py
    .venv/bin/python interp/set_cascade.py report
"""
import gc, json, os, sys, time
from pathlib import Path
import numpy as np
from setdata import TASKS, load
from setread import answer_tokens, set_readout

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / "set_bench_full"
MODELS = os.environ.get("MODELS", "meta-llama/Llama-3.2-3B-Instruct,Qwen/Qwen3-4B-Instruct-2507").split(",")
DATASETS = os.environ.get("DATASETS", "reuters,eurlex").split(",")
N, MAX_PASSES = 100, 40


def pick_j(labels, gold, own):
    for j in range(int(0.1 * len(labels)), len(labels) // 2):
        if not own[j] and labels[j] not in gold:
            return j
    return None


def run():
    for mid in MODELS:
        name = mid.split("/")[-1]
        b = None
        for ds in DATASETS:
            labels, docs = load(ds); docs = docs[:N]
            jac = {d["id"]: d for d in map(json.loads, open(OUT / name / f"{ds}.jsonl")) if d["method"] == "jacobi"}
            bno = {d["id"]: d for d in map(json.loads, open(OUT / name / f"{ds}.jsonl")) if d["method"] == "bno"}
            path = OUT / name / f"{ds}_cascade.jsonl"
            done = {d["id"] for d in map(json.loads, open(path))} if path.exists() else set()
            log = open(path, "a"); t0 = time.time()
            for i, doc in enumerate(docs):
                if doc["id"] in done or doc["id"] not in jac:
                    continue
                own = [jac[doc["id"]]["p"][l] >= 0.5 for l in labels]
                j = pick_j(labels, set(doc["gold"]), own)
                if j is None:
                    continue
                if b is None:
                    from set_bench import backend
                    b = backend(mid)[0]; yes, no = answer_tokens(b.tok)
                kw = dict(task=TASKS[ds])
                ans = [yes if o else no for o in own]; ans[j] = yes; n = 0
                while True:                                    # Jacobi with line j clamped to "yes"
                    p = set_readout(b, doc["text"], labels, answers=ans, **kw); n += 1
                    new = [yes if p[l] >= 0.5 else no for l in labels]; new[j] = yes
                    if new == ans or n >= MAX_PASSES:
                        break
                    ans = new
                forced_jac = [a == yes for a in ans]
                bans = [no] * len(labels); bans[j] = yes
                pb = set_readout(b, doc["text"], labels, answers=bans, **kw)
                after = list(range(j + 1, len(labels)))
                gold = set(doc["gold"])
                rec = dict(id=doc["id"], j=j, n_after=len(after), passes=n,
                           gold_after=sum(labels[k] in gold for k in after),
                           jacobi=sum(own[k] for k in after), jacobi_forced=sum(forced_jac[k] for k in after),
                           bno=sum(bno[doc["id"]]["p"][labels[k]] >= 0.5 for k in after),
                           bno_forced=sum(pb[labels[k]] >= 0.5 for k in after),
                           jacobi_forced_false=sum(forced_jac[k] and labels[k] not in gold for k in after),
                           jacobi_false=sum(own[k] and labels[k] not in gold for k in after))
                log.write(json.dumps(rec) + "\n"); log.flush()
                if (i + 1) % 25 == 0:
                    print(f"{name:24s} {ds:8s} {i + 1:3d}/{N}  {(time.time() - t0) / 60:5.1f} min", flush=True)
            log.close()
        del b; gc.collect()
        try:
            import torch; torch.mps.empty_cache()
        except Exception:
            pass


def report():
    out = {}
    for mid in MODELS:
        name = mid.split("/")[-1]
        for ds in DATASETS:
            f = OUT / name / f"{ds}_cascade.jsonl"
            if not f.exists():
                continue
            R = [json.loads(l) for l in open(f)]
            s = lambda k: float(np.mean([r[k] for r in R]))
            out[f"{name}|{ds}"] = {k: s(k) for k in ("n_after", "gold_after", "jacobi", "jacobi_forced", "bno", "bno_forced",
                                                     "jacobi_false", "jacobi_forced_false", "passes")} | dict(docs=len(R))
            o = out[f"{name}|{ds}"]
            print(f"{name:24s} {ds:8s} docs {len(R):3d}  lines after j {o['n_after']:.0f} (gold {o['gold_after']:.1f})  "
                  f"yes after j: Jacobi {o['jacobi']:.1f} -> forced {o['jacobi_forced']:.1f}   B-no {o['bno']:.1f} -> forced {o['bno_forced']:.1f}")
    num_p = REPO / "paper" / "numbers.json"
    num = json.load(open(num_p)); num["cascade_forced"] = out
    json.dump(num, open(num_p, "w"), indent=1)
    table(out)


def table(out):
    """tables/cascade_forced.tex: "yes" answers on the lines after the forced line, without / with the forced yes"""
    nm = {"Llama-3.2-3B-Instruct": "Llama-3.2-3B", "Qwen3-4B-Instruct-2507": "Qwen3-4B"}
    ds = {"reuters": "Reuters", "eurlex": "EUR-LEX"}
    L = ["\\begin{tabular}{llcccccc}", "\\toprule",
         " & & & & \\multicolumn{2}{c}{Jacobi} & \\multicolumn{2}{c}{\\bno{}} \\\\",
         "\\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
         "Model & Dataset & Lines after & Gold after & own & forced & own & forced \\\\", "\\midrule"]
    for k, o in out.items():
        m, d = k.split("|")
        L.append(f"{nm.get(m, m)} & {ds.get(d, d)} & {o['n_after']:.0f} & {o['gold_after']:.1f} & {o['jacobi']:.1f} & "
                 f"{o['jacobi_forced']:.1f} & {o['bno']:.1f} & {o['bno_forced']:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(REPO / "paper" / "tables" / "cascade_forced.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table(json.load(open(REPO / "paper" / "numbers.json"))["cascade_forced"]); sys.exit()
    if sys.argv[1:] != ["report"]:
        run()
    report()
