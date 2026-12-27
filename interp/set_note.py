"""Sheet variants for B-no, same documents as interp/set_bench.py (first 100), labels in the dataset's own order.

Placeholder note: does telling the model that the pre-filled answers are placeholders weaken the pull of the earlier
lines (the position effect: gold labels lose ~3.5 log-odds from the top of the list to the bottom)?
    note_no   pre-filled " no", and the instructions say a pre-filled `no` is a placeholder, not an answer
    note_q    pre-filled " ?",  and the instructions say a pre-filled `?` is a placeholder, not an answer
Answer codes: do the words yes / no matter, or does any pair of codes defined in the instructions work?
    ab_B      the instructions define `A` = applies, `B` = does not; pre-filled " B" (the code version of B-no); P(A)
    ab_A      the same, pre-filled " A"
    ph_yes    yes / no, pre-filled " yes" (as set_bench `ph_yes`, not run for Qwen3.6 there)
No label list: does B-no need the labels listed in the prompt, or is the sheet enough?
    nolist    pre-filled " no", the prompt has no `Labels:` list (labels appear only on the sheet)
compared with set_bench `bno` (pre-filled " no", no note). Records: runs/<SET_OUT>/<model>/<dataset>_note.jsonl.

    MODELS=gguf DATASETS=meurlex127,meurlex567 .venv/bin/python -u interp/set_note.py
    ... interp/set_note.py report                                                     # the table only
"""
import gc, json, os, sys
from pathlib import Path
import numpy as np
from setdata import TASKS, load
from setread import set_readout
from set_baselines import macro_auc
from set_order import run_name

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / os.environ.get("SET_OUT", "set_bench_full")
MODELS = os.environ.get("MODELS", "gguf").split(",")
DATASETS = os.environ.get("DATASETS", "meurlex127,meurlex567").split(",")
N = int(os.environ.get("N_NOTE", 100))
VARIANTS = {"note_no": dict(placeholder=" no", note=True), "note_q": dict(placeholder=" ?", note=True),
            "ab_B": dict(placeholder=" B", codes=(" A", " B")), "ab_A": dict(placeholder=" A", codes=(" A", " B")),
            "ph_yes": dict(placeholder=" yes"), "nolist": dict(label_list=False)}
VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ.get("VARIANTS", ",".join(VARIANTS)).split(",")}


def run():
    for mid in MODELS:
        b = None
        for ds in DATASETS:
            labels, docs = load(ds)
            path = OUT / run_name(mid) / f"{ds}_note.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
            done = {(d["id"], d["method"]) for d in map(json.loads, open(path))} if path.exists() else set()
            log = open(path, "a")
            for i, doc in enumerate(docs[:N]):
                for name, kv in VARIANTS.items():
                    if (doc["id"], name) in done:
                        continue
                    if b is None:
                        from set_bench import backend         # HFBackend, or llama.cpp for "gguf"
                        b = backend(mid)[0]
                    p = set_readout(b, doc["text"], labels, task=TASKS[ds], **kv)
                    log.write(json.dumps(dict(id=doc["id"], method=name, gold=doc["gold"], p=dict(p))) + "\n"); log.flush()
                if (i + 1) % 25 == 0:
                    print(f"{run_name(mid):24s} {ds:10s} {i + 1:4d}/{N}", flush=True)
            log.close()
        del b; gc.collect()
        try:
            import torch; torch.mps.empty_cache()
        except Exception:
            pass


def logit(p):
    return np.log(p) - np.log1p(-p)


def report():
    for ds in DATASETS:
        labels, docs = load(ds)
        D = docs[:N]; K = len(labels)
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in D])
        print(f"\n{ds}  K={K}  {N} docs  gold/doc {Y.sum(1).mean():.2f}")
        print(f"  {'model':24s} {'method':8s} {'macroAUC':>9s} {'micro-F1':>9s} {'set':>6s}   gold log-odds by fifth of the list (top -> bottom)")
        for mid in MODELS:
            m = run_name(mid)
            R = {}
            for f in (f"{ds}.jsonl", f"{ds}_note.jsonl"):
                for d in map(json.loads, open(OUT / m / f)):
                    if d["method"] in ("bno", *VARIANTS):
                        R.setdefault(d["method"], {})[d["id"]] = d["p"]
            for k in ("bno", *VARIANTS):
                if k not in R or not all(d["id"] in R[k] for d in D):
                    continue
                S = np.array([[R[k][d["id"]][l] for l in labels] for d in D]); P = S >= 0.5
                q = [[] for _ in range(5)]
                for di, d in enumerate(D):
                    for j, l in enumerate(labels):
                        if Y[di, j]:
                            q[j * 5 // K].append(logit(S[di, j]))
                print(f"  {m:24s} {k:8s} {macro_auc(Y, S):9.3f} {2 * (P & Y).sum() / (P.sum() + Y.sum()):9.3f} {P.sum(1).mean():6.2f}  "
                      + "  ".join(f"{np.mean(x):+5.1f}" for x in q))


if __name__ == "__main__":
    if "report" not in sys.argv:
        run()
    report()
    sys.stdout.flush(); os._exit(0)                            # skip the llama.cpp Metal teardown abort
