"""Label-order test for B-no: the same documents as interp/set_bench.py (first 100), labels in other fixed orders.

    default   the dataset's own order (set_bench `bno`; EUR-LEX: EuroVoc id order, Reuters: alphabetical)
    alpha     alphabetical                      rev   the default order reversed
    shuffled  per-document shuffle (set_bench `order`)
Does the order matter (macro AUC, micro-F1 at 0.5, set size)? Records: runs/<SET_OUT>/<model>/<dataset>_order.jsonl.
With labels reversed, a position effect follows the position, a label effect follows the label.

    .venv/bin/python -u interp/set_order.py
    MODELS=gguf DATASETS=meurlex127,meurlex567 .venv/bin/python -u interp/set_order.py     # Qwen3.6 on llama.cpp
"""
import gc, json, os, sys
from pathlib import Path
import numpy as np
from setdata import TASKS, load
from setread import set_readout
from set_baselines import macro_auc

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / os.environ.get("SET_OUT", "set_bench")
MODELS = os.environ.get("MODELS", "meta-llama/Llama-3.2-3B-Instruct,Qwen/Qwen3-4B-Instruct-2507,google/gemma-3-4b-it").split(",")
DATASETS = os.environ.get("DATASETS", "eurlex,reuters").split(",")
N = int(os.environ.get("N_ORDER", 100))
GGUF_NAME = "Qwen3.6-35B-A3B-UD-IQ3_S"


def run_name(mid):
    return GGUF_NAME if mid == "gguf" else mid.split("/")[-1]


def orders(ds, labels):
    o = {"alpha": sorted(labels, key=str.lower), "rev": labels[::-1]}
    if o["alpha"] == labels:                                  # Reuters is already alphabetical
        del o["alpha"]
    return o


def run():
    for mid in MODELS:
        b = None
        for ds in DATASETS:
            labels, docs = load(ds)
            path = OUT / run_name(mid) / f"{ds}_order.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
            done = {(d["id"], d["method"]) for d in map(json.loads, open(path))} if path.exists() else set()
            log = open(path, "a")
            for i, doc in enumerate(docs[:N]):
                for name, order in orders(ds, labels).items():
                    if (doc["id"], name) in done:
                        continue
                    if b is None:
                        from set_bench import backend         # HFBackend, or llama.cpp for "gguf"
                        b = backend(mid)[0]
                    p = set_readout(b, doc["text"], order, task=TASKS[ds])
                    log.write(json.dumps(dict(id=doc["id"], method=name, gold=doc["gold"], p=dict(p))) + "\n"); log.flush()
                if (i + 1) % 25 == 0:
                    print(f"{run_name(mid):24s} {ds:10s} {i + 1:4d}/{N}", flush=True)
            log.close()
        del b; gc.collect()
        try:
            import torch; torch.mps.empty_cache()
        except Exception:
            pass


def report():
    for ds in DATASETS:
        labels, docs = load(ds)
        ids = [d["id"] for d in docs[:N]]
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs[:N]])
        print(f"\n{ds}  K={len(labels)}  {N} docs")
        print(f"  {'model':24s} {'order':9s} {'macroAUC':>9s} {'micro-F1':>9s} {'set':>6s}")
        for mid in MODELS:
            m = run_name(mid)
            R = {}
            for f, ren in ((f"{ds}.jsonl", {"bno": "default", "order": "shuffled"}), (f"{ds}_order.jsonl", None)):
                for d in map(json.loads, open(OUT / m / f)):
                    k = ren.get(d["method"]) if ren else d["method"]
                    if k:
                        R.setdefault(k, {})[d["id"]] = d["p"]
            for k in ("default", "alpha", "rev", "shuffled"):
                if k not in R or not all(i in R[k] for i in ids):
                    continue
                S = np.array([[R[k][i][l] for l in labels] for i in ids]); P = S >= 0.5
                print(f"  {m:24s} {k:9s} {macro_auc(Y, S):9.3f} {2 * (P & Y).sum() / (P.sum() + Y.sum()):9.3f} {P.sum(1).mean():6.2f}")


if __name__ == "__main__":
    if "report" not in sys.argv:
        run()
    report()
    sys.stdout.flush(); os._exit(0)                            # skip the llama.cpp Metal teardown abort
