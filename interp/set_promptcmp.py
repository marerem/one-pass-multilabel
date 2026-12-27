"""Which system prompt for the paper: B-no with Jev's system prompt (runs/set_bench_full) vs no system message
(runs/set_bench_nosys_full), Qwen3.6, on the 500 B-no documents per dataset.

    dev   documents 101-500 (SemEval, GoEmotions: 201-500): NOT in the paper tables; the choice is made here
    eval  the first 100 / 200: the documents of the paper tables; reported, not used for the choice

Rule (fixed before the no-prompt results were seen): take the mean over the 7 datasets of the dev macro AUC; switch to
no system prompt only if it beats Jev's by more than 0.005, else keep Jev's (whose results for every method exist).
Paired bootstrap (1000 resamples of documents) for the per-dataset differences.

    .venv/bin/python interp/set_promptcmp.py
"""
import json
from pathlib import Path
import numpy as np
from setdata import load
from set_tables import DATASETS, N, NAME, BIG, macro_auc

REPO = Path(__file__).resolve().parent.parent
RUNS = {"jev": REPO / "runs" / "set_bench_full", "none": REPO / "runs" / "set_bench_nosys_full"}
MARGIN, REPS, N_ALL = 0.005, 1000, 500


def scores(run, ds, labels, ids):
    P = {d["id"]: d["p"] for d in map(json.loads, open(RUNS[run] / BIG / f"{ds}.jsonl")) if d["method"] == "bno"}
    missing = [i for i in ids if i not in P]
    assert not missing, f"{run} {ds}: {len(missing)} docs missing"
    return np.array([[P[i][l] for l in labels] for i in ids])


def main():
    rng = np.random.default_rng(0)
    rows, dev_means = [], {"jev": [], "none": []}
    print(f"{'dataset':15s} {'split':5s} {'docs':>4s} {'Jev':>7s} {'none':>7s} {'none-Jev':>9s} {'95% CI':>17s}")
    for ds in DATASETS:
        labels, docs = load(ds)
        for split, sl in (("dev", slice(N[ds], N_ALL)), ("eval", slice(0, N[ds]))):
            D = docs[sl]; ids = [d["id"] for d in D]
            Y = np.array([[l in set(d["gold"]) for l in labels] for d in D])
            S = {r: scores(r, ds, labels, ids) for r in RUNS}
            a = {r: macro_auc(Y, S[r]) for r in RUNS}
            boot = [rng.integers(0, len(ids), len(ids)) for _ in range(REPS)]
            diff = [macro_auc(Y[b], S["none"][b]) - macro_auc(Y[b], S["jev"][b]) for b in boot]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            print(f"{NAME[ds]:15s} {split:5s} {len(ids):4d} {a['jev']:7.3f} {a['none']:7.3f} {a['none'] - a['jev']:+9.3f}   [{lo:+.3f}, {hi:+.3f}]", flush=True)
            rows.append(dict(ds=ds, split=split, docs=len(ids), jev=a["jev"], none=a["none"], ci=[lo, hi]))
            if split == "dev":
                for r in RUNS:
                    dev_means[r].append(a[r])
    mj, mn = np.mean(dev_means["jev"]), np.mean(dev_means["none"])
    choice = "none" if mn - mj > MARGIN else "jev"
    print(f"\ndev mean macro AUC over {len(DATASETS)} datasets: Jev {mj:.4f}  none {mn:.4f}  (none - Jev {mn - mj:+.4f}, margin {MARGIN})")
    print(f"CHOICE: {'no system prompt' if choice == 'none' else 'Jev system prompt'}")
    json.dump(dict(rows=rows, dev_mean=dict(jev=mj, none=mn), margin=MARGIN, choice=choice),
              open(REPO / "paper" / "prompt_choice.json", "w"), indent=1)


if __name__ == "__main__":
    main()
