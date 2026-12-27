"""Phase B of the set-readout study: small open models at full precision (bf16, transformers on MPS).

For every model x dataset (interp/setdata.py), on the same shuffled documents:
    bno        B-no: label lines pre-filled " no", ONE pass                            first N_MAIN docs
    jacobi     fixed point from B-no (= line-by-line greedy), passes counted           first N_ABL docs
    ph_unknown placeholder " unknown" (YOFO), ph_q " ?", ph_yes " yes", blank (none)   first N_ABL docs
    order      B-no with the labels shuffled per document                              first N_ABL docs
    iso        each line sees the prompt but no other line (shared-prefix batch)       first N_ABL docs
    perlabel   a separate yes/no question per label (prefix cached)                    first N_ABL docs
    gen        free greedy generation of the whole list, parsed                        first N_GEN docs, K <= 30
Records: runs/set_bench/<model>/<dataset>.jsonl, one line per (doc, method), resumable.

    .venv/bin/python -u interp/set_bench.py Qwen/Qwen3-4B-Instruct-2507 google/gemma-3-4b-it meta-llama/Llama-3.2-3B-Instruct
Phase A: model "gguf" = Qwen3.6-35B-A3B UD-IQ3_S through llama.cpp (LlamaCppBackend); METHODS=bno,jacobi,... limits
the methods, JACOBI_MAX caps the passes (records keep `iters`, so a capped run is visible).
"""
import gc, json, os, random, sys, time
from pathlib import Path
from setdata import TASKS, descriptions, load
from setread import HFBackend, LlamaCppBackend, answer_tokens, jacobi, parse_lines, per_label, set_readout, sheet

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / os.environ.get("SET_OUT", "set_bench")                               # set_bench_nosys for SET_SYSTEM=none
N_MAIN, N_GEN = int(os.environ.get("N_MAIN", 500)), int(os.environ.get("N_GEN", 100))
GEN_K = int(os.environ.get("GEN_K", 30))                                                  # gen only for K <= GEN_K labels
N_ABL = {"semeval": 200, "goemotions": 200, "reuters": 100, "eurlex": 100,           # K-pass baselines are costly at K ~ 100
         "meurlex21": 100, "meurlex127": 100, "meurlex567": 100, "arxiv": 200, "arxivdesc": 200}
if "N_ABL" in os.environ:
    N_ABL = dict.fromkeys(N_ABL, int(os.environ["N_ABL"]))
DATASETS = os.environ.get("DATASETS", "semeval,goemotions,reuters,eurlex").split(",")
PLACEHOLDERS = {"ph_unknown": " unknown", "ph_q": " ?", "ph_yes": " yes", "blank": None}
METHODS = set(os.environ.get("METHODS", "bno,jacobi,ph_unknown,ph_q,ph_yes,blank,order,iso,perlabel,gen").split(","))
JACOBI_MAX = int(os.environ["JACOBI_MAX"]) if "JACOBI_MAX" in os.environ else None
GGUF_CTX = int(os.environ.get("GGUF_CTX", 8192))


def backend(model_id):
    """HF model id -> HFBackend (bf16, MPS); "gguf" -> Qwen3.6-35B-A3B UD-IQ3_S on llama.cpp. Returns (backend, run name)"""
    if model_id != "gguf":
        return HFBackend(model_id), model_id.split("/")[-1]
    from pathlib import Path as P
    from llamacpp_scorer import LlamaCppScorer
    gguf = next(P.home().glob(".cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"))
    return LlamaCppBackend(LlamaCppScorer(str(gguf), "Qwen/Qwen3.6-35B-A3B-FP8", n_ctx=GGUF_CTX)), "Qwen3.6-35B-A3B-UD-IQ3_S"


def run_model(model_id):
    b, name = backend(model_id)
    yes, no = answer_tokens(b.tok)
    for ds in DATASETS:
        labels, docs = load(ds)
        task = TASKS[ds]
        kw = dict(task=task, descriptions=descriptions(ds))
        path = OUT / name / f"{ds}.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
        done = {(d["id"], d["method"]) for d in map(json.loads, open(path))} if path.exists() else set()
        log = open(path, "a")

        def rec(doc, method, fn):
            if method not in METHODS or (doc["id"], method) in done:
                return
            t0, s0 = time.time(), dict(b.stats)
            p, extra = fn()
            d = dict(id=doc["id"], method=method, gold=doc["gold"], p=dict(p),             # full precision: rounding tied tiny P(yes) at 0
                     s=round(time.time() - t0, 3), passes=b.stats["passes"] - s0["passes"], tokens=b.stats["tokens"] - s0["tokens"], **extra)
            log.write(json.dumps(d) + "\n"); log.flush(); done.add((doc["id"], method))

        def lp_to_p(lps):
            return [1 / (1 + pow(2.718281828459045, n - y)) for y, n in lps]

        t_ds = time.time()
        for i, doc in enumerate(docs[:N_MAIN]):
            text = doc["text"]
            rec(doc, "bno", lambda: (set_readout(b, text, labels, **kw), {}))
            if i < N_ABL.get(ds, 100):
                rec(doc, "jacobi", lambda: (lambda pn: (pn[0], dict(iters=pn[1])))(jacobi(b, text, labels, **kw, max_passes=JACOBI_MAX)))
                for m, ph in PLACEHOLDERS.items():
                    rec(doc, m, lambda: (set_readout(b, text, labels, **kw, placeholder=ph), {}))
                order = labels[:]; random.Random(str(doc["id"])).shuffle(order)
                rec(doc, "order", lambda: (set_readout(b, text, order, **kw), dict(order=order)))
                def iso():
                    ids, read = sheet(b.tok, text, labels, **kw)
                    head = ids[:read[0] + 1 - len(b.tok(labels[0] + ":", add_special_tokens=False)["input_ids"])]
                    seqs = [head + b.tok(f"{l}:", add_special_tokens=False)["input_ids"] for l in labels]
                    return dict(zip(labels, lp_to_p(b.shared_prefix(seqs, [yes, no])))), {}
                rec(doc, "iso", iso)
                rec(doc, "perlabel", lambda: (dict(zip(labels, lp_to_p(b.shared_prefix([per_label(b.tok, text, l, **kw) for l in labels], [yes, no])))), {}))
            if i < N_GEN and len(labels) <= GEN_K:
                def gen():
                    ids, _ = sheet(b.tok, text, labels, **kw, lines=False)
                    out, n_new = b.generate(ids, 8 * len(labels) + 24)
                    got = parse_lines(out, labels)
                    return {l: got.get(l, 0.0) for l in labels}, dict(parsed=len(got), new_tokens=n_new, out=out[:1500])
                rec(doc, "gen", gen)
            if (i + 1) % 25 == 0:
                el = time.time() - t_ds
                print(f"{name:24s} {ds:11s} {i + 1:4d}/{N_MAIN}  {el / 60:5.1f} min", flush=True)
        log.close()
    del b; gc.collect()
    try:
        import torch; torch.mps.empty_cache()
    except Exception:
        pass


if __name__ == "__main__":
    skip = OUT / "skip.txt"                                   # models listed here are skipped (lets a running queue be reordered)
    for m in sys.argv[1:]:
        if skip.exists() and m in skip.read_text().split():
            print(f"=== {m} skipped (listed in {skip.name})", flush=True)
            continue
        t0 = time.time()
        try:
            run_model(m)
            print(f"=== {m} done in {(time.time() - t0) / 3600:.2f} h", flush=True)
        except Exception as e:                                # e.g. gated model without access: go on with the next
            print(f"=== {m} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
    sys.stdout.flush()
    os._exit(0)                                               # skip llama.cpp's Metal teardown, which aborts on exit
