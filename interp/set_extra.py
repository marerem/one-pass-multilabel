"""Two baselines reviewers ask for (Qwen3.6 via llama.cpp, the reported documents of every label set):

ctn    Compare-to-None (Ma et al. 2025, arXiv 2505.17510, Sec. 5.2.1 and App. A.1): the generated-list prompt
       (interp/set_list.py, which offers `none`), one pass, read at the first answer position (Qwen3.6's lists start
       with a label name): P(l) = sigmoid(S(l) - S(none)), S = log-probability of the label's FIRST token. Labels that
       share a first token get the same score, as in the original; records count them.
short  shortlist then score (as dLLM-SetScore's SBERT k=32 shortlist, and ICXML's retrieve-then-rerank) on the large
       label sets: the k labels most similar to the document under BGE-large (the embedding baseline's scores,
       runs/set_bench_full/baselines), then NPR on the shortlist (1 pass of k lines) or per-label prompts on it
       (k passes, cached prefix). Labels outside the shortlist rank below every shortlisted label (by BGE score) and
       are never predicted.

Records: runs/set_bench_full/Qwen3.6-35B-A3B-UD-IQ3_S/<dataset>_ctn.jsonl and <dataset>_short.jsonl, resumable.

    .venv/bin/python -u interp/set_extra.py run          # both, then report
    .venv/bin/python interp/set_extra.py report
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from setdata import TASKS, load
from setread import answer_tokens, enc, per_label, set_readout
from set_list import N, list_prompt, micro

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "runs" / "set_bench_full"
NAME = "Qwen3.6-35B-A3B-UD-IQ3_S"
ALL = ["semeval", "goemotions", "reuters", "eurlex", "meurlex21", "meurlex127", "meurlex567"]
SHORT_SETS = os.environ.get("SHORT_SETS", "meurlex127,meurlex567").split(",")
KS = [int(k) for k in os.environ.get("KS", "32,100").split(",")]


def _done(path, key):
    return {key(d) for d in map(json.loads, open(path))} if path.exists() else set()


def run():
    from set_bench import backend
    b, name = backend("gguf"); assert name == NAME
    yes, no = answer_tokens(b.tok)
    for ds in ALL:                                                     # Compare-to-None
        labels, docs = load(ds); docs = docs[:N[ds]]
        first = {l: enc(b.tok, l)[0] for l in labels}; none = enc(b.tok, "none")[0]
        want = sorted(set(first.values()) | {none})
        col = len(labels) - len(set(first.values()))
        path = RUN / NAME / f"{ds}_ctn.jsonl"; done = _done(path, lambda d: d["id"]); log = open(path, "a"); t0 = time.time()
        for i, doc in enumerate(docs):
            if doc["id"] in done:
                continue
            ids = list_prompt(b.tok, doc["text"], labels, TASKS[ds]); t1 = time.time()
            lp = dict(zip(want, b.logp_at(ids, [len(ids) - 1], want)[0]))
            p = {l: float(1 / (1 + np.exp(lp[none] - lp[first[l]]))) for l in labels}
            log.write(json.dumps(dict(id=doc["id"], gold=doc["gold"], p=p, shared_first_token=col, s=round(time.time() - t1, 3))) + "\n")
            log.flush()
        log.close(); print(f"ctn   {ds:11s} {len(docs)} docs  {(time.time() - t0) / 60:.1f} min  ({col} labels share a first token)", flush=True)
    for ds in SHORT_SETS:                                              # shortlist then score
        labels, docs = load(ds); docs = docs[:N[ds]]
        emb = {d["id"]: d["p"] for d in map(json.loads, open(RUN / "baselines" / f"{ds}.jsonl")) if d["method"] == "emb"}
        path = RUN / NAME / f"{ds}_short.jsonl"; done = _done(path, lambda d: (d["id"], d["method"], d["k"]))
        log = open(path, "a"); t0 = time.time()
        for i, doc in enumerate(docs):
            e = emb[doc["id"]]
            for k in KS:
                top = set(sorted(labels, key=lambda l: -e[l])[:k])
                sl = [l for l in labels if l in top]                  # the dataset's own order, as for NPR
                for m in ("npr", "perlabel"):
                    if (doc["id"], m, k) in done:
                        continue
                    t1, s0 = time.time(), b.stats["tokens"]
                    if m == "npr":
                        p = set_readout(b, doc["text"], sl, task=TASKS[ds])
                    else:
                        lps = b.shared_prefix([per_label(b.tok, doc["text"], l, task=TASKS[ds]) for l in sl], [yes, no])
                        p = {l: float(1 / (1 + np.exp(n - y))) for l, (y, n) in zip(sl, lps)}
                    log.write(json.dumps(dict(id=doc["id"], method=m, k=k, gold=doc["gold"], p={l: float(p[l]) for l in sl},
                                              s=round(time.time() - t1, 3), tokens=b.stats["tokens"] - s0)) + "\n"); log.flush()
            if (i + 1) % 10 == 0:
                print(f"short {ds:11s} {i + 1}/{len(docs)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        log.close()


def _auc(Y, S):
    from set_tables import macro_auc
    return macro_auc(Y, S)


def report():
    rng = np.random.default_rng(0)
    out = {}
    print("Compare-to-None (Ma et al.) vs NPR, Qwen3.6: macro AUC and micro P / R / F1 at P >= .5")
    for ds in ALL:
        f = RUN / NAME / f"{ds}_ctn.jsonl"
        if not f.exists():
            continue
        labels, docs = load(ds); docs = docs[:N[ds]]
        C = {d["id"]: d for d in map(json.loads, open(f))}
        B = {d["id"]: d for d in map(json.loads, open(RUN / NAME / f"{ds}.jsonl")) if d["method"] == "bno"}
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        Sc = np.array([[C[d["id"]]["p"][l] for l in labels] for d in docs]); Sb = np.array([[B[d["id"]]["p"][l] for l in labels] for d in docs])
        boot = [rng.integers(0, len(docs), len(docs)) for _ in range(1000)]
        diff = np.percentile([_auc(Y[ix], Sb[ix]) - _auc(Y[ix], Sc[ix]) for ix in boot], [2.5, 97.5])
        ac, ab = _auc(Y, Sc), _auc(Y, Sb); pc, pb = micro(Y, Sc >= .5), micro(Y, Sb >= .5)
        out[("ctn", ds)] = dict(K=len(labels), auc=ac, npr_auc=ab, d=ab - ac, ci=diff, prf=pc, npr_prf=pb, shared=next(iter(C.values()))["shared_first_token"])
        print(f"  {ds:11s} K={len(labels):3d} shared-first-token labels {out[('ctn', ds)]['shared']:3d} | CtN AUC {ac:.3f} P {pc[0]:.2f} R {pc[1]:.2f} F1 {pc[2]:.3f}"
              f" | NPR AUC {ab:.3f} F1 {pb[2]:.3f} | NPR - CtN {ab - ac:+.3f} [{diff[0]:+.3f}, {diff[1]:+.3f}]")
    print("Shortlist (BGE top-k) then score, Qwen3.6")
    for ds in SHORT_SETS:
        f = RUN / NAME / f"{ds}_short.jsonl"
        if not f.exists():
            continue
        labels, docs = load(ds); docs = docs[:N[ds]]; ids = [d["id"] for d in docs]
        emb = {d["id"]: d["p"] for d in map(json.loads, open(RUN / "baselines" / f"{ds}.jsonl")) if d["method"] == "emb"}
        R = {}
        for d in map(json.loads, open(f)):
            R[(d["id"], d["method"], d["k"])] = d
        B = {d["id"]: d for d in map(json.loads, open(RUN / NAME / f"{ds}.jsonl")) if d["method"] == "bno"}
        P = {d["id"]: d for d in map(json.loads, open(RUN / NAME / f"{ds}.jsonl")) if d["method"] == "perlabel"}
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        Sb = np.array([[B[i]["p"][l] for l in labels] for i in ids])
        out[("full", ds)] = dict(auc=_auc(Y, Sb), f1=micro(Y, Sb >= .5)[2], s=np.mean([B[i]['s'] for i in ids]),
                                 pl_auc=_auc(Y, np.array([[P[i]['p'][l] for l in labels] for i in ids])),
                                 pl_f1=micro(Y, np.array([[P[i]['p'][l] for l in labels] for i in ids]) >= .5)[2],
                                 pl_s=np.mean([P[i]['s'] for i in ids]))
        print(f"  {ds} K={len(labels)}: NPR on all labels AUC {_auc(Y, Sb):.3f} F1 {micro(Y, Sb >= .5)[2]:.3f} "
              f"({np.mean([B[i]['s'] for i in ids]):.1f} s/doc)" + (f"; per-label on all AUC {_auc(Y, np.array([[P[i]['p'][l] for l in labels] for i in ids])):.3f}" if all(i in P for i in ids) else ""))
        for k in KS:
            if not all((i, "npr", k) in R and (i, "perlabel", k) in R for i in ids):
                continue
            rec = np.mean([np.mean([l in R[(i, 'npr', k)]['p'] for l in d['gold']]) for i, d in zip(ids, docs) if d['gold']])
            line = f"    k={k:3d} shortlist recall {rec:.2f} |"
            for m in ("npr", "perlabel"):
                S = np.array([[R[(i, m, k)]["p"].get(l, -1 + 1e-3 * emb[i][l]) for l in labels] for i in ids])
                prf = micro(Y, S >= .5)
                out[("short", ds, k, m)] = dict(auc=_auc(Y, S), prf=prf, recall=rec, s=np.mean([R[(i, m, k)]['s'] for i in ids]))
                line += f" {m}: AUC {_auc(Y, S):.3f} P {prf[0]:.2f} R {prf[1]:.2f} F1 {prf[2]:.3f} {np.mean([R[(i, m, k)]['s'] for i in ids]):.1f} s/doc |"
            print(line)
    short_table(out)
    return out


def short_table(out, path=REPO / "paper" / "tables" / "shortlist.tex"):
    """appendix table: shortlist then score vs NPR on all labels"""
    f = lambda x: f"{x:.3f}".replace("0.", ".", 1)
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{\bno{}} & \multicolumn{2}{c}{Per-label prompts} & \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Labels & Shortlist & recall & AUC & F1 & AUC & F1 & s/doc \\", r"\midrule"]
    for ds, K in (("meurlex127", 127), ("meurlex567", 567)):
        if ("full", ds) not in out:
            continue
        a = out[("full", ds)]
        L.append(f"{K} & all & 1 & {f(a['auc'])} & {f(a['f1'])} & {f(a['pl_auc'])} & {f(a['pl_f1'])} & {a['s']:.1f} / {a['pl_s']:.1f} \\\\")
        for k in KS:
            n, p = out.get(("short", ds, k, "npr")), out.get(("short", ds, k, "perlabel"))
            if n and p:
                L.append(f" & top {k} & {f(n['recall'])} & {f(n['auc'])} & {f(n['prf'][2])} & {f(p['auc'])} & {f(p['prf'][2])} & {n['s']:.1f} / {p['s']:.1f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    path.write_text("\n".join(L) + "\n"); print(f"wrote {path}")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report(); sys.exit()
    run(); report()
    sys.stdout.flush(); os._exit(0)
