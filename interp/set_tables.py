"""Every number in the paper, computed from the raw records (runs/set_bench_full/<model>/<dataset>.jsonl and
runs/set_bench_full/baselines/<dataset>.jsonl), so nothing is transcribed by hand.

    -> paper/numbers.json        all metrics, CIs and the series the figures plot (interp/set_figures.py)
    -> paper/tables/*.tex        LaTeX tables included by paper/main.tex

Documents: per dataset the first N (semeval/goemotions 200, others 100) of the shared Random(0) shuffle, i.e. the
documents every ablation and baseline ran on. Macro AUC is over labels with a positive and a negative among them.
CIs: 1000 bootstrap resamples of documents (the same resamples for every method), 95% percentile; paired CIs for
differences with NPR use the same resamples. P(yes) >= 0.5 for sets; raw outputs, no calibration.

    .venv/bin/python interp/set_tables.py
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from setdata import load

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "runs" / "set_bench_full"                  # full precision (runs/set_bench rounded P(yes) to 5 decimals)
PAPER = REPO / "paper"; (PAPER / "tables").mkdir(parents=True, exist_ok=True)
DATASETS = ["semeval", "goemotions", "reuters", "eurlex", "meurlex21", "meurlex127", "meurlex567"]
N = {"semeval": 200, "goemotions": 200, "reuters": 100, "eurlex": 100, "meurlex21": 100, "meurlex127": 100, "meurlex567": 100}
NAME = {"semeval": "SemEval E-c", "goemotions": "GoEmotions", "reuters": "Reuters", "eurlex": "EUR-LEX",
        "meurlex21": "MultiEURLEX L1", "meurlex127": "MultiEURLEX L2", "meurlex567": "MultiEURLEX L3"}
MODELS = {"Qwen3.6-35B-A3B-UD-IQ3_S": "Qwen3.6-35B-A3B (3-bit)", "Qwen3-4B-Instruct-2507": "Qwen3-4B",
          "Llama-3.2-3B-Instruct": "Llama-3.2-3B", "gemma-3-4b-it": "Gemma-3-4B"}
BIG = "Qwen3.6-35B-A3B-UD-IQ3_S"
REPS = 1000


def ranks(s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    top = np.cumsum(cnt)
    return ((top - cnt + 1 + top) / 2)[inv]


def label_aucs(Y, S):
    """per-label rank AUC (nan where a label has one class only)"""
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        y = Y[:, j]; n1 = y.sum(); n0 = len(y) - n1
        if n1 and n0:
            out[j] = (ranks(S[:, j])[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def macro_auc(Y, S):
    return float(np.nanmean(label_aucs(Y, S)))


def micro_f1(Y, S):
    P = S >= 0.5
    return float(2 * (P & Y).sum() / max(P.sum() + Y.sum(), 1))


def micro_pr(Y, S):
    """micro precision and recall at P(yes) >= 0.5"""
    P = S >= 0.5; tp = (P & Y).sum()
    return float(tp / max(P.sum(), 1)), float(tp / max(Y.sum(), 1))


def records(ds):
    """{(model, method): {doc id: record}} for one dataset"""
    R = defaultdict(dict)
    for m in MODELS:
        f = BENCH / m / f"{ds}.jsonl"
        if f.exists():
            for d in map(json.loads, open(f)):
                R[(m, d["method"])][d["id"]] = d
    f = BENCH / "baselines" / f"{ds}.jsonl"
    for d in map(json.loads, open(f)):
        R[("baseline", d["method"])][d["id"]] = d
    f = BENCH / BIG / f"{ds}_ctn.jsonl"                        # Compare-to-None (interp/set_extra.py)
    if f.exists():
        for d in map(json.loads, open(f)):
            R[(BIG, "ctn")][d["id"]] = d
    return R


def main():
    rng = np.random.default_rng(0)
    out = {"datasets": {}, "cascade": {}, "position": {}}
    for ds in DATASETS:
        labels, docs = load(ds)
        docs = docs[:N[ds]]; ids = [d["id"] for d in docs]
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        boot = [rng.integers(0, len(ids), len(ids)) for _ in range(REPS)]
        R = records(ds)
        res, S_of = {}, {}
        for (m, meth), P in R.items():
            if not all(i in P for i in ids):
                continue
            S = np.array([[P[i]["p"][l] for l in labels] for i in ids]); S_of[(m, meth)] = S
            bs = [macro_auc(Y[b], S[b]) for b in boot]
            res[f"{m}|{meth}"] = dict(
                auc=macro_auc(Y, S), auc_ci=list(np.percentile(bs, [2.5, 97.5])), _boot=bs,
                f1=None if meth == "emb" else micro_f1(Y, S),
                prec=None if meth == "emb" else micro_pr(Y, S)[0], rec=None if meth == "emb" else micro_pr(Y, S)[1],
                size=None if meth == "emb" else float((S >= .5).sum(1).mean()),
                passes=float(np.mean([P[i].get("passes", 1) for i in ids])),
                tokens=float(np.mean([P[i]["tokens"] for i in ids])) if "tokens" in P[ids[0]] else None,
                sec=float(np.mean([P[i]["s"] for i in ids])))
        for k, r in res.items():                              # paired difference with the same model's NPR
            m = k.split("|")[0]
            ref = res.get(f"{m}|bno") if m != "baseline" else res.get(f"{BIG}|bno")
            if ref and k != f"{m}|bno":
                d = np.array(ref["_boot"]) - np.array(r["_boot"])
                r["bno_minus"] = ref["auc"] - r["auc"]; r["bno_minus_ci"] = list(np.percentile(d, [2.5, 97.5]))
        for r in res.values():
            del r["_boot"]
        J = {m: S_of.get((m, "jacobi")) for m in MODELS}
        for m in MODELS:
            if (m, "bno") in S_of and J[m] is not None:
                same = (S_of[(m, "bno")] >= .5) == (J[m] >= .5)
                res[f"{m}|bno"]["agree_jacobi"] = float(same.mean())
                res[f"{m}|jacobi"]["iters"] = float(np.mean([R[(m, "jacobi")][i]["iters"] for i in ids]))
        out["datasets"][ds] = dict(name=NAME[ds], K=len(labels), docs=len(ids), gold=float(Y.sum(1).mean()),
                                   chance_prec=float(Y.mean()),                    # precision of a random yes
                                   n_auc_labels=int(np.sum(~np.isnan(label_aucs(Y, Y.astype(float))))), res=res)
        # cascade: yes-rate by position in the (fixed) label list, deciles, NPR vs Jacobi
        for m in MODELS:
            for meth in ("bno", "jacobi"):
                if (m, meth) in S_of:
                    yes = (S_of[(m, meth)] >= .5).mean(0)
                    out["cascade"].setdefault(ds, {})[f"{m}|{meth}"] = [float(x.mean()) for x in np.array_split(yes, 10)]
        print(f"{ds:11s} K={len(labels):3d} docs={len(ids)}  methods={len(res)}", flush=True)
    prev = json.load(open(PAPER / "numbers.json")) if (PAPER / "numbers.json").exists() else {}
    prev.update(out)                                          # keep sections other scripts write (rank, quant, ...)
    json.dump(prev, open(PAPER / "numbers.json", "w"), indent=1)
    tables(out)


def fmt(r, key="auc", ci=True):
    if r is None:
        return "--"
    s = f"{r[key]:.3f}"
    return s + (f"\\,{{\\scriptsize[{r[key + '_ci'][0]:.2f},{r[key + '_ci'][1]:.2f}]}}" if ci else "")


def tables(out):
    D = out["datasets"]
    # main: Qwen3.6 + baselines, macro AUC [CI], every dataset
    # rows grouped as: the answer sheet (ours: NPR and other ways to fill / read the sheet, Sec. 2) | baselines (Sec. 3)
    groups = [("\\shortstack[l]{\\textit{Answer sheet}\\\\\\textit{(ours)}}",
               [(BIG, "bno", "NPR (ours), 1 pass", "\\bno{} (pre-filled `no')", "1"),
                (BIG, "ph_unknown", "Pre-filled `unknown'", "Pre-filled `unknown' (YOFO)", "1"),
                (BIG, "jacobi", "Jacobi", "Jacobi (own answers)", "2.2--4.7"),
                (BIG, "iso", "Isolated lines, $K$", "Isolated lines", "$K$")]),
              ("\\textit{Baselines}",
               [(BIG, "perlabel", "Per-label prompts, $K$", "Per-label prompts", "$K$"),
                (BIG, "ctn", "Compare-to-None, 1", "Compare-to-None", "1"),
                ("baseline", "nli", "Zero-shot NLI, $K$", "Zero-shot NLI", "$K$"),
                ("baseline", "emb", "Embedding sim., 1", "Embedding similarity", "1")])]
    cols = [c[:3] for _, g in groups for c in g]
    L = ["\\begin{tabular}{llc" + "c" * len(DATASETS) + "}", "\\toprule",
         "\\multicolumn{2}{l}{Method} & Passes & " + " & ".join(f"{D[d]['name']}" for d in DATASETS) + " \\\\",
         " & & & " + " & ".join(f"$K$={D[d]['K']}" for d in DATASETS) + " \\\\", "\\midrule"]
    best = [max((D[d]["res"][f"{mm}|{mt}"]["auc"] for mm, mt, _ in cols if f"{mm}|{mt}" in D[d]["res"]), default=0) for d in DATASETS]
    for gi, (gname, g) in enumerate(groups):
        for ri, (m, meth, _, lab, passes) in enumerate(g):
            row = [D[d]["res"].get(f"{m}|{meth}") for d in DATASETS]
            cells = ["--" if r is None else (f"\\textbf{{{r['auc']:.3f}}}" if abs(r["auc"] - b) < 1e-9 else f"{r['auc']:.3f}") for r, b in zip(row, best)]
            head = f"\\multirow{{{len(g)}}}{{*}}{{{gname}}}" if ri == 0 else ""
            L.append(f"{head} & {lab} & {passes} & " + " & ".join(cells) + " \\\\")
        if gi < len(groups) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(PAPER / "tables" / "main_auc.tex", "w").write("\n".join(L) + "\n")

    # CI + set size for every method (appendix): dataset as a multirow, method names as in Table 1, 3-decimal CIs
    short = {c[1]: c[3] for _, g in groups for c in g}
    L = ["\\begin{tabular}{llccc}", "\\toprule", "Dataset & Method & Macro AUC [95\\% CI] & Micro-F1 & $|\\hat{Y}|$ / $|Y|$ \\\\", "\\midrule"]
    for d in DATASETS:
        rows = [(meth, D[d]["res"].get(f"{m}|{meth}")) for m, meth, _ in cols]
        rows = [(meth, r) for meth, r in rows if r is not None]
        for k, (meth, r) in enumerate(rows):
            f1 = "--" if r["f1"] is None else f"{r['f1']:.3f}"
            size = "--" if r["size"] is None else f"{r['size']:.1f} / {D[d]['gold']:.1f}"
            ci = f"{r['auc']:.3f}\\,{{\\scriptsize[{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}]}}"
            head = f"\\multirow{{{len(rows)}}}{{*}}{{{D[d]['name']}}}" if k == 0 else ""
            L.append(f"{head} & {short[meth]} & {ci} & {f1} & {size} \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"; L.append("\\end{tabular}")
    open(PAPER / "tables" / "ci_qwen36.tex", "w").write("\n".join(L) + "\n")

    # small models: NPR vs per-label vs Jacobi, AUC and set size (appendix)
    small = [m for m in MODELS if m != BIG]
    L = ["\\begin{tabular}{ll" + "c" * 4 + "}", "\\toprule",
         "Model & Method & " + " & ".join(D[d]["name"] for d in DATASETS[:4]) + " \\\\", "\\midrule"]
    for m in small:
        for meth, lab in (("bno", "\\bno{}"), ("jacobi", "Jacobi"), ("iso", "Isolated lines"), ("perlabel", "Per-label prompts"),
                          ("ph_unknown", "Pre-filled `unknown'"), ("ph_q", "Pre-filled `?'"), ("blank", "Blank"), ("ph_yes", "Pre-filled `yes'")):
            cells = []
            for d in DATASETS[:4]:
                r = D[d]["res"].get(f"{m}|{meth}")
                cells.append("--" if r is None else f"{r['auc']:.3f} ({r['size']:.1f})")
            L.append(f"{MODELS[m] if meth == 'bno' else ''} & {lab} & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"; L.append("\\end{tabular}")
    open(PAPER / "tables" / "small_models.tex", "w").write("\n".join(L) + "\n")

    # cost on Qwen3.6: tokens processed and seconds per document; Jacobi also passes
    L = ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
         "Dataset ($K$) & \\multicolumn{2}{c}{\\bno{} (1 pass)} & \\multicolumn{2}{c}{Isolated lines ($K$)} & \\multicolumn{2}{c}{Per-label prompts ($K$)} & \\multicolumn{3}{c}{Jacobi} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}",
         " & tokens & s & tokens & s & tokens & s & passes & tokens & s \\\\", "\\midrule"]
    for d in DATASETS:
        b, i_, p, j = (D[d]["res"].get(f"{BIG}|{x}") for x in ("bno", "iso", "perlabel", "jacobi"))
        L.append(f"{D[d]['name']} ({D[d]['K']}) & {b['tokens']:.0f} & {b['sec']:.1f} & {i_['tokens']:.0f} & {i_['sec']:.1f} & "
                 f"{p['tokens']:.0f} & {p['sec']:.1f} & {j['iters']:.1f} & {j['tokens']:.0f} & {j['sec']:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(PAPER / "tables" / "cost.tex", "w").write("\n".join(L) + "\n")


ARXIV = [("bno", "\\bno{} (ours)", "1"), ("perlabel", "Per-label prompts (baseline)", "$K$"),
         ("nli", "Zero-shot NLI (baseline)", "$K$"), ("emb", "Embedding similarity (baseline)", "1")]          # below the first row: the three baselines


def arxiv():
    """arXiv cs (40 labels, 200 papers): label names vs names + official descriptions -> numbers.json["arxiv"], tables/arxiv.tex.
    Macro AUC over all labels with a positive, and over labels with >= 5 positive papers; paired CI vs NPR with names."""
    labels, docs = load("arxiv")
    docs = docs[:200]; ids = [d["id"] for d in docs]
    Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
    m5 = Y.sum(0) >= 5
    rng = np.random.default_rng(0); boot = [rng.integers(0, len(ids), len(ids)) for _ in range(REPS)]
    def mauc(Yb, Sb, mask=None):
        a = label_aucs(Yb, Sb)
        return float(np.nanmean(a if mask is None else a[mask]))
    S, sec = {}, {}
    for ds, form in (("arxiv", "names"), ("arxivdesc", "desc")):
        for f in (BENCH / BIG / f"{ds}.jsonl", BENCH / "baselines" / f"{ds}.jsonl"):
            R = defaultdict(dict)
            for d in map(json.loads, open(f)):
                R[d["method"]][d["id"]] = d
            for meth, P in R.items():
                S[(meth, form)] = np.array([[P[i]["p"][l] for l in labels] for i in ids])
                sec[(meth, form)] = float(np.mean([P[i]["s"] for i in ids]))
    ref = S[("bno", "names")]; ref_b = [mauc(Y[b], ref[b]) for b in boot]
    res = {}
    for meth, _, _ in ARXIV:
        for form in ("names", "desc"):
            X = S[(meth, form)]; xb = [mauc(Y[b], X[b]) for b in boot]
            r = dict(auc=mauc(Y, X), auc_ci=list(np.percentile(xb, [2.5, 97.5])), auc5=mauc(Y, X, m5), sec=sec[(meth, form)],
                     f1=None if meth == "emb" else micro_f1(Y, X), size=None if meth == "emb" else float((X >= .5).sum(1).mean()),
                     prec=None if meth == "emb" else micro_pr(Y, X)[0], rec=None if meth == "emb" else micro_pr(Y, X)[1])
            if (meth, form) != ("bno", "names"):
                r["minus_bno"] = r["auc"] - mauc(Y, ref)
                r["minus_bno_ci"] = list(np.percentile(np.array(xb) - np.array(ref_b), [2.5, 97.5]))
            if meth != "bno":                                 # vs NPR given the same label form
                fb = res[f"bno|{form}"]
                r["minus_bno_form"] = r["auc"] - fb["auc"]
                r["minus_bno_form_ci"] = list(np.percentile(np.array(xb) - np.array(fb["_b"]), [2.5, 97.5]))
            r["_b"] = xb
            res[f"{meth}|{form}"] = r
    for r in res.values():
        del r["_b"]
    out = dict(K=len(labels), docs=len(ids), gold=float(Y.sum(1).mean()), chance_prec=float(Y.mean()), n_auc_labels=int((Y.sum(0) > 0).sum()),
               n_auc5_labels=int(m5.sum()), res=res)
    num = json.load(open(PAPER / "numbers.json")); num["arxiv"] = out
    json.dump(num, open(PAPER / "numbers.json", "w"), indent=1)
    arxiv_table(out)
    print("arxiv:", {k: round(v["auc"], 3) for k, v in res.items()})


def arxiv_table(out):
    """tables/arxiv.tex from numbers.json["arxiv"]: NPR, then the baselines below a rule, with forward passes"""
    res = out["res"]
    L = ["\\begin{tabular}{lccccccccc}", "\\toprule",
         " & & \\multicolumn{4}{c}{Label names} & \\multicolumn{4}{c}{Names + descriptions} \\\\",
         "Method & Passes & AUC & AUC$_{\\ge5}$ & P & R & AUC & AUC$_{\\ge5}$ & P & R \\\\", "\\midrule"]
    best = {f: max(res[f"{m}|{f}"]["auc"] for m, _, _ in ARXIV) for f in ("names", "desc")}
    for k, (meth, lab, passes) in enumerate(ARXIV):
        cells = []
        for form in ("names", "desc"):
            r = res[f"{meth}|{form}"]
            a = f"{r['auc']:.3f}"
            pr = ["--", "--"] if r["prec"] is None else [f"{r['prec']:.2f}", f"{r['rec']:.2f}"]
            cells += [f"\\textbf{{{a}}}" if abs(r["auc"] - best[form]) < 1e-9 else a, f"{r['auc5']:.3f}", *pr]
        L.append(f"{lab} & {passes} & " + " & ".join(cells) + " \\\\")
        if k == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(PAPER / "tables" / "arxiv.tex", "w").write("\n".join(L) + "\n")


def prompt_table():
    """NPR with vs without Jev's system prompt (paper/prompt_choice.json, interp/set_promptcmp.py) -> tables/prompt.tex"""
    pc = json.load(open(PAPER / "prompt_choice.json"))
    R = {(r["ds"], r["split"]): r for r in pc["rows"]}
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{3}{c}{Held-out documents (choice)} & \\multicolumn{3}{c}{Reported documents} \\\\",
         "Dataset & jevify & none & $\\Delta$ [95\\% CI] & jevify & none & $\\Delta$ [95\\% CI] \\\\", "\\midrule"]
    for ds in DATASETS:
        d, e = R[(ds, "dev")], R[(ds, "eval")]
        L.append(f"{NAME[ds]} & {d['jev']:.3f} & {d['none']:.3f} & {d['none'] - d['jev']:+.3f} {{\\scriptsize[{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}]}} & "
                 f"{e['jev']:.3f} & {e['none']:.3f} & "
                 f"{e['none'] - e['jev']:+.3f} {{\\scriptsize[{e['ci'][0]:+.3f},{e['ci'][1]:+.3f}]}} \\\\")
    m = pc["dev_mean"]
    L += ["\\midrule", f"Mean & {m['jev']:.3f} & {m['none']:.3f} & {m['none'] - m['jev']:+.3f} & & & \\\\", "\\bottomrule", "\\end{tabular}"]
    open(PAPER / "tables" / "prompt.tex", "w").write("\n".join(L) + "\n")


SHEET = [("bno", "dataset order", "\\texttt{no}, dataset order (\\bno)"), ("alpha", "order", "\\texttt{no}, alphabetical order"),
         ("rev", "order", "\\texttt{no}, reversed order"), ("note_no", "note", "\\texttt{no} + ``placeholder, not an answer''"),
         ("note_q", "note", "\\texttt{?} + ``placeholder, not an answer''"), ("ph_unknown", "bench", "\\texttt{unknown}"),
         ("ab_B", "note", "codes A/B, pre-filled \\texttt{B}"), ("ab_A", "note", "codes A/B, pre-filled \\texttt{A}"),
         ("ph_yes", "note", "\\texttt{yes}"), ("nolist", "note", "\\texttt{no}, labels not listed in the prompt")]


def logit(p):
    with np.errstate(divide="ignore"):                        # P = 0 in a few records copied from the rounded run
        return np.log(p) - np.log1p(-p)


def sheet():
    """What fills the sheet, Qwen3.6 on MultiEURLEX L2/L3 (first 100 documents): label order (interp/set_order.py),
    placeholder note and answer codes (interp/set_note.py) -> numbers.json["sheet"], tables/sheet.tex.
    Position effect: within the same document and label, log-odds of P(yes) regressed on the label's relative position
    (0 = first line, 1 = last) over the three orders (dataset, alphabetical, reversed); CI from 1000 document resamples.
    Label effect: SD over labels (>= 3 gold documents) of a label's mean gold log-odds over the three orders.
    Small models: label order on EUR-LEX and Reuters (dataset / alphabetical / reversed / per-document shuffle)."""
    out = {}
    for ds in ("meurlex127", "meurlex567"):
        labels, docs = load(ds)
        docs = docs[:100]; K = len(labels)
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        R = defaultdict(dict)
        for f in (f"{ds}.jsonl", f"{ds}_order.jsonl", f"{ds}_note.jsonl"):
            for d in map(json.loads, open(BENCH / BIG / f)):
                R[d["method"]][d["id"]] = d["p"]
        S = {m: np.array([[R[m][d["id"]][l] for l in labels] for d in docs]) for m, _, _ in SHEET}
        pos = {"bno": np.arange(K), "rev": np.arange(K)[::-1],                 # line of each label (dataset order)
               "alpha": np.argsort(np.argsort([l.lower() for l in labels], kind="stable"))}
        res = {}
        for m, _, _ in SHEET:
            L = logit(S[m])
            lines = np.argsort(pos.get(m, pos["bno"]))                             # label columns in sheet order
            res[m] = dict(auc=macro_auc(Y, S[m]), size=float((S[m] >= .5).sum(1).mean()), f1=micro_f1(Y, S[m]),
                          gold_med=float(np.median(L[Y])), other_med=float(np.median(L[~Y])),
                          gold_fifths=[float(L[:, j][Y[:, j]].mean()) for j in np.array_split(lines, 5)])
        x = np.stack([pos[m] / (K - 1) for m in pos]); x = x - x.mean(0)      # orders x labels, centred per label
        L = np.stack([logit(S[m]) for m in pos]); L = L - L.mean(0)            # orders x docs x labels
        slope = {}
        rng = np.random.default_rng(0)
        boot = [rng.integers(0, len(docs), len(docs)) for _ in range(REPS)]
        for who, mask in (("gold", Y), ("all", np.ones_like(Y))):
            sxy = np.einsum("ol,odl,dl->d", x, L, mask); sxx = (x ** 2).sum(0) @ mask.T
            slope[who] = dict(est=float(sxy.sum() / sxx.sum()),
                              ci=list(np.percentile([sxy[b].sum() / sxx[b].sum() for b in boot], [2.5, 97.5])))
        Lm = np.mean([logit(S[m]) for m in pos], 0)
        lab = [Lm[:, j][Y[:, j]].mean() for j in range(K) if Y[:, j].sum() >= 3]
        out[ds] = dict(K=K, gold=float(Y.sum(1).mean()), res=res, slope=slope, label_sd=float(np.std(lab)), n_labels=len(lab))
    small = {}
    for m in MODELS:
        if m == BIG:
            continue
        for ds in ("eurlex", "reuters"):
            labels, docs = load(ds)
            docs = docs[:100]
            Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
            R = defaultdict(dict)
            for f, ren in ((f"{ds}.jsonl", {"bno": "dataset", "order": "shuffled"}), (f"{ds}_order.jsonl", None)):
                for d in map(json.loads, open(BENCH / m / f)):
                    k = ren.get(d["method"]) if ren else d["method"]
                    if k:
                        R[k][d["id"]] = d["p"]
            small[f"{m}|{ds}"] = {k: macro_auc(Y, np.array([[P[d["id"]][l] for l in labels] for d in docs])) for k, P in R.items()
                                  if all(d["id"] in P for d in docs)}
    out["small_order"] = small
    num = json.load(open(PAPER / "numbers.json")); num["sheet"] = out
    json.dump(num, open(PAPER / "numbers.json", "w"), indent=1)
    T = ["\\begin{tabular}{lcccc}", "\\toprule",
         " & \\multicolumn{2}{c}{L2, $K$=127} & \\multicolumn{2}{c}{L3, $K$=567} \\\\",
         f"Pre-filled answer & AUC & $|\\hat{{Y}}|$ (gold {out['meurlex127']['gold']:.1f}) & AUC & $|\\hat{{Y}}|$ (gold {out['meurlex567']['gold']:.1f}) \\\\",
         "\\midrule"]
    for i, (m, _, lab) in enumerate(SHEET):
        if i in (3, 6, 9):
            T.append("\\midrule")
        a, b = out["meurlex127"]["res"][m], out["meurlex567"]["res"][m]
        T.append(f"{lab} & {a['auc']:.3f} & {a['size']:.1f} & {b['auc']:.3f} & {b['size']:.1f} \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]
    open(PAPER / "tables" / "sheet.tex", "w").write("\n".join(T) + "\n")
    for ds in ("meurlex127", "meurlex567"):
        o = out[ds]
        print(ds, {m: (round(r["auc"], 3), round(r["size"], 2)) for m, r in o["res"].items()})
        print("   slope", {w: (round(s["est"], 2), [round(c, 2) for c in s["ci"]]) for w, s in o["slope"].items()},
              "label sd", round(o["label_sd"], 2), o["n_labels"])
        print("   fifths", {m: [round(v, 1) for v in o["res"][m]["gold_fifths"]] for m in ("bno", "alpha", "rev")})
        print("   medians", {m: (round(o["res"][m]["gold_med"], 1), round(o["res"][m]["other_med"], 1)) for m in ("bno", "ph_yes", "ab_A")})
    print("small order", {k: {m: round(v, 3) for m, v in d.items()} for k, d in small.items()})


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["main", "arxiv", "prompt", "sheet"]  # main takes > 10 min (bootstrap at K = 567)
    if "main" in parts:
        main()
    if "arxiv" in parts:
        arxiv()
    if "prompt" in parts:
        prompt_table()
    if "sheet" in parts:
        sheet()
