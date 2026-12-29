"""Generate-the-list baseline (Ma et al. 2025): the model writes the labels that apply, and the answer is parsed.

Same chat prompt as NPR (system message, text, task, label list); only the instruction differs:
    "Which of these labels apply? List the labels that apply, one per line, exactly as written above. If no label
     applies, answer `none`."
Greedy decoding (temperature 0), at most MAX_NEW = 1024 new tokens; when the cap is hit the last, possibly cut line is
set aside (`cut`), not parsed.
One label per line, not comma-separated, because some label names contain commas
("agriculture, forestry and fisheries").

Parsing is part of the result, so it is strict by default and every repair is counted:
    strict   a line equals a label after normalising case, whitespace, list markers (-, *, 1.), quotes, backticks,
             bold markers and trailing punctuation
    repairs  (1) a line holding several labels joined by commas is split, longest label first;
             (2) `label: yes` / `label: no` lines (the sheet format) count as yes / no;
             (3) a sentence ending in a colon before the labels ("The labels that apply are: joy") is read after it
    fuzzy    an unmatched piece close to exactly one label (difflib ratio >= .9), reported separately, never in the
             strict numbers
    invented pieces matching no label are kept in the record and counted
Decisions = strict + repairs. Scores are 0/1, so AUC is not a ranking; we report micro precision / recall / F1 and the
paired bootstrap difference to NPR at P >= .5 on the same documents.

Records: runs/set_bench_full/<model>/<dataset>_list.jsonl, one line per document, resumable.

    .venv/bin/python -u interp/set_list.py gguf                         # Qwen3.6, all seven label sets
    DATASETS=semeval,goemotions,reuters,eurlex .venv/bin/python -u interp/set_list.py meta-llama/Llama-3.2-3B-Instruct ...
    .venv/bin/python interp/set_list.py report
    N_DOCS=5 SET_OUT=set_list_test .venv/bin/python -u interp/set_list.py gguf          # quick test
"""
import difflib, gc, json, os, re, sys, time
from pathlib import Path
import numpy as np
from setdata import TASKS, load
from setread import chat, enc

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / os.environ.get("SET_OUT", "set_bench_full")
NPR_DIR = REPO / "runs" / "set_bench_full"
ALL = ["semeval", "goemotions", "reuters", "eurlex", "meurlex21", "meurlex127", "meurlex567"]
DATASETS = os.environ.get("DATASETS", ",".join(ALL)).split(",")
N = {"semeval": 200, "goemotions": 200, "reuters": 100, "eurlex": 100, "meurlex21": 100, "meurlex127": 100, "meurlex567": 100}
if "N_DOCS" in os.environ:
    N = dict.fromkeys(N, int(os.environ["N_DOCS"]))
MAX_NEW = int(os.environ.get("MAX_NEW", 1024))
NONE = {"none", "no labels", "no label", "no label applies", "no labels apply", "none of the labels", "none apply", "n/a"}


def list_prompt(tok, text, labels, task):
    user = (f"Text:\n{text}\n\nTask: {task}\nLabels:\n" + "\n".join(f"- {l}" for l in labels) +
            "\n\nWhich of these labels apply? List the labels that apply, one per line, exactly as written above. "
            "If no label applies, answer `none`.")
    return enc(tok, chat(tok, user))


def norm(s):
    s = s.strip().replace("**", "").replace("`", "").replace("“", "").replace("”", "")
    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", s)                # list markers
    s = s.strip().strip("'\"").strip().rstrip(".;:").strip()
    return re.sub(r"\s+", " ", s).lower()


def parse_list(out, labels):
    """-> dict(yes=[labels], repaired=n, fuzzy=[labels], invented=[pieces], none=bool, dup=n)"""
    low = {l.lower(): l for l in labels}
    yes, fuzzy, invented, rep, dup, said_none = [], [], [], 0, 0, False

    def add(l):
        nonlocal dup
        if l in yes:
            dup += 1
        else:
            yes.append(l)

    for line in out.splitlines():
        n = norm(line)
        if not n:
            continue
        if n in NONE:
            said_none = True; continue
        if n in low:
            add(low[n]); continue
        m = re.fullmatch(r"(.+?)\s*:\s*(yes|no)\b.*", n)               # repair 2: sheet format
        if m and m.group(1).strip() in low:
            rep += 1
            if m.group(2) == "yes":
                add(low[m.group(1).strip()])
            continue
        if ":" in n and n.split(":")[0].strip() not in low:            # repair 3: "The labels that apply are: joy"
            tail = parse_list(n.rsplit(":", 1)[1], labels)
            if tail["yes"]:
                rep += 1; [add(l) for l in tail["yes"]]; invented += tail["invented"]; continue
        parts = [norm(p) for p in n.split(",")]                        # repair 1: several labels on one line
        i, pieces = 0, []
        while i < len(parts):
            for j in range(len(parts), i, -1):                         # longest join first (labels with commas)
                cand = ", ".join(parts[i:j])
                if cand in low:
                    pieces.append(("ok", low[cand])); i = j; break
            else:
                pieces.append(("bad", parts[i])); i += 1
        if len(parts) > 1 and any(k == "ok" for k, _ in pieces):
            rep += 1
            for k, v in pieces:
                if k == "ok":
                    add(v)
                elif v:
                    invented.append(v)
            continue
        invented.append(n)
    for v in invented:                                                 # fuzzy: reported, not used
        close = difflib.get_close_matches(v, list(low), n=2, cutoff=0.9)
        if len(close) == 1:
            fuzzy.append(low[close[0]])
    return dict(yes=yes, repaired=rep, fuzzy=fuzzy, invented=invented, none=said_none, dup=dup)


def backend(model_id):
    if model_id == "gguf":
        from set_bench import backend as gguf_backend
        return gguf_backend("gguf")
    from setread import HFBackend
    return HFBackend(model_id), model_id.split("/")[-1]


def run_model(model_id):
    b, name = backend(model_id)
    for ds in DATASETS:
        labels, docs = load(ds); docs = docs[:N[ds]]
        path = OUT / name / f"{ds}_list.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
        done = {d["id"] for d in map(json.loads, open(path))} if path.exists() else set()
        log = open(path, "a"); t0 = time.time()
        for i, doc in enumerate(docs):
            if doc["id"] not in done:
                t1, s0 = time.time(), b.stats["tokens"]
                ids = list_prompt(b.tok, doc["text"], labels, TASKS[ds])
                out, n_new = b.generate(ids, MAX_NEW)
                capped = n_new >= MAX_NEW                              # the last line may be cut mid-label: not parsed
                body, cut = (out.rsplit("\n", 1) if capped and "\n" in out else (out, "")) if capped else (out, "")
                r = parse_list(body, labels)
                log.write(json.dumps(dict(id=doc["id"], gold=doc["gold"], out=out, new_tokens=n_new, capped=capped, cut=cut,
                                          prompt_tokens=len(ids), s=round(time.time() - t1, 3), **r)) + "\n"); log.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(docs):
                print(f"{name:26s} {ds:11s} {i + 1:4d}/{len(docs)}  {(time.time() - t0) / 60:5.1f} min", flush=True)
        log.close()
    del b; gc.collect()
    try:
        import torch; torch.mps.empty_cache()
    except Exception:
        pass


def micro(Y, P):
    tp = (P & Y).sum(); p = tp / max(P.sum(), 1); r = tp / max(Y.sum(), 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


sys.path.insert(0, str(REPO))
from npr import calibrate as npr_cal                                  # the package's cut-off fitting, used as is
MODELS = ["Qwen3.6-35B-A3B-UD-IQ3_S", "Llama-3.2-3B-Instruct", "Qwen3-4B-Instruct-2507", "gemma-3-4b-it"]
SHORT = {"Qwen3.6-35B-A3B-UD-IQ3_S": "Qwen3.6", "Llama-3.2-3B-Instruct": "Llama-3.2-3B", "Qwen3-4B-Instruct-2507": "Qwen3-4B",
         "gemma-3-4b-it": "Gemma-3-4B"}
NAME = {"semeval": "SemEval", "goemotions": "GoEmotions", "reuters": "Reuters", "eurlex": "EUR-LEX", "meurlex21": "MEURLEX L1",
        "meurlex127": "MEURLEX L2", "meurlex567": "MEURLEX L3"}


def analyse(model, ds, reps=1000):
    """list vs NPR on the reported documents. NPR at P >= .5 (raw), and NPR at one cut-off per label set chosen to
    maximise micro F1 on held-out documents (the NPR records after the reported ones, up to document 500)."""
    labels, docs = load(ds); n = N[ds]
    L = {d["id"]: d for d in map(json.loads, open(OUT / model / f"{ds}_list.jsonl"))}
    B = {d["id"]: d for d in map(json.loads, open(NPR_DIR / model / f"{ds}.jsonl")) if d["method"] == "bno"}
    test, held = docs[:n], [d for d in docs[n:500] if d["id"] in B]
    gold = lambda D: np.array([[l in set(d["gold"]) for l in labels] for d in D])
    prob = lambda D: np.array([[B[d["id"]]["p"][l] for l in labels] for d in D])
    Y, S, G = gold(test), prob(test), np.array([[l in set(L[d["id"]]["yes"]) for l in labels] for d in test])
    t = npr_cal.fit([B[d["id"]]["p"] for d in held], [d["gold"] for d in held], labels).threshold
    T = S >= t; H = S >= 0.5
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, n, n) for _ in range(reps)]
    d_raw = [micro(Y[ix], H[ix])[2] - micro(Y[ix], G[ix])[2] for ix in boot]
    d_tun = [micro(Y[ix], T[ix])[2] - micro(Y[ix], G[ix])[2] for ix in boot]
    rec = [L[d["id"]] for d in test]
    return dict(model=model, ds=ds, K=len(labels), docs=n, held=len(held), t=t,
                list=micro(Y, G), npr=micro(Y, H), tuned=micro(Y, T),
                d_raw=(micro(Y, H)[2] - micro(Y, G)[2], *np.percentile(d_raw, [2.5, 97.5])),
                d_tun=(micro(Y, T)[2] - micro(Y, G)[2], *np.percentile(d_tun, [2.5, 97.5])),
                set=G.sum(1).mean(), npr_set=H.sum(1).mean(), gold=Y.sum(1).mean(), one=(G.sum(1) == 1).mean(),
                inv_docs=np.mean([bool(d["invented"]) for d in rec]), inv=np.mean([len(d["invented"]) for d in rec]),
                rep_docs=np.mean([d["repaired"] > 0 for d in rec]), fuzzy=sum(len(d["fuzzy"]) for d in rec),
                capped=np.mean([d["capped"] for d in rec]), new=np.mean([d["new_tokens"] for d in rec]),
                s_list=np.mean([d["s"] for d in rec]), s_npr=np.mean([B[d["id"]]["s"] for d in test]),
                tok_list=np.mean([d["prompt_tokens"] + d["new_tokens"] for d in rec]),
                tok_npr=np.mean([B[d["id"]]["tokens"] for d in test]))


def few_labels(model, ds, sizes=(10, 20, 50), draws=200):
    """the cut-off chosen on only n labelled held-out documents (200 random draws of n), applied to the reported
    documents: {n: (mean F1, 5th pct, 95th pct, share of draws beating the list, median cut-off)}"""
    labels, docs = load(ds); n0 = N[ds]
    L = {d["id"]: d for d in map(json.loads, open(OUT / model / f"{ds}_list.jsonl"))}
    B = {d["id"]: d for d in map(json.loads, open(NPR_DIR / model / f"{ds}.jsonl")) if d["method"] == "bno"}
    test, held = docs[:n0], [d for d in docs[n0:500] if d["id"] in B]
    gold = lambda D: np.array([[l in set(d["gold"]) for l in labels] for d in D])
    prob = lambda D: np.array([[B[d["id"]]["p"][l] for l in labels] for d in D])
    Y, S = gold(test), prob(test)
    f_list = micro(Y, np.array([[l in set(L[d["id"]]["yes"]) for l in labels] for d in test]))[2]
    hs, hg = [B[d["id"]]["p"] for d in held], [d["gold"] for d in held]
    rng = np.random.default_rng(0); out = {}
    for n in [k for k in sizes if k < len(held)] + [len(held)]:
        F, T = [], []
        for _ in range(draws if n < len(held) else 1):
            ix = rng.choice(len(held), n, replace=False)
            t = npr_cal.fit([hs[i] for i in ix], [hg[i] for i in ix], labels).threshold
            F.append(micro(Y, S >= t)[2]); T.append(t)
        F = np.array(F)
        out[n] = (F.mean(), np.percentile(F, 5), np.percentile(F, 95), (F > f_list).mean(), float(np.median(T)))
    return f_list, micro(Y, S >= 0.5)[2], out


def rows():
    return [analyse(m, ds) for m in MODELS for ds in ALL if (OUT / m / f"{ds}_list.jsonl").exists()
            and sum(1 for _ in open(OUT / m / f"{ds}_list.jsonl")) >= N[ds]]


def report():
    R = rows()
    for r in R:
        sig = lambda d: "*" if d[1] > 0 or d[2] < 0 else " "
        print(f"{SHORT[r['model']]:12s} {NAME[r['ds']]:10s} K={r['K']:3d} | list F1 {r['list'][2]:.3f} (P {r['list'][0]:.2f} R {r['list'][1]:.2f}, "
              f"{r['set']:.1f}/doc, gold {r['gold']:.1f}) | NPR@.5 {r['npr'][2]:.3f} {r['d_raw'][0]:+.3f}{sig(r['d_raw'])} | "
              f"NPR@{r['t']:.4g} {r['tuned'][2]:.3f} {r['d_tun'][0]:+.3f}{sig(r['d_tun'])} "
              f"[{r['d_tun'][1]:+.3f},{r['d_tun'][2]:+.3f}] | invented {r['inv_docs']:.0%} repaired {r['rep_docs']:.0%} "
              f"capped {r['capped']:.0%} | s {r['s_list']:.2f} vs {r['s_npr']:.2f}")
    table(R); few_table(R)
    return R


def _n(x, d=3):
    """.633 / $-$.028 style, as the other tables"""
    s = f"{x:.{d}f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def table(R, out=REPO / "paper" / "tables" / "listgen.tex"):
    """appendix table: generated list vs NPR (raw, and with a cut-off chosen on held-out documents)"""
    sig = lambda d: "$^*$" if d[1] > 0 or d[2] < 0 else ""
    dd = lambda d: ("+" if d[0] >= 0 else "") + _n(d[0]) + sig(d)
    lines = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
             r" & & \multicolumn{5}{c}{Generated list} & \multicolumn{2}{c}{\bno{}, $P\ge.5$} & \multicolumn{2}{c}{\bno{}, held-out cut-off} \\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"Model & Dataset ($K$) & labels (gold) & invented & capped & tokens & F1 & F1 & $\Delta$ & F1 ($t$) & $\Delta$ \\",
             r"\midrule"]
    prev = None
    for r in R:
        if prev and prev != r["model"]:
            lines.append(r"\midrule")
        lo = np.log(r["t"]) - np.log1p(-r["t"])
        lines.append(f"{SHORT[r['model']] if prev != r['model'] else ''} & {NAME[r['ds']]} ({r['K']}) & {r['set']:.1f} ({r['gold']:.1f}) & "
                     f"{100 * r['inv_docs']:.0f}\\% & {100 * r['capped']:.0f}\\% & {r['new']:.0f} & {_n(r['list'][2])} & {_n(r['npr'][2])} & "
                     f"{dd(r['d_raw'])} & {_n(r['tuned'][2])} ({lo:+.1f}) & {dd(r['d_tun'])} \\\\".replace("(+", "(").replace("(-", "($-$"))
        prev = r["model"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def few_table(R, out=REPO / "paper" / "tables" / "listfew.tex"):
    """appendix table: F1 of NPR with the cut-off chosen on n labelled documents (mean over 200 draws, 5th-95th pct)"""
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Model & Dataset & list & $P\ge.5$ & $n{=}10$ & $n{=}20$ & $n{=}50$ & all held-out \\", r"\midrule"]
    prev = None
    for r in R:
        if prev and prev != r["model"]:
            lines.append(r"\midrule")
        fl, f5, res = few_labels(r["model"], r["ds"]); full = res[max(res)]
        cell = lambda v: f"{_n(v[0])} \\tiny[{_n(v[1], 2)}, {_n(v[2], 2)}]"
        lines.append(f"{SHORT[r['model']] if prev != r['model'] else ''} & {NAME[r['ds']]} & {_n(fl)} & {_n(f5)} & "
                     + " & ".join(cell(res[n]) for n in (10, 20, 50)) + f" & {_n(full[0])} ({max(res)}) \\\\")
        prev = r["model"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report(); sys.exit()
    if sys.argv[1:] == ["few"]:
        for m in MODELS:
            for ds in ALL:
                f = OUT / m / f"{ds}_list.jsonl"
                if not f.exists() or sum(1 for _ in open(f)) < N[ds]:
                    continue
                fl, f5, res = few_labels(m, ds)
                print(f"{SHORT[m]:12s} {NAME[ds]:10s} list {fl:.3f}  NPR@.5 {f5:.3f} | " + "  ".join(
                    f"n={n}: {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}] win {v[3]:.0%}" for n, v in res.items()))
        sys.exit()
    for m in sys.argv[1:]:
        t0 = time.time()
        try:
            run_model(m)
            print(f"=== {m} done in {(time.time() - t0) / 3600:.2f} h", flush=True)
        except Exception as e:
            print(f"=== {m} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
    sys.stdout.flush()
    os._exit(0)                                               # skip llama.cpp's Metal teardown, which aborts on exit
