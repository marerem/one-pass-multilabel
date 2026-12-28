"""Paper figures from paper/numbers.json (written by interp/set_tables.py) -> paper/figures/*.pdf

    scaling.pdf      macro AUC, and precision / recall at 0.5, vs number of labels (MultiEURLEX levels 1-3, same documents), Qwen3.6
    cascade.pdf      yes-rate along the label list, B-no vs Jacobi (own answers), Reuters and EUR-LEX
    placeholder.pdf  what fills the answer slots: macro AUC and predicted/gold set size, 4 datasets

    .venv/bin/python interp/set_figures.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"; (PAPER / "figures").mkdir(parents=True, exist_ok=True)
NUM = json.load(open(PAPER / "numbers.json"))
D = NUM["datasets"]
BIG = "Qwen3.6-35B-A3B-UD-IQ3_S"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]      # categorical slots 1-4, fixed order
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = 3.15                                                  # ACL column width, inches

plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 1.5, "lines.markersize": 4.5, "legend.frameon": False, "pdf.fonttype": 42})


def scaling():
    """left: macro AUC (ranking); right: micro precision and recall at P(yes) >= 0.5 (decisions), with the precision
    of a random yes (share of gold label slots)"""
    levels = ["meurlex21", "meurlex127", "meurlex567"]
    K = [D[d]["K"] for d in levels]
    rows = [(f"{BIG}|bno", "B-no (ours)"), (f"{BIG}|perlabel", "Per-label prompts (baseline)"),
            ("baseline|emb", "Embedding similarity (baseline)"), ("baseline|nli", "Zero-shot NLI (baseline)")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 2.35), gridspec_kw=dict(wspace=0.42))
    for (key, lab), c in zip(rows, SERIES):
        y = [D[d]["res"][key]["auc"] for d in levels]
        lo = [D[d]["res"][key]["auc_ci"][0] for d in levels]; hi = [D[d]["res"][key]["auc_ci"][1] for d in levels]
        ax.fill_between(K, lo, hi, color=c, alpha=0.12, linewidth=0)
        ax.plot(K, y, color=c, marker="o", markeredgecolor="white", markeredgewidth=0.8, label=lab)
    for (key, _), c in zip(rows[:2], SERIES):
        bx.plot(K, [D[d]["res"][key]["prec"] for d in levels], color=c, marker="o", markeredgecolor="white", markeredgewidth=0.8)
        bx.plot(K, [D[d]["res"][key]["rec"] for d in levels], color=c, marker="s", markeredgecolor="white", markeredgewidth=0.8, linestyle="--")
    bx.plot(K, [D[d]["chance_prec"] for d in levels], color=INK2, linestyle=":", linewidth=1.2)
    for a in (ax, bx):
        a.set_xscale("log"); a.set_xticks(K); a.set_xticklabels([str(k) for k in K]); a.minorticks_off()
        a.set_xlabel("number of labels $K$")
    ax.set_ylabel("macro AUC (ranking)"); bx.set_ylabel("at $P\\geq0.5$ (decisions)")
    bx.set_ylim(0, 0.75)
    from matplotlib.lines import Line2D
    style = [Line2D([], [], color=INK2, marker="o", label="precision"), Line2D([], [], color=INK2, marker="s", linestyle="--", label="recall"),
             Line2D([], [], color=INK2, linestyle=":", label="chance prec.")]
    bx.legend(handles=style, loc="upper right", fontsize=5.6, handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, handlelength=1.8)
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.17, top=0.79, wspace=0.45)
    fig.savefig(PAPER / "figures" / "scaling.pdf", bbox_inches="tight", pad_inches=0.02)


def cascade():
    """yes-rate by position in the (fixed) label list, deciles: Jacobi (own answers) vs B-no, four models, with the share
    of gold labels per decile as a reference (so label-frequency spikes are not mistaken for a cascade)"""
    from setdata import load
    models = [("Llama-3.2-3B-Instruct", "Llama-3.2-3B"), ("Qwen3-4B-Instruct-2507", "Qwen3-4B"), ("gemma-3-4b-it", "Gemma-3-4B"),
              (BIG, "Qwen3.6-35B")]
    fig, axes = plt.subplots(1, 2, figsize=(COL * 2, 2.0), sharey=True)
    for ax, ds in zip(axes, ["reuters", "eurlex"]):
        C = NUM["cascade"][ds]
        labels, docs = load(ds); docs = docs[:100]
        Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
        gold = [float(x.mean()) for x in np.array_split(Y.mean(0), 10)]
        x = np.arange(1, 11)
        for (m, lab), c in zip(models, SERIES):
            ax.plot(x, C[f"{m}|jacobi"], color=c, marker="o", markeredgecolor="white", markeredgewidth=0.8, label=f"{lab}, Jacobi")
            ax.plot(x, C[f"{m}|bno"], color=c, linestyle=(0, (3, 2)), linewidth=1.2, label=f"{lab}, B-no")
        ax.plot(x, gold, color=INK2, linestyle=":", linewidth=1.3, label="gold labels")
        ax.set_title(f"{D[ds]['name']} ($K$={D[ds]['K']}, gold {D[ds]['gold']:.1f} labels/doc)", fontsize=7.5, color=INK)
        ax.set_xticks(x); ax.set_xlabel("position in the label list (decile)")
    axes[0].set_ylabel("share of lines answered yes")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=6.2, bbox_to_anchor=(0.5, 1.03), columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.78)); fig.savefig(PAPER / "figures" / "cascade.pdf", bbox_inches="tight", pad_inches=0.02)


def placeholder():
    ph = [("bno", "“no”"), ("ph_unknown", "“unknown”"), ("ph_q", "“?”"), ("blank", "blank"), ("ph_yes", "“yes”")]
    models = [("Llama-3.2-3B-Instruct", "Llama-3.2-3B"), ("gemma-3-4b-it", "Gemma-3-4B"),
              ("Qwen3-4B-Instruct-2507", "Qwen3-4B"), (BIG, "Qwen3.6-35B")]
    dss = ["semeval", "goemotions", "reuters", "eurlex"]
    fig, axes = plt.subplots(1, 2, figsize=(COL * 2, 1.9))
    x = np.arange(len(ph))
    for (m, lab), c, off in zip(models, SERIES, (-0.18, -0.06, 0.06, 0.18)):
        auc, ratio = [], []
        for k, _ in ph:
            rs = [D[d]["res"].get(f"{m}|{k}") for d in dss]
            ok = all(rs)
            auc.append(np.mean([r["auc"] for r in rs]) if ok else np.nan)
            ratio.append(np.exp(np.mean([np.log(r["size"] / D[d]["gold"]) for r, d in zip(rs, dss)])) if ok else np.nan)
        kw = dict(color=c, marker="o", markeredgecolor="white", markeredgewidth=0.8, linestyle="none", label=lab)
        axes[0].plot(x + off, auc, **kw); axes[1].plot(x + off, ratio, **kw)
    axes[1].set_yscale("log"); axes[1].axhline(1, color=INK2, linewidth=0.8)
    for ax, yl in zip(axes, ["macro AUC", "predicted / gold set size"]):
        ax.set_xticks(x); ax.set_xticklabels([p for _, p in ph]); ax.set_xlabel("token pre-filled in every answer slot"); ax.set_ylabel(yl)
    axes[0].legend(loc="lower left", fontsize=6.5)
    fig.tight_layout(pad=0.3); fig.savefig(PAPER / "figures" / "placeholder.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    scaling(); cascade(); placeholder()
    print("figures:", sorted(p.name for p in (PAPER / "figures").glob("*.pdf")))
