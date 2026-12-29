"""Calibration: choose how NPR turns scores into decisions, from a few labelled documents.

NPR's raw scores rank labels well, but the fixed cut-off P >= 0.5 is often too strict on long label lists. In the
paper's experiment, one cut-off chosen on 20 labelled documents was within about .01 F1 of one chosen on 300-400.

    import npr
    clf = npr.load("Qwen/Qwen3-4B-Instruct-2507")
    report = clf.calibrate(texts, gold, labels, fraction=0.2)    # fit on 20%, check on the other 80%
    print(report)                                                # F1 at 0.5 vs the fitted cut-off, on the 80%
    clf.predict(text, labels)                                    # now uses the fitted cut-off
    clf.calibration.save("cutoff.json")                          # npr-classify / npr-serve --calibration cutoff.json

Options (fit(...) and NPR.calibrate(...)):
    metric      "micro_f1" (default) | "macro_f1" | ("precision", 0.9) | ("recall", 0.8)
                a target keeps the precision (or recall) at least that high and maximises the other; it counts only
                where at least 10 labels are predicted on the calibration documents, and warns if it cannot be met.
                Targets are estimated on few documents: check them with fraction=...
    per_label   False (default): one cut-off for every label. True: own cut-off for each label with at least
                `min_positives` positive documents in the calibration data, the shared cut-off for the rest
    platt       False (default). True: also rescale the probabilities, P' = sigmoid(a * logodds + b), so that they
                match observed frequencies. Monotonic: the ranking (and AUC) does not change
Scores stay raw unless platt=True; calibration never changes which label ranks above which.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np

MAX_CANDIDATES = 2000   # candidate cut-offs: midpoints between the observed scores (log-odds), thinned to at most this


def _matrix(scores, gold, labels):
    S = np.array([[float(s[l]) for l in labels] for s in scores])
    Y = np.array([[l in set(g) for l in labels] for g in gold], dtype=bool)
    unknown = {x for g in gold for x in g} - set(labels)
    if unknown:
        raise ValueError(f"gold labels not in the label list: {sorted(unknown)[:5]}")
    return S, Y


def _logodds(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _sigmoid(z):
    return float(1 / (1 + np.exp(-z)))


def _prf(tp, pred, pos):
    p = np.where(pred > 0, tp / np.maximum(pred, 1), 1.0)
    r = np.where(pos > 0, tp / np.maximum(pos, 1), 0.0)
    f = np.where(pred + pos > 0, 2 * tp / np.maximum(pred + pos, 1), 0.0)
    return p, r, f


def _candidates(Z):
    """cut-offs in log-odds, ascending: below every score, then the midpoints between consecutive distinct scores,
    so no cut-off sits on a score or at an arbitrary edge"""
    z = np.unique(Z.ravel())
    c = np.concatenate([[z[0] - 1.0], (z[1:] + z[:-1]) / 2])
    if len(c) > MAX_CANDIDATES:
        c = np.unique(np.quantile(c, np.linspace(0, 1, MAX_CANDIDATES)))
    return c


def _counts(Z, Y, cand):
    """tp, predicted, positive counts per label at each candidate cut-off: arrays (candidates, labels).
    Sorting per label keeps memory at candidates x labels, whatever the number of documents."""
    C, K = len(cand), Z.shape[1]
    tp, pred = np.empty((C, K), dtype=np.int64), np.empty((C, K), dtype=np.int64)
    for j in range(K):
        s, sp = np.sort(Z[:, j]), np.sort(Z[Y[:, j], j])
        pred[:, j] = len(s) - np.searchsorted(s, cand, side="left")
        tp[:, j] = len(sp) - np.searchsorted(sp, cand, side="left")
    return tp, pred, np.broadcast_to(Y.sum(0), (C, K))


def _best(v, among=None):
    """index of the maximum of v (optionally among some indices); ties: the middle one of the tied cut-offs"""
    idx = np.arange(len(v)) if among is None else np.asarray(among)
    top = idx[v[idx] >= v[idx].max() - 1e-12]
    return int(top[len(top) // 2])


MIN_PREDICTED = 10      # a precision / recall target counts only where the cut-off predicts at least this many labels


def _choose(tp, pred, pos, metric):
    """index of the chosen candidate, for counts summed over the labels the cut-off applies to"""
    if metric == "macro_f1":
        return _best(_prf(tp, pred, pos)[2].mean(1))
    a, b, c = tp.sum(1), pred.sum(1), pos.sum(1)
    p, r, f = _prf(a, b, c)
    if metric == "micro_f1":
        return _best(f)
    kind, target = metric
    enough = b >= min(MIN_PREDICTED, max(c.max(), 1))       # a precision measured on 2 predictions is noise
    if kind == "precision":                                 # highest recall with precision >= target
        ok = np.flatnonzero((p >= target) & enough)
        if len(ok):
            return _best(r, ok)
        best = _best(p, np.flatnonzero(enough)) if enough.any() else _best(f)
        warnings.warn(f"precision {target} is not reached on the calibration documents (best: {p[best]:.2f}); "
                      "using the cut-off with the highest precision. Add labelled documents or lower the target.")
        return best
    if kind == "recall":                                    # highest precision with recall >= target
        ok = np.flatnonzero((r >= target) & enough)
        return _best(p, ok) if len(ok) else 0
    raise ValueError(f"unknown metric {metric!r}")


def _platt(S, Y, iters=50, l2=1e-3):
    """a, b of P' = sigmoid(a * logodds + b), fitted by Newton's method on the log-loss"""
    x, y = _logodds(S).ravel(), Y.ravel().astype(float)
    w = np.array([1.0, 0.0])
    for _ in range(iters):
        z = np.clip(w[0] * x + w[1], -40, 40); q = 1 / (1 + np.exp(-z))
        g = np.array([((q - y) * x).sum(), (q - y).sum()]) + l2 * w
        h = q * (1 - q)
        H = np.array([[(h * x * x).sum(), (h * x).sum()], [(h * x).sum(), h.sum()]]) + l2 * np.eye(2)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


@dataclass
class Calibration:
    threshold: float = 0.5
    per_label: dict = field(default_factory=dict)          # label -> own cut-off
    platt: tuple | None = None                              # (a, b) or None
    metric: object = "micro_f1"
    n_docs: int = 0

    def probabilities(self, scores):
        """{label: P} after the optional Platt rescaling (unchanged without it)"""
        if not self.platt:
            return dict(scores)
        a, b = self.platt
        return {l: float(1 / (1 + np.exp(-(a * _logodds(p) + b)))) for l, p in scores.items()}

    def cutoff(self, label):
        return self.per_label.get(label, self.threshold)

    def decide(self, scores):
        """labels predicted for one document's {label: P(yes)} (raw NPR scores)"""
        return [l for l, p in self.probabilities(scores).items() if p >= self.cutoff(l)]

    def to_dict(self):
        d = asdict(self)
        d["metric"] = list(self.metric) if isinstance(self.metric, tuple) else self.metric
        return d

    def save(self, path):
        json.dump(self.to_dict(), open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        d["platt"] = tuple(d["platt"]) if d.get("platt") else None
        d["metric"] = tuple(d["metric"]) if isinstance(d.get("metric"), list) else d.get("metric", "micro_f1")
        return cls(**d)


def fit(scores, gold, labels, *, metric="micro_f1", per_label=False, min_positives=5, platt=False):
    """a Calibration from labelled documents: scores = [{label: P(yes)}] (raw NPR), gold = [[labels]]"""
    if not scores:
        raise ValueError("no labelled documents")
    if isinstance(metric, list):
        metric = tuple(metric)
    S, Y = _matrix(scores, gold, labels)
    ab = _platt(S, Y) if platt else None
    Z = _logodds(S) if not ab else ab[0] * _logodds(S) + ab[1]
    cand = _candidates(Z)
    tp, pred, pos = _counts(Z, Y, cand)
    cal = Calibration(threshold=_sigmoid(cand[_choose(tp, pred, pos, metric)]), platt=ab, metric=metric, n_docs=len(scores))
    if per_label:
        m = "micro_f1" if metric == "macro_f1" else metric           # one label: macro = micro
        for j, l in enumerate(labels):
            if Y[:, j].sum() >= min_positives:
                cj = _candidates(Z[:, j:j + 1]); tj, pj, qj = _counts(Z[:, j:j + 1], Y[:, j:j + 1], cj)
                cal.per_label[l] = _sigmoid(cj[_choose(tj, pj, qj, m)])
    return cal


def evaluate(scores, gold, labels, calibration=None):
    """micro precision / recall / F1 and macro F1 of the decisions (calibration=None: P >= 0.5)"""
    cal = calibration or Calibration()
    S, Y = _matrix(scores, gold, labels)
    D = np.array([[l in set(cal.decide(s)) for l in labels] for s in scores])
    tp, pred, pos = (D & Y).sum(), D.sum(), Y.sum()
    p, r, f = (float(v) for v in _prf(np.array(tp), np.array(pred), np.array(pos)))
    macro = float(_prf((D & Y).sum(0), D.sum(0), Y.sum(0))[2][Y.sum(0) > 0].mean()) if Y.any() else 0.0
    return dict(precision=p, recall=r, f1=f, macro_f1=macro, labels_per_doc=float(D.sum(1).mean()))


def split_fit(scores, gold, labels, *, fraction=0.2, seed=0, **kw):
    """fit on `fraction` of the documents (random, seeded), evaluate on the rest: (Calibration, report)"""
    n = len(scores)
    k = max(1, min(n - 1, round(fraction * n)))
    if n < 2:
        raise ValueError("need at least 2 labelled documents to split")
    ix = np.random.default_rng(seed).permutation(n)
    fit_ix, test_ix = ix[:k], ix[k:]
    cal = fit([scores[i] for i in fit_ix], [gold[i] for i in fit_ix], labels, **kw)
    ts, tg = [scores[i] for i in test_ix], [gold[i] for i in test_ix]
    report = dict(fit_docs=int(k), test_docs=int(n - k), threshold=cal.threshold, per_label=len(cal.per_label),
                  platt=cal.platt, raw_0_5=evaluate(ts, tg, labels), calibrated=evaluate(ts, tg, labels, cal))
    return cal, report
