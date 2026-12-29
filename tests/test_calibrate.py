import json

import numpy as np
import pytest
from conftest import TOKENIZERS, FakeBackend, cached_tokenizer

from npr import calibrate as cal
from npr.calibrate import Calibration


def synthetic(n=200, K=30, seed=0):
    """scores whose best F1 cut-off is well below 0.5 (as NPR on long label lists): positives ~ P .2, negatives ~ .01"""
    rng = np.random.default_rng(seed)
    labels = [f"l{j}" for j in range(K)]
    gold = [[l for l in labels if rng.random() < 0.08] for _ in range(n)]
    scores = [{l: float(np.clip(rng.normal(0.2 if l in g else 0.01, 0.06), 1e-4, 1)) for l in labels} for g in gold]
    return labels, scores, gold


def test_fit_beats_fixed_half_on_unseen_documents():
    labels, scores, gold = synthetic()
    c = cal.fit(scores[:40], gold[:40], labels)
    assert 0.03 < c.threshold < 0.2
    raw, tuned = cal.evaluate(scores[40:], gold[40:], labels), cal.evaluate(scores[40:], gold[40:], labels, c)
    assert tuned["f1"] > raw["f1"] + 0.3


def test_targets():
    labels, scores, gold = synthetic()
    hp = cal.fit(scores, gold, labels, metric=("precision", 0.95))
    hr = cal.fit(scores, gold, labels, metric=("recall", 0.95))
    assert cal.evaluate(scores, gold, labels, hp)["precision"] >= 0.95
    assert cal.evaluate(scores, gold, labels, hr)["recall"] >= 0.95
    assert hr.threshold < hp.threshold


def test_per_label_only_with_enough_positives():
    labels, scores, gold = synthetic(n=60)
    c = cal.fit(scores, gold, labels, per_label=True, min_positives=6)
    counts = {l: sum(l in g for g in gold) for l in labels}
    assert set(c.per_label) == {l for l, k in counts.items() if k >= 6}
    rare = next(l for l in labels if counts[l] < 6)
    assert c.cutoff(rare) == c.threshold


def test_platt_keeps_ranking_and_matches_frequencies():
    labels, scores, gold = synthetic()
    c = cal.fit(scores, gold, labels, platt=True)
    s = scores[0]; q = c.probabilities(s)
    assert [l for l, _ in sorted(s.items(), key=lambda x: x[1])] == [l for l, _ in sorted(q.items(), key=lambda x: x[1])]
    P = np.array([list(c.probabilities(s).values()) for s in scores])
    Y = np.array([[l in g for l in labels] for g in gold])
    assert abs(P.mean() - Y.mean()) < 0.01                     # mean probability ~ observed rate of positives


def test_split_fit_report_and_save_load(tmp_path):
    labels, scores, gold = synthetic()
    c, rep = cal.split_fit(scores, gold, labels, fraction=0.2)
    assert rep["fit_docs"] == 40 and rep["test_docs"] == 160
    assert rep["calibrated"]["f1"] > rep["raw_0_5"]["f1"]
    for kw in ({}, dict(metric=("precision", 0.9), per_label=True, platt=True)):
        c = cal.fit(scores, gold, labels, **kw)
        c.save(tmp_path / "c.json"); d = Calibration.load(tmp_path / "c.json")
        assert d == c and d.decide(scores[3]) == c.decide(scores[3])
        json.load(open(tmp_path / "c.json"))


def test_errors():
    labels, scores, gold = synthetic(n=5)
    with pytest.raises(ValueError):
        cal.fit(scores, [["unknown"]] + gold[1:], labels)
    with pytest.raises(ValueError):
        cal.fit([], [], labels)


def test_classifier_uses_calibration(tmp_path):
    from npr.classifier import NPR
    clf = NPR(FakeBackend(cached_tokenizer(TOKENIZERS[0])))
    texts = ["sports news", "economy news", "sports and economy", "nothing here"] * 3
    gold = [["sports"], ["economy"], ["sports", "economy"], []] * 3
    rep = clf.calibrate(texts, gold, ["sports", "economy"], fraction=0.5)
    assert rep["calibrated"]["f1"] == 1.0 and clf.calibration is not None
    assert clf.predict("sports again", ["sports", "economy"]) == ["sports"]
    assert clf.predict("sports again", ["sports", "economy"], threshold=0.999) == []     # explicit threshold wins
    clf.calibration = Calibration(threshold=1e-4)                                       # everything passes
    assert clf.predict("x", ["sports", "economy"]) == ["sports", "economy"]
    clf.calibration.save(tmp_path / "c.json")
    assert NPR(clf.backend, calibration=str(tmp_path / "c.json")).calibration.threshold == 1e-4


def test_unreachable_precision_warns_and_still_predicts():
    labels, scores, gold = synthetic()
    with pytest.warns(UserWarning, match="not reached"):
        c = cal.fit(scores, gold, labels, metric=("precision", 1.01))
    assert cal.evaluate(scores, gold, labels, c)["labels_per_doc"] > 0
