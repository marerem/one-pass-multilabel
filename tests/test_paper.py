"""Slow: the package reproduces the paper's saved scores (repository checkout with runs/ needed).
    pytest -m slow tests/test_paper.py"""
import json

import numpy as np
import pytest
from conftest import REPO

pytestmark = pytest.mark.slow
RUNS = REPO / "runs" / "set_bench_full"


def saved(model_dir, ds, method="bno"):
    f = RUNS / model_dir / f"{ds}.jsonl"
    if not f.exists():
        pytest.skip(f"{f} not found")
    return {d["id"]: d["p"] for d in map(json.loads, open(f)) if d["method"] == method}


def jev_system():
    return pytest.importorskip("jevify.engine.template").SYSTEM_PROMPT


def test_hf_matches_paper_single_and_batched():
    import npr
    from npr.bench import TASKS, load_dataset
    labels, docs = load_dataset("reuters")
    ref = saved("Qwen3-4B-Instruct-2507", "reuters")
    clf = npr.load("Qwen/Qwen3-4B-Instruct-2507", system=jev_system(), task=TASKS["reuters"], batch_size=4)
    docs = docs[:4]
    single = [clf.scores(d["text"], labels) for d in docs]
    for d, s in zip(docs, single):
        assert max(abs(s[l] - ref[d["id"]][l]) for l in labels) < 1e-6          # same as the paper's run
    batched = clf.scores_batch([d["text"] for d in docs], labels)
    lo = lambda p: np.log(np.clip(p, 1e-12, 1 - 1e-12)) - np.log1p(-np.clip(p, 1e-12, 1 - 1e-12))
    for s, b in zip(single, batched):                    # bf16 batching rounds differently: within bf16 noise
        assert np.max(np.abs(lo(np.array([s[l] for l in labels])) - lo(np.array([b[l] for l in labels])))) < 1.0


def test_per_label_matches_paper():
    import npr
    from npr.bench import TASKS, load_dataset
    labels, docs = load_dataset("semeval")
    ref = saved("Qwen3-4B-Instruct-2507", "semeval", "perlabel")
    clf = npr.load("Qwen/Qwen3-4B-Instruct-2507", system=jev_system(), task=TASKS["semeval"], batch_size=1)
    for d in docs[:3]:                                   # batch_size=1: the paper's runs; bf16 batching only rounds
        s = clf.per_label_scores(d["text"], labels)      # differently (as far from float32 as single passes);
        assert max(abs(s[l] - ref[d["id"]][l]) for l in labels) < 1e-4   # the paper reused a cached prefix: ~1e-5


def test_llamacpp_matches_paper_q8():
    pytest.importorskip("llama_cpp")
    from huggingface_hub import try_to_load_from_cache
    import npr
    from npr.bench import TASKS, load_dataset
    path = try_to_load_from_cache("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q8_0.gguf")
    if not isinstance(path, str):
        pytest.skip("Q8_0 GGUF not cached")
    labels, docs = load_dataset("semeval")
    ref = saved("Qwen3-4B-Instruct-2507-Q8_0", "semeval")
    clf = npr.load(path, tokenizer="Qwen/Qwen3-4B-Instruct-2507", system=jev_system(), task=TASKS["semeval"])
    for d in docs[:5]:
        s = clf.scores(d["text"], labels)
        assert max(abs(s[l] - ref[d["id"]][l]) for l in labels) < 1e-6


def test_bench_metrics_match_paper_from_saved_outputs():
    from npr.bench import N_DOCS, evaluate, load_dataset
    labels, docs = load_dataset("semeval")
    docs = docs[:N_DOCS["semeval"]]
    ref = saved("Qwen3-4B-Instruct-2507", "semeval")
    Y = np.array([[l in set(d["gold"]) for l in labels] for d in docs])
    S = np.array([[ref[d["id"]][l] for l in labels] for d in docs])
    assert round(evaluate(Y, {"npr": S}, reps=10)["npr"]["auc"], 3) == 0.841            # Table 6 of the paper
