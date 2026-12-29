"""npr-classify: score a file of texts against a label set.

    npr-classify texts.txt --labels labels.txt --model Qwen/Qwen3-4B-Instruct-2507 > scores.jsonl
    npr-classify texts.jsonl --labels "economy,sports,politics" --task "Which topics is the article about?"

Input: a .txt file with one text per line, or .jsonl with a "text" field ("-" reads stdin as .txt).
Output (stdout or --out): one JSON line per text, {"id", "scores", "predicted"}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .core import DEFAULT_TASK


def add_model_args(ap):
    ap.add_argument("--model", required=True, help="Hugging Face id, path to a .gguf file, or the model name on a server")
    ap.add_argument("--backend", choices=["hf", "vllm", "llamacpp"], default=None)
    ap.add_argument("--tokenizer", help="Hugging Face tokenizer id (needed for .gguf models)")
    ap.add_argument("--base-url", help="OpenAI-compatible vLLM server, e.g. http://host:8000/v1")
    ap.add_argument("--server-api-key", help="key for --base-url (also: NPR_SERVER_API_KEY)")
    ap.add_argument("--system", help="system message (default: none); 'jevify' uses the paper's system message")
    ap.add_argument("--task", default=DEFAULT_TASK, help=f"the question (default: {DEFAULT_TASK!r})")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--vllm-mode", choices=["exact", "prompt_logprobs"], default="exact",
                    help="vLLM / --base-url: exact (prefix cache + allowed_token_ids) or prompt_logprobs (top-k)")
    ap.add_argument("--calibration", help="cut-off file from npr-calibrate (default: P >= 0.5)")


def system_message(s):
    if s == "jevify":
        from jevify.engine.template import SYSTEM_PROMPT
        return SYSTEM_PROMPT
    return s


def model_from_args(args):
    from .classifier import load
    kw = {}
    if args.base_url:
        kw["api_key"] = args.server_api_key or os.environ.get("NPR_SERVER_API_KEY")
        kw["mode"] = args.vllm_mode
    elif args.backend == "vllm":
        kw["mode"] = args.vllm_mode
    elif args.backend in (None, "hf") and not args.model.endswith(".gguf"):
        kw["batch_size"] = args.batch_size
    return load(args.model, args.tokenizer, backend=args.backend, base_url=args.base_url,
                system=system_message(args.system), task=args.task, calibration=args.calibration, **kw)


def _labels(s):
    if os.path.exists(s):
        return [l.strip() for l in open(s, encoding="utf-8") if l.strip()]
    return [l.strip() for l in s.split(",") if l.strip()]


def _texts(path):
    f = sys.stdin if path == "-" else open(path, encoding="utf-8")
    if path.endswith(".jsonl"):
        return [json.loads(l)["text"] for l in f if l.strip()]
    return [l.rstrip("\n") for l in f if l.strip()]


def calibrate_main(argv=None):
    """npr-calibrate labelled.jsonl --labels labels.txt --model ... --out cutoff.json [--fraction 0.2]

    labelled.jsonl: one {"text": ..., "labels": [...]} per line. Writes the cut-off file for --calibration and prints
    a report; with --fraction, the cut-off is fitted on that share and checked on the rest."""
    ap = argparse.ArgumentParser(prog="npr-calibrate", description="fit NPR's cut-off on labelled documents")
    ap.add_argument("input", help=".jsonl with fields 'text' and 'labels'")
    ap.add_argument("--labels", required=True, help="file with one label per line, or a comma-separated list")
    ap.add_argument("--out", required=True, help="cut-off file to write (JSON)")
    ap.add_argument("--fraction", type=float, help="fit on this share (e.g. 0.2) and report on the rest")
    ap.add_argument("--metric", default="micro_f1", help="micro_f1 | macro_f1 | precision=0.9 | recall=0.8")
    ap.add_argument("--per-label", action="store_true", help="own cut-off for labels with >= --min-positives examples")
    ap.add_argument("--min-positives", type=int, default=5)
    ap.add_argument("--platt", action="store_true", help="also rescale the probabilities (ranking unchanged)")
    add_model_args(ap)
    args = ap.parse_args(argv)
    labels = _labels(args.labels)
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    metric = args.metric if "=" not in args.metric else (args.metric.split("=")[0], float(args.metric.split("=")[1]))
    clf = model_from_args(args)
    kw = dict(metric=metric, per_label=args.per_label, min_positives=args.min_positives, platt=args.platt)
    res = clf.calibrate([r["text"] for r in rows], [r["labels"] for r in rows], labels, fraction=args.fraction,
                        batch_size=args.batch_size, **kw)
    clf.calibration.save(args.out)
    if args.fraction:
        a, b = res["raw_0_5"], res["calibrated"]
        print(f"fitted on {res['fit_docs']} documents, checked on {res['test_docs']}: cut-off {res['threshold']:.3g}"
              + (f", {res['per_label']} per-label" if res["per_label"] else ""))
        for name, r in (("P >= 0.5", a), ("calibrated", b)):
            print(f"  {name:10s}  precision {r['precision']:.3f}  recall {r['recall']:.3f}  F1 {r['f1']:.3f}  "
                  f"macro F1 {r['macro_f1']:.3f}  {r['labels_per_doc']:.2f} labels/doc")
    else:
        print(f"fitted on {res.n_docs} documents: cut-off {res.threshold:.3g}")
    print(f"wrote {args.out}", file=sys.stderr)


def classify_main(argv=None):
    ap = argparse.ArgumentParser(prog="npr-classify", description="NPR: score every label of every text in one pass each")
    ap.add_argument("input", help=".txt (one text per line), .jsonl (field 'text'), or - for stdin")
    ap.add_argument("--labels", required=True, help="file with one label per line, or a comma-separated list")
    ap.add_argument("--threshold", type=float, help="fixed cut-off (default: --calibration, else 0.5)")
    ap.add_argument("--out", help="output .jsonl (default: stdout)")
    add_model_args(ap)
    args = ap.parse_args(argv)
    labels, texts = _labels(args.labels), _texts(args.input)
    clf = model_from_args(args)
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    step = max(args.batch_size, 1)
    for i in range(0, len(texts), step):
        for j, s in enumerate(clf.scores_batch(texts[i:i + step], labels)):
            out.write(json.dumps({"id": i + j, "scores": s, "predicted": clf.decide(s, args.threshold)},
                                 ensure_ascii=False) + "\n")
        out.flush()
        print(f"{min(i + step, len(texts))}/{len(texts)} texts", file=sys.stderr)


if __name__ == "__main__":
    classify_main()
