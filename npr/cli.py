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
    elif args.backend in (None, "hf") and not args.model.endswith(".gguf"):
        kw["batch_size"] = args.batch_size
    return load(args.model, args.tokenizer, backend=args.backend, base_url=args.base_url,
                system=system_message(args.system), task=args.task, **kw)


def _labels(s):
    if os.path.exists(s):
        return [l.strip() for l in open(s, encoding="utf-8") if l.strip()]
    return [l.strip() for l in s.split(",") if l.strip()]


def _texts(path):
    f = sys.stdin if path == "-" else open(path, encoding="utf-8")
    if path.endswith(".jsonl"):
        return [json.loads(l)["text"] for l in f if l.strip()]
    return [l.rstrip("\n") for l in f if l.strip()]


def classify_main(argv=None):
    ap = argparse.ArgumentParser(prog="npr-classify", description="NPR: score every label of every text in one pass each")
    ap.add_argument("input", help=".txt (one text per line), .jsonl (field 'text'), or - for stdin")
    ap.add_argument("--labels", required=True, help="file with one label per line, or a comma-separated list")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", help="output .jsonl (default: stdout)")
    add_model_args(ap)
    args = ap.parse_args(argv)
    labels, texts = _labels(args.labels), _texts(args.input)
    clf = model_from_args(args)
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    step = max(args.batch_size, 1)
    for i in range(0, len(texts), step):
        for j, s in enumerate(clf.scores_batch(texts[i:i + step], labels)):
            out.write(json.dumps({"id": i + j, "scores": s, "predicted": [l for l, p in s.items() if p >= args.threshold]},
                                 ensure_ascii=False) + "\n")
        out.flush()
        print(f"{min(i + step, len(texts))}/{len(texts)} texts", file=sys.stderr)


if __name__ == "__main__":
    classify_main()
