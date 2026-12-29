"""NPR as an HTTP API.

    npr-serve --model Qwen/Qwen3-4B-Instruct-2507 [--backend vllm] [--api-keys keys.txt] [--host 127.0.0.1 --port 8000]

    POST /v1/classify   Authorization: Bearer <key>
        {"text": "...", "labels": ["a", "b"], "task": "...", "descriptions": {...}, "threshold": 0.5}
        (no threshold: the server's --calibration file, else 0.5)
        or {"texts": ["...", "..."], "labels": [...]}
    ->  {"model": "...", "results": [{"scores": {"a": 0.97, "b": 0.01}, "predicted": ["a"]}]}
    GET  /health

The server builds the prompt and the pre-filled `label: no` lines itself; clients send only text and labels.
API keys: one per line in --api-keys, or comma-separated in NPR_API_KEYS. Without keys the API is open, so it binds
to 127.0.0.1 unless --host says otherwise. Request texts are never logged.
"""
import argparse
import hmac
import os
import threading
from typing import Optional

from pydantic import BaseModel


class ClassifyRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[list[str]] = None
    labels: list[str]
    task: Optional[str] = None
    descriptions: Optional[dict[str, str]] = None
    threshold: Optional[float] = None                # default: the server's calibration, else 0.5


def create_app(clf, *, api_keys=None, model_name="npr", max_labels=2000, max_texts=64):
    from fastapi import Depends, FastAPI, Header, HTTPException

    keys = [k for k in (api_keys or []) if k]
    lock = threading.Lock()                          # one forward pass at a time on the shared model

    def auth(authorization: Optional[str] = Header(default=None)):
        if not keys:
            return
        given = (authorization or "").removeprefix("Bearer ").strip()
        if not any(hmac.compare_digest(given.encode(), k.encode()) for k in keys):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    app = FastAPI(title="NPR", description="Negative-Prefilled Readout: every label, one forward pass")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name}

    @app.post("/v1/classify", dependencies=[Depends(auth)])
    def classify(req: ClassifyRequest):
        texts = req.texts if req.texts is not None else ([req.text] if req.text is not None else None)
        if not texts:
            raise HTTPException(status_code=422, detail="send 'text' or 'texts'")
        if len(texts) > max_texts or len(req.labels) > max_labels:
            raise HTTPException(status_code=413, detail=f"at most {max_texts} texts and {max_labels} labels per request")
        try:
            with lock:
                scores = clf.scores_batch(texts, req.labels, task=req.task, descriptions=req.descriptions)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None
        return {"model": model_name,
                "results": [{"scores": s, "predicted": clf.decide(s, req.threshold)} for s in scores]}

    return app


def _keys(path):
    keys = [k.strip() for k in os.environ.get("NPR_API_KEYS", "").split(",") if k.strip()]
    if path:
        keys += [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
    return keys


def main(argv=None):
    from .cli import add_model_args, model_from_args
    ap = argparse.ArgumentParser(prog="npr-serve", description="NPR as an HTTP API")
    add_model_args(ap)
    ap.add_argument("--api-keys", help="file with one API key per line (also: NPR_API_KEYS=key1,key2)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    keys = _keys(args.api_keys)
    if not keys:
        print("npr-serve: no API keys set; the API is open to anyone who can reach "
              f"{args.host}:{args.port}")
    import uvicorn
    clf = model_from_args(args)
    uvicorn.run(create_app(clf, api_keys=keys, model_name=args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
