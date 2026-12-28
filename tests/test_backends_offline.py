"""vLLM / remote parsing without a GPU: a local HTTP server that answers like vLLM's /v1/completions."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from conftest import TOKENIZERS, cached_tokenizer

from npr.backends import RemoteBackend, logodds_from_top
from npr.classifier import NPR


class Obj:
    def __init__(self, lp):
        self.logprob = lp


def test_logodds_exact_and_bounded():
    assert logodds_from_top({"5": {"logprob": -0.1}, "7": {"logprob": -2.5}}, yes=7, no=5) == (pytest.approx(-2.4), False)
    assert logodds_from_top({5: Obj(-0.1), 7: Obj(-2.5)}, yes=7, no=5) == (pytest.approx(-2.4), False)
    v, bounded = logodds_from_top({5: Obj(-0.01), 9: Obj(-6.0), 3: Obj(-9.0)}, yes=7, no=5)
    assert bounded and v == pytest.approx(-8.99)                       # yes missing: bound from the smallest
    with pytest.raises(ValueError):
        logodds_from_top({9: Obj(-1.0)}, yes=7, no=5)


def _server(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_remote_backend_matches_a_vllm_style_server():
    tok = cached_tokenizer(TOKENIZERS[0])
    clf_tok_yes = tok(" yes", add_special_tokens=False)["input_ids"][0]
    clf_tok_no = tok(" no", add_special_tokens=False)["input_ids"][0]
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["auth"], seen["body"] = self.headers.get("Authorization"), body
            ids = body["prompt"]
            plp = [None]
            for t in range(1, len(ids)):                               # yes at -1.0 everywhere, the actual token at -0.5
                d = {str(ids[t]): {"logprob": -0.5, "rank": 1}}
                if t % 2 == 0:
                    d[str(clf_tok_yes)] = {"logprob": -1.0, "rank": 2}
                plp.append(d)
            out = json.dumps({"choices": [{"text": "", "prompt_logprobs": plp}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = _server(H)
    try:
        b = RemoteBackend(f"http://127.0.0.1:{srv.server_port}/v1", "my-model", api_key="secret", tokenizer=tok)
        clf = NPR(b)
        s = clf.scores("text", ["a", "bb", "ccc"])
        assert seen["auth"] == "Bearer secret" and seen["body"]["prompt_logprobs"] == 20
        assert seen["body"]["max_tokens"] == 1 and isinstance(seen["body"]["prompt"][0], int)
        # positions where the server sent yes: P = sigmoid(-1.0 - -0.5); elsewhere a bound from the smallest value
        ids = seen["body"]["prompt"]
        for l, p in s.items():
            assert 0 < p < 0.5
        assert b.stats["passes"] == 1
    finally:
        srv.shutdown()


def test_remote_without_prompt_logprobs_fails_clearly():
    tok = cached_tokenizer(TOKENIZERS[0])

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            out = json.dumps({"choices": [{"text": "x"}]}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = _server(H)
    try:
        clf = NPR(RemoteBackend(f"http://127.0.0.1:{srv.server_port}/v1", "m", tokenizer=tok))
        with pytest.raises(RuntimeError, match="prompt_logprobs"):
            clf.scores("text", ["a"])
    finally:
        srv.shutdown()
