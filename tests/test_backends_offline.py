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
        b = RemoteBackend(f"http://127.0.0.1:{srv.server_port}/v1", "my-model", api_key="secret", tokenizer=tok,
                          mode="prompt_logprobs")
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
        clf = NPR(RemoteBackend(f"http://127.0.0.1:{srv.server_port}/v1", "m", tokenizer=tok, mode="prompt_logprobs"))
        with pytest.raises(RuntimeError, match="prompt_logprobs"):
            clf.scores("text", ["a"])
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- exact mode (prefix cache + allowed_token_ids)

def toy_logodds(prefix):
    """a deterministic stand-in for the model: log-odds of ' yes' after a prefix (depends on every token before it)"""
    return float(((sum(prefix) * 2654435761) % 1000) / 100 - 5)


def reference(items):
    """what an exact backend must return: toy log-odds at each stored colon, the context being the input up to it"""
    return [np.array([toy_logodds(ids[:p + 1]) for p in pos]) for ids, pos in items]


def items_for(tok, labels=("a", "bb", "c c", "iron, steel")):
    from npr.core import sheet_input
    return [sheet_input(tok, t, list(labels)) for t in ("first text", "a second, longer text")]


def test_remote_exact_mode_matches_reference():
    tok = cached_tokenizer(TOKENIZERS[0])
    from npr.core import answer_tokens
    yes, no = answer_tokens(tok)
    calls = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            prompts = body["prompt"] if isinstance(body["prompt"][0], list) else [body["prompt"]]
            choices = []
            for i, pr in enumerate(prompts):
                ch = {"index": i, "text": ""}
                if body.get("logprobs"):
                    assert body["allowed_token_ids"] == [yes, no] and body["return_tokens_as_token_ids"]
                    assert body["top_p"] == 1.0 and body["top_k"] == -1 and body["temperature"] == 1.0   # neutral sampling
                    assert tok.decode(pr[-1:]).endswith(":")                # cut right after a colon
                    lo = toy_logodds(pr)
                    ch["logprobs"] = {"top_logprobs": [{f"token_id:{yes}": lo / 2, f"token_id:{no}": -lo / 2}]}
                choices.append(ch)
            out = json.dumps({"choices": choices[::-1]}).encode()           # out of order: must sort by index
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = _server(H)
    try:
        b = RemoteBackend(f"http://127.0.0.1:{srv.server_port}/v1", "m", tokenizer=tok, workers=1)
        items = items_for(tok)
        got = b.readout(items, yes, no)
        for g, r in zip(got, reference(items)):
            np.testing.assert_allclose(g, r, atol=1e-9)
        assert len(calls) == 4 and b.stats["requests"] == 4 and b.stats["bounded"] == 0   # warm-up + batch per doc
        assert calls[0]["prompt"] == items[0][0] and "logprobs" not in calls[0]
    finally:
        srv.shutdown()


class _Logprob:
    def __init__(self, lp):
        self.logprob = lp


def fake_vllm(monkeypatch, generated):
    """a stand-in `vllm` module: LLM.generate answers like vLLM, with the toy model"""
    import sys
    import types

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class TokensPrompt(dict):
        def __init__(self, prompt_token_ids):
            super().__init__(prompt_token_ids=prompt_token_ids)

    class LLM:
        def __init__(self, **kw):
            if "logprobs_mode" in kw:
                raise TypeError("old vLLM")                                  # exercise the fallback
            self.kw = kw

        def generate(self, prompts, params, use_tqdm=False):
            generated.append((len(prompts), params.kw))
            outs = []
            for pr in prompts:
                ids = pr["prompt_token_ids"]
                o = types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=None)], prompt_logprobs=None)
                if params.kw.get("allowed_token_ids"):
                    y, n = params.kw["allowed_token_ids"]; lo = toy_logodds(ids)
                    o.outputs[0].logprobs = [{y: _Logprob(lo / 2), n: _Logprob(-lo / 2)}]
                if params.kw.get("prompt_logprobs"):
                    y, n = FAKE_YN
                    o.prompt_logprobs = [None] + [{ids[t]: _Logprob(-0.0), **({y: _Logprob(toy_logodds(ids[:t]))} if ids[t] == n else {})}
                                                  for t in range(1, len(ids))]
                outs.append(o)
            return outs

    mod = types.ModuleType("vllm"); mod.LLM, mod.SamplingParams = LLM, SamplingParams
    inputs = types.ModuleType("vllm.inputs"); inputs.TokensPrompt = TokensPrompt; mod.inputs = inputs
    monkeypatch.setitem(sys.modules, "vllm", mod); monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)


FAKE_YN = (None, None)


def test_local_vllm_both_modes_match_reference(monkeypatch):
    global FAKE_YN
    tok = cached_tokenizer(TOKENIZERS[0])
    from npr.backends import VLLMBackend
    from npr.core import answer_tokens
    yes, no = answer_tokens(tok); FAKE_YN = (yes, no)
    generated = []
    fake_vllm(monkeypatch, generated)
    items = items_for(tok)
    b = VLLMBackend(TOKENIZERS[0], mode="exact", docs_per_call=1)
    for g, r in zip(b.readout(items, yes, no), reference(items)):
        np.testing.assert_allclose(g, r, atol=1e-9)
    assert [n for n, _ in generated] == [1, 4, 1, 4]                         # per document: warm-up, then 4 labels
    assert generated[1][1]["allowed_token_ids"] == [yes, no] and generated[0][1].get("allowed_token_ids") is None
    b2 = VLLMBackend(TOKENIZERS[0], mode="prompt_logprobs")
    for g, r in zip(b2.readout(items, yes, no), reference(items)):
        np.testing.assert_allclose(g, r, atol=1e-9)
