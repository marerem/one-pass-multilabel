import pytest
from conftest import TOKENIZERS, FakeBackend, cached_tokenizer

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from npr.classifier import NPR  # noqa: E402
from npr.server import create_app  # noqa: E402


def client(keys):
    clf = NPR(FakeBackend(cached_tokenizer(TOKENIZERS[0])))
    return TestClient(create_app(clf, api_keys=keys, model_name="fake"))


def test_classify_with_key():
    c = client(["k1", "k2"])
    r = c.post("/v1/classify", json={"text": "we talk about sports", "labels": ["sports", "economy"]},
               headers={"Authorization": "Bearer k2"})
    assert r.status_code == 200
    res = r.json()["results"][0]
    assert res["predicted"] == ["sports"] and res["scores"]["sports"] > 0.9 > res["scores"]["economy"]


def test_rejects_missing_or_wrong_key():
    c = client(["k1"])
    assert c.post("/v1/classify", json={"text": "x", "labels": ["a"]}).status_code == 401
    assert c.post("/v1/classify", json={"text": "x", "labels": ["a"]}, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_batch_and_validation():
    c = client([])
    r = c.post("/v1/classify", json={"texts": ["sports here", "economy here"], "labels": ["sports", "economy"]})
    assert [x["predicted"] for x in r.json()["results"]] == [["sports"], ["economy"]]
    assert c.post("/v1/classify", json={"labels": ["a"]}).status_code == 422
    assert c.post("/v1/classify", json={"text": "x", "labels": ["a", "a"]}).status_code == 422
    assert c.get("/health").json()["status"] == "ok"
