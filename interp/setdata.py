"""Multi-label datasets for the set-readout study. load(name) -> (labels, docs), docs = [dict(id, text, gold)].
Each test set is shuffled with Random(0), so the first n documents are the same sample for every model and method.

    semeval    SemEval-2018 E-c (English), 11 emotions, tweets
    goemotions GoEmotions "simplified" test (>= 2 raters), 28 labels incl. neutral, Reddit comments
    reuters    Reuters-21578 ModApte test, the 90 topics with >= 1 train and >= 1 test document, newswire
    eurlex     LexGLUE EUR-LEX test, 100 EuroVoc concepts (English names), EU legislation; first 300 words
    meurlex21 / meurlex127 / meurlex567   MultiEURLEX test (English), EuroVoc levels 1 / 2 / 3: the same documents
               with 21, 127 or 567 labels, for the scaling curve; first 300 words. Built from the HF tar
               (coastalcph/multi_eurlex) into data/multi_eurlex/test_en.jsonl
    arxiv      arXiv cs papers submitted 2026-11-01..20 (interp/fetch_arxiv.py), title + abstract, the 40 cs.*
               categories by name; gold = the paper's cs.* categories (primary and cross-lists)
    arxivdesc  the same documents and labels, plus arXiv's official description of every category (descriptions())
"""
import json, random, re
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = Path(__file__).resolve().parent.parent
MAX_WORDS = 300
TASKS = {
    "semeval": "Which emotions does the tweet express?",
    "goemotions": "Which emotions does the comment express?",
    "reuters": "Which topics is the news article about?",
    "eurlex": "Which subject areas does the EU legal document cover?",
    **{f"meurlex{k}": "Which subject areas does the EU legal document cover?" for k in (21, 127, 567)},
    **{k: "Which arXiv categories does the paper belong to?" for k in ("arxiv", "arxivdesc")},
}
MEURLEX_LEVEL = {"meurlex21": "level_1", "meurlex127": "level_2", "meurlex567": "level_3"}


def _parquet(repo, path, revision="refs/convert/parquet"):
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset", revision=revision))


def _cut(text, n=MAX_WORDS):
    w = text.split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def _taxonomy():
    return json.load(open(REPO / "data" / "arxiv" / "taxonomy_cs.json"))


def descriptions(name):
    """{label: description} for datasets whose labels come with one (the prompt lists them), else None"""
    return {t["name"]: t["description"] for t in _taxonomy()} if name == "arxivdesc" else None


def load(name):
    if name == "semeval":
        df = _parquet("SemEvalWorkshop/sem_eval_2018_task_1", "subtask5.english/test/0000.parquet")
        labels = [c for c in df.columns if c not in ("ID", "Tweet")]
        docs = [dict(id=r.ID, text=r.Tweet, gold=[l for l in labels if getattr(r, l)]) for r in df.itertuples()]
    elif name == "goemotions":
        df = _parquet("google-research-datasets/go_emotions", "simplified/test/0000.parquet")
        meta = open(hf_hub_download("google-research-datasets/go_emotions", "README.md", repo_type="dataset")).read()
        blk = meta[meta.find("config_name: simplified"):]
        labels = [n for _, n in re.findall(r"'(\d+)': (\w+)", blk)[:28]]
        docs = [dict(id=r.id, text=r.text, gold=[labels[i] for i in r.labels]) for r in df.itertuples()]
    elif name == "reuters":
        tr = _parquet("ucirvine/reuters21578", "ModApte/train/0000.parquet")
        te = _parquet("ucirvine/reuters21578", "ModApte/test/0000.parquet")
        both = {t for ts in tr.topics for t in ts} & {t for ts in te.topics for t in ts}
        labels = sorted(both)
        docs = [dict(id=str(r.new_id), text=_cut(f"{r.title}\n{r.text}".strip()), gold=[t for t in r.topics if t in both])
                for r in te.itertuples() if any(t in both for t in r.topics)]
    elif name == "eurlex":
        df = _parquet("coastalcph/lex_glue", "eurlex/test-00000-of-00001.parquet", revision="main")
        meta = open(hf_hub_download("coastalcph/lex_glue", "README.md", repo_type="dataset")).read()
        blk = meta[meta.find("config_name: eurlex"):]
        ids = [c for _, c in re.findall(r"'(\d+)': '(\d+)'", blk)[:100]]
        names = json.load(open(REPO / "data" / "eurovoc" / "eurovoc_descriptors.json"))
        labels = [names[c]["en"] for c in ids]
        docs = [dict(id=f"eurlex-{i}", text=_cut(r.text), gold=[labels[j] for j in r.labels]) for i, r in enumerate(df.itertuples())]
    elif name in MEURLEX_LEVEL:
        lv = MEURLEX_LEVEL[name]
        codes = json.load(open(REPO / "data" / "eurovoc" / "eurovoc_concepts.json"))[lv]
        names = json.load(open(REPO / "data" / "eurovoc" / "eurovoc_descriptors.json"))
        labels = [names[c]["en"] for c in codes]
        name_of = dict(zip(codes, labels))
        docs = [dict(id=d["celex_id"], text=_cut(d["text"]), gold=[name_of[c] for c in d[lv]])
                for d in map(json.loads, open(REPO / "data" / "multi_eurlex" / "test_en.jsonl"))]
    elif name in ("arxiv", "arxivdesc"):
        code_name = {t["code"]: t["name"] for t in _taxonomy()}
        labels = list(code_name.values())
        docs = [dict(id=p["id"], text=_cut(f"{p['title']}\n{p['abstract']}"), gold=[code_name[c] for c in p["categories"] if c in code_name])
                for p in map(json.loads, open(REPO / "data" / "arxiv" / "cs_2611.jsonl"))]
    else:
        raise KeyError(name)
    assert len(set(labels)) == len(labels), "duplicate label names"
    random.Random(0).shuffle(docs)
    return labels, docs


if __name__ == "__main__":
    for n in TASKS:
        labels, docs = load(n)
        print(f"{n:11s} labels {len(labels):3d}  docs {len(docs):5d}  gold/doc {sum(len(d['gold']) for d in docs) / len(docs):.2f}  "
              f"empty {sum(not d['gold'] for d in docs)}  e.g. {labels[:4]}")
