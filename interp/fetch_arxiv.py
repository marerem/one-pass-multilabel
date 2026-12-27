"""arXiv multi-label test set with long label descriptions, for the set-readout study.

    data/arxiv/taxonomy_cs.json   the 40 cs.* categories: code, name, official description (arxiv.org/category_taxonomy)
    data/arxiv/cs_2611.jsonl      computer-science papers submitted 2026-11-01..20 (after the models' training data):
                                  id, title, abstract, categories (all, in arXiv order). 10 pages of 100 at random
                                  offsets (Random(0)) of the date-sorted query, de-duplicated.

    .venv/bin/python interp/fetch_arxiv.py
"""
import html, json, random, re, time, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "arxiv"; OUT.mkdir(parents=True, exist_ok=True)
Q = "cat:cs.*+AND+submittedDate:%5B202611010000+TO+202611202359%5D"
API = "https://export.arxiv.org/api/query?search_query={q}&sortBy=submittedDate&sortOrder=ascending&start={s}&max_results={n}"
A = "{http://www.w3.org/2005/Atom}"


def get(url):
    for k in range(5):
        try:
            return urllib.request.urlopen(url, timeout=120).read().decode()
        except Exception as e:
            print("retry", k, e); time.sleep(10)
    raise RuntimeError(url)


def taxonomy():
    s = get("https://arxiv.org/category_taxonomy")
    items = re.findall(r'<h4>(cs\.[A-Z]{2}) <span>\(([^)]*)\)</span></h4>\s*</div>\s*<div class="column"><p>(.*?)</p>', s, re.S)
    tax = [dict(code=c, name=html.unescape(n), description=" ".join(html.unescape(d).split())) for c, n, d in items]
    assert len(tax) == 40, len(tax)
    json.dump(tax, open(OUT / "taxonomy_cs.json", "w"), indent=1)
    return tax


def papers(pages=10, per=100):
    total = int(re.search(r"<opensearch:totalResults[^>]*>(\d+)<", get(API.format(q=Q, s=0, n=1))).group(1))
    starts = sorted(random.Random(0).sample(range(0, min(total, 10000) - per, per), pages))   # the API refuses start >= 10000
    seen, out = set(), []
    for i, s in enumerate(starts):
        time.sleep(3)                                          # arXiv API etiquette: one request every 3 s
        root = ET.fromstring(get(API.format(q=Q, s=s, n=per)))
        for e in root.iter(A + "entry"):
            pid = e.find(A + "id").text.rsplit("/", 1)[-1]
            if pid in seen:
                continue
            seen.add(pid)
            out.append(dict(id=pid, title=" ".join(e.find(A + "title").text.split()),
                            abstract=" ".join(e.find(A + "summary").text.split()),
                            categories=[c.get("term") for c in e.iter(A + "category")],
                            published=e.find(A + "published").text))
        print(f"page {i + 1}/{pages} start {s}: {len(out)} papers", flush=True)
    with open(OUT / "cs_2611.jsonl", "w") as f:
        for p in out:
            f.write(json.dumps(p) + "\n")
    return total, out


if __name__ == "__main__":
    tax = taxonomy()
    total, ps = papers()
    codes = {t["code"] for t in tax}
    n_cs = [len([c for c in p["categories"] if c in codes]) for p in ps]
    print(f"{len(tax)} categories, {len(ps)} papers (of {total}); cs labels/paper {sum(n_cs) / len(n_cs):.2f}, "
          f"no cs label {sum(n == 0 for n in n_cs)}")
