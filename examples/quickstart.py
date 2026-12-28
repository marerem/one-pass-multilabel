"""NPR quickstart: score every label of a text in one forward pass, with any Hugging Face chat model.

    pip install git+https://github.com/marerem/one-pass-multilabel
    python examples/quickstart.py
"""
import npr

clf = npr.load("Qwen/Qwen3-4B-Instruct-2507")      # or any chat model, e.g. "meta-llama/Llama-3.2-3B-Instruct"

text = ("GRAIN SHIPS LOADING AT PORTLAND There were six grain ships loading and eight ships were waiting to load at "
        "Portland, according to the Portland Merchants Exchange.")
labels = ["acq", "alum", "barley", "corn", "crude", "grain", "interest", "ship", "trade", "wheat"]

scores = clf.scores(text, labels, task="Which topics is the news article about?")
for label, p in sorted(scores.items(), key=lambda x: -x[1]):
    print(f"{label:10s} {p:.3f}")

print("predicted:", clf.predict(text, labels, task="Which topics is the news article about?"))
