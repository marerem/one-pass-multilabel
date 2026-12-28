import pytest
from conftest import TOKENIZERS, cached_tokenizer

from npr.core import answer_tokens, check_labels, per_label_input, sheet_input

TRICKY = ["joy", "anger management", "co-operation", "trade (exports)", "level 2", "ü-umlaut", "C++", "x:y", "1990s"]


@pytest.mark.parametrize("mid", TOKENIZERS)
def test_every_position_is_a_colon_followed_by_no(mid):
    tok = cached_tokenizer(mid)
    yes, no = answer_tokens(tok)
    ids, colons = sheet_input(tok, "Some text about trade.", TRICKY)
    assert len(colons) == len(TRICKY) and colons == sorted(colons)
    for label, c in zip(TRICKY, colons):
        assert ids[c + 1] == no                                       # the pre-filled " no"
        assert tok.decode(ids[:c + 1]).endswith(f"{label}:")          # read right after "label:"
    assert yes != no


@pytest.mark.parametrize("mid", TOKENIZERS)
def test_prompt_lists_labels_and_answer_lines_follow(mid):
    tok = cached_tokenizer(mid)
    ids, colons = sheet_input(tok, "hello", ["a1", "b2"], task="Which?")
    text = tok.decode(ids)
    assert "Labels:\n- a1\n- b2" in text and "Task: Which?" in text
    assert text.rstrip().endswith("a1: no\nb2: no")


def test_per_label_reads_at_the_end():
    tok = cached_tokenizer(TOKENIZERS[0])
    ids, pos = per_label_input(tok, "hello", "joy")
    assert pos == [len(ids) - 1] and tok.decode(ids).endswith("Answer:")
    assert "Labels:" not in tok.decode(ids)                           # the baseline never shows the list


def test_label_checks():
    with pytest.raises(ValueError):
        check_labels(["a", "a"])
    with pytest.raises(ValueError):
        check_labels(["a\nb"])
    with pytest.raises(ValueError):
        check_labels([])
