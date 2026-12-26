import pytest

from shop_tools.report import table


def rows(chosen, prompt="p"):
    return [{"id": i, "expected": "track_order", "chosen": c, "prompt": prompt} for i, c in enumerate(chosen)]


def test_table_shows_scores_gain_and_mistakes():
    text = table({"original": rows([None, "cancel_order", "track_order", "track_order"]),
                  "tuned": rows(["track_order"] * 4)})
    assert "2/4 = 50.0%" in text and "4/4 = 100.0%" in text
    assert "+50.0 points" in text
    assert "track_order read as no valid action (1)" in text


def test_different_prompts_are_refused():
    with pytest.raises(ValueError, match="different prompts"):
        table({"original": rows(["track_order"]), "tuned": rows(["track_order"], "other")})


def test_different_messages_are_refused():
    with pytest.raises(ValueError, match="same messages"):
        table({"original": rows(["track_order"] * 2), "tuned": rows(["track_order"])})


def test_table_compares_with_the_classifier_and_splits_the_kinds():
    asked = [{"id": i, "expected": "talk_to_human", "kind": k, "prompt": "p"}
             for i, k in enumerate(["no_fit", "no_fit", "two_requests"])]
    text = table({"tuned": [{**r, "chosen": "talk_to_human"} for r in asked],
                  "classifier": [{**r, "chosen": "return_item"} for r in asked]})
    assert "Fine-tuned minus classifier: +100.0 points" in text
    assert "| tuned | 2/2 | 1/1 |" in text and "| classifier | 0/2 | 0/1 |" in text
