"""The simple classifier: word and letter patterns with logistic regression."""

import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from shop_tools.data import DATA, ROOT, load, load_set, save


SETTINGS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]  # eight, like the eight epochs of the fine-tuned model


def build(alpha: float):
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        ),
        LogisticRegression(alpha=alpha, max_iter=3000),
    )


def fit(rows: list[dict], alpha: float):
    return build(alpha).fit([r["text"] for r in rows], [r["expected"] for r in rows])


def best_setting(train: list[dict], practice: list[dict]) -> float:
    """The setting with the most correct answers on practice."""
    texts, expected = [r["text"] for r in practice], [r["expected"] for r in practice]
    scores = {alpha: fit(train, alpha).score(texts, expected) for alpha in SETTINGS}
    print("practice scores by setting:", {a: f"{s:.1%}" for a, s in scores.items()})
    return max(scores, key=scores.get)


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--set", default="practice", choices=["practice", "test"])
    name = args.parse_args().set
    rows = load_set(name)
    train = load(DATA / "train.jsonl")
    alpha = best_setting(train, load(DATA / "practice.jsonl"))
    print(f"chosen setting: {alpha}")
    answers = fit(train, alpha).predict([r["text"] for r in rows])
    save_to = ROOT / "results" / name
    save_to.mkdir(parents=True, exist_ok=True)
    save(save_to / "classifier.jsonl", [{**r, "chosen": str(a)} for r, a in zip(rows, answers)])
    right = sum(a == r["expected"] for a, r in zip(answers, rows))
    print(f"simple classifier on {name}: {right}/{len(rows)} = {right / len(rows):.1%}")


if __name__ == "__main__":
    main()
