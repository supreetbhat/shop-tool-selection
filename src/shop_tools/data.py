"""Load and check messages, split them, and find near-copies."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz, process
from sklearn.model_selection import train_test_split

from shop_tools.actions import ACTIONS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
GENERATED = DATA / "raw" / "generated.jsonl"  # the 1,000 synthetic messages
NEW_TEST = DATA / "raw" / "new_test.jsonl"  # the synthetic test messages, as delivered
NEAR_COPY = 85


def load(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for number, row in enumerate(rows, 1):
        if not str(row.get("text", "")).strip() or row.get("expected") not in ACTIONS:
            raise ValueError(f"{path.name}: message {number} has no text or an unknown action")
    return rows


def save(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def normal(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def near_copies(new: list[dict], old: list[dict]) -> list[tuple[int, int]]:
    """Pairs (index in new, index in old) of messages that are almost the same."""
    scores = process.cdist(
        [normal(r["text"]) for r in new], [normal(r["text"]) for r in old],
        scorer=fuzz.ratio, score_cutoff=NEAR_COPY, workers=4,
    )
    return [(int(a), int(b)) for a, b in zip(*scores.nonzero())]


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """80% training, 20% practice, with the same mix of actions in both."""
    mix = [f"{r['expected']}/{r.get('kind', '')}" for r in rows]
    return train_test_split(rows, test_size=0.2, random_state=0, stratify=mix)


def clean_test(new: list[dict], known: list[dict]) -> tuple[list[dict], list[str], list[str]]:
    """Number the new messages. Leave out near-copies of the known ones, and repeats."""
    new = [{**row, "id": f"t{i:04d}"} for i, row in enumerate(new, 1)]
    copied = {a for a, _ in near_copies(new, known)}
    seen, kept, copies, repeats = set(), [], [], []
    for i, row in enumerate(new):
        if i in copied:
            copies.append(row["id"])
        elif normal(row["text"]) in seen:
            repeats.append(row["id"])
        else:
            seen.add(normal(row["text"]))
            kept.append(row)
    return kept, copies, repeats


def load_set(name: str) -> list[dict]:
    """A set that is ready to be answered. The test is refused if it was not prepared."""
    rows = load(DATA / f"{name}.jsonl")
    if name == "test" and (any("id" not in r for r in rows) or near_copies(rows, load(GENERATED))):
        raise ValueError("the test is not prepared: run `python -m shop_tools.data prepare-test`")
    return rows


def split_generated() -> None:
    rows = [{"id": f"m{i:04d}", **row} for i, row in enumerate(load(GENERATED), 1)]
    train, practice = split(rows)
    copied = {a for a, _ in near_copies(train, practice)}
    train = [row for i, row in enumerate(train) if i not in copied]
    save(DATA / "train.jsonl", train)
    save(DATA / "practice.jsonl", practice)
    print(f"training {len(train)}, practice {len(practice)}, near-copies removed from training {len(copied)}")


def prepare_test() -> None:
    kept, copies, repeats = clean_test(load(NEW_TEST), load(GENERATED))
    save(DATA / "test.jsonl", kept)
    print(f"test {len(kept)}, per action {dict(Counter(r['expected'] for r in kept))}")
    print(f"left out as near-copies of the 1,000: {len(copies)} {copies}")
    print(f"left out as repeats: {len(repeats)} {repeats}")


if __name__ == "__main__":
    commands = {"split": split_generated, "prepare-test": prepare_test}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(f"choose one of: {', '.join(commands)}")
    commands[sys.argv[1]]()
