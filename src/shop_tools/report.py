"""Build the results table from the saved answers."""

import argparse
from collections import Counter

from shop_tools.actions import ACTIONS
from shop_tools.data import ROOT, load
from shop_tools.scoring import difference, wilson


def right(rows: list[dict]) -> list[bool]:
    return [r["chosen"] == r["expected"] for r in rows]


def table(models: dict[str, list[dict]]) -> str:
    ids = [[r["id"] for r in rows] for rows in models.values()]
    if any(i != ids[0] for i in ids):
        raise ValueError("the models did not answer the same messages")
    lines = ["| Model | Correct | 95% range | No valid action | " + " | ".join(ACTIONS) + " |",
             "|---" * (4 + len(ACTIONS)) + "|"]
    for name, rows in models.items():
        ok = right(rows)
        low, high = wilson(sum(ok), len(ok))
        each = []
        for action in ACTIONS:
            hits = [o for o, r in zip(ok, rows) if r["expected"] == action]
            each.append(f"{sum(hits)}/{len(hits)}")
        lines.append(f"| {name} | {sum(ok)}/{len(ok)} = {sum(ok) / len(ok):.1%} | {low:.1%} to {high:.1%} | "
                     f"{sum(r['chosen'] is None for r in rows)} | " + " | ".join(each) + " |")
    if {"original", "tuned"} <= models.keys():
        if [r["prompt"] for r in models["original"]] != [r["prompt"] for r in models["tuned"]]:
            raise ValueError("the original and the fine-tuned model got different prompts")
    for before in ("original", "classifier"):
        if {before, "tuned"} <= models.keys():
            gain, low, high = difference(right(models[before]), right(models["tuned"]))
            lines += ["", f"Fine-tuned minus {before}: {gain * 100:+.1f} points "
                      f"(95% range {low * 100:+.1f} to {high * 100:+.1f})."]
    kinds = sorted({r.get("kind") for rows in models.values() for r in rows if r.get("kind")})
    if kinds:
        lines += ["", "| Inside talk_to_human | " + " | ".join(kinds) + " |", "|---" * (1 + len(kinds)) + "|"]
        for name, rows in models.items():
            hits = [[o for o, r in zip(right(rows), rows) if r.get("kind") == kind] for kind in kinds]
            lines.append(f"| {name} | " + " | ".join(f"{sum(h)}/{len(h)}" for h in hits) + " |")
    for name, rows in models.items():
        mixed = Counter((r["expected"], r["chosen"] or "no valid action")
                        for r in rows if r["chosen"] != r["expected"])
        if mixed:
            lines += ["", f"Most common mistakes, {name}: "
                      + "; ".join(f"{a} read as {b} ({n})" for (a, b), n in mixed.most_common(5))]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--set", default="test", choices=["practice", "test"])
    name = args.parse_args().set
    folder = ROOT / "results" / name
    names = [n for n in ("original", "tuned", "classifier") if (folder / f"{n}.jsonl").exists()]
    print(table({n: load(folder / f"{n}.jsonl") for n in names}))


if __name__ == "__main__":
    main()
