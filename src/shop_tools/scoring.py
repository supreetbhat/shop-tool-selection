"""Decide whether a model's raw answer is right, and how certain the score is."""

import math
import re

import numpy as np

from shop_tools.actions import ACTIONS

START = "<start_function_call>"
CALL = re.compile(r"<start_function_call>\s*call:(\w+)\s*\{.*?\}\s*<end_function_call>", re.S)


def chosen_action(answer: str) -> str | None:
    """The action named by the only call in the answer, or None if there is no valid action."""
    calls = CALL.findall(answer)
    if len(calls) != 1 or answer.count(START) != 1 or calls[0] not in ACTIONS:
        return None
    return calls[0]


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share of correct answers."""
    p = correct / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (centre - spread) / scale, (centre + spread) / scale


def difference(before: list[bool], after: list[bool], rounds: int = 10_000) -> tuple[float, float, float]:
    """Gain of `after` over `before` on the same messages, with a 95% interval from resampling."""
    if len(before) != len(after):
        raise ValueError("both models must answer the same messages")
    gain = np.array(after, dtype=float) - np.array(before, dtype=float)
    picks = np.random.default_rng(0).integers(0, len(gain), size=(rounds, len(gain)))
    low, high = np.percentile(gain[picks].mean(axis=1), [2.5, 97.5])
    return float(gain.mean()), float(low), float(high)
