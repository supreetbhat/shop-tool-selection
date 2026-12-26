"""Run a FunctionGemma model on a set and save every raw answer."""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shop_tools.actions import TOOLS, messages
from shop_tools.data import ROOT, load_set
from shop_tools.scoring import chosen_action

BASE = "google/functiongemma-270m-it"
RESULTS = ROOT / "results"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def prompt(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(messages(text), tools=TOOLS, add_generation_prompt=True, tokenize=False)


def answer_all(model, tokenizer, rows: list[dict], batch: int = 16) -> list[dict]:
    tokenizer.padding_side = "left"
    model.eval()
    out = []
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        prompts = [prompt(tokenizer, r["text"]) for r in part]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            tokens = model.generate(**inputs, max_new_tokens=64, do_sample=False, top_k=None, top_p=None)
        answers = tokenizer.batch_decode(tokens[:, inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        for row, asked, answer in zip(part, prompts, answers):
            answer = answer.replace(tokenizer.pad_token, "")
            out.append({**row, "prompt": asked, "answer": answer, "chosen": chosen_action(answer)})
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("name", help="name for the saved answers, such as original")
    args.add_argument("--model", default=BASE)
    args.add_argument("--set", default="practice", choices=["practice", "test"])
    args.add_argument("--limit", type=int)
    a = args.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEVICE)
    rows = answer_all(model, tokenizer, load_set(a.set)[: a.limit])
    folder = RESULTS / a.set
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{a.name}.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    right = sum(r["chosen"] == r["expected"] for r in rows)
    print(f"{a.name} on {a.set}: {right}/{len(rows)} = {right / len(rows):.1%}, "
          f"no valid action: {sum(r['chosen'] is None for r in rows)}")


if __name__ == "__main__":
    main()
