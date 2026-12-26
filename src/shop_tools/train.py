"""Fine-tune FunctionGemma on the training messages. Only the answer part is learned."""

import argparse

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from shop_tools.actions import TOOLS, messages
from shop_tools.data import DATA, ROOT, load
from shop_tools.predict import BASE, answer_all, prompt

MAX_TOKENS = 1024


def example(tokenizer, row: dict) -> dict:
    call = {"type": "function", "function": {"name": row["expected"], "arguments": {}}}
    asked = prompt(tokenizer, row["text"])
    full = tokenizer.apply_chat_template(
        messages(row["text"]) + [{"role": "assistant", "tool_calls": [call]}], tools=TOOLS, tokenize=False
    )
    if not full.startswith(asked):
        raise ValueError("the training text does not start with the prompt used for testing")
    question = tokenizer(asked, add_special_tokens=False)["input_ids"]
    answer = tokenizer(full[len(asked) :], add_special_tokens=False)["input_ids"]
    if len(question) + len(answer) > MAX_TOKENS:
        raise ValueError(f"message {row.get('id')} is too long and would be cut")
    return {"input_ids": question + answer, "completion_mask": [0] * len(question) + [1] * len(answer)}


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("name", help="name of this run, such as run1")
    args.add_argument("--epochs", type=int, default=8)
    args.add_argument("--rate", type=float, default=5e-5)
    args.add_argument("--limit", type=int)
    a = args.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="eager")
    rows = load(DATA / "train.jsonl")[: a.limit]
    folder = ROOT / "models" / a.name
    SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([example(tokenizer, r) for r in rows]),
        args=SFTConfig(
            output_dir=str(folder), num_train_epochs=a.epochs, learning_rate=a.rate,
            per_device_train_batch_size=4, lr_scheduler_type="constant", max_length=MAX_TOKENS,
            packing=False, gradient_checkpointing=False, save_strategy="epoch", save_only_model=True,
            logging_steps=20, report_to="none", seed=0,
        ),
    ).train()

    practice = rows if a.limit else load(DATA / "practice.jsonl")
    for path in sorted(folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        saved = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(model.device)
        done = answer_all(saved, tokenizer, practice)
        right = sum(r["chosen"] == r["expected"] for r in done)
        print(f"{path.name}: {right}/{len(done)} = {right / len(done):.1%}, "
              f"no valid action: {sum(r['chosen'] is None for r in done)}", flush=True)


if __name__ == "__main__":
    main()
