# Shop tool selection

I fine-tuned a tiny language model (**FunctionGemma 270M**) to read a shop customer's message and pick the right action. On 995 synthetic test messages it went from **26.6% to 94.8%** correct. A simple text classifier reached 90.5%.

**Try the model:** [SupreetBhat/functiongemma-270m-shop-tools](https://huggingface.co/SupreetBhat/functiongemma-270m-shop-tools) on Hugging Face

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="Bar chart of correct answers for the fine-tuned model, the simple classifier and the original model" src="docs/results-light.svg">
</picture>

## The five actions

| Action | When it is right |
|---|---|
| `track_order` | The customer asks where an order is or why it is late |
| `cancel_order` | The customer wants to stop an order that has not arrived |
| `return_item` | The customer wants to send an item back, without a replacement |
| `exchange_item` | The customer wants another size, colour or a replacement |
| `talk_to_human` | The customer asks for a person, makes two requests, or needs something else |

The model only chooses the action. Nothing is carried out.

## Before and after

Real answers from the test:

| Customer message | Original model | Fine-tuned model |
|---|---|---|
| "package status pls #29481" | "I apologize, but I cannot assist..." | `track_order` |
| "want to return my salad spinner, arrived yesterday" | `exchange_item` | `return_item` |
| "real agent pls" | "I am sorry, but I cannot assist..." | `talk_to_human` |

## Results

All three models answered the same 995 messages, which were not used in training.

| Model | Correct | 95% range | No valid action |
|---|---|---|---|
| Original FunctionGemma 270M | 26.6% | 24.0% to 29.5% | 537 |
| **Fine-tuned FunctionGemma 270M** | **94.8%** | 93.2% to 96.0% | 0 |
| Simple classifier (TF-IDF + logistic regression) | 90.5% | 88.5% to 92.1% | 0 |

- **Fine-tuning added 68 points.** The original model gave no valid action in 537 answers: 323 had no action at all, 213 named several and 1 named an action that does not exist. Counting its first action whenever it gave one would only raise it to 33.8%.
- **The simple classifier came close.** The fine-tuned model leads by 4.3 points (95% range 2.3 to 6.4).
- **The clearest difference is messages with two requests at once:** 58 of 59 right, against 29 of 59 for the classifier. Without them, the gap is 1.5 points and could be chance.
- **The fine-tuned model still gets 52 wrong.** 25 of those went to a person when an action would have fitted. The weakest group is requests no other action covers: 50 of 60 right.

## How it works

1. **Data:** 1,000 synthetic messages, split into 798 for training and 200 for choosing the settings. Two near-copies were removed.
2. **Training:** 8 epochs with Hugging Face TRL. Epoch 5 scored best on the 200 practice messages, so I kept that one.
3. **Test:** a separate set of 1,000 synthetic messages. Five were left out because they nearly copied the first set.
4. **Scoring:** an answer counts only if it names exactly one valid action. The original and the fine-tuned model get identical prompts.

## Conclusion: classifier or fine-tuned model?

**Start with the simple classifier. Fine-tune only if it fails on messages that matter to you.**

| What I compared | Simple classifier | Fine-tuned model |
|---|---|---|
| All messages | 90.5% | **94.8%** |
| The four order actions | 94.1% | 95.0% |
| Two requests in one message | 29 of 59 | **58 of 59** |
| Training time | **0.4 seconds** | 25 minutes |

**Choose the classifier when:**
- each message asks for one clear thing. On the four order actions it was about as good as the fine-tuned model.
- you want to retrain often, because it takes less than a second.

**Choose the fine-tuned model when:**
- one message can hold several requests. In 30 of 59 such messages the classifier picked an order action and missed that a person was needed.
- those mistakes cost more than the longer training and the larger model.

**Do not use the original model as it is.** With the same prompt it was right only 26.6% of the time.

I compared the message types after seeing the scores, so a new test should confirm this pattern.

## Run it

You need [uv](https://docs.astral.sh/uv/) and access to [FunctionGemma](https://huggingface.co/google/functiongemma-270m-it) on Hugging Face. I trained on a MacBook with an M4 Pro.

```bash
uv sync
uv run pytest                                      # run the tests
uv run python -m shop_tools.report                 # rebuild the results from the saved answers
```

To repeat the whole experiment:

```bash
uv run hf auth login
uv run python -m shop_tools.data split             # training and practice messages
uv run python -m shop_tools.train run1             # fine-tune, one saved model per epoch
cp -R models/run1/checkpoint-1000 models/tuned     # epoch 5 scored best on practice

uv run python -m shop_tools.data prepare-test      # remove near-copies from the test
uv run python -m shop_tools.predict original --set test
uv run python -m shop_tools.predict tuned --model models/tuned --set test
uv run python -m shop_tools.classifier --set test
uv run python -m shop_tools.report
```

The fine-tuned model is not included. FunctionGemma is covered by the [Gemma terms](https://gemma.ai/resources/terms/).
