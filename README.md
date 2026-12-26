# Shop tool selection

Can a tiny language model read a shop customer's message and pick the right action? I fine-tuned **FunctionGemma 270M** to do it, then compared it with the original model and with a simple text classifier.

> "wheres my parcel its been a week" → `track_order`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="Bar chart of correct answers for the fine-tuned model, the simple classifier and the original model" src="docs/results-light.svg">
</picture>

## Results

All three models answered the same 995 messages, which were not used in training.

| Model | Correct | 95% range | No valid action |
|---|---|---|---|
| Original FunctionGemma 270M | 26.6% | 24.0% to 29.5% | 537 |
| **Fine-tuned FunctionGemma 270M** | **94.8%** | 93.2% to 96.0% | 0 |
| Simple classifier (TF-IDF + logistic regression) | 90.5% | 88.5% to 92.1% | 0 |

- **Fine-tuning added 68 points.** Much of that is learning to answer in the right format: the original model gave no single valid action in 537 of its 995 answers.
- **The simple classifier came close.** The fine-tuned model leads by 4.3 points (95% range 2.3 to 6.4).
- **The clearest difference is messages with two requests at once:** 58 of 59 right, against 29 of 59 for the classifier. Without them, the gap is 1.5 points and could be chance.

## When is fine-tuning worth it?

Build the simple classifier first and look at what it gets wrong. It trained in 0.4 seconds, against 25 minutes for the fine-tuned model. Fine-tuning paid off here for messages with two requests at once. For the four order actions, both did about equally well.

I looked at the message types after seeing the scores, so a new test would have to confirm this pattern.

## The five actions

| Action | When it is right |
|---|---|
| `track_order` | The customer asks where an order is or why it is late |
| `cancel_order` | The customer wants to stop an order that has not arrived |
| `return_item` | The customer wants to send an item back, without a replacement |
| `exchange_item` | The customer wants another size, colour or a replacement |
| `talk_to_human` | The customer asks for a person, makes two requests, or needs something else |

The model only chooses the action. Nothing is carried out.

## How it works

1. **Data:** 1,000 synthetic messages, split into 798 for training and 200 for choosing the settings. Two near-copies were removed.
2. **Training:** 8 epochs with Hugging Face TRL. Epoch 5 scored best on the 200 practice messages, so I kept that one.
3. **Test:** a separate set of 1,000 synthetic messages. Five were left out because they nearly copied the first set.
4. **Scoring:** an answer counts only if it names exactly one valid action. The original and the fine-tuned model get identical prompts.

## Limits

- The training and test messages are synthetic data. Real customers may write differently.
- I did not record which generator produced each set, so both may come from the same one. That would make the scores too high.
- The labels were not all checked by a person, and a few are debatable.
- Every action has the same share of the test. In a real shop the mix will differ, and so will the scores.
- I did not test a better prompt for the original model, larger models or less training data.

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

## Project layout

```text
src/shop_tools/   actions, data, training, prediction, scoring and report
tests/            automated tests
data/             training, practice and test messages
results/          every saved model answer
```

The fine-tuned model is not included. FunctionGemma is covered by the [Gemma terms](https://gemma.ai/resources/terms/).
