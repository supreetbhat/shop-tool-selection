"""The five actions, and the prompt every FunctionGemma model gets."""

ACTIONS = {
    "track_order": "The customer wants to know where an order is, when it arrives or why it is late.",
    "cancel_order": "The customer wants to stop an order that has not arrived yet.",
    "return_item": "The customer wants to send back an item they received and does not want a replacement.",
    "exchange_item": (
        "The customer wants a different size, colour or replacement for an item they received, "
        "or says the size is wrong without asking for anything else."
    ),
    "talk_to_human": (
        "The customer asks for a person, makes two different requests, reports a broken or wrong item "
        "without saying what they want, or needs something the other actions do not cover."
    ),
}

# Google requires this sentence to switch on function calling.
DEVELOPER = "You are a model that can do function calling with the following functions"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    }
    for name, description in ACTIONS.items()
]


def messages(text: str) -> list[dict]:
    return [{"role": "developer", "content": DEVELOPER}, {"role": "user", "content": text}]
