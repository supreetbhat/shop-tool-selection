import pytest

from shop_tools.scoring import chosen_action, difference, wilson


def call(name, details=""):
    return f"<start_function_call>call:{name}{{{details}}}<end_function_call>"


def test_correct_call():
    assert chosen_action(call("track_order")) == "track_order"


def test_wrong_action_is_still_read_as_that_action():
    assert chosen_action(call("return_item")) != "exchange_item"


def test_extra_details_and_text_are_ignored():
    answer = "Sure. " + call("exchange_item", "size:<escape>43<escape>") + "<start_function_response>"
    assert chosen_action(answer) == "exchange_item"


@pytest.mark.parametrize("answer", [
    call("refund_order"),
    "",
    "track_order",
    call("track_order") + call("cancel_order"),
    call("track_order") + call("track_order"),
    "<start_function_call>call:track_order{",
    call("track_order") + "<start_function_call>call:cancel",
])
def test_no_valid_action(answer):
    assert chosen_action(answer) is None


def test_wilson_matches_known_value():
    low, high = wilson(85, 100)
    assert low == pytest.approx(0.767, abs=0.001)
    assert high == pytest.approx(0.907, abs=0.001)


def test_difference():
    gain, low, high = difference([False] * 50 + [True] * 50, [True] * 80 + [False] * 20)
    assert gain == pytest.approx(0.30)
    assert low < gain < high


def test_difference_needs_the_same_messages():
    with pytest.raises(ValueError):
        difference([True], [True, False])
