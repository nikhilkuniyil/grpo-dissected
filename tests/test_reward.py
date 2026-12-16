from decimal import Decimal as D
import pytest
from grpo.reward import extract_answer, parse_number, parse_gold, score


@pytest.mark.parametrize("text,want", [
    ("18", D(18)), (" 18 ", D(18)), ("18.00", D(18)), ("1,234", D(1234)), ("$1,234.50", D("1234.50")),
    ("-5", D(-5)), ("-$5", D(-5)), ("18.", D(18)), ("0.5", D("0.5")),
])
def test_parse_number_accepts(text, want):
    assert parse_number(text) == want


@pytest.mark.parametrize("text", ["", "abc", "18 dollars", "1/2", "1e3", "--5", "5-", "1.2.3", "18%", "$"])
def test_parse_number_rejects(text):
    assert parse_number(text) is None


def test_gold():
    assert parse_gold("blah blah\n#### 1,234") == D(1234)
    assert parse_gold("x #### -7") == D(-7)
    with pytest.raises(ValueError):
        parse_gold("no marker")


def test_extract_last_complete_tag():
    assert extract_answer("<answer>1</answer> then <answer>2</answer>") == "2"
    assert extract_answer("<think>x</think><answer>\n42\n</answer>") == "\n42\n"


def test_truncated_or_missing_tag_is_format_failure():
    for c in ["<answer>42", "no tag 42", "<answer>42</answr>", ""]:
        r = score(c, D(42))
        assert (r.reward, r.format_ok) == (0.0, False)


def test_score_correct_wrong_and_unparseable():
    assert score("<answer>42</answer>", D(42)).reward == 1.0
    assert score("<answer>42.0</answer>", D(42)).reward == 1.0
    wrong = score("<answer>41</answer>", D(42))
    assert (wrong.reward, wrong.format_ok) == (0.0, True)
    junk = score("<answer>42 apples</answer>", D(42))
    assert (junk.reward, junk.format_ok) == (0.0, True)
