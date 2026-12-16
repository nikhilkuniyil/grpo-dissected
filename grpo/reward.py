"""Reward for GSM8K: strict numeric match on the content of the last complete <answer>...</answer> tag.

Reward is 1.0 only if the tag exists, its content is a plain number, and it equals the gold number.
'format_ok' (a complete tag exists) is logged separately and is never rewarded.
Strictness choices (review these): text like '18 dollars' counts as NOT a number; '$1,234.50' and '18.00' are fine.
"""
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional

_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def extract_answer(completion: str) -> Optional[str]:
    """Content of the LAST complete <answer> tag, or None (missing or truncated tag)."""
    matches = _TAG.findall(completion)
    return matches[-1] if matches else None


def parse_number(text: str) -> Optional[Decimal]:
    """'$1,234.50' -> Decimal('1234.50'); returns None if anything but a plain number remains."""
    t = text.strip().replace(",", "")
    sign = ""
    if t.startswith("-"):
        sign, t = "-", t[1:].strip()
    t = t.removeprefix("$").strip()
    if re.fullmatch(r"\d+\.", t):      # '18.' (sentence-final period)
        t = t[:-1]
    t = sign + t
    if not _NUMBER.fullmatch(t):
        return None
    try:
        return Decimal(t)
    except InvalidOperation:
        return None


def parse_gold(gsm8k_answer: str) -> Decimal:
    """GSM8K gold: the number after '####' (commas removed)."""
    if "####" not in gsm8k_answer:
        raise ValueError("no '####' in gold answer")
    num = parse_number(gsm8k_answer.split("####")[-1])
    if num is None:
        raise ValueError(f"unparseable gold: {gsm8k_answer[-40:]!r}")
    return num


@dataclass(frozen=True)
class RewardResult:
    reward: float
    format_ok: bool


def score(completion: str, gold: Decimal) -> RewardResult:
    ans = extract_answer(completion)
    if ans is None:
        return RewardResult(0.0, False)
    val = parse_number(ans)
    return RewardResult(1.0 if val is not None and val == gold else 0.0, True)
