"""3-shot <think>/<answer> GSM8K prompt, copied verbatim from Helios-YQH/llm-from-scratch (MIT license,
post-training/lm_alignment/prompts/r1_zero_three_shot_gsm8k.prompt; same text as Appendix A.1 of arXiv 2610.04928).

The template ends with 'Assistant: <think>' (no trailing space/newline); the model's completion continues from there.
"""
from pathlib import Path

PROMPT_PATH = Path(__file__).resolve().parent.parent / "configs" / "prompts" / "r1_zero_three_shot_gsm8k.prompt"

# The three worked examples inside the template. They must be excluded from every split.
FEWSHOT_QUESTIONS = [
    "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
    "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
    "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
]


def load_template() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def build_prompt(question: str, template: str = None) -> str:
    template = load_template() if template is None else template
    return template.replace("{question}", question.strip())   # not str.format: questions may contain braces
