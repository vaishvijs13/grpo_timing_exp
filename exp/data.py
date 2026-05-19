import re
from datasets import load_dataset

_ANSWER_RE = re.compile(r"####\s*([\d,\-]+)")


def _parse_gold(answer_text: str) -> int | None:
    m = _ANSWER_RE.search(answer_text)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def format_prompt(question: str) -> str:
    return (
        "Solve this math problem step by step. "
        "Put your final answer inside \\boxed{}.\n\n"
        f"Problem: {question}\n\nSolution:"
    )


def load_gsm8k(n: int = 500) -> list[tuple[str, int]]:
    ds = load_dataset("gsm8k", "main", split="train")
    items: list[tuple[str, int]] = []
    for ex in ds:
        gold = _parse_gold(ex["answer"])
        if gold is None:
            continue
        items.append((format_prompt(ex["question"]), gold))
        if len(items) >= n:
            break
    return items
