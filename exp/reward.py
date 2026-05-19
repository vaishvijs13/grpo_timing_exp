import re

_BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")


def extract_boxed(text: str) -> int | None:
    matches = _BOXED_RE.findall(text)
    if not matches:
        return None
    raw = matches[-1].replace(",", "").strip()
    try:
        return int(float(raw))
    except (ValueError, OverflowError):
        return None


def compute_reward(response: str, gold: int) -> float:
    pred = extract_boxed(response)
    if pred is None:
        return 0.0
    return 1.0 if pred == gold else 0.0
