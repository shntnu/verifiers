from datasets import Dataset

import verifiers as vf

SYSTEM_PROMPT = "Reply with exactly the requested phrase. Nothing else."

TASKS = [
    ("Reply with exactly hello rlm.", "hello rlm"),
    ("Reply with exactly taskset harness.", "taskset harness"),
    ("Reply with exactly runtime boundary.", "runtime boundary"),
    ("Reply with exactly sandbox lease.", "sandbox lease"),
    ("Reply with exactly toolset scope.", "toolset scope"),
    ("Reply with exactly group reward.", "group reward"),
    ("Reply with exactly endpoint proxy.", "endpoint proxy"),
    ("Reply with exactly cleanup signal.", "cleanup signal"),
    ("Reply with exactly harbor task.", "harbor task"),
    ("Reply with exactly recursive model.", "recursive model"),
]


def build_dataset():
    return Dataset.from_list([{"question": q, "answer": a, "info": {}} for q, a in TASKS])


def _extract_text(completion) -> str:
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            content = None
            if isinstance(msg, dict):
                content = msg.get("content", "")
            elif hasattr(msg, "content"):
                content = msg.content
            if isinstance(content, str):
                parts.append(content)
        return " ".join(parts)
    return str(completion)


def _strip_think(text: str) -> str:
    import re
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def exact_match_reward(completion, answer, **kwargs) -> float:
    raw = _extract_text(completion)
    text = _strip_think(raw).strip().lower()
    target = answer.strip().lower()
    if text == target:
        return 1.0
    if target in text:
        return 0.8
    words = target.split()
    hits = sum(1 for w in words if w in text)
    return 0.2 * (hits / len(words))


def brevity_reward(completion, answer, **kwargs) -> float:
    raw = _extract_text(completion)
    text = _strip_think(raw)
    length = len(text.split())
    if length <= 5:
        return 1.0
    return max(0.0, 1.0 - (length - 5) / 20.0)


def load_environment(**kwargs) -> vf.Environment:
    rubric = vf.Rubric(
        funcs=[exact_match_reward, brevity_reward],
        weights=[0.8, 0.2],
    )
    return vf.SingleTurnEnv(
        dataset=build_dataset,
        system_prompt=SYSTEM_PROMPT,
        rubric=rubric,
    )
