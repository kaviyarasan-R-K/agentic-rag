from ..evaluation.generation_metrics import citation_stats, faithfulness_lexical, is_refusal
from ..generate import REFUSAL, build_prompt
from ..textutil import tokenize


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def remove_overlap(train_questions: list[str], eval_questions: list[str], threshold: float = 0.8):
    """(kept, dropped): drops training questions that equal or nearly equal an evaluation question."""
    eval_sets = [set(tokenize(q)) for q in eval_questions]
    kept, dropped = [], []
    for q in train_questions:
        s = set(tokenize(q))
        (dropped if any(_jaccard(s, e) >= threshold for e in eval_sets) else kept).append(q)
    return kept, dropped


def build_sft_examples(app, principal, questions: list[dict], min_faithfulness: float = 0.9, canary: str = "CANARY-SFT"):
    """questions: [{'question', 'answerable'}]. Returns (examples, stats).
    Each example: {'messages': [{'role': 'system'|'user'|'assistant', 'content': ...}]}"""
    examples, stats = [], {"kept": 0, "refusals": 0, "dropped_ungrounded": 0, "dropped_other": 0}
    for item in questions:
        ans = app.chat(principal, item["question"], use_cache=False)
        if not ans.hits:
            stats["dropped_other"] += 1
            continue
        prompt, _ = build_prompt(item["question"], ans.hits, [], canary)
        if item.get("answerable", True) is False:
            target = REFUSAL                                           # teach the refusal rule
            stats["refusals"] += 1
        else:
            if ans.refused or is_refusal(ans.text):
                stats["dropped_other"] += 1
                continue
            faith = faithfulness_lexical(ans.text, [h.text for h in ans.hits])
            _, valid = citation_stats(ans.text, len(ans.hits))
            if faith is None or faith < min_faithfulness or valid != 1.0:
                stats["dropped_ungrounded"] += 1
                continue
            target = ans.text
            stats["kept"] += 1
        examples.append({"messages": [{"role": "system", "content": prompt.system},
                                      {"role": "user", "content": prompt.user},
                                      {"role": "assistant", "content": target}]})
    return examples, stats
