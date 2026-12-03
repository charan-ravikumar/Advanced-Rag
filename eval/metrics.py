"""
eval/metrics.py — two dependency-free metric helpers: the old token-F1 passage match (kept as a secondary column of the
retrieval evaluation) and SQuAD-style answer token-F1.
"""

import re
import string
from collections import Counter

MATCH_THRESHOLD = 0.25


def token_f1_set(a: str, b: str) -> float:
    """Unigram-set F1 used to decide whether a chunk matches a gold passage."""
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta or not tb:
        return 0.0
    inter = ta & tb
    p = len(inter) / len(ta)
    r = len(inter) / len(tb)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def is_relevant(gold_evidence: list, chunk: str) -> bool:
    return any(token_f1_set(ev, chunk) >= MATCH_THRESHOLD for ev in gold_evidence)


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)
