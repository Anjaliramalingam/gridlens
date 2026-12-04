"""
Scoring utilities: exact match and set F1.
"""

from __future__ import annotations

from typing import Any


def exact_match(predicted: Any, ground_truth: Any) -> bool:
    """
    Strict equality check, with normalisation for bools and strings.
    """
    if predicted is None:
        return False

    # Normalise strings
    if isinstance(ground_truth, str) and isinstance(predicted, str):
        return ground_truth.strip().lower() == predicted.strip().lower()

    # Bool answers
    if isinstance(ground_truth, bool):
        if isinstance(predicted, bool):
            return predicted == ground_truth
        if isinstance(predicted, str):
            return (ground_truth and predicted.lower() in ("yes", "true", "1")) or (
                not ground_truth and predicted.lower() in ("no", "false", "0")
            )
        return False

    # Numeric answers
    if isinstance(ground_truth, (int, float)) and isinstance(predicted, (int, float)):
        return int(predicted) == int(ground_truth)

    return predicted == ground_truth


def set_f1(predicted: list[str], ground_truth: list[str]) -> float:
    """
    Compute token-level set F1 between predicted and ground-truth answer sets.
    Used when answers are sets of node IDs or lists.
    """
    pred_set = set(predicted)
    gt_set = set(ground_truth)

    if not gt_set and not pred_set:
        return 1.0
    if not gt_set or not pred_set:
        return 0.0

    tp = len(pred_set & gt_set)
    precision = tp / len(pred_set)
    recall = tp / len(gt_set)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_answer(
    model_answer: "ModelAnswer",  # type: ignore[name-defined]
    task: "Task",  # type: ignore[name-defined]
) -> "ModelAnswer":  # type: ignore[name-defined]
    """
    Compute exact_match (and set_f1 when applicable) for a ModelAnswer.
    Mutates and returns the same object.
    """
    from gridlens.tasks.schema import ModelAnswer, Task  # noqa: F811

    em = exact_match(model_answer.parsed_answer, task.answer)
    model_answer.exact_match = em

    # Set F1 — only when both are lists
    if isinstance(task.answer, list) and isinstance(model_answer.parsed_answer, list):
        model_answer.set_f1 = set_f1(model_answer.parsed_answer, task.answer)

    return model_answer
