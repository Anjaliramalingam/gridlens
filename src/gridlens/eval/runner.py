"""
Async evaluation runner.

Loads a TaskStore, calls the specified adapter for each task, scores
results, and writes them to a ResultStore.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Sequence

from tqdm.asyncio import tqdm_asyncio

from gridlens.eval.adapter_base import BaseAdapter
from gridlens.eval.scoring import score_answer
from gridlens.tasks.schema import ModelAnswer, Task
from gridlens.tasks.store import ResultStore, TaskStore


class _RateLimiter:
    """Simple async min-interval rate limiter for API calls."""

    def __init__(self, rpm: float | None) -> None:
        self._interval = (60.0 / rpm) if rpm and rpm > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next_time = 0.0

    async def acquire(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                await asyncio.sleep(self._next_time - now)
                now = time.monotonic()
            self._next_time = now + self._interval


async def _evaluate_task(
    task: Task,
    adapter: BaseAdapter,
    image_dir: Path,
    style: str = "clean",
    semaphore: asyncio.Semaphore | None = None,
    limiter: _RateLimiter | None = None,
) -> ModelAnswer | None:
    """Evaluate a single (task, style) pair with concurrency & rate limiting."""
    image_path = image_dir / f"{task.task_id}_{style}.png"
    if not image_path.exists():
        # Try matching image attached to the task
        matching = [img.path for img in task.images if img.style == style]
        if matching and Path(matching[0]).exists():
            image_path = Path(matching[0])
        elif task.images and style == "clean" and Path(task.images[0].path).exists():
            image_path = Path(task.images[0].path)
        else:
            return None

    async def _run_one() -> ModelAnswer:
        if limiter:
            await limiter.acquire()
        return await adapter.evaluate(task, image_path, style=style)

    if semaphore:
        async with semaphore:
            answer = await _run_one()
    else:
        answer = await _run_one()

    return score_answer(answer, task)


def _load_existing_results(
    result_store: ResultStore,
    resume: bool,
    overwrite: bool,
) -> dict[tuple[str, str], ModelAnswer]:
    """Load existing results keyed by (task_id, style), preferring non-error answers."""
    existing: dict[tuple[str, str], ModelAnswer] = {}
    if not overwrite and resume and result_store.path.exists():
        for ans in result_store:
            key = (ans.task_id, ans.style)
            if key not in existing or (existing[key].error is not None and ans.error is None):
                existing[key] = ans
    return existing


def _plan_pending_pairs(
    tasks: Sequence[Task],
    styles: Sequence[str],
    existing: dict[tuple[str, str], ModelAnswer],
) -> list[tuple[Task, str]]:
    """Return only (task, style) pairs that have not succeeded yet."""
    pending: list[tuple[Task, str]] = []
    for task in tasks:
        for st in styles:
            prev = existing.get((task.task_id, st))
            if prev is not None and prev.error is None:
                continue
            pending.append((task, st))
    return pending


def _summarize_results(answers: Sequence[ModelAnswer]) -> dict[str, float]:
    """Compute overall and valid-only accuracy metrics."""
    valid = [a for a in answers if a.error is None and a.exact_match is not None]
    em_all = [a for a in answers if a.exact_match is not None]
    errors = sum(1 for a in answers if a.error is not None)
    return {
        "exact_match_accuracy": (sum(int(bool(a.exact_match)) for a in em_all) / len(em_all)) if em_all else 0.0,
        "valid_accuracy": (sum(int(bool(a.exact_match)) for a in valid) / len(valid)) if valid else 0.0,
        "n_evaluated": len(em_all),
        "n_valid": len(valid),
        "n_errors": errors,
    }


async def run_evaluation(
    dataset_path: str | Path,
    adapter: BaseAdapter,
    output_path: str | Path,
    image_dir: str | Path,
    style: str = "clean",
    styles: Sequence[str] | None = None,
    max_concurrency: int = 5,
    limit: int | None = None,
    resume: bool = True,
    overwrite: bool = False,
    rpm: float | None = None,
) -> dict[str, float]:
    """
    Run evaluation of *adapter* on tasks in *dataset_path*.

    Supports multiple styles, rate limiting (*rpm*), clean resume (skips already
    succeeded (task_id, style) pairs and retries failed ones), and overwrite mode.
    Returns aggregate metrics: {metric: value}.
    """
    store = TaskStore(dataset_path)
    result_store = ResultStore(output_path)
    sem = asyncio.Semaphore(max_concurrency)
    limiter = _RateLimiter(rpm)
    image_dir = Path(image_dir)

    style_list = list(styles) if styles else [style]
    tasks = store.all()
    if limit:
        tasks = tasks[:limit]

    existing = _load_existing_results(result_store, resume=resume, overwrite=overwrite)
    pending_pairs = _plan_pending_pairs(tasks, style_list, existing)

    if pending_pairs:
        coros = [
            _evaluate_task(task, adapter, image_dir, style=st, semaphore=sem, limiter=limiter)
            for task, st in pending_pairs
        ]
        new_answers = await tqdm_asyncio.gather(*coros, desc=f"Evaluating {adapter.model_id}")
        for ans in new_answers:
            if ans is not None:
                existing[(ans.task_id, ans.style)] = ans

    all_answers = list(existing.values())
    if all_answers or overwrite:
        result_store.save_all(all_answers)

    return _summarize_results(all_answers)


def get_adapter(model: str) -> BaseAdapter:
    """Factory: return the right adapter for a model identifier string."""
    model_lower = model.lower()
    if "claude" in model_lower:
        from gridlens.eval.adapter_claude import ClaudeAdapter
        return ClaudeAdapter(model=model)
    if "gpt" in model_lower or "openai" in model_lower:
        from gridlens.eval.adapter_openai import OpenAIAdapter
        return OpenAIAdapter(model=model)
    if "gemini" in model_lower or "gemma" in model_lower:
        from gridlens.eval.adapter_gemini import GeminiAdapter
        return GeminiAdapter(model=model)
    raise ValueError(f"Unknown model: {model!r}. Expected 'claude-*', 'gpt-*', 'gemini-*', or 'gemma-*'.")
