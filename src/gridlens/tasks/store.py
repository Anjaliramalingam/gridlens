"""
JSONL task store — append-only, with optional in-memory index.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

from gridlens.tasks.schema import Task, ModelAnswer


class TaskStore:
    """
    Append-only JSONL store for Task objects.

    File format: one JSON object per line (newline-delimited JSON / JSONL).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def append(self, task: Task) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(task.model_dump_json() + "\n")

    def append_many(self, tasks: list[Task]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            for task in tasks:
                fh.write(task.model_dump_json() + "\n")

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[Task]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield Task.model_validate_json(line)

    def all(self) -> list[Task]:
        return list(self)

    def sample(self, n: int, seed: int | None = None) -> list[Task]:
        tasks = self.all()
        rng = random.Random(seed)
        return rng.sample(tasks, min(n, len(tasks)))

    def by_type(self, task_type: str) -> list[Task]:
        from gridlens.tasks.schema import TaskType
        tt = TaskType(task_type)
        return [t for t in self if t.task_type == tt]

    def __len__(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())


class ResultStore:
    """JSONL store for ModelAnswer objects."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, answer: ModelAnswer) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(answer.model_dump_json() + "\n")

    def save_all(self, answers: list[ModelAnswer]) -> None:
        """Atomically overwrite the store with *answers* (prevents duplicates on resume)."""
        tmp = self.path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for answer in answers:
                fh.write(answer.model_dump_json() + "\n")
        tmp.replace(self.path)

    def __iter__(self) -> Iterator[ModelAnswer]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield ModelAnswer.model_validate_json(line)

    def all(self) -> list[ModelAnswer]:
        return list(self)
