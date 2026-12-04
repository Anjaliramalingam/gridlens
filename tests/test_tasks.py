"""
Tests for Pydantic schema, TaskStore, and dataset generator.
"""

import json
import tempfile
from pathlib import Path

import pytest

from gridlens.tasks.generator import generate_dataset
from gridlens.tasks.schema import Task, TaskType
from gridlens.tasks.store import TaskStore


class TestSchema:
    def test_task_round_trip(self):
        task = Task(
            circuit_id="c1",
            circuit={"graph_id": "c1", "nodes": ["n0", "n1"], "edges": []},
            task_type=TaskType.CONNECTIVITY,
            question="Is connected?",
            answer=True,
            answer_type="bool",
        )
        json_str = task.model_dump_json()
        restored = Task.model_validate_json(json_str)
        assert restored.task_id == task.task_id
        assert restored.answer is True
        assert restored.task_type == TaskType.CONNECTIVITY

    def test_question_prompt_contains_question(self):
        task = Task(
            circuit_id="c1",
            circuit={},
            task_type=TaskType.REACHABILITY,
            question="Can current flow from n0 to n5?",
            answer=False,
            answer_type="bool",
        )
        prompt = task.question_prompt()
        assert "n0" in prompt
        assert "n5" in prompt


class TestTaskStore:
    def test_append_and_iterate(self, tmp_path):
        store_path = tmp_path / "tasks.jsonl"
        store = TaskStore(store_path)

        tasks = []
        for i in range(5):
            t = Task(
                circuit_id=f"c{i}",
                circuit={},
                task_type=TaskType.COMPONENT_COUNT,
                question="How many resistors?",
                answer=i,
                answer_type="int",
            )
            store.append(t)
            tasks.append(t)

        loaded = store.all()
        assert len(loaded) == 5
        assert [t.answer for t in loaded] == list(range(5))

    def test_len(self, tmp_path):
        store = TaskStore(tmp_path / "t.jsonl")
        assert len(store) == 0
        store.append(Task(circuit_id="c", circuit={}, task_type=TaskType.CONNECTIVITY, question="q", answer=True, answer_type="bool"))
        assert len(store) == 1


class TestGenerator:
    def test_generate_produces_n_tasks(self, tmp_path):
        out = tmp_path / "tasks.jsonl"
        manifest = generate_dataset(n=10, output_path=out, seed=1)
        assert manifest.n_tasks == 10
        store = TaskStore(out)
        assert len(store) == 10

    def test_generate_all_task_types_appear(self, tmp_path):
        out = tmp_path / "tasks.jsonl"
        generate_dataset(n=50, output_path=out, seed=7, tasks_per_circuit=4)
        store = TaskStore(out)
        types_seen = {t.task_type for t in store}
        # We should see at least 3 of the 4 task types
        assert len(types_seen) >= 3

    def test_runner_resume_deduplicates_errors(self, tmp_path):
        from gridlens.eval.runner import _load_existing_results, _plan_pending_pairs, _summarize_results
        from gridlens.tasks.schema import ModelAnswer
        from gridlens.tasks.store import ResultStore

        ds_path = tmp_path / "tasks.jsonl"
        generate_dataset(n=2, output_path=ds_path, seed=1)
        tasks = TaskStore(ds_path).all()

        res_path = tmp_path / "res.jsonl"
        rs = ResultStore(res_path)
        # Seed store with 1 error + 1 valid duplicate for tasks[0], and 1 error for tasks[1]
        rs.append(ModelAnswer(task_id=tasks[0].task_id, model_id="mock", style="clean", raw_response="", error="503", exact_match=False))
        rs.append(ModelAnswer(task_id=tasks[0].task_id, model_id="mock", style="clean", raw_response="yes", parsed_answer=True, exact_match=True))
        rs.append(ModelAnswer(task_id=tasks[1].task_id, model_id="mock", style="clean", raw_response="", error="429 rate limit", exact_match=False))

        existing = _load_existing_results(rs, resume=True, overwrite=False)
        assert len(existing) == 2
        assert existing[(tasks[0].task_id, "clean")].error is None

        pending = _plan_pending_pairs(tasks, ["clean"], existing)
        assert len(pending) == 1
        assert pending[0][0].task_id == tasks[1].task_id

        # Simulate retry succeeding and atomic save_all
        existing[(tasks[1].task_id, "clean")] = ModelAnswer(
            task_id=tasks[1].task_id, model_id="mock", style="clean", raw_response="no", parsed_answer=False, exact_match=True
        )
        rs.save_all(list(existing.values()))
        final_rows = ResultStore(res_path).all()
        assert len(final_rows) == 2
        metrics = _summarize_results(final_rows)
        assert metrics["n_errors"] == 0
        assert metrics["valid_accuracy"] == 1.0
