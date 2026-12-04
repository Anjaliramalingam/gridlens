"""
Pydantic v2 task schema.

A *Task* captures:
  - the circuit definition
  - the question asked of the LLM
  - the ground-truth answer (computed by CrossVerifiedSolver)
  - metadata for versioning and reproducibility
"""

from __future__ import annotations

import hashlib
import uuid
from enum import Enum
from pathlib import Path
from typing import Any, Union

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Task types
# ---------------------------------------------------------------------------

class TaskType(str, Enum):
    REACHABILITY = "reachability"
    CONNECTIVITY = "connectivity"
    COMPONENT_COUNT = "component_count"
    SHORT_CIRCUIT = "short_circuit"


# ---------------------------------------------------------------------------
# Answer types
# ---------------------------------------------------------------------------

AnswerValue = Union[bool, int, float, str, list[str]]


# ---------------------------------------------------------------------------
# Image record
# ---------------------------------------------------------------------------

class ImageRecord(BaseModel):
    image_id: str
    path: str                       # relative to dataset root
    width: int
    height: int
    style: str = "clean"           # clean | printed | handdrawn | scanned
    rotation_deg: float = 0.0
    skew_deg: float = 0.0
    noise_sigma: float = 0.0
    sha256: str = ""

    def compute_sha256(self, data: bytes) -> None:
        self.sha256 = hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

class Task(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    schema_version: str = "1.0"

    # Circuit
    circuit_id: str
    circuit: dict[str, Any]         # serialised CircuitGraph.to_dict()

    # Task definition
    task_type: TaskType
    question: str                   # natural-language question for the LLM
    answer: AnswerValue             # ground-truth answer
    answer_type: str                # "bool" | "int" | "str"

    # Optional task-specific parameters
    params: dict[str, Any] = Field(default_factory=dict)

    # Images (may be multiple styles)
    images: list[ImageRecord] = Field(default_factory=list)

    # Provenance
    topology: str = "random"
    seed: int | None = None
    generator_version: str = "1.0"

    @field_validator("answer", mode="before")
    @classmethod
    def coerce_answer(cls, v: Any) -> Any:
        return v

    @model_validator(mode="after")
    def set_answer_type(self) -> "Task":
        if self.answer_type == "":
            self.answer_type = type(self.answer).__name__
        return self

    def question_prompt(self, style: str = "default") -> str:
        """Return the question formatted for a multimodal LLM prompt."""
        base = (
            "You are analysing an electrical circuit diagram.\n"
            f"Question: {self.question}\n"
            "Answer with ONLY the answer value — no explanation.\n"
            "For yes/no questions answer exactly 'yes' or 'no'.\n"
            "For count questions answer with just the integer.\n"
        )
        return base


# ---------------------------------------------------------------------------
# Evaluation result
# ---------------------------------------------------------------------------

class ModelAnswer(BaseModel):
    task_id: str
    model_id: str
    style: str = "clean"
    raw_response: str
    parsed_answer: AnswerValue | None = None
    exact_match: bool | None = None
    set_f1: float | None = None
    latency_s: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Dataset manifest
# ---------------------------------------------------------------------------

class DatasetManifest(BaseModel):
    dataset_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    schema_version: str = "1.0"
    n_tasks: int = 0
    task_type_counts: dict[str, int] = Field(default_factory=dict)
    generator_config: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""
