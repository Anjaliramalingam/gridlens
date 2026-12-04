"""
Base adapter interface for LLM evaluation.
"""

from __future__ import annotations

import abc
import base64
import io
import time
from pathlib import Path
from typing import Any

from gridlens.tasks.schema import ModelAnswer, Task


class BaseAdapter(abc.ABC):
    """
    Abstract base class for a multimodal LLM adapter.

    Subclasses must implement `_call_api`.
    """

    model_id: str = "unknown"

    async def evaluate(
        self,
        task: Task,
        image_path: str | Path,
        style: str = "clean",
    ) -> ModelAnswer:
        """
        Send the task question + image to the LLM and return a ModelAnswer.
        """
        image_path = Path(image_path)
        image_b64 = self._encode_image(image_path)

        prompt = task.question_prompt(style=style)

        t0 = time.monotonic()
        try:
            raw, tokens_in, tokens_out = await self._call_api(prompt, image_b64, image_path.suffix)
            latency = time.monotonic() - t0
        except Exception as exc:
            latency = time.monotonic() - t0
            return ModelAnswer(
                task_id=task.task_id,
                model_id=self.model_id,
                style=style,
                raw_response="",
                error=str(exc),
                latency_s=latency,
            )

        parsed = self._parse_answer(raw, task.answer_type)

        return ModelAnswer(
            task_id=task.task_id,
            model_id=self.model_id,
            style=style,
            raw_response=raw,
            parsed_answer=parsed,
            latency_s=latency,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    @abc.abstractmethod
    async def _call_api(
        self,
        prompt: str,
        image_b64: str,
        image_ext: str,
    ) -> tuple[str, int | None, int | None]:
        """
        Return (raw_text_response, tokens_in, tokens_out).
        tokens_in / tokens_out may be None if the API does not report them.
        """

    @staticmethod
    def _encode_image(path: Path) -> str:
        return base64.b64encode(path.read_bytes()).decode()

    @staticmethod
    def _parse_answer(raw: str, answer_type: str) -> Any:
        """Best-effort parse of the raw LLM response into the expected type."""
        text = raw.strip().lower()

        if answer_type == "bool":
            if text in ("yes", "true", "1"):
                return True
            if text in ("no", "false", "0"):
                return False
            # Try to find a yes/no inside a longer string
            if "yes" in text:
                return True
            if "no" in text:
                return False
            return None

        if answer_type == "int":
            import re
            m = re.search(r"\d+", raw)
            return int(m.group()) if m else None

        if answer_type == "float":
            import re
            m = re.search(r"[\d.]+", raw)
            return float(m.group()) if m else None

        return raw.strip()
