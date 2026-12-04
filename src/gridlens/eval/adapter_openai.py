"""
OpenAI GPT-4o adapter.
"""

from __future__ import annotations

import os

import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from gridlens.eval.adapter_base import BaseAdapter


class OpenAIAdapter(BaseAdapter):
    def __init__(self, model: str = "gpt-4o", api_key: str | None = None) -> None:
        self.model_id = model
        self._client = openai.AsyncOpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def _call_api(
        self,
        prompt: str,
        image_b64: str,
        image_ext: str,
    ) -> tuple[str, int | None, int | None]:
        media_type = "image/png" if image_ext.lower() in (".png", "") else "image/jpeg"

        response = await self._client.chat.completions.create(
            model=self.model_id,
            max_tokens=256,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{image_b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        raw = response.choices[0].message.content or ""
        usage = response.usage
        return raw, usage.prompt_tokens if usage else None, usage.completion_tokens if usage else None
