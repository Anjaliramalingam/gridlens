"""
Anthropic Claude adapter.
"""

from __future__ import annotations

import os

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from gridlens.eval.adapter_base import BaseAdapter


class ClaudeAdapter(BaseAdapter):
    def __init__(self, model: str = "claude-opus-4-5", api_key: str | None = None) -> None:
        self.model_id = model
        self._client = anthropic.AsyncAnthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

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

        message = await self._client.messages.create(
            model=self.model_id,
            max_tokens=256,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        raw = message.content[0].text if message.content else ""
        return raw, message.usage.input_tokens, message.usage.output_tokens
