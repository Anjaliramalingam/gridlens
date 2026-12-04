"""
Google Gemini adapter.

Uses the current `google-genai` SDK (google.genai).
Falls back to the legacy `google.generativeai` SDK if google.genai is not
installed, so the codebase works with either package.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re

from gridlens.eval.adapter_base import BaseAdapter


class GeminiAdapter(BaseAdapter):
    def __init__(
        self,
        model: str = "gemini-3.8-flash",
        api_key: str | None = None,
        max_attempts: int = 4,
    ) -> None:
        self.model_id = model
        self._api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        self._max_attempts = max_attempts
        self._use_new_sdk = self._init_client()

    def _init_client(self) -> bool:
        """Try the new google-genai SDK first; fall back to generativeai."""
        try:
            import google.genai as genai  # type: ignore[import]
            self._client = genai.Client(api_key=self._api_key)
            return True
        except ImportError:
            pass
        try:
            import google.generativeai as genai_legacy  # type: ignore[import]
            genai_legacy.configure(api_key=self._api_key)
            self._legacy_model = genai_legacy.GenerativeModel(self.model_id)
            return False
        except ImportError as exc:
            raise ImportError(
                "Install either 'google-genai' or 'google-generativeai' to use GeminiAdapter."
            ) from exc

    @staticmethod
    def _parse_retry_delay(err_msg: str) -> float | None:
        m = re.search(r"retry(?:Delay['\"]?:\s*['\"]?| in )(\d+(?:\.\d+)?)s", err_msg, re.IGNORECASE)
        return float(m.group(1)) if m else None

    async def _call_api(
        self,
        prompt: str,
        image_b64: str,
        image_ext: str,
    ) -> tuple[str, int | None, int | None]:
        max_attempts = self._max_attempts
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                return await self._call_api_once(prompt, image_b64, image_ext)
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                # Don't waste time retrying if daily quota or auth/not-found failed
                if any(tok in msg for tok in ("PerDay", "404", "401", "403", "API_KEY_INVALID")):
                    raise
                if attempt == max_attempts - 1:
                    raise
                delay = self._parse_retry_delay(msg)
                if delay is not None:
                    wait_s = min(delay + 1.5, 65.0)
                else:
                    wait_s = min(2.0 ** (attempt + 1), 30.0)
                await asyncio.sleep(wait_s)
        assert last_exc is not None
        raise last_exc

    async def _call_api_once(
        self,
        prompt: str,
        image_b64: str,
        image_ext: str,
    ) -> tuple[str, int | None, int | None]:
        image_bytes = base64.b64decode(image_b64)
        mime_type = "image/png" if image_ext.lower() in (".png", "") else "image/jpeg"

        loop = asyncio.get_event_loop()

        if self._use_new_sdk:
            import google.genai as genai  # type: ignore[import]
            import google.genai.types as genai_types  # type: ignore[import]

            part_image = genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
            part_text = genai_types.Part.from_text(text=prompt)

            response = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: self._client.models.generate_content(
                        model=self.model_id,
                        contents=[part_image, part_text],
                    ),
                ),
                timeout=60.0,
            )
            raw = response.text or ""
            try:
                meta = response.usage_metadata
                tokens_in = meta.prompt_token_count
                tokens_out = meta.candidates_token_count
            except Exception:
                tokens_in = tokens_out = None
        else:
            response = await loop.run_in_executor(
                None,
                lambda: self._legacy_model.generate_content(
                    [{"mime_type": mime_type, "data": image_bytes}, prompt]
                ),
            )
            raw = response.text or ""
            try:
                usage = response.usage_metadata
                tokens_in = usage.prompt_token_count
                tokens_out = usage.candidates_token_count
            except Exception:
                tokens_in = tokens_out = None

        return raw, tokens_in, tokens_out

