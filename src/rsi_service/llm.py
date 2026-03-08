from __future__ import annotations

import asyncio
import os


class GeminiGenerator:
    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        self.model_name = model
        self.api_key = api_key or os.getenv("RSI_GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self._ready = False
        self._genai = None
        self.last_error: str = ""

    def _ensure_ready(self) -> tuple[bool, str | None]:
        if self._ready:
            return True, None
        if not self.api_key:
            self.last_error = "Gemini API key missing (`RSI_GEMINI_API_KEY` or `GOOGLE_API_KEY`)."
            return False, "Gemini API key missing (`RSI_GEMINI_API_KEY` or `GOOGLE_API_KEY`)."
        try:
            import google.generativeai as genai  # type: ignore
        except Exception:
            self.last_error = "Package `google-generativeai` not installed."
            return False, "Package `google-generativeai` not installed."
        genai.configure(api_key=self.api_key)
        self._genai = genai
        self._ready = True
        self.last_error = ""
        return True, None

    async def generate(self, prompt: str) -> str | None:
        ok, _ = self._ensure_ready()
        if not ok:
            return None
        assert self._genai is not None
        loop = asyncio.get_event_loop()

        try:
            model = self._genai.GenerativeModel(self.model_name)
            response = await loop.run_in_executor(None, model.generate_content, prompt)
            text = getattr(response, "text", None)
            if text and str(text).strip():
                self.last_error = ""
                return str(text).strip()
            # Fallback parse for responses where `.text` is empty but parts exist.
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                joined = " ".join(str(getattr(part, "text", "")).strip() for part in parts if getattr(part, "text", ""))
                if joined.strip():
                    self.last_error = ""
                    return joined.strip()
            self.last_error = "Empty Gemini response."
            return None
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def status(self) -> dict[str, str]:
        ok, reason = self._ensure_ready()
        return {
            "provider": "gemini",
            "model": self.model_name,
            "status": "ready" if ok else "not_ready",
            "reason": reason or "",
            "last_error": self.last_error,
        }


__all__ = ["GeminiGenerator"]
