"""
Unified LLM Client for QueryPilot.
Single entry point for Google Gemini, OpenAI, Groq, and local Ollama chat completions,
so SQL synthesis, answer summaries, and connection tests share one code path.
Zero emojis used in this file.
"""

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


class LLMClient:
    def __init__(self, settings):
        self.settings = settings
        self.last_error: Optional[str] = None

    def provider_chain(self) -> List[str]:
        """
        Returns the ordered list of providers to try for the configured mode.
        An explicitly chosen provider is used alone so failures are visible
        instead of silently switching to another backend.
        """
        provider = (self.settings.default_llm_provider or "auto").lower()
        if provider in ["gemini", "openai", "groq", "ollama"]:
            return [provider]
        if provider == "auto":
            chain = []
            if self.settings.gemini_api_key:
                chain.append("gemini")
            if self.settings.openai_api_key:
                chain.append("openai")
            if getattr(self.settings, "groq_api_key", ""):
                chain.append("groq")
            chain.append("ollama")
            return chain
        return []

    def is_enabled(self) -> bool:
        return bool(self.provider_chain())

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None
    ) -> Optional[Tuple[str, str]]:
        """
        Sends one chat completion to the first provider that answers.
        Returns (response_text, engine_label), or None when every provider failed.
        The reason for the last failure is kept in self.last_error.
        """
        self.last_error = None
        params = self.settings.params
        max_tokens = max_tokens or params.max_tokens
        temperature = params.temperature if temperature is None else temperature
        timeout = timeout or params.llm_timeout_sec
        errors = []

        for provider in self.provider_chain():
            try:
                if provider == "gemini":
                    if not self.settings.gemini_api_key:
                        raise RuntimeError("GEMINI_API_KEY is not set")
                    text, engine = self._gemini(system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout)
                elif provider == "openai":
                    if not self.settings.openai_api_key:
                        raise RuntimeError("OPENAI_API_KEY is not set")
                    text, engine = self._openai(system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout)
                elif provider == "groq":
                    if not getattr(self.settings, "groq_api_key", ""):
                        raise RuntimeError("GROQ_API_KEY is not set")
                    text, engine = self._groq(system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout)
                else:
                    text, engine = self._ollama(system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout)
                if text and text.strip():
                    return text, engine
                errors.append(f"{provider}: empty response")
            except Exception as e:
                errors.append(f"{provider}: {self._describe_error(e)}")

        self.last_error = "; ".join(errors) if errors else "No LLM provider configured"
        print(f"[QueryPilot LLM Notice] {self.last_error}")
        return None

    @staticmethod
    def _describe_error(e: Exception) -> str:
        if isinstance(e, urllib.error.HTTPError):
            try:
                body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                body = ""
            return f"HTTP {e.code} {body}".strip()
        if isinstance(e, urllib.error.URLError):
            return f"connection failed ({e.reason})"
        return str(e) or e.__class__.__name__

    @staticmethod
    def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers}
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", errors="replace"))

    def _gemini(self, system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout) -> Tuple[str, str]:
        model = self.settings.gemini_model or "gemini-2.0-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        generation_config: Dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if json_schema:
            generation_config["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config
        }
        # API key goes in a header rather than the URL so it never lands in logs
        data = self._post_json(url, payload, {"x-goog-api-key": self.settings.gemini_api_key}, timeout)
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, f"Google Gemini ({model})"

    def _openai(self, system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout) -> Tuple[str, str]:
        model = self.settings.openai_model or "gpt-4o-mini"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        if json_schema:
            payload["response_format"] = {"type": "json_object"}
        data = self._post_json(
            "https://api.openai.com/v1/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.settings.openai_api_key}"},
            timeout
        )
        return data["choices"][0]["message"]["content"], f"OpenAI ({model})"

    def _groq(self, system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout) -> Tuple[str, str]:
        """
        Groq serves open models behind an OpenAI-compatible endpoint. Rate-limit responses (HTTP 429)
        are retried after the delay the service asks for, so a burst of questions slows down instead of failing.
        """
        model = self.settings.groq_model or "openai/gpt-oss-120b"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            # Reasoning models spend part of the budget thinking before the JSON answer
            "max_completion_tokens": max_tokens + 2048
        }
        if json_schema:
            payload["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            payload["reasoning_effort"] = "low"
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key}",
            # The default urllib agent string is rejected by the gateway in front of the API
            "User-Agent": "querypilot/1.0"
        }
        last_error: Optional[Exception] = None
        for attempt in range(6):
            try:
                data = self._post_json("https://api.groq.com/openai/v1/chat/completions", payload, headers, timeout)
                return data["choices"][0]["message"].get("content") or "", f"Groq ({model})"
            except urllib.error.HTTPError as e:
                last_error = e
                if e.code == 429 or e.code >= 500:
                    retry_after = e.headers.get("retry-after") if e.headers else None
                    try:
                        delay = float(retry_after) if retry_after else 2.0 * (attempt + 1)
                    except ValueError:
                        delay = 2.0 * (attempt + 1)
                    if delay > 90:
                        raise
                    time.sleep(min(delay + 0.5, 90))
                    continue
                if e.code == 400 and "response_format" in payload:
                    # json_validate_failed: ask again without forced JSON; the caller's parser copes with prose
                    payload.pop("response_format", None)
                    continue
                raise
        raise last_error or RuntimeError("Groq request failed")

    def _ollama(self, system_prompt, user_prompt, json_schema, max_tokens, temperature, timeout) -> Tuple[str, str]:
        model = self.settings.ollama_model or "qwen3:4b"
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False,
            # Thinking models (qwen3, deepseek-r1) spend minutes reasoning on CPU/laptop
            # hardware and blow past any sane timeout, so it is off unless OLLAMA_THINK=true.
            "think": self.settings.ollama_think,
            "options": {
                "temperature": temperature,
                # Ollama defaults to a small context window and silently truncates the
                # start of long prompts (the instructions and schema) without this.
                "num_ctx": self.settings.params.ollama_num_ctx,
                "num_predict": max_tokens if not self.settings.ollama_think else max_tokens + 4096
            }
        }
        if json_schema:
            payload["format"] = json_schema
        try:
            data = self._post_json(url, payload, {}, timeout)
        except urllib.error.HTTPError as e:
            detail = self._describe_error(e).lower()
            if e.code == 400 and "think" in detail:
                # Models without thinking support reject the 'think' field; retry without it
                payload.pop("think", None)
                data = self._post_json(url, payload, {}, timeout)
            elif "repeat" in detail:
                # Greedy decoding fell into a loop ("token repeat limit reached"); retry once
                # with a little sampling and a repetition penalty to break out of it
                payload["options"].update({"temperature": 0.3, "repeat_penalty": 1.15})
                data = self._post_json(url, payload, {}, timeout)
            else:
                raise
        msg = data.get("message", {})
        content = (msg.get("content") or "").strip()
        if not content:
            content = (msg.get("thinking") or "").strip()
        return content, f"Local Ollama ({model})"
