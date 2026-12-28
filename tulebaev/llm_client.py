import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        # Все участники используют одну модель, но собственные ключи.
        api_key = (
            self.api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
        )
        model = (
            self.model
            or os.getenv("LLM_MODEL")
            or os.getenv("OPENROUTER_MODEL")
        )
        base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")

        if not api_key or not model:
            raise RuntimeError("Укажите LLM_API_KEY и LLM_MODEL в окружении.")

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "reasoning": {"enabled": False},
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "3000")),
        }

        request = Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=90) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Ошибка API LLM: HTTP {exc.code}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(
                "Модель недоступна или превышено время ожидания."
            ) from exc

        try:
            choice = result["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("API вернул неожиданный ответ.") from exc

        if choice.get("finish_reason") == "length":
            raise RuntimeError("Ответ модели обрезан по лимиту токенов.")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Модель вернула пустой ответ.")

        return text.strip()

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        # Для извлечения фактов и проверки удобен структурированный ответ.
        text = self.generate(system_prompt, user_prompt, temperature=0.0)

        if text.startswith("```") and text.endswith("```"):
            text = "\n".join(text.splitlines()[1:-1])

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Модель вернула некорректный JSON.") from exc

        if not isinstance(data, dict):
            raise RuntimeError("Ожидался JSON-объект.")

        return data


llm = LLMClient()
