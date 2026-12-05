#!/usr/bin/env python3

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass
class LLMResponse:
    # shared result format for real and mock clients
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class BaseLLMClient:
    def generate(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        raise NotImplementedError


class MockLLMClient(BaseLLMClient):
    # offline client for tests and local demos
    def __init__(
        self,
        default_response: str | None = None,
        responses_map: dict[str, str] | None = None,
    ):
        self.default_response = default_response or "Réponse simulée [Article 1.1, p. 303]."
        self._custom_default = default_response is not None
        self.responses_map = responses_map or {}
        self.call_history: list[dict[str, Any]] = []

    def set_response_for_query(self, query: str, response: str) -> None:
        self.responses_map[query.strip().casefold()] = response

    def generate(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        self.call_history.append({"prompt": prompt, "system_prompt": system_prompt})
        normalized = prompt.casefold()
        answer = next(
            (response for key, response in self.responses_map.items() if key in normalized),
            self.default_response,
        )
        if answer == self.default_response and not self._custom_default:
            match = re.search(
                r"\[Source 1\] Article\s+(\S+).*?\(pages PDF\s*:\s*(\d+)",
                prompt,
            )
            if match:
                answer = (
                    "Réponse simulée fondée sur le contexte "
                    f"[Article {match.group(1)}, p. {match.group(2)}]."
                )
        return LLMResponse(
            text=answer,
            model="mock-deterministic",
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(answer.split()),
            total_tokens=len(prompt.split()) + len(answer.split()),
        )


class OpenAICompatibleClient(BaseLLMClient):
    # sends chat requests to an openai-compatible endpoint
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip(
            "/"
        )
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.timeout = float(timeout if timeout is not None else os.getenv("LLM_TIMEOUT", "30"))
        self.max_tokens = int(
            max_tokens if max_tokens is not None else os.getenv("LLM_MAX_TOKENS", "800")
        )
        self.temperature = temperature
        # optionnel : "none" coupe la reflexion des modeles qui raisonnent (ex. qwen3 via ollama),
        # sinon elle consomme le budget max_tokens et la reponse arrive vide
        self.reasoning_effort = (
            reasoning_effort or os.getenv("LLM_REASONING_EFFORT", "")
        ).strip() or None
        if not self.api_key:
            raise ValueError("clé API absente. définir LLM_API_KEY ou utiliser --mock.")
        if self.timeout <= 0 or self.max_tokens < 1:
            raise ValueError("LLM_TIMEOUT et LLM_MAX_TOKENS doivent être positifs.")

    def generate(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                if choice.get("finish_reason") == "length":
                    raise RuntimeError("réponse LLM tronquée : augmenter LLM_MAX_TOKENS")
                raise ValueError("réponse LLM vide ou invalide")
        except httpx.HTTPStatusError as error:
            raise RuntimeError(f"erreur API LLM {error.response.status_code}") from error
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise RuntimeError("réponse API LLM invalide") from error
        except httpx.HTTPError as error:
            raise RuntimeError("échec de la requête API LLM") from error

        usage = data.get("usage") or {}
        return LLMResponse(
            text=text.strip(),
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
        )


def load_dotenv_if_present(path: Path | None = None) -> None:
    # fills only environment values that are not already set
    env_path = path or Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip("\"'")


def get_llm_client(force_mock: bool = False) -> BaseLLMClient:
    load_dotenv_if_present()
    if force_mock or os.getenv("LLM_PROVIDER", "").strip().lower() == "mock":
        return MockLLMClient()
    return OpenAICompatibleClient()
