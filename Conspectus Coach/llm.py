import os
import time
from dataclasses import dataclass
from typing import Iterator, TypeVar

import ollama
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

GEN_PROVIDER = os.getenv("GEN_PROVIDER", "ollama").lower()
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "bggpt:12b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_sec: float


def _build_messages(system: str, messages: list[dict]) -> list[dict]:
    full = []
    if system.strip():
        full.append({"role": "system", "content": system})
    full.extend(messages)
    return full


def generate_text(
    system: str,
    messages: list[dict],
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> LLMResponse:
    if GEN_PROVIDER != "ollama":
        raise ValueError(f"Неподдържан GEN_PROVIDER: {GEN_PROVIDER}")

    t0 = time.perf_counter()
    resp = ollama.chat(
        model=OLLAMA_MODEL,
        messages=_build_messages(system, messages),
        options={"temperature": temperature, "num_predict": max_tokens},
    )
    dt = time.perf_counter() - t0

    return LLMResponse(
        text=resp["message"]["content"],
        input_tokens=int(resp.get("prompt_eval_count") or 0),
        output_tokens=int(resp.get("eval_count") or 0),
        latency_sec=round(dt, 2),
    )


def generate_structured(
    system: str,
    messages: list[dict],
    schema: type[T],
    attempts: int = 3,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> T:
    if GEN_PROVIDER != "ollama":
        raise ValueError(f"Неподдържан GEN_PROVIDER: {GEN_PROVIDER}")

    json_schema = schema.model_json_schema()
    schema_hint = (
        f"{system}\n\n"
        "Върни САМО валиден JSON обект без допълнителен текст, отговарящ на схемата:\n"
        f"{json_schema}"
    )
    convo = _build_messages(schema_hint, messages)

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=convo,
            format=json_schema,
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        raw = resp["message"]["content"]
        try:
            if isinstance(raw, dict):
                return schema.model_validate(raw)
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            last_error = exc
            convo.append({"role": "assistant", "content": str(raw)})
            convo.append(
                {
                    "role": "user",
                    "content": (
                        f"Изходът не мина валидация (опит {attempt}/{attempts}): {exc}. "
                        "Поправи JSON обекта според схемата."
                    ),
                }
            )

    raise RuntimeError(f"Неуспешно структурирано генериране след {attempts} опита: {last_error}")


def stream_text(
    system: str,
    messages: list[dict],
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> Iterator[str]:
    if GEN_PROVIDER != "ollama":
        raise ValueError(f"Неподдържан GEN_PROVIDER: {GEN_PROVIDER}")

    stream = ollama.chat(
        model=OLLAMA_MODEL,
        messages=_build_messages(system, messages),
        options={"temperature": temperature, "num_predict": max_tokens},
        stream=True,
    )
    for chunk in stream:
        token = chunk["message"]["content"]
        if token:
            yield token


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if EMBED_PROVIDER != "ollama":
        raise ValueError(f"Неподдържан EMBED_PROVIDER: {EMBED_PROVIDER}")

    resp = ollama.embed(model=OLLAMA_EMBED_MODEL, input=texts)
    embeddings = resp["embeddings"]
    for vec in embeddings:
        if len(vec) != 1024:
            raise ValueError(f"Очаквани 1024 измерения от {OLLAMA_EMBED_MODEL}, получени {len(vec)}")
    return embeddings