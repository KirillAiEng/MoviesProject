from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).resolve().parent
FILMS_PATH = BASE_DIR / "films.json"
LOG_PATH = BASE_DIR / "calls.jsonl"


class Pick(BaseModel):
    film_id: str
    why: str


class Response(BaseModel):
    status: Literal["ok", "no_match"]
    reason: str
    picks: list[Pick] = Field(default_factory=list)


def load_films() -> list[dict]:
    with FILMS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def make_client() -> OpenAI:
    return OpenAI(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
    )


def append_log(record: dict) -> None:
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_pick(
    query: str,
    client=None,
    films: list[dict] | None = None,
    model: str = "qwen3.5:4b-32k",
) -> dict:
    films = films if films is not None else load_films()
    catalog_ids = [str(film["id"]) for film in films]
    request = {"query": query, "catalog_ids": catalog_ids}

    catalog_json = json.dumps(films, ensure_ascii=False)
    messages = [
        {
            "role": "system",
            "content": (
                "Подбирай только фильмы из каталога в тегах. "
                "Возвращай JSON без markdown по схеме status/reason/picks. "
                "status может быть только ok или no_match. "
                "Каждый picks содержит film_id и why. "
                "Если подходящих фильмов нет — no_match и picks: []. "
                "Не больше трех фильмов и не повторяй film_id. "
                'Пример ответа: {"status":"ok","reason":"Подходит по жанру и настроению.","picks":[{"film_id":"interstellar","why":"Фантастическая драма с семейной линией."}]}'
            ),
        },
        {
            "role": "user",
            "content": f"<каталог>{catalog_json}</каталог>\n<запрос>{query}</запрос>",
        },
    ]

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    try:
        if client is None:
            client = make_client()
        result = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
            extra_body={
                "reasoning_effort": "none",
                "num_ctx": 32768,
                "options": {"num_ctx": 32768},
            },
        )
        choice = result.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise ValueError("truncated response")
        content = choice.message.content
        if not content:
            raise ValueError("empty response")
        raw_usage = getattr(result, "usage", None)
        if raw_usage:
            usage = {
                "prompt_tokens": getattr(raw_usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(raw_usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(raw_usage, "total_tokens", 0) or 0,
            }
        parsed = Response.model_validate_json(content)
    except ValidationError:
        record = {
            "source": "invalid",
            "request": request,
            "usage": usage,
            "cost": 0,
            "rejected_ids": [],
            "error": "pydantic.ValidationError",
        }
        append_log(record)
        return {"source": "invalid", "picks": [], "reason": "Ошибка формата ответа модели."}
    except Exception as exc:
        record = {
            "source": "invalid",
            "request": request,
            "usage": usage,
            "cost": 0,
            "rejected_ids": [],
            "error": f"{type(exc).__name__}: {str(exc)}",
        }
        append_log(record)
        return {"source": "invalid", "picks": [], "reason": "Ошибка обращения к модели."}

    ids = [pick.film_id for pick in parsed.picks]
    id_set = set(catalog_ids)
    rejected = [film_id for film_id in ids if film_id not in id_set]
    duplicate = len(ids) != len(set(ids))

    if rejected or duplicate or (parsed.status == "ok" and not ids) or len(ids) > 3:
        record = {
            "source": "invalid",
            "request": request,
            "usage": usage,
            "cost": 0,
            "rejected_ids": rejected,
            "error": "foreign_id_or_duplicate" if rejected or duplicate else "invalid_pick_shape",
        }
        append_log(record)
        return {"source": "invalid", "picks": [], "reason": "Ответ модели не прошёл проверку."}

    if parsed.status == "no_match":
        record = {
            "source": "no_match",
            "request": request,
            "usage": usage,
            "cost": 0,
            "rejected_ids": [],
        }
        append_log(record)
        return {"source": "no_match", "picks": [], "reason": parsed.reason}

    catalog_by_id = {str(film["id"]): film for film in films}
    checked_picks = [{"film": catalog_by_id[pick.film_id], "why": pick.why} for pick in parsed.picks]
    record = {
        "source": "ok",
        "request": request,
        "usage": usage,
        "cost": 0,
        "rejected_ids": [],
    }
    append_log(record)
    return {"source": "ok", "picks": checked_picks, "reason": parsed.reason}


def pick(query: str, client=None) -> dict:
    result = run_pick(query, client=client)
    if result["source"] == "ok":
        for item in result["picks"]:
            film = item["film"]
            print(f'{film["title"]} ({film["year"]}), {film["minutes"]} мин.')
            print(film["description"])
            print(f'Почему: {item["why"]}')
            print()
    elif result["source"] == "no_match":
        print("Подходящих фильмов в каталоге нет.")
        if result["reason"]:
            print(result["reason"])
    else:
        print("Модель вернула некорректный ответ.")
    return result


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    query = " ".join(sys.argv[1:])
    if not query:
        print('Использование: uv run kino.py "запрос"')
        raise SystemExit(2)
    pick(query)
