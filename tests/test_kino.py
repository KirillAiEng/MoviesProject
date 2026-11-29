import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from kino import Pick, Response, pick


FILMS = [
    {
        "id": "test-movie",
        "title": "Проверочный фильм",
        "year": 2024,
        "minutes": 100,
        "genres": ["драма"],
        "countries": ["Казахстан"],
        "languages": ["русский"],
        "description": "Описание из тестового каталога.",
    }
]


class StubClient:
    def __init__(self, response):
        message = SimpleNamespace(parsed=response, refusal=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        completion = SimpleNamespace(choices=[choice], usage=usage)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(parse=lambda **kwargs: completion)
        )


def test_foreign_id_is_rejected_and_logged(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "calls.jsonl"
    monkeypatch.setattr("kino.LOG_PATH", log_path)

    outcome, ids = pick(
        StubClient(Response(
            status="ok",
            reason="Подходит",
            picks=[Pick(film_id="not-in-catalog", why="Нет в каталоге")],
        )),
        "stub-model",
        "посоветуй фильм",
        FILMS,
    )

    assert (outcome, ids) == ("invalid", [])
    assert "Проверочный фильм" not in capsys.readouterr().out
    row = json.loads(log_path.read_text(encoding="utf-8"))
    assert row["outcome"] == "invalid"
    assert row["rejected"] == ["not-in-catalog"]


def test_duplicate_id_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("kino.LOG_PATH", tmp_path / "calls.jsonl")
    response = Response(
        status="ok",
        reason="Подходит",
        picks=[
            Pick(film_id="test-movie", why="Первый"),
            Pick(film_id="test-movie", why="Повтор"),
        ],
    )

    outcome, ids = pick(StubClient(response), "stub-model", "посоветуй", FILMS)

    assert (outcome, ids) == ("invalid", [])


def test_no_match_returns_empty_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("kino.LOG_PATH", tmp_path / "calls.jsonl")
    response = Response(status="no_match", reason="Нет совпадения", picks=[])

    outcome, ids = pick(StubClient(response), "stub-model", "ищу что-то", FILMS)

    assert (outcome, ids) == ("no_match", [])


def test_schema_rejects_bad_status():
    with pytest.raises(ValidationError):
        Response.model_validate({"status": "maybe", "reason": "test", "picks": []})
