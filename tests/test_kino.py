from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from kino import Response, run_pick


class StubClient:
    def __init__(self, content: str, finish_reason: str = "stop"):
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        completions = SimpleNamespace(create=lambda **kwargs: SimpleNamespace(choices=[choice], usage=usage))
        self.chat = SimpleNamespace(completions=completions)


def test_foreign_id(tmp_path, monkeypatch):
    monkeypatch.setattr("kino.LOG_PATH", tmp_path / "calls.jsonl")
    result = run_pick("посоветуй фильм", StubClient(
        '{"status":"ok","reason":"Тест","picks":[{"film_id":"avatar-7","why":"Несуществующий"}]}'
    ))
    assert result["source"] == "invalid"
    assert result["picks"] == []


def test_duplicate_id(tmp_path, monkeypatch):
    monkeypatch.setattr("kino.LOG_PATH", tmp_path / "calls.jsonl")
    result = run_pick("посоветуй фильм", StubClient(
        '{"status":"ok","reason":"Тест","picks":[{"film_id":"interstellar","why":"Первый"},{"film_id":"interstellar","why":"Повтор"}]}'
    ))
    assert result["source"] == "invalid"
    assert result["picks"] == []


def test_no_match(tmp_path, monkeypatch):
    monkeypatch.setattr("kino.LOG_PATH", tmp_path / "calls.jsonl")
    result = run_pick("ничего подходящего", StubClient(
        '{"status":"no_match","reason":"В каталоге нет подходящего фильма.","picks":[]}'
    ))
    assert result["source"] == "no_match"
    assert result["picks"] == []


def test_schema_rejects_bad_status():
    with pytest.raises(ValidationError):
        Response.model_validate({"status":"maybe","reason":"test","picks":[]})
