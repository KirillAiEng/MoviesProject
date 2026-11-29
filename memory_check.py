from __future__ import annotations

import json
import os

from openai import OpenAI

from kino import load_films


def main() -> None:
    films = load_films()
    selected = films[:10]
    client = OpenAI(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
    )

    mismatches = 0
    print("Сравнение памяти модели с каталогом (без каталога в контексте):")
    for film in selected:
        prompt = (
            f'Назови только год выхода и длительность в минутах фильма "{film["title"]}". '
            'Ответь JSON вида {"year": число, "minutes": число}.'
        )
        try:
            result = client.chat.completions.create(
                model="qwen3.5:4b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
                extra_body={"reasoning_effort": "none"},
            )
            answer = json.loads(result.choices[0].message.content)
            wrong_year = answer.get("year") != film["year"]
            wrong_minutes = answer.get("minutes") != film["minutes"]
            mismatched = wrong_year or wrong_minutes
            mismatches += int(mismatched)
            print(
                f'{film["title"]}: каталог={film["year"]}/{film["minutes"]}, '
                f'модель={answer.get("year")}/{answer.get("minutes")}, '
                f'{"РАСХОЖДЕНИЕ" if mismatched else "совпало"}'
            )
        except Exception as exc:
            mismatches += 1
            print(f'{film["title"]}: ошибка вызова: {type(exc).__name__}: {exc}')

    print(f"Число расхождений: {mismatches}/10")


if __name__ == "__main__":
    main()
