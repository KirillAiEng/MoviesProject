from __future__ import annotations

import json
import sys
from pathlib import Path

from kino import DEFAULT_MODEL, make_client, pick, load_films

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with (BASE_DIR / "queries.json").open("r", encoding="utf-8") as file:
        queries = json.load(file)

    counts = {"ok": 0, "no_match": 0, "invalid": 0}
    foreign_ids = 0
    expectations_passed = 0
    films = load_films()
    client = make_client()

    for item in queries:
        outcome, picked_ids = pick(client, DEFAULT_MODEL, item["query"], films)
        counts[outcome] = counts.get(outcome, 0) + 1

        with (BASE_DIR / "calls.jsonl").open("r", encoding="utf-8") as log_file:
            last = json.loads(log_file.readlines()[-1])
        foreign_ids += len(last.get("rejected", []))

        expected = item.get("expect", {})
        if expected.get("no_match"):
            if outcome == "no_match":
                expectations_passed += 1
        else:
            if any(str(film_id) in {str(i) for i in picked_ids}
                   for film_id in expected.get("must", [])):
                expectations_passed += 1

    print("Исходы:")
    print(f"ok: {counts['ok']}")
    print(f"no_match: {counts['no_match']}")
    print(f"invalid: {counts['invalid']}")
    print(f"Чужих id поймано проверкой: {foreign_ids}")
    print(f"Запросов с ожиданием пройдено: {expectations_passed}/{len(queries)}")


if __name__ == "__main__":
    main()
