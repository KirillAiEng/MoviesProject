from __future__ import annotations

import json
from pathlib import Path

from kino import run_pick

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    with (BASE_DIR / "queries.json").open("r", encoding="utf-8") as file:
        queries = json.load(file)

    counts = {"ok": 0, "no_match": 0, "invalid": 0}
    foreign_ids = 0
    expectations_passed = 0

    for item in queries:
        result = run_pick(item["query"])
        source = result["source"]
        counts[source] = counts.get(source, 0) + 1

        with (BASE_DIR / "calls.jsonl").open("r", encoding="utf-8") as log_file:
            last = json.loads(log_file.readlines()[-1])
        foreign_ids += len(last.get("rejected_ids", []))

        if item["no_match"]:
            if source == "no_match":
                expectations_passed += 1
        else:
            picked_ids = [pick["film"]["id"] for pick in result["picks"]]
            if any(film_id in picked_ids for film_id in item["must"]):
                expectations_passed += 1

    print("Исходы:")
    print(f"ok: {counts['ok']}")
    print(f"no_match: {counts['no_match']}")
    print(f"invalid: {counts['invalid']}")
    print(f"Чужих id поймано проверкой: {foreign_ids}")
    print(f"Запросов с ожиданием пройдено: {expectations_passed}/{len(queries)}")


if __name__ == "__main__":
    main()
