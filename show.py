import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "calls.jsonl"


def main() -> None:
    if not LOG_PATH.exists():
        print("Журнал вызовов пуст.")
        return

    counts = {"ok": 0, "no_match": 0, "invalid": 0}
    prompt_tokens = 0
    completion_tokens = 0
    cost = 0.0

    with LOG_PATH.open("r", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    for row in rows:
        outcome = row["outcome"]
        counts[outcome] = counts.get(outcome, 0) + 1
        prompt_tokens += row.get("usage", {}).get("prompt_tokens", 0)
        completion_tokens += row.get("usage", {}).get("completion_tokens", 0)
        cost += row.get("cost", 0)

    print(f"Вызовов: {len(rows)}")
    print(f"ok: {counts['ok']}, no_match: {counts['no_match']}, invalid: {counts['invalid']}")
    print(f"Токены: prompt={prompt_tokens}, completion={completion_tokens}, total={prompt_tokens + completion_tokens}")
    print(f"Цена: ${cost:.6f} (локальная Ollama)")


if __name__ == "__main__":
    main()
