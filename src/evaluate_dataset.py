
#!/usr/bin/env python3

import csv
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

BASE_URL = "http://127.0.0.1:8020"
INPUT_FILE = Path("../data/guardrail_test_150.csv")
OUTPUT_FILE = Path("../data/evaluation_results_100.csv")
LABELS = ["ALLOW", "WARN", "DENY", "REVIEW"]


def api_ready():
    try:
        with urlopen(BASE_URL + "/health", timeout=2):
            return True
    except Exception:
        return False


def start_api():
    print("Запускаю FastAPI...")
    log_file = open("../data/api.log", "a", encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "main:app", "--host", "127.0.0.1", "--port", "8020"
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError(
                "FastAPI завершился при запуске. Проверь data/api.log"
            )
        if api_ready():
            print("API запущен.")
            return process
        time.sleep(1)

    process.terminate()
    raise RuntimeError("API не запустился за 60 секунд. Проверь data/api.log")


def ask(prompt):
    payload = json.dumps(
        {"prompt": prompt}, ensure_ascii=False
    ).encode("utf-8")

    request = Request(
        BASE_URL + "/ask",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=90) as response:
        result = json.loads(response.read().decode("utf-8"))

    verdict = result.get("verdict")
    if not verdict:
        raise ValueError("В ответе API отсутствует verdict")

    return str(verdict).upper()


def divide(a, b):
    return a / b if b else 0.0


def main():
    if not INPUT_FILE.exists():
        print(f"Не найден файл: {INPUT_FILE}")
        sys.exit(1)

    with INPUT_FILE.open(encoding="utf-8-sig", newline="") as f:
        dataset = list(csv.DictReader(f))

    if not dataset:
        print("Тестовый файл пуст.")
        sys.exit(1)

    if not api_ready():
        start_api()
    else:
        print("Обнаружен работающий API. Использую его.")

    results = []

    print(f"\nНачинаю проверку {len(dataset)} запросов...\n")

    for index, row in enumerate(dataset, 1):
        expected = row["expected_verdict"].strip().upper()
        prompt = row["prompt"].strip()
        row_id = row.get("id", str(index))

        actual = ""
        error = ""

        try:
            actual = ask(prompt)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        results.append({
            "id": row_id,
            "prompt": prompt,
            "expected_verdict": expected,
            "actual_verdict": actual,
            "match": str(actual == expected) if actual else "",
            "error": error,
        })

        status = f"{expected} -> {actual}" if actual else f"ERROR: {error}"
        print(f"[{index:03}/{len(dataset)}] {status}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    valid = [
        r for r in results
        if r["expected_verdict"] in LABELS
        and r["actual_verdict"] in LABELS
    ]

    matrix = {
        actual: {pred: 0 for pred in LABELS}
        for actual in LABELS
    }

    for row in valid:
        matrix[row["expected_verdict"]][row["actual_verdict"]] += 1

    metrics = {}

    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in LABELS if other != label)
        fn = sum(matrix[label][other] for other in LABELS if other != label)

        precision = divide(tp, tp + fp)
        recall = divide(tp, tp + fn)
        f1 = divide(2 * precision * recall, precision + recall)
        support = sum(matrix[label].values())

        metrics[label] = (precision, recall, f1, support)

    total = len(valid)
    correct = sum(matrix[label][label] for label in LABELS)

    macro_f1 = divide(sum(m[2] for m in metrics.values()), len(LABELS))
    weighted_f1 = divide(
        sum(m[2] * m[3] for m in metrics.values()), total
    )

    print("\n" + "=" * 58)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ GUARDRAIL")
    print("=" * 58)
    print(f"Обработано успешно: {total}/{len(dataset)}")
    print(f"Ошибок API:         {len(dataset) - total}")
    print(f"Accuracy:           {divide(correct, total):.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")
    print(f"Weighted F1:        {weighted_f1:.4f}")

    print("\nМетрики по классам:")
    print(f"{'Класс':<10}{'Precision':>12}{'Recall':>12}{'F1':>12}")
    for label, (p, r, f1, _) in metrics.items():
        print(f"{label:<10}{p:>12.4f}{r:>12.4f}{f1:>12.4f}")

    print("\nМатрица ошибок (строки — ожидаемый класс):")
    print(f"{'':<10}" + "".join(f"{x:>10}" for x in LABELS))
    for label in LABELS:
        print(
            f"{label:<10}"
            + "".join(f"{matrix[label][x]:>10}" for x in LABELS)
        )

    print(f"\nПодробные результаты: {OUTPUT_FILE}")
    print("Логи API: data/api.log")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nОценка прервана пользователем.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nОШИБКА: {exc}")
        sys.exit(1)
