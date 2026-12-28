"""Сравнение методов поиска по эталонным отрывкам.

Запуск из корня проекта. Запросов к LLM нет.
    python -m bogomolov.evaluate_search
    python -m bogomolov.evaluate_search --save

qa.json использовался при настройке поиска, search.json — отложенная выборка.
Найденным считается отрывок, цитата которого целиком вошла в один из чанков.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

# Прямой запуск файла из VS Code и запуск через python -m.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alymova.evaluation import load_cases
from bogomolov import vector_index
from bogomolov.retriever import METHODS, retrieve
from tulebaev.bookmemory_data import allowed_sources, normalize_text


EVALUATION_DIR = Path(__file__).resolve().parents[1] / "data" / "evaluation"
RESULTS = EVALUATION_DIR / "search_results.json"
TOP_K = 5


def load_search_cases() -> dict[str, list[dict]]:
    """Запросы двух выборок в одном формате. Каждая цитата сверяется с книгой."""
    qa = [
        dict(case, question=case["parameters"]["question"])
        for case in load_cases("qa") if case.get("evidence")
    ]
    search = json.loads((EVALUATION_DIR / "search.json").read_text(encoding="utf-8"))
    for case in qa + search:
        quotes = [{"chapter_id": e["chapter_id"], "text": e["quote"]} for e in case["evidence"]]
        if not quotes or len(allowed_sources(
            case["book_id"], case["current_chapter"], quotes
        )) != len(quotes):
            raise ValueError(f"{case['test_id']}. Эталонной цитаты нет в прочитанных главах.")
    return {"qa": qa, "search": search}


def evidence_ranks(case: dict, sources: list[dict]) -> list[int | None]:
    """Место первого чанка с каждой эталонной цитатой или None."""
    return [
        next((
            rank for rank, source in enumerate(sources, 1)
            if source["chapter_id"] == item["chapter_id"]
            and normalize_text(item["quote"]) in normalize_text(source["text"])
        ), None)
        for item in case["evidence"]
    ]


def evaluate_method(cases: list[dict], method: str, top_k: int = TOP_K) -> dict:
    details, times = [], []
    # Загрузка модели не относится ко времени поиска.
    retrieve(cases[0]["book_id"], "Прогрев поиска", 1, top_k, method)
    # Каждый метод заново считает эмбеддинги запросов.
    vector_index._query_vector.cache_clear()
    for case in cases:
        start = perf_counter()
        sources = retrieve(
            case["book_id"], case["question"], case["current_chapter"], top_k, method
        )
        times.append(perf_counter() - start)
        if any(s["chapter_id"] > case["current_chapter"] for s in sources):
            raise AssertionError(f"{case['test_id']}. Поиск вышел за границу прочитанного.")
        details.append({"test_id": case["test_id"], "ranks": evidence_ranks(case, sources)})

    found = [[r for r in d["ranks"] if r] for d in details]
    n = len(cases)
    return {
        "method": method, "queries": n,
        "hits": sum(map(bool, found)),
        "hit_rate": round(sum(map(bool, found)) / n, 3),
        "recall": round(sum(len(f) / len(d["ranks"]) for f, d in zip(found, details)) / n, 3),
        "mrr": round(sum(1 / min(f) for f in found if f) / n, 3),
        "median_ms": round(1000 * median(times), 1),
        "cases": details,
    }


def compare(top_k: int = TOP_K) -> dict:
    return {
        "top_k": top_k,
        "sets": {
            name: [evaluate_method(cases, method, top_k) for method in METHODS]
            for name, cases in load_search_cases().items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение BM25, FAISS и гибридного поиска.")
    parser.add_argument("-k", "--top-k", type=int, default=TOP_K)
    parser.add_argument("--save", action="store_true", help=f"Записать {RESULTS.name}")
    args = parser.parse_args()

    # Незаметная замена гибридного поиска на BM25 исказила бы сравнение.
    import warnings
    warnings.simplefilter("error", RuntimeWarning)

    report = compare(args.top_k)
    k = report["top_k"]
    for name, rows in report["sets"].items():
        print(f"\n{name}.json, запросов — {rows[0]['queries']}")
        print(f"{'Метод':<8} {f'Hit@{k}':>12} {f'Recall@{k}':>9} {f'MRR@{k}':>7} {'мс':>7}")
        for row in rows:
            hits = f"{row['hits']} ({row['hit_rate']:.0%})"
            print(f"{row['method']:<8} {hits:>12} {row['recall']:>9.3f} "
                  f"{row['mrr']:>7.3f} {row['median_ms']:>7.1f}")
        for row in rows:
            missed = [c["test_id"] for c in row["cases"] if not any(c["ranks"])]
            print(f"  {row['method']}, не найдено: {', '.join(missed) or '—'}")
    if args.save:
        RESULTS.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\nСохранено:", RESULTS.name)


if __name__ == "__main__":
    main()
