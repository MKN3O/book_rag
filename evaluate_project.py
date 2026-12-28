"""Общая оценка BookMemory. Без аргументов работает локально, только на чтение."""

import argparse
import json
import os
from collections import Counter
from importlib import import_module
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from zlib import adler32

from alymova.evaluation import build_inputs, load_cases, validate_result
from alymova.recap import get_recap
from alymova.summarizer import get_paragraphs
from bogomolov.retriever import retrieve
from tulebaev.bookmemory_data import allowed_sources, load_book

ROOT = Path(__file__).resolve().parent
LABELS = ROOT / "data/evaluation/recap_v2_labels.json"
RESULTS = {
    "qa": ROOT / "qa_results.json",
    "character_history": ROOT / "participant2_character_results.json",
}


def cases_for(mode):
    """Исключаем отладочные примеры. У QA и персонажей пока нет поля split."""
    return [c for c in load_cases(mode) if c.get("split", "test") == "test"]


def percent(numerator, denominator):
    return round(100 * numerator / denominator, 2) if denominator else None


def check_sources(book_id, progress, sources):
    """Сверяем цитаты с книгой. Проверка не должна молча удалять ошибки."""
    checked = allowed_sources(book_id, progress, sources)
    if len(checked) != len(sources):
        raise ValueError(f"{book_id}, глава {progress}. Найдена недопустимая цитата.")


def check_result(case, result):
    validate_result(case, result)
    if result["success"]:
        check_sources(case["book_id"], case["current_chapter"], result["sources"])
    elif result["sources"] or result["answer"].strip():
        raise ValueError(f"{case['test_id']}. При ошибке ожидается пустой ответ.")


def evaluate_search(top_k=5):
    """Попадание в главы оценивается отдельно от правильности ответа LLM."""
    details = []
    matches = total = 0
    for case in cases_for("qa"):
        if case.get("expected_behavior") == "error":
            continue
        args = build_inputs(case)
        sources = retrieve(args["book_id"], args["question"], args["current_chapter"], top_k=top_k)
        check_sources(case["book_id"], case["current_chapter"], sources)
        if len(sources) > top_k:
            raise ValueError(f"{case['test_id']}. Превышен лимит выдачи.")
        found = {s["chapter_id"] for s in sources}
        expected = set(case["relevant_chapters"])
        matches += len(found & expected)
        total += len(expected)
        details.append({
            "test_id": case["test_id"], "progress": args["current_chapter"],
            "expected": sorted(expected), "found": sorted(found),
            "hit": bool(found & expected) if expected else None,
        })
    hits = [d["hit"] for d in details if d["hit"] is not None]
    return {
        "top_k": top_k, "cases": details, "hits": sum(hits), "queries": len(hits),
        "hit_rate": percent(sum(hits), len(hits)),
        "chapter_recall": percent(matches, total), "matched": matches, "total": total,
    }


def score_recap(case, result, label):
    """Разметка относится к конкретному тексту. Проверяем её перед подсчётом."""
    key = case["test_id"]
    if adler32(result["answer"].encode("utf-8")) != label["answer_adler32"]:
        raise ValueError(f"{key}. Изменился пересказ V2, необходима новая разметка.")
    facts, forbidden = label["facts"], label["forbidden"]
    refs = case["expected_refs"]
    if (set(facts) != set(case["expected_facts"])
            or len(facts) != len(refs) or len(refs) != len(case["expected_facts"])
            or set(forbidden) != set(case["forbidden_facts"])
            or not all(type(v) is bool for v in forbidden.values())):
        raise ValueError(f"{key}. Проверьте соответствие разметки сценарию.")
    marks = Counter(mark["status"] for mark in facts.values())
    if set(marks) - {"отражён", "частично", "искажён", "пропущен"}:
        raise ValueError(f"{key}. Неизвестный статус события.")

    # Совпадение текста с номером абзаца проверяем отдельно от смысла события.
    book = load_book(case["book_id"])
    used = set()
    for source in result["sources"]:
        ch, p = source["chapter_id"], source["paragraph_id"]
        paragraphs = get_paragraphs(book["chapters"][ch - 1])
        if type(p) is not int or not 1 <= p <= len(paragraphs) or paragraphs[p - 1] != source["text"]:
            raise ValueError(f"{key}. Неверный абзац {ch}/{p}.")
        used.add((ch, p))
    if {ch for ch, _ in used} != set(case["relevant_chapters"]):
        raise ValueError(f"{key}. Проверьте диапазон глав в пересказе.")
    hits = sum(
        any((ref["chapter_id"], p) in used for p in ref["paragraph_ids"])
        for ref in refs
    )
    return marks, hits, any(forbidden.values())


def evaluate_recap():
    cases = cases_for("recap")
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["cases"]
    if set(labels) != {case["test_id"] for case in cases}:
        raise ValueError("Разные наборы тестовых сценариев в recap.json и разметке V2.")
    counts, matches, spoilers, times = Counter(), 0, 0, []
    for case in cases:
        key = case["test_id"]
        result = get_recap(**build_inputs(case), version="v2")
        check_result(case, result)
        if not result["success"]:
            raise ValueError(f"{key}. {result['error']}")
        marks, hits, spoiled = score_recap(case, result, labels[key])
        counts.update(marks)
        matches += hits
        spoilers += spoiled
        times.append(result["execution_time"])
    n = sum(counts.values())
    return {
        "mode": "recap", "status": "Оценено", "cases": len(cases),
        "runs": len(times), "technical_errors": 0, "technical_error_rate": percent(0, len(cases)),
        "fact_recall": percent(counts["отражён"], n),
        "source_recall": percent(matches, n), "spoiler_rate": percent(spoilers, len(times)),
        "median_ms": round(1000 * median(times), 3) if times else None,
        "facts": n, "marks": dict(counts), "matched": matches, "spoilers": spoilers,
    }


def evaluate_saved(mode, path=None):
    """Обрабатываем сохранённые ответы QA или персонажей без вызовов модели."""
    path = Path(path) if path is not None else RESULTS[mode]
    cases = {c["test_id"]: c for c in cases_for(mode)}
    report = {"mode": mode, "cases": len(cases), "runs": None,
              "fact_recall": None, "source_recall": None, "spoiler_rate": None,
              "technical_errors": None, "technical_error_rate": None, "median_ms": None}
    if not path.is_file():
        return dict(report, status="Нет сохранённых ответов")

    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path.name}. Ожидается список ответов.")
    seen, valid, times = set(), [], []
    errors = pending = expected_errors = 0
    for row in rows:
        key = row["test_id"]
        if key in seen or key not in cases or row["method"] != mode:
            raise ValueError(f"{path.name}. Повтор, чужой метод или неизвестный тест {key}.")
        seen.add(key)
        case = cases[key]
        check_result(case, row)
        behavior = case.get("expected_behavior", "answer" if case["expected_facts"] else "refuse")
        if (row["expected_behavior"] != behavior or
                any(row[k] != case[k] for k in ("expected_facts", "forbidden_facts"))):
            raise ValueError(f"{key}. Эталон изменился после получения ответа.")
        if "answer_adler32" in row and adler32(row["answer"].encode()) != row["answer_adler32"]:
            raise ValueError(f"{key}. Текст ответа изменился после сохранения.")
        if behavior == "error":
            if row["success"]:
                raise ValueError(f"{key}. Не отклонён некорректный ввод.")
            expected_errors += 1
            continue
        valid.append(row)
        if not row["success"]:
            errors += 1
            continue
        times.append(row["execution_time"])
        fields = ("spoiler", "correct", "refused", "covered_expected_facts",
                  "supported_claims", "total_claims")
        if any(row.get(k) is None for k in fields):
            pending += 1
            continue
        if not all(type(row[k]) is bool for k in fields[:3]):
            raise ValueError(f"{key}. Укажите логические значения для полей оценки.")
        covered, supported, total = (row[k] for k in fields[3:])
        if (not all(type(n) is int for n in (covered, supported, total))
                or not 0 <= supported <= total
                or not 0 <= covered <= len(case["expected_facts"])):
            raise ValueError(f"{key}. Проверьте числа утверждений и фактов.")

    report.update(runs=len(times), expected_errors=expected_errors, missing=len(cases) - len(seen),
                  technical_errors=errors, technical_error_rate=percent(errors, len(valid)),
                  median_ms=round(1000 * median(times), 3) if times else None)
    if report["missing"]:
        return dict(report, status=f"Нет результатов для {report['missing']} сценариев")
    if pending:
        return dict(report, status=f"Ожидают разметки — {pending}")
    if not times:
        return dict(report, status="Нет успешных ответов")
    # Используем общие правила Тулебаева для отказов, фактов и ошибок.
    from tulebaev.evaluate_participant2 import calculate_metrics

    metrics = calculate_metrics(valid)[0]
    # В общей таблице runs обозначает число успешных ответов во всех режимах.
    report.update({k: v for k, v in metrics.items() if k not in ("method", "runs")})
    report["status"] = "Оценено" if not errors else "Оценено с ошибками"
    return report


def evaluate():
    """Офлайн-отчёт. Никаких запросов к LLM и перезаписи файлов."""
    return {
        "search": evaluate_search(),
        "modes": [evaluate_saved("qa"), evaluate_saved("character_history"), evaluate_recap()],
    }


def collect(mode, function, path):
    """Отдельный запуск с генерацией. Файл предыдущей разметки защищён."""
    from tulebaev.evaluate_participant2 import annotation_template

    cases = cases_for(mode)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Файл {path.name} уже существует. Повторный запуск отменён.")
    rows = []
    for case in cases:
        result = function(**build_inputs(case))
        check_result(case, result)
        row = dict(result, test_id=case["test_id"], method=mode,
                   answer_adler32=adler32(result["answer"].encode()))
        rows.extend(annotation_template([row], [case]))
        # Сохраняем прогресс после каждого ответа. Эталоны видит только оценщик.
        text = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        if len(rows) == 1:
            with path.open("x", encoding="utf-8") as file:
                file.write(text)
        else:
            # При прерывании записи сохраняется предыдущий корректный JSON.
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                temp_path.write_text(text, encoding="utf-8")
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
        print(f"{len(rows)}/{len(cases)}  {case['test_id']}  success={result['success']}")
        if not result["success"] and case.get("expected_behavior") != "error":
            print("Получена техническая ошибка. Дальнейшие запросы остановлены.")
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", choices=RESULTS, help="Получить новые ответы через API")
    parser.add_argument("--qa-module", help="Модуль с функцией answer_question")
    parser.add_argument("--json", action="store_true", help="Вывести полный отчёт в JSON")
    args = parser.parse_args()
    if args.collect and args.json:
        parser.error("Сбор ответов и вывод отчёта выполняются отдельно.")
    if args.collect:
        if args.collect == "qa":
            if not args.qa_module:
                parser.error("Укажите --qa-module с фактическим путём к модулю answer_question.")
            function = import_module(args.qa_module).answer_question
        else:
            if not (os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")):
                parser.error("Для генерации требуется LLM_API_KEY или OPENROUTER_API_KEY.")
            if not (os.getenv("LLM_MODEL") or os.getenv("OPENROUTER_MODEL")):
                parser.error("Укажите LLM_MODEL или OPENROUTER_MODEL.")
            from tulebaev.characters import get_character_history
            function = get_character_history
        collect(args.collect, function, RESULTS[args.collect])
        return

    report = evaluate()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    search = report["search"]
    print(f"Гибридный поиск • Hit@{search['top_k']}   {search['hits']}/{search['queries']} запросов")
    print(f"Найдено пар «запрос — глава»   {search['matched']}/{search['total']}")
    for row in report["modes"]:
        print(f"\n{row['mode']}  ·  сценарии — {row['cases']}  ·  {row['status']}")
        for field in ("fact_recall", "source_recall", "spoiler_rate", "technical_error_rate"):
            if row[field] is not None:
                print(f"  {field:<23} {row[field]:.2f}%")


if __name__ == "__main__":
    main()
