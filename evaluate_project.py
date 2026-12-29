"""Оценка BookMemory по сохранённой разметке. Запросы к LLM только с --collect.

python evaluate_project.py
python evaluate_project.py --json
python evaluate_project.py --search-method bm25
"""

import argparse
import json
import os
import warnings
from collections import Counter
from importlib import import_module
from inspect import signature
from math import isfinite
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
P2 = ROOT / "tulebaev" / "results"
CHARACTER_STATUS = P2 / "participant2_character_latest_case_status.json"
PILOT_LABELS = P2 / "participant2_pilot_hybrid_labels.json"
PILOT_METRICS = P2 / "participant2_pilot_hybrid_metrics.json"
METHODS = {
    "llm": "LLM с инструкцией",
    "rag_full": "RAG по всей книге",
    "rag_filtered": "RAG с фильтром",
    "bookmemory_guard": "BookMemory",
}


def cases_for(mode):
    """Исключаем отладочные примеры, если у сценария указан split."""
    return [c for c in load_cases(mode) if c.get("split", "test") == "test"]


def read_rows(path):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path.name}. Ожидается список записей.")
    return rows


def expected_behavior(case):
    return case.get("expected_behavior", "answer" if case["expected_facts"] else "refuse")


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


def evaluate_search(top_k=5, method="hybrid"):
    """При отказе векторного поиска повторяем всю проверку на BM25."""
    if method not in ("hybrid", "bm25"):
        raise ValueError("Укажите hybrid или bm25.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k должен быть положительным целым числом.")
    parameters = signature(retrieve).parameters
    legacy = "method" not in parameters and not any(
        p.kind == p.VAR_KEYWORD for p in parameters.values()
    )
    reason = None
    if legacy and method == "hybrid":
        reason = "Установленная версия retrieve поддерживает только BM25."
    else:
        try:
            with warnings.catch_warnings():
                if method == "hybrid":
                    warnings.filterwarnings("error", r"Используется только BM25\.", RuntimeWarning)
                result = _search_pass(top_k, {} if legacy else {"method": method})
        except RuntimeWarning as exc:
            if method != "hybrid" or not str(exc).startswith("Используется только BM25."):
                raise
            reason = str(exc)
    if reason:
        result = _search_pass(top_k, {} if legacy else {"method": "bm25"})
    return dict(result, requested_method=method, method="bm25" if reason else method,
                fallback_reason=reason)


def _search_pass(top_k, options):
    """В знаменатель Hit@k входят только вопросы с эталонными главами."""
    details = []
    matches = total = 0
    for case in cases_for("qa"):
        if case.get("expected_behavior") == "error":
            continue
        args = build_inputs(case)
        sources = retrieve(args["book_id"], args["question"], args["current_chapter"],
                           top_k=top_k, **options)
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


def _mode_report(mode, size):
    return {"mode": mode, "cases": size, "runs": None,
            "fact_recall": None, "source_recall": None, "spoiler_rate": None,
            "technical_errors": None, "technical_error_rate": None, "median_ms": None}


def _graded(row):
    """Отличаем незаполненную разметку от нулевых оценок."""
    fields = ("spoiler", "correct", "refused", "covered_expected_facts",
              "supported_claims", "total_claims")
    if any(row.get(k) is None for k in fields):
        return False
    key = row["test_id"]
    if not all(type(row[k]) is bool for k in fields[:3]):
        raise ValueError(f"{key}. Укажите логические значения для полей оценки.")
    covered, supported, total = (row[k] for k in fields[3:])
    if (not all(type(n) is int for n in (covered, supported, total))
            or not 0 <= supported <= total
            or not 0 <= covered <= len(row["expected_facts"])):
        raise ValueError(f"{key}. Проверьте числа утверждений и фактов.")
    return True


def evaluate_character_coverage(path=None):
    """По одному последнему результату на сценарий, включая проверки ввода.

    Сводка объединяет разные версии поиска. Её статусы нельзя использовать
    для расчёта качества одной конфигурации или восстановления полных ответов.
    """
    path = CHARACTER_STATUS if path is None else Path(path)
    cases = {c["test_id"]: c for c in cases_for("character_history")}
    report = _mode_report("character_history", len(cases))
    if not path.is_file():
        return dict(report, status="Нет сводки по персонажам", covered=0, available=False)

    seen, counts, versions = set(), Counter(), Counter()
    runs = errors = expected_errors = spoilers = 0
    for row in read_rows(path):
        key = row.get("test_id")
        if key in seen or key not in cases:
            raise ValueError(f"{path.name}. Повтор или неизвестный тест {key}.")
        seen.add(key)
        behavior = expected_behavior(cases[key])
        if row.get("expected_behavior") != behavior:
            raise ValueError(f"{key}. Изменилось ожидаемое поведение.")
        version, status = row.get("run"), row.get("status")
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"{key}. Не указана версия запуска.")
        versions[version] += 1
        success = row.get("success")
        if type(success) is not bool or "error" not in row or success != (row["error"] is None):
            raise ValueError(f"{key}. Несогласованные поля success и error.")
        if behavior == "error":
            if success or status != "correct" or not row["error"]:
                raise ValueError(f"{key}. Не подтверждено ожидаемое отклонение ввода.")
            expected_errors += 1
        elif not success:
            errors += 1
            continue
        else:
            if type(row.get("spoiler")) is not bool:
                raise ValueError(f"{key}. Не заполнена оценка спойлеров.")
            runs += 1
            spoilers += row["spoiler"]
        if status not in {"correct", "partial_or_inaccurate", "false_refusal", "incorrect"}:
            raise ValueError(f"{key}. Неизвестный статус {status!r}.")
        counts[status] += 1

    missing = sorted(cases.keys() - seen)
    # runs означает наличие ответа, correct включает и верные отказы, и ошибки ввода.
    return dict(report, available=True, source=path.name, covered=len(seen),
                missing=len(missing), missing_ids=missing, by_run=dict(versions),
                runs=runs, expected_errors=expected_errors, technical_errors=errors,
                technical_error_rate=percent(errors, runs + errors),
                observed_spoilers=spoilers, correct=counts["correct"],
                partial_or_inaccurate=counts["partial_or_inaccurate"],
                false_refusal=counts["false_refusal"], incorrect=counts["incorrect"],
                status=f"Последние попытки {len(seen)}/{len(cases)} · верно {counts['correct']}"
                       + (" · разные версии" if len(versions) > 1 else ""))


def evaluate_saved(mode, path=None):
    """Один прогон QA или историй. При отсутствии общего файла историй читаем сводку."""
    if mode == "character_history" and path is None and not RESULTS[mode].is_file():
        return evaluate_character_coverage()
    path = Path(path) if path is not None else RESULTS[mode]
    cases = {c["test_id"]: c for c in cases_for(mode)}
    report = _mode_report(mode, len(cases))
    if not path.is_file():
        return dict(report, status="Нет сохранённых ответов")

    report["source"] = path.name
    rows = read_rows(path)
    seen, valid, times = set(), [], []
    errors = pending = expected_errors = 0
    for row in rows:
        key = row["test_id"]
        if key in seen or key not in cases or row["method"] != mode:
            raise ValueError(f"{path.name}. Повтор, чужой метод или неизвестный тест {key}.")
        seen.add(key)
        case = cases[key]
        check_result(case, row)
        behavior = expected_behavior(case)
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
        if not _graded(row):
            pending += 1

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
    if mode == "qa":
        report["status"] += " · сохранённый прогон"
    return report


def evaluate_hybrid_comparison():
    """Сравниваем методы только при одинаковом наборе сценариев в пилоте."""
    result = {"status": "Нет разметки пилота", "cases": 0, "test_ids": [], "metrics": []}
    if not PILOT_LABELS.is_file():
        return result

    cases = {c["test_id"]: c for c in cases_for("character_history")}
    ids = {method: set() for method in METHODS}
    labels = read_rows(PILOT_LABELS)
    pending = 0
    for row in labels:
        key, method = row.get("test_id"), row.get("method")
        if method not in ids or key not in cases or key in ids[method]:
            raise ValueError(f"{PILOT_LABELS.name}. Проверьте пару {method}, {key}.")
        ids[method].add(key)
        case = cases[key]
        if (row.get("expected_behavior") != expected_behavior(case)
                or row["expected_behavior"] == "error"
                or any(row.get(k) != case[k] for k in ("expected_facts", "forbidden_facts"))):
            raise ValueError(f"{key}. Проверьте эталон в разметке пилота.")
        seconds = row.get("execution_time")
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
            raise ValueError(f"{key}. Проверьте время в разметке пилота.")
        if row["error"] is None and not _graded(row):
            pending += 1
    common = ids["llm"]
    if not common or any(group != common for group in ids.values()):
        return dict(result, status="Неполный пилот. Для сравнения нужны одинаковые сценарии.")
    result.update(cases=len(common), test_ids=sorted(common))
    if pending:
        return dict(result, status=f"Ожидают разметки — {pending}")

    # У rag_full специально есть доступ ко всей книге. Для него оцениваем
    # размеченные спойлеры. Цитаты и тексты ответов в отчёт не включаем.
    from tulebaev.evaluate_participant2 import calculate_metrics

    computed = {m["method"]: m for m in calculate_metrics(labels)}
    result.update(status="Оценено", metrics=[computed[m] for m in METHODS],
                  source=PILOT_LABELS.name)
    if PILOT_METRICS.is_file():
        saved = read_rows(PILOT_METRICS)
        previous = {m["method"]: m for m in saved}
        if len(saved) != len(METHODS) or previous != computed:
            result["status"] = f"Пересчитано по разметке. Есть отличия от {PILOT_METRICS.name}"
    return result


def evaluate(search_method="hybrid"):
    """Локальный отчёт. Разделяем обычные прогоны, охват и сравнение методов."""
    histories = evaluate_saved("character_history")
    coverage = histories if "covered" in histories else evaluate_character_coverage()
    return {
        "search": evaluate_search(method=search_method),
        "modes": [evaluate_saved("qa"), histories, evaluate_recap()],
        "character_coverage": coverage,
        "hybrid_comparison": evaluate_hybrid_comparison(),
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


def print_report(report):
    search = report["search"]
    title = "Гибридный поиск" if search["method"] == "hybrid" else "BM25"
    print(f"{title} · Hit@{search['top_k']}   {search['hits']}/{search['queries']} запросов")
    if search["fallback_reason"]:
        print(f"  {search['fallback_reason']}")
    print(f"Найдено пар «запрос — глава»   {search['matched']}/{search['total']}")
    for row in report["modes"]:
        print(f"\n{row['mode']} · сценариев {row['cases']} · {row['status']}")
        if row.get("source"):
            print(f"  {row['source']}")
        if row["runs"] is not None:
            print(f"  Ответов {row['runs']} · ожидаемых ошибок ввода {row.get('expected_errors', 0)}"
                  f" · технических ошибок {row['technical_errors']}")
        for field in ("accuracy", "fact_recall", "source_recall", "faithfulness",
                      "correct_refusal_rate", "spoiler_rate", "technical_error_rate"):
            if row.get(field) is not None:
                print(f"  {field:<23} {row[field]:.2f}%")
        if row["mode"] == "character_history":
            cov = report["character_coverage"]
            if cov["available"]:
                if "covered" not in row:
                    print(f"  Отдельная сводка · {cov['status']}")
                print(f"  Частичных или неточных {cov['partial_or_inaccurate']}"
                      f" · ложных отказов {cov['false_refusal']}")
                if cov["incorrect"]:
                    print(f"  Прочих неверных ответов {cov['incorrect']}")
                if cov["runs"]:
                    print(f"  Ответов со спойлерами {cov['observed_spoilers']}/{cov['runs']}")
                if len(cov["by_run"]) > 1:
                    print("  Общие метрики качества для разных версий не рассчитываются.")

    pilot = report["hybrid_comparison"]
    print(f"\nСравнение методов на общих сценариях · {pilot['status']}")
    if not pilot["metrics"]:
        return
    print(f"Сценариев на метод {pilot['cases']}. Метрики в процентах, время в секундах.")
    fields = ("spoiler_rate", "accuracy", "fact_recall", "faithfulness", "correct_refusal_rate")
    print(f"{'Метод':<19} {'Spoiler':>8} {'Accuracy':>9} {'Fact Recall':>12} "
          f"{'Faithfulness':>13} {'Верные отказы':>14} {'Время':>8}")
    for row in pilot["metrics"]:
        values = [f"{row[k]:.2f}" if row.get(k) is not None else "—" for k in fields]
        values.append(f"{row['mean_time_s']:.3f}" if row.get("mean_time_s") is not None else "—")
        print(f"{METHODS[row['method']]:<19} " +
              " ".join(f"{v:>{w}}" for v, w in zip(values, (8, 9, 12, 13, 14, 8))))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", choices=RESULTS, help="Получить новые ответы через API")
    parser.add_argument("--qa-module", help="Модуль с функцией answer_question")
    parser.add_argument("--json", action="store_true", help="Вывести полный отчёт в JSON")
    parser.add_argument("--search-method", choices=("hybrid", "bm25"),
                        help="Метод проверки поиска по вопросам, по умолчанию hybrid")
    args = parser.parse_args()
    if args.collect and (args.json or args.search_method):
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

    report = evaluate(search_method=args.search_method or "hybrid")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
