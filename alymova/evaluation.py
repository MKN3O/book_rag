"""Загрузка примеров и проверка общего формата ответов BookMemory."""

import json
from math import isfinite
from pathlib import Path

# Путь к данным зависит только от расположения этого файла.
EVALUATION_DIR = Path(__file__).resolve().parents[1] / "data" / "evaluation"

# У каждого режима один собственный аргумент и два общих.
MODE_PARAMETER = {
    "qa": "question",
    "character_history": "character",
    "recap": "last_n_chapters",
}


def load_cases(mode: str) -> list[dict]:
    """Прочитать файл одного участника и проверить структуру разметки."""
    if mode not in MODE_PARAMETER:
        raise ValueError(f"Неизвестный режим {mode!r}.")

    path = EVALUATION_DIR / f"{mode}.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError(f"В {path.name} ожидается список примеров.")

    seen = set()
    for number, case in enumerate(cases, 1):
        where = f"{path.name}, пример {number}"
        if not isinstance(case, dict) or case.get("mode") != mode:
            raise ValueError(f"{where}. Проверь поле mode.")
        test_id = case.get("test_id")
        if not isinstance(test_id, str) or not test_id.strip() or test_id in seen:
            raise ValueError(f"{where}. Нужен непустой уникальный test_id.")
        seen.add(test_id)
        book_id = case.get("book_id")
        if not isinstance(book_id, str) or not book_id.strip():
            raise ValueError(f"{where}. Укажи book_id.")
        if type(case.get("current_chapter")) is not int:
            raise ValueError(f"{where}. Проверь book_id и current_chapter.")
        parameters = case.get("parameters")
        if not isinstance(parameters, dict) or set(parameters) != {MODE_PARAMETER[mode]}:
            raise ValueError(f"{where}. В parameters укажи только {MODE_PARAMETER[mode]}.")
        for key in ("expected_facts", "forbidden_facts", "relevant_chapters"):
            if not isinstance(case.get(key), list):
                raise ValueError(f"{where}. Поле {key} должно быть списком.")
        for chapter in case["relevant_chapters"]:
            if type(chapter) is not int or not 1 <= chapter <= case["current_chapter"]:
                raise ValueError(f"{where}. Недоступная глава в разметке.")
    return cases


def build_inputs(case: dict) -> dict:
    """Выбрать только аргументы функции. Эталонные факты остаются у проверяющего."""
    parameter = MODE_PARAMETER[case["mode"]]
    return {
        "book_id": case["book_id"],
        "current_chapter": case["current_chapter"],
        parameter: case["parameters"][parameter],
    }


def validate_result(case: dict, result: dict) -> None:
    """Проверить поля результата и номера источников. Смысл ответа проверяется отдельно."""
    if not isinstance(result, dict) or type(result.get("current_chapter")) is not int:
        raise ValueError("Ожидается словарь результата с целым номером главы.")
    for key in ("book_id", "mode", "current_chapter"):
        if result.get(key) != case[key]:
            raise ValueError(f"Поле {key} не совпадает с запросом.")
    if type(result.get("success")) is not bool or not isinstance(result.get("answer"), str):
        raise ValueError("Проверь поля success и answer.")
    if "error" not in result:
        raise ValueError("Поле error обязательно.")
    if result["success"]:
        if not result["answer"].strip() or result["error"] is not None:
            raise ValueError("Для успешного запроса нужны текст ответа и error=None.")
    elif not isinstance(result.get("error"), str) or not result["error"].strip():
        raise ValueError("При неудаче нужно описать ошибку в поле error.")

    seconds = result.get("execution_time")
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
        raise ValueError("Укажи время выполнения в секундах.")
    if not isinstance(result.get("sources"), list):
        raise ValueError("Поле sources должно быть списком.")
    first = 1
    if case["mode"] == "recap" and result["success"]:
        first = max(1, case["current_chapter"] - case["parameters"]["last_n_chapters"] + 1)
    for source in result["sources"]:
        fragment = source.get("text") if isinstance(source, dict) else None
        if not isinstance(fragment, str) or not fragment.strip():
            raise ValueError("В каждом источнике нужен текст фрагмента.")
        chapter = source.get("chapter_id")
        if type(chapter) is not int or not first <= chapter <= case["current_chapter"]:
            raise ValueError(f"Источник из недоступной главы {chapter}.")
