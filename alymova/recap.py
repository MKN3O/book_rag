"""Выбор глав для пересказа прочитанной части книги."""

import json

from time import perf_counter

from .summarizer import summary_path


TOTAL_CHAPTERS = {
    "dubrovsky": 19,
    "alye_parusa": 7
}


def select_chapter_ids(
    current_chapter: int,
    last_n_chapters: int = 3,
    *,
    total_chapters: int,
) -> list[int]:
    """Вернуть номера последних N прочитанных глав в порядке чтения."""
    # Ноль означает, что читатель ещё не закончил первую главу.
    if type(total_chapters) is not int or total_chapters < 1:
        raise ValueError("У книги должна быть хотя бы одна глава.")
    if type(current_chapter) is not int or not 0 <= current_chapter <= total_chapters:
        raise ValueError(f"Укажи последнюю прочитанную главу от 0 до {total_chapters}.")
    if type(last_n_chapters) is not int or last_n_chapters < 1:
        raise ValueError("Количество глав для пересказа должно быть положительным целым.")

    # Если прочитано меньше N глав, начинаем с первой.
    first_chapter = max(1, current_chapter - last_n_chapters + 1)
    return list(range(first_chapter, current_chapter + 1))


def select_recap_chapters(
    book: dict,
    current_chapter: int,
    last_n_chapters: int = 3
) -> list[dict]:
    """
    Возвращает последние N прочитанных глав книги.
    """

    # Определяем номера необходимых глав
    chapter_ids = select_chapter_ids(
        current_chapter=current_chapter,
        last_n_chapters=last_n_chapters,
        total_chapters=book["total_chapters"]
    )

    # Отбираем необходимые главы
    selected_chapters = [
        chapter
        for chapter in book["chapters"]
        if chapter["chapter_id"] in chapter_ids
    ]

    # Сортируем главы в порядке их следования в книге
    selected_chapters.sort(
        key=lambda chapter: chapter["chapter_id"]
    )

    # Проверяем, что все необходимые главы найдены
    found_ids = [
        chapter["chapter_id"]
        for chapter in selected_chapters
    ]

    if found_ids != chapter_ids:
        raise ValueError(
            "Некоторые главы отсутствуют или дублируются."
        )

    return selected_chapters


def get_recap(
    book_id: str,
    current_chapter: int,
    last_n_chapters: int = 3,
    *,
    version: str = "v2"
) -> dict:
    """
    Формирует краткий пересказ последних N прочитанных
    глав на основе предварительно сохранённых данных.

    По умолчанию используется версия LLM V2.
    """

    start = perf_counter()

    # Формируем общую структуру результата
    result = {
        "book_id": book_id,
        "mode": "recap",
        "current_chapter": current_chapter,
        "answer": "",
        "sources": [],
        "success": False,
        "error": None
    }

    try:

        # Проверяем наличие книги
        if book_id not in TOTAL_CHAPTERS:
            raise ValueError("Неизвестная книга.")

        # Проверяем версию суммаризации
        if version not in ("v1", "v2"):
            raise ValueError(
                f"Неизвестная версия пересказа: {version}"
            )

        # Определяем номера доступных глав
        chapter_ids = select_chapter_ids(
            current_chapter=current_chapter,
            last_n_chapters=last_n_chapters,
            total_chapters=TOTAL_CHAPTERS[book_id]
        )

        parts = []
        sources = {}

        for number in chapter_ids:

            # Формируем путь к сохранённому пересказу
            path = summary_path(
                book_id,
                number,
                version=version
            )

            # Проверяем наличие файла
            if not path.is_file():
                raise ValueError(
                    f"Отсутствует пересказ главы {number}."
                )

            # Загружаем данные
            data = json.loads(
                path.read_text(encoding="utf-8")
            )

            # Проверяем принадлежность пересказа книге и главе
            if (
                data["book_id"] != book_id
                or data["chapter_id"] != number
            ):
                raise ValueError(
                    f"Некорректные данные главы {number}."
                )

            summary = data["summary"]

            # Проверяем наличие пересказа и источников
            if (
                not isinstance(summary, str)
                or not summary.strip()
                or not data["sources"]
            ):
                raise ValueError(
                    f"Неполный пересказ главы {number}."
                )

            # Добавляем название главы и её содержание
            parts.append(
                f"{data['chapter_title']}\n{summary}"
            )

            # Собираем уникальные источники
            for source in data["sources"]:

                if (
                    source["chapter_id"] != number
                    or not source["text"].strip()
                ):
                    raise ValueError(
                        f"Некорректный источник в главе {number}."
                    )

                key = (number, source["paragraph_id"])

                sources[key] = source

        # Объединяем пересказы выбранных глав
        result["answer"] = (
            "\n\n".join(parts)
            or "Пока нет прочитанных глав"
        )

        result["sources"] = list(sources.values())
        result["success"] = True

    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:

        result["error"] = str(error)

    # Измеряем время выполнения
    result["execution_time"] = perf_counter() - start

    return result


