"""Выбор глав для пересказа прочитанной части книги."""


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

