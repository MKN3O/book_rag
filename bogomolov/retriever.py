"""Локальный поиск по прочитанным главам BookMemory (BM25).

Запуск из корня проекта без аргументов проверяет обе книги.
    python -m bogomolov.retriever
    python -m bogomolov.retriever dubrovsky 8 "Кто такой Дефорж?" -k 3

В participant_2.ipynb укажите RETRIEVER_MODULE = "bogomolov.retriever".
Для поиска нужны только стандартная библиотека Python и файлы проекта.
"""

import argparse
import math
import re
import sys
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

# Прямой запуск файла из VS Code и запуск через python -m.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tulebaev.bookmemory_data import allowed_sources, load_book, validate_progress


# Параметры BM25. Чем больше B, тем сильнее учитывается длина фрагмента.
K1 = 1.5
B = 0.75
MAX_CHARS = 2100
# При близких оценках отдаём предпочтение фрагментам из разных глав.
CHAPTER_BONUS = 1.15

# Служебные слова и общая часть вопросов о персонажах.
STOP_WORDS = set("""
    без был была были было быть ведь все всего где для его ему еще
    зачем или как какая какие какой кем когда кого кому которая который
    кто мне может надо нее нем они она оно при про так такая такие такой
    там чем что это этот эта эти этом есть почему куда чей через после
    расскажи расскажите известно знаем персонаж персонажа персонаже
    напомни напомните книге книги главе главы произведения произведении
""".split())

# Упрощённое приведение падежных форм к общей основе.
ENDING = re.compile(
    r"^([а-я]{3,}?)(?:ого|его|ому|ему|ыми|ими|ами|ями|ий|ый|ой|ая|яя|ое|ее|"
    r"ую|юю|ые|ие|ых|их|ым|им|ом|ем|ам|ям|ах|ях|ей|а|я|у|ю|ы|и|е|о|ь|й)$"
)


def _terms(text: str) -> list[str]:
    """Нормализация применяется только при поиске. Цитаты остаются исходными."""
    words = re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
    return [
        ENDING.sub(r"\1", word)
        for word in words
        if len(word) >= 3 and word not in STOP_WORDS
    ]


def _chunks(text: str) -> Iterator[str]:
    """Делит главу на непрерывные фрагменты, сохраняя диалоги и пунктуацию."""
    start = 0
    while start < len(text):
        end = min(start + MAX_CHARS, len(text))
        if end < len(text):
            # Ищем конец предложения или абзаца во второй половине окна.
            window = text[start:end]
            cuts = [m.end() for m in re.finditer(r'[.!?…][»”"]?(?=\s)|\n', window)]
            cut = cuts[-1] if cuts else 0
            if cut < MAX_CHARS // 2:
                cut = window.rfind(" ")
            if cut > 0:
                end = start + cut

        passage = text[start:end].strip()
        if passage:
            yield passage
        start = end


@lru_cache(maxsize=64)
def _index_chapter(text: str) -> tuple[tuple[str, Counter], ...]:
    """Повторно используем только текст и счётчики слов отдельной главы."""
    return tuple((part, Counter(_terms(part))) for part in _chunks(text))


def retrieve(
    book_id: str,
    query: str,
    current_chapter: int,
    top_k: int = 5,
) -> list[dict]:
    """Возвращает до top_k цитат из глав 1..current_chapter включительно.

    Каждый источник содержит book_id, chapter_id, chunk_id (с 1 внутри
    главы) и text. Если совпадений нет или прогресс равен нулю, возвращает [].
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Укажите непустой текст запроса.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k должен быть положительным целым числом.")

    book = load_book(book_id)
    validate_progress(book, current_chapter)
    terms = list(dict.fromkeys(_terms(query)))
    if not current_chapter or not terms:
        return []

    # Ограничиваем поиск до вычисления любых статистик корпуса.
    # Даже после поиска по всей книге будущие главы не влияют на ранги.
    documents = []
    for chapter in book["chapters"][:current_chapter]:
        for number, (text, counts) in enumerate(_index_chapter(chapter["text"]), 1):
            documents.append((chapter["chapter_id"], number, text, counts))

    size = len(documents)
    if not size:
        return []
    avg_len = sum(sum(counts.values()) for _, _, _, counts in documents) / size
    if not avg_len:
        return []

    # Чем реже слово встречается в доступных фрагментах, тем выше его вес.
    df = {
        term: sum(term in counts for _, _, _, counts in documents)
        for term in terms
    }
    # Если запрос содержит редкие слова, отбрасываем слишком частые.
    # Если таких слов нет, используем весь запрос.
    rare = [t for t in terms if 0 < df[t] <= size / 3]
    if rare:
        terms = rare
    idf = {t: math.log1p((size - df[t] + 0.5) / (df[t] + 0.5)) for t in terms}

    ranked = []
    for chapter_id, chunk_id, text, counts in documents:
        norm = K1 * (1 - B + B * sum(counts.values()) / avg_len)
        score = sum(
            idf[t] * counts[t] * (K1 + 1) / (counts[t] + norm)
            for t in terms if t in counts
        )
        if score > 0:
            source = {
                "book_id": book_id,
                "chapter_id": chapter_id,
                "chunk_id": chunk_id,
                "text": text,
            }
            ranked.append((score, source))

    # При равных оценках сохраняем порядок фрагментов в книге.
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    # Небольшой бонус лучшему фрагменту каждой главы. Так одна сцена
    # с повторами имени реже вытесняет всю остальную историю персонажа.
    seen = set()
    for i, (score, source) in enumerate(ranked):
        chapter_id = source["chapter_id"]
        if chapter_id not in seen:
            ranked[i] = (score * CHAPTER_BONUS, source)
            seen.add(chapter_id)
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [source for _, source in ranked[:top_k]]


def self_check() -> None:
    """Проверяет границы поиска и совместимость с проверкой цитат участника 2."""
    for book_id, name in (("dubrovsky", "Дефорж"), ("alye_parusa", "Ассоль")):
        total = load_book(book_id)["total_chapters"]
        query = f"Расскажи, что известно о персонаже: {name}."
        # Начинаем с полной книги, как в run_experiments. Затем уменьшаем
        # прогресс, чтобы проверить работу с уже заполненным кешем.
        for progress in range(total, -1, -1):
            sources = retrieve(book_id, query, progress, top_k=5)
            checked = allowed_sources(book_id, progress, sources)
            if len(checked) != len(sources) or len(sources) > 5:
                raise AssertionError(f"Ошибка проверки цитат в {book_id}, глава {progress}")
            if progress == total and not sources:
                raise AssertionError(f"Не найден персонаж в {book_id}")
        print(f"{book_id} — проверены все значения прогресса от 0 до {total}.")

    if retrieve("dubrovsky", "Дефорж", 7):
        raise AssertionError("Слишком раннее появление персонажа.")
    question = "Кто такой Дефорж в доме Троекурова?"
    for progress, expected in ((8, {8}), (10, {8, 10})):
        sources = retrieve("dubrovsky", question, progress)
        chapters = sorted({s["chapter_id"] for s in sources})
        if not expected.issubset(chapters):
            raise AssertionError(f"Пропущена нужная глава при прогрессе {progress}.")
        print(f"Прочитано глав — {progress}. Главы в выдаче — {chapters}.")
    print("Проверки пройдены. Запросов к языковой модели не было.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск цитат в прочитанных главах.")
    parser.add_argument("book_id", help="Например, dubrovsky или alye_parusa")
    parser.add_argument("current_chapter", type=int, help="Последняя прочитанная глава")
    parser.add_argument("query", help="Вопрос или имя персонажа")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="Лимит цитат")
    if len(sys.argv) == 1:
        self_check()
        return

    args = parser.parse_args()
    try:
        sources = retrieve(args.book_id, args.query, args.current_chapter, args.top_k)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    if not sources:
        print("В прочитанных главах совпадений нет.")
    for i, source in enumerate(sources, 1):
        print(f"\n{i}. Глава {source['chapter_id']}, фрагмент {source['chunk_id']}")
        print(source["text"])


if __name__ == "__main__":
    main()
