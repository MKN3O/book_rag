"""Гибридный поиск по прочитанным главам BookMemory (BM25 + FAISS).

Запуск из корня проекта без аргументов проверяет обе книги.
    python -m bogomolov.retriever
    python -m bogomolov.retriever dubrovsky 8 "Кто такой Дефорж?" -k 3
    python -m bogomolov.retriever dubrovsky 8 "Кто такой Дефорж?" --method bm25

В participant_2.ipynb укажите RETRIEVER_MODULE = "bogomolov.retriever".
Для BM25 нужна только стандартная библиотека. Векторный поиск описан в
vector_index.py. Если он недоступен, гибридный режим предупреждает об этом
и использует BM25.
"""

import argparse
import math
import re
import sys
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Прямой запуск файла из VS Code и запуск через python -m.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bogomolov import vector_index
from bogomolov.chunking import make_chunks
from tulebaev.bookmemory_data import allowed_sources, load_book, validate_progress


# Параметры BM25. Чем больше B, тем сильнее учитывается длина фрагмента.
K1 = 1.5
B = 0.75
# При близких оценках отдаём предпочтение фрагментам из разных глав.
CHAPTER_BONUS = 1.15

# Доля фрагментов, выше которой слово считается слишком частым.
MAX_DF = 0.5

METHODS = ("hybrid", "bm25", "vector")
# Слияние рангов RRF. Оценки BM25 и косинусная близость несопоставимы напрямую.
RRF_K = 60
CANDIDATES = 50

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
    r"ую|юю|ые|ие|ых|их|ым|им|ом|ем|ам|ям|ах|ях|ей|ью|а|я|у|ю|ы|и|е|о|ь|й)$"
)


def _stem(word: str) -> str:
    stem = ENDING.sub(r"\1", re.sub(r"(?<=[а-я]{3})(?:ся|сь)$", "", word))
    # Родительный падеж множественного числа. Парусов и паруса дают парус.
    stem = re.sub(r"(?<=[а-я]{3})(?:ов|ев)$", "", stem)
    # Беглая гласная. Отец и отца дают отц.
    return re.sub(r"(?<=[а-я])ец$", "ц", stem) if len(stem) >= 4 else stem


def _terms(text: str) -> list[str]:
    """Нормализация применяется только при поиске. Цитаты остаются исходными."""
    words = re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
    return [_stem(word) for word in words if len(word) >= 3 and word not in STOP_WORDS]


@lru_cache(maxsize=4096)
def _counts(text: str) -> Counter:
    """Повторно используем только счётчики слов отдельного чанка."""
    return Counter(_terms(text))


def _bm25(chunks: list[dict], terms: list[str]) -> list[int]:
    """Номера чанков по убыванию BM25. Статистики считаются только по chunks."""
    counts = [_counts(chunk["text"]) for chunk in chunks]
    size = len(chunks)
    avg_len = sum(sum(c.values()) for c in counts) / size
    if not avg_len:
        return []

    # Чем реже слово встречается в доступных фрагментах, тем выше его вес.
    df = {t: sum(t in c for c in counts) for t in terms}
    # Слова из большинства фрагментов почти не помогают выбрать нужный.
    # Если других слов в запросе нет, используем весь запрос.
    terms = [t for t in terms if 0 < df[t] <= size * MAX_DF] or terms
    idf = {t: math.log1p((size - df[t] + 0.5) / (df[t] + 0.5)) for t in terms}

    scores = {}
    for i, c in enumerate(counts):
        norm = K1 * (1 - B + B * sum(c.values()) / avg_len)
        score = sum(idf[t] * c[t] * (K1 + 1) / (c[t] + norm) for t in terms if t in c)
        if score > 0:
            scores[i] = score

    # При равных оценках сохраняем порядок фрагментов в книге.
    ranked = sorted(scores, key=scores.get, reverse=True)
    # Небольшой бонус лучшему фрагменту каждой главы. Так одна сцена
    # с повторами имени реже вытесняет всю остальную историю персонажа.
    seen = set()
    for i in ranked:
        chapter_id = chunks[i]["chapter_id"]
        if chapter_id not in seen:
            scores[i] *= CHAPTER_BONUS
            seen.add(chapter_id)
    return sorted(ranked, key=scores.get, reverse=True)


def _fuse(rankings: list[list[int]]) -> list[int]:
    """Reciprocal Rank Fusion. Выше те чанки, которые высоко в обоих списках."""
    scores = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (RRF_K + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def retrieve(
    book_id: str,
    query: str,
    current_chapter: int,
    top_k: int = 5,
    method: str = "hybrid",
) -> list[dict]:
    """Возвращает до top_k цитат из глав 1..current_chapter включительно.

    Каждый источник содержит book_id, chapter_id, chunk_id (с 1 внутри
    главы) и text. При нулевом прогрессе возвращает []. Методы bm25 и hybrid
    также возвращают [], если ни одно слово запроса не встретилось в
    прочитанных главах. Векторный поиск нашёл бы ближайший фрагмент всегда,
    даже для персонажа, который ещё не появился.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Укажите непустой текст запроса.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k должен быть положительным целым числом.")
    if method not in METHODS:
        raise ValueError(f"Метод поиска должен быть одним из {', '.join(METHODS)}.")

    book = load_book(book_id)
    validate_progress(book, current_chapter)
    chunks = make_chunks(book)
    # Ограничиваем поиск до вычисления любых статистик и рангов.
    # Чанки идут в порядке чтения, прочитанные главы образуют начало списка.
    read = [c for c in chunks if c["chapter_id"] <= current_chapter]
    if not read:
        return []

    if method == "vector":
        ranked = vector_index.search(book_id, query, chunks, len(read), top_k)
    else:
        terms = list(dict.fromkeys(_terms(query)))
        ranked = _bm25(read, terms) if terms else []
        if ranked and method == "hybrid":
            try:
                nearest = vector_index.search(
                    book_id, query, chunks, len(read), max(CANDIDATES, top_k)
                )
                ranked = _fuse([ranked[:max(CANDIDATES, top_k)], nearest])
            except vector_index.VectorSearchUnavailable as exc:
                warnings.warn(f"Используется только BM25. {exc}", RuntimeWarning, stacklevel=2)

    return [
        {key: read[i][key] for key in ("book_id", "chapter_id", "chunk_id", "text")}
        for i in ranked[:top_k]
    ]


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

    parser.add_argument("--method", choices=METHODS, default="hybrid", help="Метод поиска")
    args = parser.parse_args()
    try:
        sources = retrieve(args.book_id, args.query, args.current_chapter, args.top_k, args.method)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    if not sources:
        print("В прочитанных главах совпадений нет.")
    for i, source in enumerate(sources, 1):
        print(f"\n{i}. Глава {source['chapter_id']}, фрагмент {source['chunk_id']}")
        print(source["text"])


if __name__ == "__main__":
    main()
