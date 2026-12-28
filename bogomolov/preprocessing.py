"""Подготовка глав для трёх режимов BookMemory.

Запуск из корня проекта: python bogomolov/preprocessing.py
"""

import json
import re
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Название, автор и ожидаемое количество глав в исходном TXT.
BOOKS = {
    "dubrovsky": ("Дубровский", "А. С. Пушкин", 19),
    "alye_parusa": ("Алые паруса", "А. Грин", 7),
}

ROMAN_NUMBERS = (
    "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX"
).split()

# У Пушкина заголовок состоит из номера, у Грина есть ещё и название.
CHAPTER_HEADER = re.compile(r"^Глава ([IVX]+)(?:\. .+)?$", re.MULTILINE)
VOLUME_HEADER = re.compile(r"^Том (?:первый|второй)$", re.MULTILINE)


def split_chapters(text: str, expected_count: int) -> list[dict]:
    """Выделить главы, сохранив заголовки и абзацы исходного текста."""
    if type(expected_count) is not int or not 1 <= expected_count <= len(ROMAN_NUMBERS):
        raise ValueError("Для этих изданий ожидается от 1 до 19 глав.")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = VOLUME_HEADER.sub("", text)
    headers = list(CHAPTER_HEADER.finditer(text))

    if len(headers) != expected_count:
        raise ValueError(f"Ожидалось глав {expected_count}, найдено {len(headers)}.")

    chapters = []
    for i, header in enumerate(headers):
        if header.group(1) != ROMAN_NUMBERS[i]:
            raise ValueError(f"Нарушена нумерация глав около «{header.group()}».")

        # Глава заканчивается перед следующим заголовком или в конце книги.
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        chapter_text = text[header.end():end].strip()
        if not chapter_text:
            raise ValueError(f"В главе {i + 1} нет текста.")

        chapters.append({
            "chapter_id": i + 1,
            "chapter_title": header.group(),
            "text": chapter_text,
        })

    return chapters


def process_book(book_id: str) -> dict:
    """Прочитать TXT, сохранить книгу в data/processed и вернуть её словарь."""
    if book_id not in BOOKS:
        raise ValueError(f"Неизвестная книга: {book_id}.")

    title, author, expected_count = BOOKS[book_id]
    path = RAW_DIR / f"{book_id}.txt"
    text = path.read_text(encoding="utf-8-sig")
    chapters = split_chapters(text, expected_count)

    book = {
        "book_id": book_id,
        "title": title,
        "author": author,
        "total_chapters": len(chapters),
        "chapters": chapters,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / f"{book_id}.json"
    output.write_text(
        json.dumps(book, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return book


def load_book(book_id: str) -> dict:
    """Загрузить уже обработанную книгу без повторного чтения TXT."""
    if book_id not in BOOKS:
        raise ValueError(f"Неизвестная книга: {book_id}.")

    path = PROCESSED_DIR / f"{book_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Сначала вызовите process_book('{book_id}').")
    return json.loads(path.read_text(encoding="utf-8"))


def get_chapters(book_id: str, start_chapter: int, end_chapter: int) -> list[dict]:
    """Вернуть главы с первой указанной по последнюю включительно."""
    book = load_book(book_id)
    total = book["total_chapters"]
    if type(start_chapter) is not int or type(end_chapter) is not int:
        raise ValueError("Номера глав должны быть целыми числами.")
    if not 1 <= start_chapter <= end_chapter <= total:
        raise ValueError(f"Укажите главы от 1 до {total} в порядке чтения.")

    return book["chapters"][start_chapter - 1:end_chapter]


if __name__ == "__main__":
    for key in BOOKS:
        result = process_book(key)
        print(f"{result['title']} — {result['total_chapters']} глав, data/processed/{key}.json")
