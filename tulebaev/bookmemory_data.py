import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return Path(os.getenv("BOOK_DATA_DIR", str(ROOT / "data")))


def load_book(book_id: str) -> dict:
    # Читаем готовый JSON первого участника, не меняя его формат.
    if not isinstance(book_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", book_id):
        raise ValueError("Некорректный идентификатор книги.")

    path = data_dir() / "processed" / f"{book_id}.json"
    if not path.is_file():
        path = data_dir() / f"{book_id}.json"
    if not path.is_file() and book_id == "participant2_demo":
        path = Path(__file__).parent / "fixtures" / "participant2_demo.json"

    with path.open(encoding="utf-8") as file:
        book = json.load(file)

    if book.get("book_id") != book_id:
        raise ValueError("Идентификатор книги в JSON не совпадает с запросом.")

    chapters = book["chapters"]
    if book["total_chapters"] != len(chapters):
        raise ValueError("Количество глав не совпадает с содержимым JSON.")
    if not all(
        type(chapter.get("chapter_id")) is int
        and isinstance(chapter.get("text"), str)
        for chapter in chapters
    ):
        raise ValueError("Некорректный формат главы.")
    if [chapter["chapter_id"] for chapter in chapters] != list(
        range(1, len(chapters) + 1)
    ):
        raise ValueError("Главы должны идти по порядку, начиная с 1.")

    return book


def validate_progress(book: dict, current_chapter: int) -> None:
    if type(current_chapter) is not int or not (
        0 <= current_chapter <= book["total_chapters"]
    ):
        raise ValueError("Некорректный номер последней прочитанной главы.")


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def allowed_sources(
    book_id: str, current_chapter: int, sources: list[dict]
) -> list[dict]:
    book = load_book(book_id)
    validate_progress(book, current_chapter)

    chapter_texts = {
        chapter["chapter_id"]: normalize_text(chapter["text"])
        for chapter in book["chapters"][:current_chapter]
    }
    result = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        if source.get("book_id", book_id) != book_id:
            continue
        chapter_id = source.get("chapter_id")
        text = source.get("text")
        if type(chapter_id) is not int or chapter_id not in chapter_texts:
            continue
        if not isinstance(text, str) or not text.strip():
            continue

        # Проверяем не только номер главы, но и подлинность цитаты.
        if normalize_text(text) not in chapter_texts[chapter_id]:
            continue

        item = {"chapter_id": chapter_id, "text": text}
        if type(source.get("chunk_id")) is int:
            item["chunk_id"] = source["chunk_id"]
        result.append(item)

    return result
