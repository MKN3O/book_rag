"""Разбиение глав на чанки с метаданными.

Запуск из корня проекта сохраняет data/chunks/<book_id>.json.
    python -m bogomolov.chunking
"""

import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

# Прямой запуск файла из VS Code и запуск через python -m.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bogomolov.preprocessing import BOOKS
from tulebaev.bookmemory_data import data_dir, load_book


# Чанк попадает в выдачу и в BM25. Крупные чанки без перекрытия дают больше
# контекста, а соседние дубли не занимают места в ограниченной выдаче.
MAX_CHARS = 2100
OVERLAP = 0
# Эмбеддинги считаются по небольшим окнам внутри чанка. Целый чанк
# не помещается в 512 токенов модели.
WINDOW_CHARS = 700
WINDOW_OVERLAP = 120

SENTENCE_END = re.compile(r'[.!?…][»”"]?(?=\s)|\n')


def split_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """Вернуть границы чанков. По возможности режем в конце предложения."""
    if not 0 <= overlap < max_chars // 2:
        raise ValueError("Перекрытие должно быть меньше половины чанка.")
    spans = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cuts = [m.end() for m in SENTENCE_END.finditer(text, start, end)]
            cut = cuts[-1] if cuts else 0
            if cut < start + max_chars // 2:
                cut = text.rfind(" ", start, end)
            if cut >= start + max_chars // 2:
                end = cut
        spans.append((start, end))
        if end == len(text):
            break
        # Следующий чанк начинаем с целого предложения или хотя бы слова.
        back = end - overlap
        sentence = SENTENCE_END.search(text, back, end)
        space = text.find(" ", back, end)
        start = sentence.end() if sentence else space + 1 if space >= 0 else end
    return spans


@lru_cache(maxsize=256)
def _chapter_chunks(text: str) -> tuple[tuple[int, int, str], ...]:
    result = []
    for start, end in split_text(text):
        part = text[start:end]
        if part.strip():
            start += len(part) - len(part.lstrip())
            part = part.strip()
            result.append((start, start + len(part), part))
    return tuple(result)


def make_chunks(book: dict) -> list[dict]:
    """Чанки всей книги в порядке чтения. chunk_id считается с 1 внутри главы."""
    return [
        {
            "book_id": book["book_id"],
            "chapter_id": chapter["chapter_id"],
            "chunk_id": number,
            "start": start,
            "end": end,
            "text": text,
        }
        for chapter in book["chapters"]
        for number, (start, end, text) in enumerate(_chapter_chunks(chapter["text"]), 1)
    ]


def make_windows(chunks: list[dict]) -> list[tuple[int, str]]:
    """Окна для эмбеддингов. Каждое хранит порядковый номер своего чанка."""
    return [
        (number, chunk["text"][start:end])
        for number, chunk in enumerate(chunks)
        for start, end in split_text(chunk["text"], WINDOW_CHARS, WINDOW_OVERLAP)
        if chunk["text"][start:end].strip()
    ]


def fingerprint(chunks: list[dict]) -> str:
    """Отпечаток связывает векторный индекс с конкретным набором чанков."""
    data = json.dumps([WINDOW_CHARS, WINDOW_OVERLAP, chunks], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def save_chunks(book_id: str) -> Path:
    """Сохранить чанки и параметры разбиения в JSON."""
    book = load_book(book_id)
    chunks = make_chunks(book)
    path = data_dir() / "chunks" / f"{book_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "book_id": book_id,
        "title": book["title"],
        "author": book["author"],
        "max_chars": MAX_CHARS,
        "overlap": OVERLAP,
        "window_chars": WINDOW_CHARS,
        "window_overlap": WINDOW_OVERLAP,
        "fingerprint": fingerprint(chunks),
        "total_chunks": len(chunks),
        "chunks": chunks,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    for key in BOOKS:
        print("Сохранены чанки:", save_chunks(key))
