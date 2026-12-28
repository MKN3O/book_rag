"""Векторная база BookMemory на FAISS.

Создание чанков, эмбеддингов и индексов из корня проекта.
    python -m pip install -r requirements-rag.txt
    python -m bogomolov.vector_index
    python -m bogomolov.vector_index dubrovsky

Первый запуск скачивает модель (около 500 МБ). Для каждой книги создаётся
отдельный индекс data/index/<book_id>.faiss. Вектор соответствует окну внутри
чанка, поиск возвращает чанки целиком. Новая книга не требует перестройки остальных индексов.
"""

import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Прямой запуск файла из VS Code и запуск через python -m.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bogomolov.chunking import fingerprint, make_chunks, make_windows, save_chunks
from bogomolov.preprocessing import BOOKS
from tulebaev.bookmemory_data import data_dir, load_book


MODEL_NAME = "intfloat/multilingual-e5-small"
# Фиксируем версию весов, чтобы запросы и индекс были совместимы.
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
BUILD_HINT = "Выполните python -m bogomolov.vector_index."


class VectorSearchUnavailable(RuntimeError):
    """Не установлены библиотеки, нет модели или индекс не создан."""


def _import(name: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise VectorSearchUnavailable(
            f"Не установлена библиотека {exc.name or name}. "
            "Выполните python -m pip install -r requirements-rag.txt."
        ) from exc
    except OSError as exc:
        # Например, установлены несовместимые сборки torch и torchaudio.
        raise VectorSearchUnavailable(f"Библиотека {name} не загружается. {exc}") from exc


@lru_cache(maxsize=1)
def _model():
    """Поиск использует только скачанную модель и сам ничего не загружает."""
    library = _import("sentence_transformers")
    from transformers.utils import logging

    logging.disable_progress_bar()
    # Сборка PyTorch с ROCm показывает видеокарты AMD тоже как cuda.
    device = "cuda" if _import("torch").cuda.is_available() else "cpu"
    try:
        return library.SentenceTransformer(
            MODEL_NAME, revision=MODEL_REVISION, device=device, local_files_only=True
        )
    except (OSError, ValueError) as exc:
        raise VectorSearchUnavailable(f"Модель {MODEL_NAME} не скачана. {BUILD_HINT}") from exc


def download_model() -> None:
    _import("sentence_transformers")
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL_NAME, revision=MODEL_REVISION,
        allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"],
        ignore_patterns=["onnx/*", "openvino/*"],
    )


def _encode(texts: list[str]):
    # Нормированные векторы. Скалярное произведение равно косинусной близости.
    return _model().encode(
        texts, batch_size=32, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    ).astype("float32")


@lru_cache(maxsize=256)
def _query_vector(query: str):
    # Модели E5 обучены с префиксами query и passage.
    return _encode([f"query: {query}"])


def build_index(book_id: str) -> dict:
    """Создать чанки, эмбеддинги и индекс FAISS для одной книги."""
    faiss = _import("faiss")
    chunks = make_chunks(load_book(book_id))
    vectors = _encode([f"passage: {text}" for _, text in make_windows(chunks)])

    # Точный поиск. При росте корпуса здесь можно создать IndexHNSWFlat или
    # IndexIVFFlat. Для них в search понадобятся их собственные параметры.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    save_chunks(book_id)
    folder = data_dir() / "index"
    folder.mkdir(parents=True, exist_ok=True)
    # Запись через Python работает и с кириллицей в пути Windows.
    (folder / f"{book_id}.faiss").write_bytes(faiss.serialize_index(index).tobytes())
    meta = {
        "book_id": book_id,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "dimension": int(index.d),
        "total_chunks": len(chunks),
        "total_vectors": int(index.ntotal),
        "chunks_fingerprint": fingerprint(chunks),
    }
    (folder / f"{book_id}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _load_index.cache_clear()
    return meta


@lru_cache(maxsize=16)
def _load_index(folder: Path, book_id: str, chunks_fingerprint: str):
    faiss = _import("faiss")
    import numpy as np

    path, meta_path = folder / f"{book_id}.faiss", folder / f"{book_id}.json"
    if not path.is_file() or not meta_path.is_file():
        raise VectorSearchUnavailable(f"Нет векторного индекса для {book_id}. {BUILD_HINT}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    index = faiss.deserialize_index(np.frombuffer(path.read_bytes(), dtype="uint8"))
    if (
        meta["chunks_fingerprint"] != chunks_fingerprint
        or (meta["model"], meta["revision"]) != (MODEL_NAME, MODEL_REVISION)
        or index.ntotal != meta["total_vectors"]
    ):
        raise VectorSearchUnavailable(f"Индекс для {book_id} устарел. {BUILD_HINT}")
    return index


def is_current(book_id: str) -> bool:
    """Проверить модель и индекс, чтобы не считать эмбеддинги повторно."""
    try:
        _model()
        _load_index(data_dir() / "index", book_id, fingerprint(make_chunks(load_book(book_id))))
        return True
    except VectorSearchUnavailable:
        return False


def search(book_id: str, query: str, chunks: list[dict], allowed: int, limit: int) -> list[int]:
    """Номера ближайших чанков среди первых allowed чанков книги.

    Чанки идут в порядке чтения, поэтому окна прочитанных глав образуют
    начало индекса. FAISS отсеивает остальные до ранжирования, а не после.
    """
    if allowed < 1:
        return []
    index = _load_index(data_dir() / "index", book_id, fingerprint(chunks))
    faiss = _import("faiss")
    parents = [number for number, _ in make_windows(chunks[:allowed])]
    # С таким запасом наберётся limit разных чанков даже при повторах.
    count = min(len(parents), limit * max(Counter(parents).values()))
    params = faiss.SearchParameters(sel=faiss.IDSelectorRange(0, len(parents)))
    _, ids = index.search(_query_vector(query), count, params=params)
    # Место чанка определяет его лучшее окно.
    return list(dict.fromkeys(parents[i] for i in ids[0] if i >= 0))[:limit]


if __name__ == "__main__":
    keys = sys.argv[1:] or list(BOOKS)
    if not all(is_current(key) for key in keys):
        download_model()
    for key in keys:
        if is_current(key):
            print(f"{key} — индекс актуален")
            continue
        info = build_index(key)
        print(f"{key} — {info['total_chunks']} чанков, {info['total_vectors']} векторов")
