"""Тесты чанков и поиска. Модель и сеть не нужны, эмбеддинги заменены заглушкой.

Запуск из корня проекта: python -m unittest bogomolov.test_search
Тесты FAISS пропускаются, если библиотека не установлена.
"""

import json
import os
import shutil
import tempfile
import unittest
import warnings
import zlib
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from bogomolov import vector_index
from bogomolov.chunking import MAX_CHARS, make_chunks, save_chunks, split_text
from bogomolov.evaluate_search import evidence_ranks, load_search_cases
from bogomolov.retriever import _fuse, _terms, retrieve
from tulebaev.bookmemory_data import ROOT, allowed_sources, load_book


BOOKS = ("dubrovsky", "alye_parusa")


def fake_encode(texts):
    """Детерминированные векторы по словам текста вместо настоящей модели."""
    import numpy as np

    vectors = np.zeros((len(texts), 64), dtype="float32")
    for row, text in zip(vectors, texts):
        for word in _terms(text.split(":", 1)[1]):
            row[zlib.crc32(word.encode()) % 64] += 1
        row /= max(float(np.linalg.norm(row)), 1e-9)
    return vectors


class ChunkTests(unittest.TestCase):
    def test_chunks_cover_text_and_keep_offsets(self):
        for book_id in BOOKS:
            book = load_book(book_id)
            chunks = make_chunks(book)
            for chapter in book["chapters"]:
                own = [c for c in chunks if c["chapter_id"] == chapter["chapter_id"]]
                self.assertEqual([c["chunk_id"] for c in own], list(range(1, len(own) + 1)))
                covered = 0
                for c in own:
                    self.assertEqual(chapter["text"][c["start"]:c["end"]], c["text"])
                    self.assertLessEqual(len(c["text"]), MAX_CHARS)
                    # Между чанками допустимы только пробельные символы.
                    self.assertFalse(chapter["text"][covered:c["start"]].strip())
                    covered = c["end"]
                self.assertFalse(chapter["text"][covered:].strip())

    def test_split_without_punctuation_terminates(self):
        for text in ("а" * 5000, "слово " * 1000, "", "коротко"):
            spans = split_text(text, 300, 50)
            self.assertEqual(spans[-1][1] if spans else 0, len(text))

    def test_saved_json(self):
        with tempfile.TemporaryDirectory() as folder:
            shutil.copy(ROOT / "data/processed/alye_parusa.json", folder)
            with patch.dict(os.environ, {"BOOK_DATA_DIR": folder}):
                data = json.loads(save_chunks("alye_parusa").read_text(encoding="utf-8"))
                self.assertEqual(data["chunks"], make_chunks(load_book("alye_parusa")))


class Bm25Tests(unittest.TestCase):
    def test_word_forms(self):
        for forms in (
            "паруса парусов парусами", "отец отца отцом", "Ассоль Ассоли Ассолью",
            "Троекуров Троекурова Троекуровым", "Дубровский Дубровского Дубровским",
        ):
            self.assertEqual(len(set(_terms(forms))), 1, forms)

    def test_unknown_words_give_nothing(self):
        for method in ("bm25", "hybrid"):
            self.assertEqual(retrieve("dubrovsky", "Дефорж", 7, method=method), [])
            self.assertEqual(retrieve("dubrovsky", "Шерлок Холмс", 19, method=method), [])
            self.assertEqual(retrieve("dubrovsky", "Дефорж", 0, method=method), [])

    def test_fallback_is_visible(self):
        error = vector_index.VectorSearchUnavailable("нет индекса")
        with patch.object(vector_index, "search", side_effect=error):
            with self.assertWarns(RuntimeWarning):
                sources = retrieve("dubrovsky", "Дефорж", 8)
            self.assertEqual(sources, retrieve("dubrovsky", "Дефорж", 8, method="bm25"))
            with self.assertRaises(vector_index.VectorSearchUnavailable):
                retrieve("dubrovsky", "Дефорж", 8, method="vector")

    def test_fusion_prefers_agreement(self):
        self.assertEqual(_fuse([[1, 2, 3], [4, 2, 5]])[0], 2)

    def test_invalid_arguments(self):
        for kwargs in ({"query": " "}, {"top_k": 0}, {"method": "other"}, {"current_chapter": 20}):
            args = {"book_id": "dubrovsky", "query": "Маша", "current_chapter": 8, **kwargs}
            with self.assertRaises(ValueError):
                retrieve(**args)


class EvaluationTests(unittest.TestCase):
    def test_evidence_exists_and_fits_one_chunk(self):
        for cases in load_search_cases().values():
            for case in cases:
                ranks = evidence_ranks(case, make_chunks(load_book(case["book_id"])))
                self.assertNotIn(None, ranks, case["test_id"])


@unittest.skipUnless(find_spec("faiss"), "faiss не установлен")
class FaissTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for book_id in BOOKS:
            shutil.copy(ROOT / f"data/processed/{book_id}.json", self.folder)
        for patcher in (
            patch.dict(os.environ, {"BOOK_DATA_DIR": temp.name}),
            patch.object(vector_index, "_encode", fake_encode),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        vector_index._query_vector.cache_clear()
        self.addCleanup(vector_index._query_vector.cache_clear)
        for book_id in BOOKS:
            vector_index.build_index(book_id)

    def test_progress_filter_is_applied_before_ranking(self):
        for progress in range(1, 20):
            for method in ("vector", "hybrid"):
                sources = retrieve("dubrovsky", "Маша и Дубровский", progress, 5, method)
                self.assertEqual(len(sources), 5)
                self.assertEqual(len(allowed_sources("dubrovsky", progress, sources)), 5)

    def test_changed_text_makes_index_stale(self):
        path = self.folder / "dubrovsky.json"
        book = json.loads(path.read_text(encoding="utf-8"))
        book["chapters"][0]["text"] += " Новое предложение."
        path.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(vector_index.VectorSearchUnavailable, "устарел"):
            retrieve("dubrovsky", "Маша", 8, method="vector")

    def test_hybrid_works_without_fallback(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertTrue(retrieve("alye_parusa", "Алые паруса", 7))


if __name__ == "__main__":
    unittest.main()
