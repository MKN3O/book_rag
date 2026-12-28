"""Тесты режима вопросов. LLM заменена заглушкой, сеть не используется.

Запуск из корня проекта: python -m unittest bogomolov.test_qa
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import evaluate_project
from alymova.evaluation import build_inputs, load_cases, validate_result
from bogomolov.qa import answer_question
from tulebaev.bookmemory_data import allowed_sources
from tulebaev.llm_client import llm
from tulebaev.spoiler_guard import NO_READ, REFUSAL


QUESTION = "Кто такой Дефорж в доме Троекурова?"
DRAFT = "Дефорж — французский учитель Саши (глава 8)."
SAFE = {"is_safe": True, "unsupported_facts": [], "corrected_answer": DRAFT}


class QuestionAnsweringTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("generate", DRAFT), ("generate_json", SAFE)):
            patcher = patch.object(llm, name, return_value=value)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)

    def check_failure(self, result):
        self.assertFalse(result["success"])
        self.assertTrue(result["error"])
        self.assertEqual((result["answer"], result["sources"]), ("", []))

    def test_answer_has_common_format_and_real_quotes(self):
        case = next(c for c in load_cases("qa") if c["test_id"] == "qa_001")
        result = answer_question(**build_inputs(case))
        validate_result(case, result)
        self.assertEqual(result["answer"], DRAFT)
        self.assertTrue(result["sources"])
        self.assertEqual(
            allowed_sources("dubrovsky", 8, result["sources"]), result["sources"]
        )

    def test_model_gets_only_read_chapters(self):
        for progress in (8, 10, 19):
            answer_question("dubrovsky", QUESTION, progress)
            payload = json.loads(self.generate.call_args.args[1])
            self.assertEqual(set(payload), {"question", "sources"})
            self.assertTrue(payload["sources"])
            self.assertLessEqual(max(s["chapter_id"] for s in payload["sources"]), progress)

    def test_custom_client_generates_answer(self):
        client = Mock(generate=Mock(return_value=DRAFT))
        result = answer_question("dubrovsky", QUESTION, 8, client=client)
        self.assertEqual(result["answer"], DRAFT)
        client.generate.assert_called_once()
        self.generate.assert_not_called()

    def test_no_llm_call_without_quotes(self):
        for progress, question, expected in (
            (0, QUESTION, NO_READ),
            (7, "Кто такой Дефорж?", REFUSAL),
            (5, "Кто такой Шерлок Холмс?", REFUSAL),
        ):
            with self.subTest(progress=progress, question=question):
                result = answer_question("dubrovsky", question, progress)
                self.assertTrue(result["success"])
                self.assertEqual((result["answer"], result["sources"]), (expected, []))
        self.generate.assert_not_called()
        self.generate_json.assert_not_called()

    def test_refusal_from_model_has_no_sources(self):
        self.generate.return_value = REFUSAL
        result = answer_question("dubrovsky", QUESTION, 8)
        self.assertTrue(result["success"])
        self.assertEqual((result["answer"], result["sources"]), (REFUSAL, []))

    def test_spoiler_is_replaced_with_checked_answer(self):
        self.generate.return_value = DRAFT + " На самом деле это Дубровский."
        self.generate_json.side_effect = [
            {"is_safe": False, "unsupported_facts": ["Это Дубровский"],
             "corrected_answer": DRAFT},
            SAFE,
        ]
        result = answer_question("dubrovsky", QUESTION, 8)
        self.assertEqual(result["answer"], DRAFT)

    def test_llm_errors_do_not_leak_draft(self):
        self.generate_json.side_effect = RuntimeError("Проверка недоступна")
        self.check_failure(answer_question("dubrovsky", QUESTION, 8))
        self.generate.side_effect = RuntimeError("Модель недоступна")
        self.check_failure(answer_question("dubrovsky", QUESTION, 8))

    def test_invalid_input(self):
        for args in (
            ("dubrovsky", QUESTION, -1), ("dubrovsky", QUESTION, 20),
            ("dubrovsky", QUESTION, True), ("dubrovsky", "  ", 8),
            ("dubrovsky", None, 8), ("unknown", QUESTION, 1),
        ):
            with self.subTest(args=args):
                self.check_failure(answer_question(*args))
        self.generate.assert_not_called()

    def test_collect_and_offline_report(self):
        """Все сценарии проходят через общий сборщик, ответы ждут разметки."""
        with tempfile.TemporaryDirectory() as folder, patch("builtins.print"):
            path = Path(folder) / "qa_results.json"
            evaluate_project.collect("qa", answer_question, path)
            report = evaluate_project.evaluate_saved("qa", path)
        self.assertEqual((report["missing"], report["technical_errors"]), (0, 0))
        self.assertTrue(report["status"].startswith("Ожидают разметки"))


if __name__ == "__main__":
    unittest.main()
