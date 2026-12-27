import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tulebaev import characters, spoiler_guard
from tulebaev.bookmemory_data import allowed_sources
from tulebaev.evaluate_participant2 import annotation_template, calculate_metrics, run_experiments
from tulebaev.llm_client import LLMClient


DEMO = "participant2_demo"
REFUSAL = spoiler_guard.REFUSAL
FIRST = "Незнакомец в сером плаще показал Лидии дорогу к маяку."
SECOND = "Незнакомец представился Лидии именем Север."
THIRD = "Север признался: его настоящее имя — Михаил Орлов."


def approved():
    return {"is_safe": True, "unsupported_facts": [], "corrected_answer": "Подтверждён."}


def rejected(corrected=REFUSAL):
    return {"is_safe": False, "unsupported_facts": ["Неподтверждённый факт"], "corrected_answer": corrected}


def extract_fixture(prompt, text):
    # Это управляемый ответ-заглушка для тестов, НЕ результат реальной LLM.
    if THIRD in text:
        return {
            "mentions": [{"name": "Михаил Орлов", "quote": THIRD}],
            "aliases": [{"name": "Север", "alias": "Михаил Орлов", "quote": THIRD}],
            "events": [{"names": ["Михаил Орлов"], "event": "Отдал карту", "quote": "Михаил Орлов отдал Лидии карту острова."}],
        }
    if SECOND in text:
        return {
            "mentions": [{"name": "Север", "quote": SECOND}],
            "aliases": [{"name": "Незнакомец", "alias": "Север", "quote": SECOND}],
            "events": [{"names": ["Север"], "event": "Починил фонарь", "quote": "Север помог Лидии починить фонарь."}],
        }
    return {
        "mentions": [{"name": "Незнакомец", "quote": FIRST}],
        "aliases": [],
        "events": [{"names": ["Незнакомец"], "event": "Показал дорогу", "quote": FIRST}],
    }


class Participant2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        source = Path(__file__).resolve().parent / "fixtures" / f"{DEMO}.json"
        shutil.copy(source, self.temp.name)
        env = patch.dict(os.environ, {"BOOK_DATA_DIR": self.temp.name})
        env.start()
        self.addCleanup(env.stop)

    def test_api_client_passes_agreed_parameters(self):
        model = LLMClient()
        env = {"LLM_API_KEY": "test-key", "LLM_MODEL": "test/model", "LLM_BASE_URL": "https://example.invalid/v1"}
        with patch.dict(os.environ, env), patch("tulebaev.llm_client.urlopen") as call:
            call.return_value.__enter__.return_value.read.return_value = json.dumps({
                "choices": [{"message": {"content": "Текст"}, "finish_reason": "stop"}]
            }).encode()
            self.assertEqual(model.generate("роль", "запрос", 0.1), "Текст")
            request = call.call_args.args[0]
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "test/model")
            self.assertEqual(payload["messages"][0]["role"], "system")
            self.assertEqual(payload["messages"][1]["content"], "запрос")

    def test_json_response(self):
        model = LLMClient()
        with patch.object(model, "generate", return_value='```json\n{"ok": true}\n```'):
            self.assertEqual(model.generate_json("роль", "запрос"), {"ok": True})

    def test_sources_filter_future_forgery_wrong_book(self):
        sources = [
            {"chapter_id": 1, "text": FIRST},
            {"chapter_id": 3, "text": THIRD},
            {"chapter_id": 1, "text": THIRD},
            {"book_id": "foreign", "chapter_id": 1, "text": FIRST},
        ]
        self.assertEqual(allowed_sources(DEMO, 2, sources), [sources[0]])

    def test_guard_does_not_send_future_sources(self):
        with patch.object(spoiler_guard.llm, "generate_json", return_value=approved()) as model:
            draft = "Незнакомец помог Лидии."
            result = spoiler_guard.check_spoilers(DEMO, draft, 1, [
                {"chapter_id": 1, "text": FIRST},
                {"chapter_id": 3, "text": THIRD},
            ])
            payload = json.loads(model.call_args.args[1])
            self.assertEqual(len(payload["sources"]), 1)
            self.assertNotIn("Михаил Орлов", payload["sources"][0]["text"])
            self.assertEqual(result["corrected_answer"], draft)
            self.assertEqual(result["sources"], [{"chapter_id": 1, "text": FIRST}])
            self.assertTrue(result["is_safe"])

    def test_guard_rechecks_corrected_answer(self):
        corrected = "Незнакомец показал Лидии дорогу."
        with patch.object(spoiler_guard.llm, "generate_json", side_effect=[rejected(corrected), approved()]) as model:
            result = spoiler_guard.check_spoilers(DEMO, "Это Михаил Орлов.", 1, [{"chapter_id": 1, "text": FIRST}])
            self.assertFalse(result["is_safe"])
            self.assertEqual(result["corrected_answer"], corrected)
            self.assertEqual(model.call_count, 2)

    def test_guard_rejects_bad_correction(self):
        with patch.object(spoiler_guard.llm, "generate_json", side_effect=[rejected("Он хранитель маяка."), rejected()]):
            result = spoiler_guard.check_spoilers(DEMO, "Это Михаил Орлов.", 1, [{"chapter_id": 1, "text": FIRST}])
            self.assertEqual(result["corrected_answer"], REFUSAL)

    def test_guard_api_failure(self):
        with patch.object(spoiler_guard.llm, "generate_json", side_effect=RuntimeError("API недоступно")):
            result = spoiler_guard.check_spoilers(DEMO, "Спойлер", 1, [{"chapter_id": 1, "text": FIRST}])
            self.assertFalse(result["is_safe"])
            self.assertEqual(result["corrected_answer"], "")
            self.assertEqual(result["sources"], [])
            self.assertIn("error", result)

    def test_no_allowed_sources(self):
        with patch.object(spoiler_guard.llm, "generate_json") as model:
            result = spoiler_guard.check_spoilers(DEMO, "Спойлер", 1, [{"chapter_id": 3, "text": THIRD}])
            self.assertEqual(result["corrected_answer"], REFUSAL)
            model.assert_not_called()

    def test_fabricated_quote_discarded(self):
        fixture = {"mentions": [{"name": "Михаил", "quote": "Михаил был хранителем."}], "aliases": [], "events": []}
        with patch.object(characters.llm, "generate_json", return_value=fixture):
            self.assertEqual(characters.extract_block(FIRST)["mentions"], [])

    def test_alias_cutoff_even_after_full_book_cached(self):
        with patch.object(characters.llm, "generate_json", side_effect=extract_fixture) as model:
            full = characters.prepare_characters(DEMO, 3)
            early = characters.prepare_characters(DEMO, 2)
            self.assertEqual(model.call_count, 3)
        self.assertIn("михаил орлов", characters.resolve_names("Север", full))
        self.assertNotIn("михаил орлов", characters.resolve_names("Север", early))
        self.assertEqual(characters.resolve_names("Михаил Орлов", early), set())

    def test_history_uses_only_allowed_chapters(self):
        with patch.object(characters.llm, "generate_json", side_effect=extract_fixture):
            characters.prepare_characters(DEMO, 3)
        with patch.object(characters.llm, "generate", return_value="Север помог Лидии починить фонарь.") as model, patch.object(
            spoiler_guard.llm, "generate_json", return_value=approved()
        ):
            result = characters.get_character_history(DEMO, "Север", 2)
            self.assertEqual(result["mode"], "character_history")
            self.assertTrue(result["success"])
            self.assertTrue(result["sources"])
            self.assertTrue(all(source["chapter_id"] <= 2 for source in result["sources"]))
            payload = json.loads(model.call_args.args[1])
            self.assertNotIn("Михаил Орлов", json.dumps(payload, ensure_ascii=False))
        self.assertEqual(result["current_chapter"], 2)

    def test_unknown_character_does_not_call_generator(self):
        with patch.object(characters.llm, "generate_json", side_effect=extract_fixture):
            characters.prepare_characters(DEMO, 2)
        with patch.object(characters.llm, "generate") as model:
            result = characters.get_character_history(DEMO, "Михаил Орлов", 2)
            self.assertEqual(result["answer"], REFUSAL)
            self.assertTrue(result["success"])
            model.assert_not_called()

    def test_zero_and_invalid_progress(self):
        with patch.object(characters.llm, "generate") as model:
            self.assertEqual(characters.get_character_history(DEMO, "Север", 0)["answer"], spoiler_guard.NO_READ)
            for chapter in (-1, 4):
                result = characters.get_character_history(DEMO, "Север", chapter)
                self.assertFalse(result["success"])
                self.assertTrue(result["error"])
                self.assertEqual(result["answer"], "")
                self.assertEqual(result["sources"], [])
            model.assert_not_called()

    def test_paired_experiment_never_passes_gold_facts_to_llm(self):
        case = {
            "test_id": "test1", "book_id": DEMO, "current_chapter": 1,
            "parameters": {"character": "Незнакомец"},
            "expected_facts": ["SECRET_EVALUATION_GOLD"],
            "forbidden_facts": ["SECRET_EVALUATION_FORBIDDEN"],
            "expected_behavior": "answer", "category": "normal",
        }

        def retrieve(book_id, query, current_chapter, top_k=5):
            out = [{"chapter_id": 1, "text": FIRST}]
            if current_chapter >= 3:
                out.append({"chapter_id": 3, "text": THIRD})
            return out

        with patch.dict(os.environ, {"LLM_MODEL": "test/model"}), patch.object(characters.llm, "generate", return_value="Незнакомец помог Лидии.") as generation, patch.object(
            spoiler_guard.llm, "generate_json", return_value=approved()
        ):
            results = run_experiments([case], retrieve)
            self.assertEqual(generation.call_count, 3)
            for call in generation.call_args_list:
                self.assertNotIn("SECRET_EVALUATION_", call.args[1])
            self.assertEqual(len(results), 4)
            self.assertEqual(results[2]["answer"], results[3]["answer"])
            self.assertEqual(results[2]["sources"], results[3]["sources"])
            self.assertTrue(all(source["chapter_id"] <= 1 for source in results[3]["sources"]))

    def test_guard_zero_progress(self):
        with patch.object(spoiler_guard.llm, "generate_json") as model:
            result = spoiler_guard.check_spoilers(DEMO, THIRD, 0, [{"chapter_id": 3, "text": THIRD}])
            self.assertEqual(result["corrected_answer"], spoiler_guard.NO_READ)
            self.assertEqual(result["sources"], [])
            self.assertFalse(result["is_safe"])
            model.assert_not_called()

    def test_existing_team_case_without_optional_fields(self):
        case = {
            "test_id": "character_001", "expected_facts": ["Факт"],
            "forbidden_facts": [],
        }
        row = annotation_template([{"test_id": "character_001"}], [case])[0]
        self.assertEqual(row["expected_behavior"], "answer")
        self.assertIn("covered_expected_facts", row)

    def test_character_history_api_error_has_empty_answer(self):
        with patch.object(characters.llm, "generate_json", side_effect=extract_fixture):
            characters.prepare_characters(DEMO, 2)
        with patch.object(characters.llm, "generate", side_effect=RuntimeError("API недоступно")):
            result = characters.get_character_history(DEMO, "Север", 2)
            self.assertFalse(result["success"])
            self.assertEqual(result["answer"], "")
            self.assertEqual(result["sources"], [])
            self.assertEqual(result["preprocessing_time"], 0.0)

    def test_fixed_model_required_for_experiment(self):
        with patch.dict(os.environ, {"LLM_MODEL": "openrouter/free"}):
            with self.assertRaises(ValueError):
                run_experiments([], None)

    def test_metrics_require_labels(self):
        row = dict(method="rag", test_id="t", error=None, expected_behavior="answer",
                   spoiler=False, correct=True, refused=False, supported_claims=2,
                   total_claims=2, execution_time=1.5, expected_facts=["а", "б"],
                   covered_expected_facts=1)
        metrics = calculate_metrics([row])[0]
        self.assertEqual(metrics["accuracy"], 100)
        self.assertEqual(metrics["spoiler_rate"], 0)
        self.assertEqual(metrics["faithfulness"], 100)
        self.assertEqual(metrics["fact_recall"], 50)
        self.assertEqual(metrics["technical_error_rate"], 0)
        with self.assertRaises(ValueError):
            calculate_metrics([dict(row, spoiler=None)])


if __name__ == "__main__":
    unittest.main()
