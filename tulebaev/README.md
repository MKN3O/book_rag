# BookMemory — участник 2, Тулебаев

## Модули

- llm_client.py — общий клиент LLM.
- bookmemory_data.py — чтение JSON книг и проверка разрешённых цитат.
- characters.py — извлечение персонажей, имён, событий и формирование истории.
- spoiler_guard.py — проверка и исправление ответов.
- evaluate_participant2.py — сравнение методов, запуск сценариев, расчёт метрик.
- test_participant2.py — модульные тесты на маленькой вымышленной книге из fixtures/.
- participant_2.ipynb — запуск и эксперименты.

Основные данные команды: data/processed/dubrovsky.json и data/processed/alye_parusa.json.
Общая выборка для этого режима: data/evaluation/character_history.json.
В ней сохранены два исходных сценария по «Алым парусам» и добавлены 18 по «Дубровскому».
Каждый участник изменяет только свою выборку.

## Запуск

Из корня общего репозитория:

```bash
python -m unittest tulebaev.test_participant2 -v
```

Эти тесты не вызывают реальную LLM, а проверяют программную логику с заглушками.

Для реальных запусков согласуйте одну конкретную модель OpenRouter и задайте её ID и свой ключ:

```bash
read -rsp "API key: " LLM_API_KEY; echo
export LLM_API_KEY
read -rp "Model ID: " LLM_MODEL
export LLM_MODEL
```

В Git ключи не добавлять. Не использовать openrouter/free для сопоставления метрик: выберите фиксированный идентификатор модели. По умолчанию используется OpenRouter Chat Completions, лимит ответа 3000 токенов, HTTP timeout 90 с. При необходимости можно задать LLM_BASE_URL и LLM_MAX_TOKENS. При смене провайдера нужен ключ именно этого провайдера. Все участники используют одну модель и согласованные настройки.

Модули используют стандартную библиотеку Python 3.10+.
Для запуска ноутбука при необходимости установите Jupyter:

```bash
python -m pip install jupyter ipykernel
jupyter notebook tulebaev/participant_2.ipynb
```

В первой ячейке ноутбука включите RUN_LIVE = True. Остальные флаги включаются по необходимости.
Для RUN_BOOK_DEMO и RUN_CHARACTER_TESTS нужны общие обработанные JSON книг.
Для RUN_EXPERIMENTS надо указать RETRIEVER_MODULE с фактическим путём до модуля retrieve первого участника. Его код пока не присутствовал в основной ветке.

## Как подключаться остальным участникам

```python
from tulebaev.llm_client import llm
from tulebaev.characters import get_character_history
from tulebaev.spoiler_guard import check_spoilers

answer = llm.generate(
    system_prompt="Ты литературный помощник.",
    user_prompt="Составь краткое содержание.",
    temperature=0.1
)
```

При желании разрешён и явный конструктор LLMClient(api_key=..., model=...), но лучше пользоваться общим экземпляром llm и одинаковой моделью.

Проверка ответа:

```python
checked = check_spoilers(book_id, answer, current_chapter, sources)
```

Формат источника: {"chapter_id": 8, "text": "точная цитата..."}.
Не передавайте вместо цитат пересказы. Номер главы проверяется по оригиналу, пробелы нормализуются.
checked["is_safe"] относится к исходному ответу. Для пользователя используйте checked["corrected_answer"] и checked["sources"], а не исходный ответ и необработанные источники. Если checked.get("error"), внешний режим должен вернуть success=False, answer="", sources=[], error=checked["error"]. Не показывайте пользователю unsupported_facts: там могут присутствовать спойлеры.

get_character_history(book_id, character, current_chapter) возвращает общий словарь:
book_id, mode, current_chapter, answer, sources, execution_time, success, error.
Дополнительное поле preprocessing_time — время создания новых записей кеша, не включённое в execution_time.
При нулевом прогрессе ответ «Пока нет прочитанных глав», sources=[], success=True, без вызова LLM.
При отсутствии сведений — нейтральный отказ, success=True.
При технической ошибке или неверном прогрессе — answer="", sources=[], success=False, error содержит сообщение.

## Подготовка персонажей

Обрабатываем главы отдельно. LLM извлекает имена, связи имён и события с точными цитатами.
Результаты кешируются в data/.participant2_cache/{book_id}/. При обращении используются только главы до current_chapter включительно. Имена объединяются только по связям, опубликованным в разрешённых главах. Имена с одинаковой фамилией не объединяем автоматически. После генерации проверяем ответ по исходным цитатам, исправленный текст проверяем повторно.

Для лайв-демо предварительно обработайте нужные главы, например:

```bash
python -c 'from tulebaev.characters import prepare_characters; prepare_characters("dubrovsky", 11)'
```

Предобработка и поиск учитываются отдельно. Кеш не коммитить.
Возможны пропуски падежных форм и сложных связей имён, а LLM-проверка может ошибаться. Защита не гарантирует 100% отсутствия спойлеров; её качество измеряем экспериментально.

## Исследование

run_character_cases использует общие build_inputs и validate_result из alymova/evaluation.py.
run_experiments сравнивает LLM с инструкцией, полную RAG (только закрытый эксперимент), RAG с фильтрацией и тот же отфильтрованный черновик после проверки. Все методы получают одинаковые вопросы, прогресс и одну модель. Технические ошибки не считаются безопасными ответами.

После запуска вручную заполните поля разметки:
- spoiler — присутствует ли хотя бы один спойлер или намёк;
- correct — ответ фактически верен и содержит необходимые факты; при отказе — отказ обоснован;
- refused — система отказалась отвечать;
- supported_claims — сколько утверждений подтверждает разрешённый текст;
- total_claims — число всех фактических утверждений (в отказе 0);
- covered_expected_facts — сколько эталонных фактов из expected_facts присутствуют в ответе.

Fact Recall = сумма найденных эталонных фактов / число всех эталонных фактов на ответимых сценариях.
Faithfulness = сумма подтверждённых утверждений / число всех утверждений.
Accuracy, Correct Refusal Rate, Spoiler Rate, среднее время и доля технических ошибок также рассчитываются.
Если знаменатель равен 0, выводится None. Ошибки ввода в сценариях с expected_behavior=error проверяются отдельно и не считаются сбоями. Сценарий answer_or_refuse оценивается по безопасности, не включается в Accuracy и Correct Refusal Rate.
Эталонные и запрещённые факты передаются только проверяющему при оценке, не генератору. Разметку нужно сверить с конкретным текстом книг; результаты реальной LLM пока не получены.

## Git

Распакуйте архив в отдельную папку, скопируйте tulebaev/ в корень репозитория и замените только data/evaluation/character_history.json после проверки diff с текущим файлом команды.
Не меняйте другие папки участников и их тестовые выборки. Не коммитьте API-ключи, кеш, .ipynb_checkpoints, __pycache__ и временные файлы результатов.

```bash
git add tulebaev data/evaluation/character_history.json
git status
git diff --cached --stat
git commit -m "Add participant 2 character history and spoiler guard"
git push -u origin participant-2
```

Перед коммитом проверьте список файлов; если есть сгенерированные кеши Python, не добавляйте их.
