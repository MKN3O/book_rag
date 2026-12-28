import json
import time

from pathlib import Path
from hashlib import sha256


# Корневая директория проекта
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Директории с сохранёнными пересказами
SUMMARIES_DIR = PROJECT_ROOT / "data" / "summaries"

SUMMARIES_V2_DIR = (
    PROJECT_ROOT / "data" / "summaries_v2_nemotron"
)

# Параметры основной языковой модели
MODEL_V2 = "nvidia/nemotron-3.5-super-vl:free"
TEMPERATURE_V2 = 0.1



def get_paragraphs(chapter: dict) -> list[str]:
    """
    Разбивает текст главы на непустые абзацы.
    """

    paragraphs = [
        paragraph.strip()
        for paragraph in chapter["text"].splitlines()
        if paragraph.strip()
    ]

    return paragraphs


SYSTEM_PROMPT = """
Ты литературный помощник, который помогает читателю
вспомнить содержание прочитанной главы художественного
произведения.

Тебе будет передан текст одной главы, разделённый
на пронумерованные абзацы.

Твоя задача — выделить основные события главы
и составить краткий пересказ.

Правила:

1. Используй исключительно информацию из предоставленного
   текста.

2. Не используй собственные знания о произведении.

3. Не добавляй информацию из других глав.

4. Не раскрывай настоящие имена персонажей, если они
   не раскрыты в предоставленном тексте.

5. Не делай предположений о дальнейшем развитии сюжета.

6. Не придумывай события, мотивы и отношения персонажей.

7. Сохраняй различие между произошедшими событиями,
   слухами и предположениями персонажей.

8. Выдели от 3 до 5 наиболее важных событий главы.
   Если событий меньше, верни фактическое количество.

9. Сохраняй порядок повествования.

10. Каждое событие опиши одним законченным предложением
    на русском языке.

11. Для каждого события укажи номер абзаца, который
    подтверждает данную информацию.

Верни результат строго в формате JSON.

Пример структуры ответа:

{
    "events": [
        {
            "text": "Описание первого события.",
            "paragraph_id": 1
        },
        {
            "text": "Описание второго события.",
            "paragraph_id": 3
        }
    ]
}

Не добавляй пояснения, комментарии и Markdown-разметку.
"""


PROMPT_V2 = """
Ты — литературный помощник, который составляет краткое содержание
прочитанной главы художественного произведения.

На вход подаётся текст одной главы, разбитый на пронумерованные
абзацы.

Твоя задача — выделить от 3 до 5 наиболее важных сюжетных событий
и составить краткий пересказ главы на русском языке.

Правила выбора событий:

1. Прочитай главу полностью перед формированием ответа.

2. Выбирай события, которые существенно влияют на развитие сюжета,
   отношения персонажей или их дальнейшие действия.

3. Отдавай приоритет поступкам персонажей, принятым решениям,
   важным встречам, конфликтам, открытиям и их последствиям.

4. Избегай второстепенных описаний внешности, обстановки,
   природы и бытовых подробностей, если они не влияют на сюжет.

5. Учитывай события из разных частей главы, включая её окончание.

Правила описания событий:

6. Для каждого события указывай, кто совершил действие,
   что именно произошло и к какому результату это привело,
   если результат известен из текста.

7. Сохраняй существенные имена, обстоятельства, мотивы
   и причинно-следственные связи.

8. Различай намерение совершить действие, просьбу о действии
   и фактическое выполнение действия.

9. Если в главе описаны просьба и её выполнение,
   постарайся сохранить обе части события.

10. Не объединяй в одно событие несколько не связанных
    между собой эпизодов.

Правила достоверности:

11. Используй исключительно информацию из предоставленного текста.

12. Не используй собственные знания о произведении,
    последующих главах и судьбах персонажей.

13. Не представляй слухи, предположения и подозрения
    персонажей как установленные факты.

14. Не раскрывай личность персонажа, если она прямо
    не раскрыта в предоставленном тексте.

15. Не придумывай причины, последствия и действия персонажей.

Правила выбора источников:

16. Для каждого события укажи номер абзаца,
    наиболее полно подтверждающего это событие.

17. Выбирай абзац, в котором описано само действие
    или его результат, а не только упомянут персонаж.

18. Используй только существующие номера абзацев.

Перед формированием ответа проверь:

- Не пропущены ли наиболее значимые события главы?
- Подтверждается ли каждое утверждение исходным текстом?
- Сохранены ли результаты действий персонажей?
- Соответствуют ли номера абзацев описанным событиям?

Расположи события в порядке повествования.
Каждое событие сформулируй одним или двумя краткими предложениями.

Верни только корректный JSON следующего формата:

{
    "events": [
        {
            "text": "Описание события",
            "paragraph_id": 1
        }
    ]
}

Не добавляй пояснений, комментариев и Markdown-разметки.
"""

def request_summary(
    chapter: dict,
    llm
) -> str:
    """
    Формирует запрос к языковой модели для
    получения краткого содержания главы.
    """

    paragraphs = get_paragraphs(chapter)

    if not paragraphs:
        raise ValueError("В главе отсутствует текст.")

    # Нумеруем абзацы
    numbered_text = "\n\n".join(
        f"[{i}] {text}"
        for i, text in enumerate(paragraphs, start=1)
    )

    # Отправляем запрос языковой модели
    response = llm.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=numbered_text,
        temperature=0.1
    )

    return response


def parse_summary(
    chapter: dict,
    raw_answer: str,
    min_events: int = 1,
    max_events: int = 5
) -> dict:
    """
    Обрабатывает ответ языковой модели,
    проверяет его структуру и извлекает источники.
    """

    # Проверяем, что модель вернула непустой ответ
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise ValueError("Модель вернула пустой ответ.")

    raw = raw_answer.strip()

    # Удаляем Markdown-разметку при её наличии
    if raw.startswith("```") and raw.endswith("```"):
        raw = "\n".join(raw.splitlines()[1:-1])

    # Преобразуем JSON в словарь Python
    try:
        data = json.loads(raw)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Ошибка JSON в строке {error.lineno}."
        ) from error

    # Проверяем структуру ответа
    if not isinstance(data, dict):
        raise ValueError("Ожидался JSON-объект.")

    events = data.get("events")

    if not isinstance(events, list) or not min_events <= len(events) <= max_events:
        raise ValueError(
            f"Ожидалось от {min_events} до {max_events} событий."
        )

    # Получаем абзацы исходной главы
    paragraphs = get_paragraphs(chapter)

    key_events = []
    sources = []

    for i, event in enumerate(events, start=1):

        if not isinstance(event, dict):
            raise ValueError(
                f"Событие {i} должно быть словарём."
            )

        text = event.get("text")
        number = event.get("paragraph_id")

        # Проверяем описание события
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Нет текста у события {i}."
            )

        # Проверяем существование указанного абзаца
        if (
            type(number) is not int
            or not 1 <= number <= len(paragraphs)
        ):
            raise ValueError(
                f"Событие {i} ссылается на неверный абзац {number}."
            )

        # Сохраняем описание события
        key_events.append(text.strip())

        # Извлекаем оригинальный фрагмент произведения
        sources.append({
            "chapter_id": chapter["chapter_id"],
            "paragraph_id": number,
            "text": paragraphs[number - 1]
        })

    # Формируем итоговый результат
    return {
        "chapter_id": chapter["chapter_id"],
        "chapter_title": chapter["chapter_title"],
        "summary": " ".join(key_events),
        "key_events": key_events,
        "sources": sources
    }


def summary_path(
    book_id: str,
    chapter_id: int,
    *,
    version: str = "v1"
) -> Path:
    """
    Формирует путь к сохранённому пересказу
    главы для выбранной версии суммаризации.
    """

    if version == "v1":
        folder = SUMMARIES_DIR

    elif version == "v2":
        folder = SUMMARIES_V2_DIR

    else:
        raise ValueError(
            f"Неизвестная версия пересказа: {version}"
        )

    return (
        folder
        / book_id
        / f"chapter_{chapter_id:02d}.json"
    )


def input_hash(chapter: dict) -> str:
    """
    Вычисляет хеш исходного текста главы
    и системного промпта.
    """

    text = SYSTEM_PROMPT + "\n" + chapter["text"]

    return sha256(
        text.encode("utf-8")
    ).hexdigest()


def save_summary(
    book_id: str,
    chapter: dict,
    raw_summary: str,
    generation_time: float,
    attempts: int = 1
) -> dict:
    """
    Обрабатывает ответ модели и сохраняет
    краткое содержание главы в JSON-файл.
    """

    # Обрабатываем ответ языковой модели
    result = parse_summary(
        chapter=chapter,
        raw_answer=raw_summary
    )

    # Добавляем дополнительную информацию
    result.update({
        "book_id": book_id,
        "raw_summary": raw_summary,
        "generation_time": generation_time,
        "attempts": attempts,
        "input_hash": input_hash(chapter)
    })

    # Формируем путь к файлу
    path = summary_path(
        book_id,
        chapter["chapter_id"]
    )

    # Создаём необходимые директории
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Сначала записываем результат во временный файл
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # Заменяем основной файл после успешной записи
    temp.replace(path)

    return result


def summarize_chapter(
    book_id: str,
    chapter: dict,
    llm,
    *,
    force: bool = False
) -> dict:
    """
    Формирует краткое содержание главы
    или загружает ранее сохранённый результат.
    """

    path = summary_path(
        book_id,
        chapter["chapter_id"]
    )

    # Проверяем наличие сохранённого результата
    if path.exists() and not force:

        saved = json.loads(
            path.read_text(encoding="utf-8")
        )

        # Проверяем актуальность данных
        if saved.get("input_hash") == input_hash(chapter):

            print(
                f"{chapter['chapter_title']} — "
                "загружено из файла"
            )

            return saved

    # Проверяем исходный текст
    if not chapter["text"].strip():
        raise ValueError("В главе отсутствует текст.")

    # Измеряем время генерации
    start = time.perf_counter()

    # Предусматриваем две попытки
    for attempt in (1, 2):

        try:

            print(
                f"{chapter['chapter_title']} — "
                f"генерация, попытка {attempt}"
            )

            raw = request_summary(
                chapter=chapter,
                llm=llm
            )

            duration = time.perf_counter() - start

            return save_summary(
                book_id=book_id,
                chapter=chapter,
                raw_summary=raw,
                generation_time=duration,
                attempts=attempt
            )

        except ValueError as error:

            if attempt == 2:
                raise

            print(f"Ошибка ответа: {error}")
            print("Повторяем запрос...")


def numbered_text_v2(chapter: dict) -> str:
    """
    Подготавливает текст главы с пронумерованными
    абзацами для передачи языковой модели.
    """

    paragraphs = get_paragraphs(chapter)

    numbered_text = "\n\n".join(
        f"[{i}] {paragraph}"
        for i, paragraph in enumerate(paragraphs, start=1)
    )

    return numbered_text


def summary_v2(
    book_id: str,
    chapter: dict,
    client=None
) -> dict | None:
    """
    Загружает сохранённый пересказ главы версии V2.

    При отсутствии пересказа выполняет генерацию,
    если передан клиент языковой модели.
    """

    number = chapter["chapter_id"]

    # Подготавливаем текст главы
    text = numbered_text_v2(chapter)

    # Определяем путь к файлу
    path = summary_path(
        book_id,
        number,
        version="v2"
    )

    # Формируем контрольную сумму входных данных
    settings = [
        book_id,
        number,
        MODEL_V2,
        TEMPERATURE_V2,
        PROMPT_V2,
        text
    ]

    signature = sha256(
        json.dumps(settings).encode()
    ).hexdigest()

    # Проверяем наличие сохранённого пересказа
    if path.exists():

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        # Проверяем актуальность кеша
        if data.get("input_hash") != signature:
            raise ValueError(
                f"{path.name} — изменились входные данные V2."
            )

        return data

    # Если генерация отключена
    if client is None:
        return None

    # Отправляем запрос к языковой модели
    start = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL_V2,
        max_tokens=2048,
        temperature=TEMPERATURE_V2,
        extra_body={
            "reasoning": {"enabled": False}
        },
        messages=[
            {
                "role": "system",
                "content": PROMPT_V2
            },
            {
                "role": "user",
                "content": text
            }
        ]
    )

    seconds = time.perf_counter() - start

    # Получаем ответ модели
    raw = response.choices[0].message.content

    if not raw:
        raise ValueError(
            f"Глава {number} — пустой ответ."
        )

    # Разбираем и проверяем ответ
    data = parse_summary(
        chapter=chapter,
        raw_answer=raw,
        min_events=3,
        max_events=8
    )

    # Добавляем информацию о генерации
    data.update(
        book_id=book_id,
        input_hash=signature,
        raw_summary=raw,
        model=response.model,
        generation_time=seconds
    )

    # Сохраняем результат
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )

    return data