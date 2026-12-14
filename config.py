"""
Спільні налаштування для всіх кроків ДЗ8: клієнт Gemini, назви моделей, embedding.

Ключ береться тільки з .env (GEMINI_API_KEY). Якщо ключа немає або він
недійсний — друкуємо зрозуміле повідомлення замість traceback.
"""

import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv(Path(__file__).with_name(".env"))

# gemini-flash-latest недоступна для цього ключа (перевірено через client.models.list()),
# тому беремо актуальну flash-lite модель.
MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768


def _fail(msg: str) -> None:
    print(f"\n[ПОМИЛКА] {msg}", file=sys.stderr)
    sys.exit(1)


try:
    # безкоштовний тариф часто відповідає 429/503 — SDK сам повторює запит із паузою
    client = genai.Client(http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(
        attempts=6, initial_delay=5, max_delay=60, http_status_codes=[429, 500, 503])))
except ValueError:
    _fail("Не знайдено GEMINI_API_KEY. Скопіюйте .env.example у .env і впишіть ключ "
          "з https://aistudio.google.com → Get API key.")


def run(main) -> None:
    """Запускає main() і перетворює помилки API на зрозумілий текст."""
    try:
        main()
    except errors.ClientError as e:
        text = str(e)
        if "API_KEY_INVALID" in text or "API key not valid" in text or e.code in (401, 403):
            _fail("Ключ GEMINI_API_KEY недійсний. Перевірте його в .env (AI Studio → Get API key).")
        if e.code == 429:
            _fail("Перевищено ліміт запитів безкоштовного тарифу. Зачекайте хвилину й запустіть ще раз.")
        _fail(f"Gemini API повернув помилку {e.code}: {e.message}")
    except errors.ServerError as e:
        _fail(f"Сервер Gemini тимчасово недоступний ({e.code}). Спробуйте пізніше.")


def embed(texts: list[str], task_type: str) -> np.ndarray:
    """Повертає нормалізовані embedding-вектори (рядок = текст) розмірності EMBED_DIM."""
    resp = client.models.embed_content(
        model=EMBED_MODEL, contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM))
    vecs = np.array([e.values for e in resp.embeddings], dtype=float)
    # при розмірності < 3072 вектори не нормалізовані — нормалізуємо самі,
    # тоді косинус = звичайний скалярний добуток
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
