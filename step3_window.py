"""
Крок 3. Короткострокова пам'ять як ковзне вікно.

Зберігаємо всю історію, але в модель відправляємо лише останні N повідомлень.
N має бути непарним: тоді вікно завжди починається з репліки user
(Gemini вимагає, щоб розмова починалась з user).

Запуск:
    python step3_window.py --window 7    # усе влазить — модель пам'ятає ім'я
    python step3_window.py --window 3    # перша репліка випала — модель забуває
"""

import argparse

from google.genai import types

from config import MODEL, client, run

SCENARIO = [
    "Привіт! Мене звати Богдан.",
    "Шукаю нову книжку на вихідні.",
    "Хочу щось до 400 гривень.",
    "Як мене звати?",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ковзне вікно короткострокової пам'яті")
    p.add_argument("--window", type=int, default=7,
                   help="скільки останніх повідомлень надсилати моделі (непарне число ≥ 1)")
    args = p.parse_args()
    if args.window < 1 or args.window % 2 == 0:
        p.error(f"--window має бути непарним числом ≥ 1 (отримано {args.window}), "
                "щоб вікно починалося з репліки user.")
    return args


def main() -> None:
    window = parse_args().window
    print(f"Розмір вікна (WINDOW): {window}\n")
    history: list[types.Content] = []
    for text in SCENARIO:
        history.append(types.Content(role="user", parts=[types.Part(text=text)]))
        visible = history[-window:]
        resp = client.models.generate_content(model=MODEL, contents=visible)
        answer = (resp.text or "").strip()
        history.append(types.Content(role="model", parts=[types.Part(text=answer)]))
        print(f"user : {text}")
        print(f"model: {answer}")
        print(f"       [у вікно потрапило {len(visible)} з {len(history) - 1} повідомлень історії]\n")


if __name__ == "__main__":
    run(main)
