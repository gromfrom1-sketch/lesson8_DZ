"""
Крок 2. Модель сама по собі stateless.

Варіант А: два незалежні виклики generate_content — другий нічого не знає про перший.
Варіант Б: client.chats.create + send_message — SDK сам пересилає всю історію.

Запуск:  python step2_stateless.py
"""

from config import MODEL, client, run

FACT = "Привіт! Мене звати Богдан, я постійний читач видавництва."
QUESTION = "Як мене звати?"


def main() -> None:
    print("=== Варіант А: два незалежні виклики generate_content ===")
    r1 = client.models.generate_content(model=MODEL, contents=FACT)
    print(f"user : {FACT}\nmodel: {r1.text.strip()}\n")
    r2 = client.models.generate_content(model=MODEL, contents=QUESTION)
    print(f"user : {QUESTION}\nmodel: {r2.text.strip()}\n")

    print("=== Варіант Б: chats.create + send_message ===")
    chat = client.chats.create(model=MODEL)
    r1 = chat.send_message(FACT)
    print(f"user : {FACT}\nmodel: {r1.text.strip()}\n")
    r2 = chat.send_message(QUESTION)
    print(f"user : {QUESTION}\nmodel: {r2.text.strip()}\n")

    history = chat.get_history()
    print(f"Довжина історії чату (кількість повідомлень): {len(history)} "
          f"({sum(m.role == 'user' for m in history)} user + "
          f"{sum(m.role == 'model' for m in history)} model)")


if __name__ == "__main__":
    run(main)
