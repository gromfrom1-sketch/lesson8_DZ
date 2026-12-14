"""
Крок 5. Довгострокова пам'ять: зберегти → знайти → підставити.

1. Зберегти: факти про Богдана → embedding (RETRIEVAL_DOCUMENT).
2. Знайти:   питання → embedding (RETRIEVAL_QUERY) → топ-2 факти за косинусом.
3. Підставити: знайдені факти йдуть у промпт, модель відповідає на їх основі.

Порогу мінімальної схожості навмисно НЕМАЄ: пасткове питання показує, що
recall() усе одно поверне 2 найближчі факти, навіть якщо вони не стосуються питання.

Запуск:  python step5_memory.py
"""

import numpy as np

from config import MODEL, client, embed, run

FACTS = [
    "Богдан найбільше любить наукову фантастику.",
    "Улюблений автор Богдана — Андрій Мельник; він уже прочитав «Орбіту 7».",
    "Богдан читає лише паперові книжки, електронні не любить.",
    "Богдан витрачає на книжки до 500 гривень на місяць.",
    "У Богдана є донька Соня, їй 6 років, вона любить казки про тварин.",
    "Богдан живе в Харкові й забирає замовлення у відділенні пошти.",
    "Богдан не читає поезію — каже, що не розуміє верлібрів.",
    "Богдан читає щовечора перед сном, приблизно 30 сторінок.",
]

QUESTIONS = [
    "Яку нову книжку порадити Богданові для себе?",
    "Що купити Богданові для доньки, щоб вкластися в його бюджет?",
    "Як і в якому вигляді доставити Богданові замовлення?",
]

TRAP = "Який у Богдана улюблений футбольний клуб?"

TOP_K = 2

# --- зберегти ---
FACT_VECS: np.ndarray | None = None


def remember() -> None:
    global FACT_VECS
    FACT_VECS = embed(FACTS, "RETRIEVAL_DOCUMENT")
    print(f"Збережено фактів у пам'яті: {len(FACTS)} (вектори {FACT_VECS.shape})\n")


# --- знайти ---
def recall(question: str, k: int = TOP_K) -> list[tuple[float, str]]:
    q = embed([question], "RETRIEVAL_QUERY")[0]
    scores = FACT_VECS @ q
    top = np.argsort(scores)[::-1][:k]          # без порогу — завжди рівно k фактів
    return [(float(scores[i]), FACTS[i]) for i in top]


# --- підставити ---
def answer(question: str, facts: list[tuple[float, str]]) -> str:
    memory = "\n".join(f"- {f}" for _, f in facts)
    prompt = (f"Ти — консультант видавництва. Ось що ти пам'ятаєш про клієнта:\n{memory}\n\n"
              f"Питання: {question}\nВідповідай коротко (1–2 речення), спираючись на ці факти.")
    return client.models.generate_content(model=MODEL, contents=prompt).text.strip()


def ask(question: str) -> None:
    found = recall(question)
    print(f"? {question}")
    for score, fact in found:
        print(f"    {score:.3f}  {fact}")
    print(f"  → {answer(question, found)}\n")


def main() -> None:
    remember()
    print("=== Звичайні питання ===\n")
    for q in QUESTIONS:
        ask(q)
    print("=== Пасткове питання (у пам'яті немає відповідного факту) ===\n")
    ask(TRAP)


if __name__ == "__main__":
    run(main)
