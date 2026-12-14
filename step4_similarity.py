"""
Крок 4. Косинусна подібність embedding-векторів.

8 речень на тему читача видавництва. S2 і S3 — однаковий зміст українською
й англійською: перевіряємо, чи модель мультимовна.

Запуск:  python step4_similarity.py
"""

from itertools import combinations

import numpy as np

from config import EMBED_DIM, EMBED_MODEL, embed, run

SENTENCES = [
    "Богдан любить наукову фантастику.",                       # S1
    "Мені подобаються книжки про космос і далеке майбутнє.",   # S2
    "I enjoy books about space and the distant future.",       # S3 = S2 англійською
    "Книжку можна забрати у відділенні пошти.",                # S4
    "Замовлення прийде на найближчу пошту в Харкові.",         # S5
    "Малеча обожнює казки про тварин.",                        # S6
    "Ця книжка коштує 450 гривень.",                           # S7
    "Футбольний матч закінчився внічию.",                      # S8
]


def main() -> None:
    vecs = embed(SENTENCES, "SEMANTIC_SIMILARITY")
    sim = vecs @ vecs.T
    n = len(SENTENCES)
    print(f"Модель: {EMBED_MODEL}, розмірність: {EMBED_DIM}\n")
    for i, s in enumerate(SENTENCES, 1):
        print(f"S{i}: {s}")

    print("\nМатриця косинусної подібності:")
    print("      " + "".join(f"  S{j + 1}  " for j in range(n)))
    for i in range(n):
        print(f"S{i + 1}  " + "".join(f" {sim[i, j]:.3f}" for j in range(n)))

    pairs = sorted(((sim[i, j], i, j) for i, j in combinations(range(n), 2)), reverse=True)
    print("\nТоп-3 найсхожіші пари:")
    for score, i, j in pairs[:3]:
        print(f"  {score:.3f}  S{i + 1} ↔ S{j + 1}:  «{SENTENCES[i]}» ↔ «{SENTENCES[j]}»")
    score, i, j = pairs[-1]
    print("\nНайменш схожа пара:")
    print(f"  {score:.3f}  S{i + 1} ↔ S{j + 1}:  «{SENTENCES[i]}» ↔ «{SENTENCES[j]}»")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    run(main)
