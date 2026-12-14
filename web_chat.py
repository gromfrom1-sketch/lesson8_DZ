"""
Веб-чат ДЗ8: обидва види пам'яті агента в одному інтерфейсі.

- Короткострокова пам'ять — ковзне вікно (крок 3): у модель іде лише
  останні N повідомлень історії, N непарне.
- Довгострокова пам'ять — факти + embedding (крок 5): на кожне питання
  шукаємо топ-K найближчих фактів і підставляємо їх у system instruction.

Під кожною відповіддю видно, що саме потрапило в контекст: скільки
повідомлень з вікна і які факти (з косинусною схожістю).

Запуск:
    .venv\\Scripts\\streamlit run web_chat.py
"""

import uuid

import numpy as np
import streamlit as st
from google.genai import types

from config import MODEL, client, embed
from step5_memory import FACTS

st.set_page_config(page_title="Пам'ять агента — веб-чат", page_icon=":material/forum:")


# ---------- стан ----------
st.session_state.setdefault("messages", [])        # [{id, role, content, ctx?}]
st.session_state.setdefault("facts", list(FACTS))  # довгострокова пам'ять


@st.cache_data(show_spinner="Рахую embedding фактів…")
def fact_vectors(facts: tuple[str, ...]) -> np.ndarray:
    """Embedding фактів рахуємо один раз на кожен набір фактів."""
    return embed(list(facts), "RETRIEVAL_DOCUMENT")


def recall(question: str, k: int, threshold: float) -> list[tuple[float, str]]:
    facts = tuple(st.session_state.facts)
    if not facts or k == 0:
        return []
    q = embed([question], "RETRIEVAL_QUERY")[0]
    scores = fact_vectors(facts) @ q
    top = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), facts[i]) for i in top if scores[i] >= threshold]


def system_prompt(found: list[tuple[float, str]]) -> str:
    base = ("Ти — привітний консультант видавництва. Відповідай українською, "
            "коротко (1–3 речення).")
    if not found:
        return base
    memory = "\n".join(f"- {f}" for _, f in found)
    return (f"{base}\nОсь що ти пам'ятаєш про клієнта (використовуй, лише якщо доречно; "
            f"якщо потрібного факту немає — чесно скажи, що не знаєш):\n{memory}")


def stream_answer(visible: list[types.Content], system: str):
    for chunk in client.models.generate_content_stream(
            model=MODEL, contents=visible,
            config=types.GenerateContentConfig(system_instruction=system)):
        if chunk.text:
            yield chunk.text


def show_context(ctx: dict) -> None:
    """Розкривний блок: що саме модель бачила на цій репліці."""
    label = f"Контекст: {ctx['visible']} з {ctx['total']} повідомлень · фактів {len(ctx['facts'])}"
    with st.expander(label, icon=":material/memory:", type="compact"):
        if ctx["facts"]:
            for score, fact in ctx["facts"]:
                st.markdown(f"`{score:.3f}` {fact}")
        else:
            st.caption("Жоден факт не пройшов поріг — пам'ять не підставлено.")


# ---------- бічна панель ----------
with st.sidebar:
    st.button("Новий діалог", icon=":material/edit_square:", width="stretch",
              on_click=lambda: st.session_state.update(messages=[]))

    st.subheader("Короткострокова пам'ять")
    window = st.slider("Вікно (останні N повідомлень)", 1, 21, 7, step=2,
                       help="Непарне, щоб вікно починалося з репліки user.")

    st.subheader("Довгострокова пам'ять")
    top_k = st.slider("Скільки фактів підставляти (top-K)", 0, 5, 2)
    threshold = st.slider("Мінімальна схожість", 0.0, 1.0, 0.0, 0.05,
                          help="0 — як у кроці 5: факти підставляються завжди, "
                               "навіть нерелевантні (пасткове питання).")

    with st.expander(f"Факти ({len(st.session_state.facts)})", icon=":material/psychology:"):
        for i, fact in enumerate(st.session_state.facts):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(fact, width="stretch")
                st.button("", icon=":material/delete:", key=f"del_{i}_{fact}",
                          help="Видалити факт", type="tertiary",
                          on_click=lambda i=i: st.session_state.facts.pop(i))
        with st.form("add_fact", clear_on_submit=True, border=False):
            new_fact = st.text_input("Новий факт", placeholder="Напр.: Богдан любить детективи.")
            if st.form_submit_button("Запам'ятати", icon=":material/add:") and new_fact.strip():
                st.session_state.facts.append(new_fact.strip())
                st.rerun()

    st.caption(f"Модель: {MODEL}")


# ---------- чат ----------
st.title("Пам'ять агента")
st.caption("Ковзне вікно + пошук фактів через embedding. Персонаж — Богдан, читач видавництва.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if ctx := m.get("ctx"):
            show_context(ctx)
        st.markdown(m["content"])

if prompt := st.chat_input("Напишіть повідомлення…", submit_mode="disable"):
    messages = st.session_state.messages
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            found = recall(prompt, top_k, threshold)
            history = [types.Content(role="user" if m["role"] == "user" else "model",
                                     parts=[types.Part(text=m["content"])])
                       for m in messages]
            visible = history[-window:]
            ctx = {"visible": len(visible), "total": len(history), "facts": found}
            show_context(ctx)
            answer = st.write_stream(stream_answer(visible, system_prompt(found)),
                                     cursor=":primary[▍]")
        except Exception as e:  # ключ/ліміт/мережа — показуємо, а не падаємо
            ctx, answer = None, f"⚠ Помилка Gemini: {e}"
            st.error(answer)
    messages.append({"id": uuid.uuid4().hex, "role": "assistant",
                     "content": answer if isinstance(answer, str) else "".join(answer),
                     "ctx": ctx})
