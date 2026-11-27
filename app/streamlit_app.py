"""UI: вставил требование → дефекты, вопросы → ответил → исправленная версия, diff, AC в Gherkin.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from req_validator.agents.critic import group_by_topic  # noqa: E402
from req_validator.agents.pipeline import Pipeline  # noqa: E402
from req_validator.agents.rewriter import diff_html  # noqa: E402
from req_validator.export import analysis_md, savings, to_html  # noqa: E402
from req_validator.schemas import TYPE_RU  # noqa: E402

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Валидатор требований BCC", page_icon="✅", layout="wide")
st.title("Валидатор требований")
st.caption("Дефекты по 8 типам · уточняющие вопросы с вариантами ответа · исправление · скоринг ISO 29148 · Gherkin")

EXAMPLES = {
    "—": "",
    "Блокировка карты": "Система должна быстро блокировать карту по запросу клиента в мобильном приложении.",
    "Перевод по телефону": "Перевод по номеру телефона доступен для клиентов всех банков Казахстана. Пользователь подтверждает перевод кодом из SMS.",
    "ПДн": "Персональные данные клиентов хранятся в базе данных.",
    "Антифрод": "Система должна автоматически выявлять 100% мошеннических операций без ложных срабатываний.",
    "Порог расходов (ТЗ)": "Держатель активной карты KZT задаёт целый порог от 1 000 до 1 000 000 ₸ включительно. По умолчанию уведомление выключено.",
}

with st.sidebar:
    mode = st.radio("Режим", ["hybrid", "rules", "llm"], help="rules — без LLM; hybrid — правила + LLM + критик")
    ex = st.selectbox("Пример", list(EXAMPLES))
    ctx_text = st.text_area("Контекст: другие требования документа (по одному на строку)", height=120,
                            help="Нужен для поиска противоречий между требованиями")


@st.cache_resource
def get_pipeline(m: str) -> Pipeline:
    return Pipeline(mode=m)


pl = get_pipeline(mode)
if mode != "rules" and not (pl.llm and pl.llm.available):
    st.sidebar.warning("Ключ LLM не найден (.env: DEEPSEEK_API_KEY или GEMINI_API_KEY) — работают только правила.")
else:
    st.sidebar.caption(f"Провайдеры: {pl.llm.label if pl.llm else 'rules-only'}")

text = st.text_area("Требование", value=EXAMPLES[ex], height=110)
context = [(f"C-{i}", t.strip()) for i, t in enumerate(ctx_text.splitlines(), 1) if t.strip()]

if st.button("Проверить", type="primary") and text.strip():
    st.session_state["analysis"] = pl.analyze(text.strip(), context)
    st.session_state.pop("refine", None)

a = st.session_state.get("analysis")
if a:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Качество 0–100", f"{a.score.score} ({a.score.grade})")
    c2.metric("Дефекты", len(a.defects))
    c3.metric("Вопросы (блокеры)", f"{len(a.questions)} ({sum(q.priority == 'блокер' for q in a.questions)})")
    c4.metric("Время / $", f"{a.elapsed_s:.1f} с / {a.usage.cost_usd:.4f}")
    for w in a.warnings:
        st.warning(w)
    with st.expander("Оценка по характеристикам ISO/IEC/IEEE 29148"):
        st.bar_chart(a.score.by_characteristic)
        for n in a.score.notes:
            st.write("•", n)
    st.subheader("Дефекты")
    if a.defects:
        st.dataframe([{"тип": TYPE_RU[d.type.value], "критичность": d.severity, "цитата": d.span, "пояснение": d.explanation,
                       "источник": d.source, "связано с": d.related_id or ""} for d in a.defects], width='stretch')
    else:
        st.success("Дефектов не найдено.")
    if a.rejected:
        with st.expander(f"Отсечено критиком: {len(a.rejected)}"):
            for d in a.rejected:
                st.write(f"«{d.span}» — {d.explanation}")

    st.subheader("Уточняющие вопросы")
    answers = {}
    with st.form("answers"):
        for topic, qs in group_by_topic(a.questions).items():
            st.markdown(f"**{topic}**")
            for q in qs:
                icon = {"блокер": "🔴", "важно": "🟠", "желательно": "🟡"}[q.priority]
                st.markdown(f"{icon} **{q.qid}** · {q.priority} · → {q.addressee}  \n{q.text}  \n"
                            f"<small>цитата: «{q.span}» · {', '.join(TYPE_RU[c] for c in q.covers)} · почему: {q.why}</small>",
                            unsafe_allow_html=True)
                labels = [o.label + (" (по умолчанию)" if o.is_default else "") for o in q.options] + ["свой ответ", "пропустить"]
                default_i = next((i for i, o in enumerate(q.options) if o.is_default), 0)
                choice = st.radio("ответ", labels, index=default_i, key=f"r_{q.qid}", horizontal=True, label_visibility="collapsed")
                own = st.text_input("свой ответ", key=f"t_{q.qid}", label_visibility="collapsed", placeholder="свой ответ (если выбран)")
                if choice == "пропустить":
                    continue
                answers[q.qid] = own if choice == "свой ответ" and own.strip() else (labels.index(choice) if choice != "свой ответ" else None)
        submitted = st.form_submit_button("Применить ответы и переписать", type="primary", disabled=not a.questions)
    if submitted:
        st.session_state["refine"] = pl.refine(a, answers, context)

r = st.session_state.get("refine")
if a and r:
    st.subheader("Было / стало")
    st.markdown(f"<div style='line-height:1.7'>{diff_html(r.before, r.after)}</div>"
                "<style>del{background:#f8d7da;text-decoration:line-through}ins{background:#d1e7dd;text-decoration:none}</style>",
                unsafe_allow_html=True)
    st.metric("Качество", r.score_after, delta=r.score_after - r.score_before)
    st.success(r.after)
    if r.remaining_questions:
        st.info("Оставшиеся вопросы: \n" + "\n".join(f"- {q.text}" for q in r.remaining_questions))
    else:
        st.success("Открытых вопросов не осталось.")
    if r.acceptance:
        st.subheader("Критерии приёмки (Gherkin)")
        st.code(r.acceptance.gherkin(), language="gherkin")
        if r.acceptance.test_cases:
            st.dataframe([t.model_dump() for t in r.acceptance.test_cases], width='stretch')
    md = analysis_md([("R-01", a)], {"R-01": r})
    sv = savings(1, 1, a.elapsed_s)
    st.caption(f"Экономия аналитика на этом требовании ≈ {sv['saved_hours']} ч (допущения — config/default.toml)")
    st.download_button("Скачать отчёт (Markdown)", md, file_name="requirement_report.md")
    st.download_button("Скачать отчёт (HTML)", to_html(md), file_name="requirement_report.html")
