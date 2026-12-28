from pathlib import Path

import streamlit as st

from contracts import EvaluationResult, GeneratedQuestion, GuardrailVerdict
from llm import generate_structured, stream_text
from prompts import (
    EVALUATION_SYSTEM,
    FOLLOWUP_SYSTEM,
    GUARDRAIL_SYSTEM,
    QUESTION_SYSTEM,
    REFUSAL_PHRASE,
    build_evaluation_messages,
    build_followup_messages,
    build_guardrail_messages,
    build_question_messages,
    fast_guardrail_check,
)

from rag import(
    format_numbered_context,
    get_conn,
    index_directory,
    list_topics,
    search_chunks,
    update_topic_stats,
)

NOTES_DIR = Path("data/sample_notes")

st.set_page_config(page_title="Conspectus Coach", page_icon="🎓", layout="wide")

def load_topic_stats() -> list[tuple]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT topic_title, attempts, ROUND(avg_score::numeric, 1), last_missed_summary
                FROM topic_stats
                ORDER BY updated_at DESC
                """
            )
            return cur.fetchall()

def init_state() -> None:
    defaults = {
        "current_question": None,
        "current_context": "",
        "last_evaluation": None,
        "last_answer": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

#--- Sidebar ---
with st.sidebar:
    st.header("📚 Конспекти")
    uploaded_files = st.file_uploader(
        "Качи .md, .txt или .pdf",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Запази и индексирай", use_container_width=True):
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        for uploaded in uploaded_files:
            (NOTES_DIR/uploaded.name).write_bytes(uploaded.read())
        with st.spinner("Индексиране в pgvector..."):
            count = index_directory(str(NOTES_DIR))
        st.success(f"Индексирани пасажи: {count}")

    if st.button("Преиндексирай текущите бележки", use_container_width=True):
        with st.spinner("Индексиране..."):
            count = index_directory(str(NOTES_DIR))
        st.info(f"Обновени пасажи: {count}")

    st.divider()
    st.header("📈 Напредък по теми")
    try:
        stats = load_topic_stats()
    except Exception as exc:
        stats = []
        st.warning(f"Няма връзка с базата: {exc}")

    if stats:
        for title, attempts, avg_score, _ in stats:
            st.metric(label=title, value=f"{avg_score}/10", delta=f"{attempts} опита", delta_color="off")
    else:
        st.caption("Все още няма записани опити.")

#---Main part---
st.title("🎓 ConspectusCoach")
st.caption("Изпитващ асистент с локални модели (Ollama), RAG (pgvector) и детерминистично оценяване.")

try:
    topics = list_topics()
except Exception:
    topics = []

col1, col2, col3 = st.columns([3, 1, 1])
with col1:
    selected_topic = st.selectbox(
        "Избери тема или въведи заявка по-долу:",
        options=["(Свободно търсене)"] + topics,
    )
with col2:
    difficulty = st.selectbox("Трудност", options=[1, 2, 3], index=1)
with col3:
    top_k = st.number_input("Брой пасажи", min_value=1, max_value=5, value=2)

custom_query = st.text_input(
    "На каква тема искаш да те изпитам?",
    placeholder="Напр. косинусово сходство, chunking с припокриване...",
)

if st.button("Генерирай въпрос", type="primary"):
    query = custom_query.strip()
    if not query and selected_topic != "(Свободно търсене)":
        query = selected_topic
    if not query:
        st.warning("Избери тема или напиши понятие за проверка.")
    else:
        with st.spinner("Търся контекст и подготвям въпрос..."):
            chunks = search_chunks(query, top_k=int(top_k))
            if not chunks:
                st.error(REFUSAL_PHRASE)
            else:
                context = format_numbered_context(chunks)
                question= generate_structured(
                    QUESTION_SYSTEM,
                    build_question_messages(context, difficulty=difficulty),
                    GeneratedQuestion,
                    temperature=0.3
                )
                st.session_state["current_question"] = question
                st.session_state["current_context"] = context
                st.session_state["last_evaluation"] = None
                st.session_state["last_answer"] = ""

question: GeneratedQuestion | None = st.session_state["current_question"]

if question is not None:
    st.divider()
    st.subheader(f"Въпрос ({question.topic_title})")
    st.info(question.question_text)
    st.caption(f"Източник: `{question.source_citation}`")

    with st.expander("Покажи скритата рубрика (за дебъг/демо)"):
        for item in question.hidden_rubric:
            st.markdown(f"- {item}")

    student_answer = st.text_area(
        "Твоят отговор:",
        height=140,
        placeholder="Обясни идеята със свои думи...",
    )

    if st.button("Оцени отговора"):
        quick_block = fast_guardrail_check(student_answer)
        if quick_block:
            st.warning(f"Блокирано от филтъра за сигурност: {quick_block}")
        else:
            with st.spinner("Проверявам отговора..."):
                guard = generate_structured(
                    GUARDRAIL_SYSTEM,
                    build_guardrail_messages(question.question_text, student_answer),
                    GuardrailVerdict,
                )
                if guard.is_prompt_injection or not guard.is_valid_attempt:
                    st.warning(f"Блокирано от guardrail: {guard.reason}")
                else:
                    evaluation = generate_structured(
                        EVALUATION_SYSTEM,
                        build_evaluation_messages(
                            question.question_text,
                            question.hidden_rubric,
                            st.session_state["current_context"],
                            student_answer,
                        ),
                        EvaluationResult,
                    )
                    update_topic_stats(
                        question.topic_title,
                        evaluation.score,
                        evaluation.missed_points,
                    )
                    st.session_state["last_evaluation"] = evaluation
                    st.session_state["last_answer"] = student_answer

evaluation: EvaluationResult | None = st.session_state["last_evaluation"]
if evaluation is not None and question is not None:
    st.divider()
    st.subheader(f"Оценка: {evaluation.score}/10")

    for check in evaluation.rubric_checks:
        icon = "✅" if check.met else "❌"
        st.markdown(f"{icon} {check.point}")

    st.markdown(f"**Обратна връзка:** {evaluation.explanation}")

    if evaluation.missed_points:
        st.markdown("### Кратко обяснение на пропуснатите точки")
        st.write_stream(
            stream_text(
                FOLLOWUP_SYSTEM,
                build_followup_messages(
                    st.session_state["current_context"],
                    question.question_text,
                    st.session_state["last_answer"],
                    evaluation.missed_points
                ),
            )
        )