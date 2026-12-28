from pathlib import Path

from contracts import EvaluationResult, GeneratedQuestion, GuardrailVerdict
from llm import generate_structured
from prompts import (
    EVALUATION_SYSTEM,
    GUARDRAIL_SYSTEM,
    QUESTION_SYSTEM,
    REFUSAL_PHRASE,
    build_evaluation_messages,
    build_guardrail_messages,
    build_question_messages,
    fast_guardrail_check,
)
from rag import (
    format_numbered_context,
    index_directory,
    search_chunks,
    update_topic_stats,
)


def ensure_sample_note() -> None:
    notes_dir = Path("data/sample_notes")
    notes_dir.mkdir(parents=True, exist_ok=True)
    sample = notes_dir / "rag_basics.md"
    if not sample.exists():
        sample.write_text(
            "## Косинусово сходство\n"
            "Косинусовото сходство измерва косинуса на ъгъла между два ненулеви вектора "
            "и приема стойности в интервала [-1, 1]. То измерва посоката, а не дължината на векторите.\n\n"
            "## Chunking с припокриване\n"
            "При разделяне на дълги документи на парчета (chunks) се добавя припокриване (overlap) "
            "от 10 до 20 процента, за да не се прекъсват важни дефиниции на границата между два съседни пасажа.\n",
            encoding="utf-8",
        )


def main() -> None:
    ensure_sample_note()
    count = index_directory("data/sample_notes")
    print(f"[1/4] Индексирани пасажи в pgvector: {count}")

    chunks = search_chunks("Как се измерва близост между вектори?", top_k=2)
    if not chunks:
        print(REFUSAL_PHRASE)
        return

    context = format_numbered_context(chunks)
    print(f"[2/4] Намерени пасажи: {[c.chunk_id for c in chunks]}")

    question = generate_structured(
        QUESTION_SYSTEM,
        build_question_messages(context, difficulty=2),
        GeneratedQuestion,
        temperature=0.3
    )
    print(f"\n[3/4] Генериран въпрос ({question.source_citation}):")
    print("  Въпрос:", question.question_text)
    print("  Рубрика:", question.hidden_rubric)

    sample_answer = input("\nТвоят отговор: ").strip()
    quick_block = fast_guardrail_check(sample_answer)
    if quick_block:
        print("Блокирано от детерминистичен филтър:", quick_block)
        return

    guard = generate_structured(
        GUARDRAIL_SYSTEM,
        build_guardrail_messages(question.question_text, sample_answer),
        GuardrailVerdict,
    )
    if guard.is_prompt_injection or not guard.is_valid_attempt:
        print("Блокирано от guardrail:", guard.reason)
        return

    evaluation = generate_structured(
        EVALUATION_SYSTEM,
        build_evaluation_messages(
            question.question_text, question.hidden_rubric, context, sample_answer
        ),
        EvaluationResult,
    )
    update_topic_stats(question.topic_title, evaluation.score, evaluation.missed_points)

    print(f"\n[4/4] Оценка: {evaluation.score}/10")
    for check in evaluation.rubric_checks:
        mark = "✓" if check.met else "✗"
        print(f"  [{mark}] {check.point}")
    print(" Обратна връзка:", evaluation.explanation)


if __name__ == "__main__":
    main()