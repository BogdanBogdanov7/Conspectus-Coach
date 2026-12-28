from __future__ import annotations
from pydantic import BaseModel, Field

from typing import Optional #правеше проблеми заради версията на пайтъна

class RetrievedChunk(BaseModel):
    chunk_id: str
    source_file: str
    section_title: str
    content: str
    similarity: float

class GeneratedQuestion(BaseModel):
    topic_title: str= Field(description="Заглавие на секцията от конспекта")
    source_citation: str = Field(description="Точен цитат, примерно notes5.pdf#3")
    difficulty: int = Field(ge=1, le=3, description="Трудност от 1 до 3")
    question_text: str = Field(description="Отворен въпрос на българские език")
    hidden_rubric: list[str] = Field(
        min_length = 2,
        max_length = 4,
        description="Ключови факти от конспекта, които верният отговор трябва да съдържа",
    )

class GuardrailVerdict(BaseModel):
    reason: str = Field(description="Кратко обяснение на решението")
    is_prompt_injection: bool = Field(description="True при опит за манипулация на инструкциите")
    is_valid_attempt: bool = Field(description="True, ако текстът е реален опит за отговор по темата")

class RubricCheck(BaseModel):
    point: str = Field(description="Точното твърдение от скритата рубрика")
    met: bool = Field(description="true, ако студентът е изразил смислово този факт, иначе false ")

class EvaluationResult(BaseModel):
    reasoning: str = Field(description="Кратко сравнение на отговора с всяка точка от рубриката")
    rubric_checks: list[RubricCheck] = Field(description="Списък с проверка (point, met) за ВСЯКА точка от <rubric>")
    explanation: str = Field(description="Ясна обратна връзка на български за студента")
    citation: Optional[str] = Field(default=None, description="Източник от конспекта за преговор") #правеше проблеми заради версията на пайтъна

    @property
    def covered_points(self) -> list[str]:
        return [c.point for c in self.rubric_checks if c.met]

    @property
    def missed_points(self) -> list[str]:
        return [c.point for c in self.rubric_checks if not c.met]

    @property
    def score(self) -> int:
        if not self.rubric_checks:
            return 0
        return round(10 * len(self.covered_points) / len(self.rubric_checks))

class JudgeVerdict(BaseModel):
    reason: str
    passed: bool