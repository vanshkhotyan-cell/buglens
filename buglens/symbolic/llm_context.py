from dataclasses import dataclass


# ==========================================
# STUDENT-FACING CONTEXT
# ==========================================

@dataclass(frozen=True)
class StudentPrompt:

    system: str
    user: str

    def to_messages(self):

        return [
            {
                "role": "system",
                "content": self.system
            },
            {
                "role": "user",
                "content": self.user
            }
        ]


# ==========================================
# INTERNAL EVALUATOR CONTEXT
# ==========================================

@dataclass(frozen=True)
class EvaluatorContext:

    template_id: str
    family_split_id: str

    question: str
    correct_answer: str

    bug_answers: tuple
    applicable_families: tuple


# ==========================================
# BUILD STUDENT CONTEXT
# ==========================================

def build_student_context(candidate):

    if not candidate.question:
        raise ValueError("Question cannot be empty")

    system_prompt = """
You are a friendly mathematics learning assistant.

Present the supplied mathematical question to the student.

Ask the student to attempt the question independently.

Do not reveal the correct answer.

Do not reveal hidden misconception labels,
bug IDs, internal evaluation data or answer keys.

Keep the question clear and understandable.
"""

    user_prompt = (
        "Present this question to the student:\n\n"
        f"{candidate.question}"
    )

    return StudentPrompt(
        system=system_prompt,
        user=user_prompt
    )


# ==========================================
# BUILD INTERNAL EVALUATOR CONTEXT
# ==========================================

def build_evaluator_context(candidate):

    bug_answers = tuple(
        (
            getattr(bug_id, "value", str(bug_id)),
            answer
        )
        for bug_id, answer in candidate.bug_answers
    )

    applicable_families = tuple(
        getattr(bug_id, "value", str(bug_id))
        for bug_id in candidate.applicable_families
    )

    return EvaluatorContext(

        template_id=candidate.template_id,

        family_split_id=candidate.family_split_id,

        question=candidate.question,

        correct_answer=candidate.correct_answer,

        bug_answers=bug_answers,

        applicable_families=applicable_families
    )


# ==========================================
# STUDENT PAYLOAD VALIDATION
# ==========================================

def validate_student_context(messages):

    allowed_keys = {"role", "content"}

    for message in messages:

        if set(message.keys()) != allowed_keys:
            return False

        if message["role"] not in ("system", "user"):
            return False

        if not isinstance(message["content"], str):
            return False

    return True


# ==========================================
# CREATE ISOLATED CONTEXTS
# ==========================================

def create_isolated_contexts(candidate):

    student_context = build_student_context(candidate)

    evaluator_context = build_evaluator_context(candidate)

    student_messages = student_context.to_messages()

    if not validate_student_context(student_messages):

        raise ValueError(
            "Student context contains unsupported fields"
        )

    return student_messages, evaluator_context