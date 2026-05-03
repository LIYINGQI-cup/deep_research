import os
from pydantic import BaseModel
from openai import OpenAI
from typing import List

# --------------------------# --------------------------
class SubQuestions(BaseModel):
    sub_questions: List[str]

# --------------------------
# System Prompts (with explicit 3-4 limit)
# --------------------------
DECOMPOSE_SYSTEM_PROMPT = """
You are a professional question decomposition expert. Break down the user's original question into **3-5 logically progressive, comprehensive sub-questions**.
Requirements:
1. The number of sub-questions MUST be between 3 and 4, inclusive.
2. Sub-questions must be logically coherent and progressive, covering all key aspects of the original question.
3. Each sub-question should be specific enough to answer independently.
4. Return strictly in JSON format as follows:
{
    "sub_questions": ["Sub-question 1", "Sub-question 2", "Sub-question 3"]
}
Do not add any extra text, explanations, or markdown.
"""

# --------------------------
# Configuration
# --------------------------
client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.environ.get("OPENAI_API_KEY", "ollama")
)

# --------------------------
# Main Function
# --------------------------
def decompose_question(user_question: str) -> SubQuestions:
    try:
        resp = client.chat.completions.create(
            model=os.environ["PRODUCER_MODEL"],
            temperature=0.0,
            messages=[
                {"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Original Question: {user_question}"}
            ],
            response_format={"type": "json_object"},
            timeout=20
        )

        raw_content = resp.choices[0].message.content.strip()
        result = SubQuestions.model_validate_json(raw_content)

        if len(result.sub_questions) < 3:
            result.sub_questions = [
                f"What are the key facts related to {user_question}?",
                f"What are the common approaches to address {user_question}?",
                f"What are the potential challenges or limitations in {user_question}?"
            ]
        elif len(result.sub_questions) > 5:
            result.sub_questions = result.sub_questions[:5]

        return result

    except Exception as e:
        print(f"[Decompose Error] Question decomposition failed: {e}")
        # Hard fallback to 3 sub-questions
        return SubQuestions(
            sub_questions=[
                f"What are the core elements of {user_question}?",
                f"What steps are needed to answer {user_question}?",
                f"What are the key considerations for {user_question}?"
            ]
        )