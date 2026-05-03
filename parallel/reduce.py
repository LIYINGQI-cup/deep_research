import os
from typing import List
from openai import OpenAI

# --------------------------
# Configuration
# --------------------------
client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.environ.get("OPENAI_API_KEY", "ollama")
)
MODEL_NAME = os.environ.get("PRODUCER_MODEL", "llama3.1:8b")
TIMEOUT = 30

# --------------------------
# System Prompt
# --------------------------
REDUCE_SYSTEM_PROMPT = """
You are a research assistant. Merge the following sub-answers into a single, coherent final report.
The report should:
1. Start with a clear introduction to the main question
2. Synthesize all key information from the sub-answers
3. Remove duplicate content
4. Use a logical structure with paragraphs
5. End with a brief conclusion
"""

# --------------------------
# Core Function
# --------------------------
def reduce_results(user_question: str, sub_answers: List, persona: str) -> str:
    """Merge sub-answers into a single report, returns string."""
    try:
        answers_text = "\n\n".join([ans.answer for ans in sub_answers])

        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.3,
            messages=[
                {"role": "system", "content": f"{REDUCE_SYSTEM_PROMPT}\nYour persona: {persona}"},
                {"role": "user", "content": f"Main Question: {user_question}\nSub-answers:\n{answers_text}"}
            ],
            timeout=TIMEOUT
        )

        final_report_text = response.choices[0].message.content.strip()
        return final_report_text

    except Exception as e:
        print(f"[Reduce Error] Report merging failed: {e}")
        # Fallback
        fallback_text = "\n\n".join([ans.answer for ans in sub_answers])
        return fallback_text