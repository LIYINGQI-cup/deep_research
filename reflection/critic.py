from pydantic import BaseModel
from openai import AsyncOpenAI
import os

client = AsyncOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)
MODEL = os.getenv("CRITIC_MODEL")

class CritiqueResult(BaseModel):
    total: int
    feedback: str

async def critique_report(report: str, domain: str) -> CritiqueResult:
    prompt = f"""
You are a strict reviewer specialized in the {domain} domain.
You must evaluate the report **only by these rules**:
1. There are 3 dimensions: accuracy, specificity, hedging.
2. Each dimension is scored from 1 to 3 (1=poor, 3=excellent).
3. The final "total" score = accuracy + specificity + hedging. (range: 3-9)
4. Provide concrete improvement suggestions in "feedback".

You must return only valid JSON:
{{
  "accuracy": int,
  "specificity": int,
  "hedging": int,
  "total": int,
  "feedback": "specific improvement points"
}}
Report content:
{report}
"""
   
    res = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Report: {report}"}
        ],
        temperature=0.2
    )
    content = res.choices[0].message.content

    try:
        return CritiqueResult.model_validate_json(content)
    except:
        return CritiqueResult(
            total=3,
            feedback="Review failed. Please revise for accuracy, specificity, and clarity."
        )