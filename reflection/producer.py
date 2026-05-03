from openai import AsyncOpenAI
import os

client = AsyncOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)
MODEL = os.getenv("PRODUCER_MODEL")

async def revise_report(old_report: str, feedback_list: list[str]) -> str:
    feedback_text = "\n".join([f"【Optimization Requirement】{item}" for item in feedback_list])

    prompt = f"""
You are a professional report writer. You must optimize the report strictly according to every feedback point.

Hard rules:
1. Do not simply rephrase words, do not copy most original content.
2. Make real substantive improvements corresponding to each suggestion.
3. Complete missing information, fix logical errors, supplement evidence, reorganize structure.
4. Output the full complete optimized report.

Original report:
{old_report}

Optimization feedback requirements:
{feedback_text}

Please output the fully optimized report:
"""
    res = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=0.7
    )
    return res.choices[0].message.content.strip()