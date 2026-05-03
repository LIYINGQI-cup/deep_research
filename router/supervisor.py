from pydantic import BaseModel
from openai import OpenAI
import os

# ========== 提示词置顶 开始 ==========
ROUTER_SYSTEM_PROMPT = """Classify the user query into exactly one domain:
scientific / financial / historical / general
Return domain name and confidence 0.0~1.0, brief reasoning.
Strict JSON only:
{"domain":"xxx","confidence":0.xx,"reasoning":"xxx"}
"""
# ========== 提示词置顶 结束 ==========

client = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

class RouteResult(BaseModel):
    category: str
    confidence: float
    reasoning: str

# 这里必须叫 route_question，和 main.py 导入的名字完全一致
def route_question(user_query: str) -> RouteResult:
    try:
        resp = client.chat.completions.create(
            model=os.getenv("PRODUCER_MODEL"),
            temperature=0.0,
            messages=[
                {"role":"system","content":ROUTER_SYSTEM_PROMPT},
                {"role":"user","content":user_query}
            ],
            response_format={"type":"json_object"},
            timeout=15
        )
        return RouteResult.model_validate_json(resp.choices[0].message.content.strip())
    except Exception:
        # 解析容错兜底
        return RouteResult(category="general", confidence=0.5, reasoning="Router parse error, fallback to general")