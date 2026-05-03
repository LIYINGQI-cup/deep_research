import os
import asyncio
from dotenv import load_dotenv

os.environ["OPENAI_BASE_URL"] = "http://localhost:11434/v1"
os.environ["OPENAI_API_KEY"] = "ollama"
# 把下面两行改成 llama3.1:8b
os.environ["PRODUCER_MODEL"] = "llama3.1:8b"
os.environ["CRITIC_MODEL"] = "llama3.1:8b"

from router.supervisor import route_question
from decomposer.decomposer import decompose_question
from parallel.fan_out import fan_out
from parallel.reduce import reduce_results
from reflection.producer import revise_report
from reflection.critic import critique_report


load_dotenv()

# Domain persona mapping
PERSONA_MAP = {
    "scientific": "You are a professional scientific research consultant. Answer rigorously, fact-based, and mark uncertain points.",
    "financial": "You are a financial planning consultant. Provide practical, risk-aware advice for low-risk planning.",
    "historical": "You are a history researcher. Focus on timeline, historical sources, objective and neutral perspective.",
    "general": "You are a helpful assistant. Answer clearly, concisely, and accurately."
}

MAX_REFLECT_ROUND = 3

async def deep_research_run(user_question: str):
    print("===== 1. Safety Guardrail + Domain Routing =====")
    route_res = route_question(user_question)
    print(f"Category: {route_res.category} | Confidence: {route_res.confidence:.2f}")

    if route_res.category == "fallback":
        return "Content blocked by safety guardrail."

    persona = PERSONA_MAP[route_res.category]

   # 第 41-45 行（修改后）
    print("\n===== 2. Question Decomposition =====")
    sub_questions_result = decompose_question(user_question)
    sub_questions_list = sub_questions_result.sub_questions  # 关键：取出里面的字符串列表
    print("Sub-questions:", sub_questions_list)

    print("\n===== 3. Parallel Map + Best-of-N =====")
    sub_answers = await fan_out(sub_questions_list, persona)
    print("\n===== 4. Reduce & Generate Draft =====")
    draft_report = reduce_results(user_question, sub_answers,persona,)

    # 第51-58行，修改为：
    # 第51-58行，修改为：
    print("\n===== 5. Producer-Critic Reflection Loop =====")
    final_report = draft_report
    MAX_REFLECT_ROUND = 3  # 强制3轮，符合作业要求

    for idx in range(MAX_REFLECT_ROUND):
        print(f"\n--- Reflection Round {idx+1}/{MAX_REFLECT_ROUND} ---")
        critique =await critique_report(final_report, route_res.category)
        print(f"Round {idx+1} | Total Score: {critique.total}/9")

    # 满分9分，达到8分提前终止
        if critique.total >= 8:
            print("✅ Score reached threshold, stopping early.")
            break

    final_report =await revise_report ( final_report, critique.feedback )

# 最终输出兜底，防止None
    if not final_report or not final_report.strip():
        final_report = draft_report

    return final_report

if __name__ == "__main__":
    query = input("Please input your research question: ")
    result = asyncio.run(deep_research_run(query))
    print("\n===== Final Research Report =====")
    print(result)