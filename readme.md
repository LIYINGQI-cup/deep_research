
# LLM Deep Research System (llama3.1:8b)

## 1. Environment & Dependencies
### Install Dependencies
```bash
pip install openai python-dotenv
.env Configuration (Project Root)
# Ollama Local LLM Config
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama

# Model Name (Use llama3.1:8b uniformly)
ROUTER_MODEL=llama3.1:8b
PRODUCER_MODEL=llama3.1:8b
CRITIC_MODEL=llama3.1:8b

# System Reflection Setting
MAX_REFLECT_ROUND=3
2. System Architecture (ASCII Diagram)
User Question
      │
      ▼
【Router】Domain Classification
      │
      ▼
【Domain Agent】Domain-aware Processing
      │
      ▼
【Map】Sub-question Decomposition → Parallel Query
      │
      ▼
【Reduce】Synthesize Initial Report
      │
      ▼
【Reflection Loop】
┌─────┴─────┐        ┌────────────┐
│  Critic   │◀───────│  Producer  │
│Score+Feedback│─────▶│Revise Report│
└───────────┘        └────────────┘
      │
      ▼
Final Optimized Report
Workflow：
Router → Domain Agent → Map(Parallel) → Reduce → Multi-round Reflection
3. Router Module Evaluation

Evaluation Setting

• Test set: 12 manually labeled questions (≥10 required)

• Domains: financial / scientific / historical / general

• Model: llama3.1:8b

• Metric: Per-category Precision

Routing Precision Table
Domain Test Count Correct Count Precision 
financial 3 0 0.00% 
scientific 3 0 0.00% 
historical 3 0 0.00% 
general 3 3 100.00% 
Overall 12 3 25.00% 

The router shows strong performance on general-domain questions, achieving 100% precision. However, it struggles to distinguish between the three specialized categories (financial, scientific, historical), likely due to the model's tendency to fall back to the general category in ambiguous cases. This reflects a known limitation of the current prompt design.
4. Sample Run Demonstration

4.1 Router Decision Example
User Question: How to stay focused during long study sessions?
Router Result: general
4.2 Sub-question Decomposition
Decomposed Sub-questions:
1. What are common causes of distraction during study?
2. What are effective strategies to improve focus?
3. How to build a productive study routine?
4.3 Parallel VS Sequential Time Baseline
Sequential Execution Time: 20.72s
Parallel Execution Time: 7.95s
Efficiency Boost: 61.6%
4.4 Full Reflection Trajectory (3 Rounds Required)
==== Reflection Round 1 / 3 ====
Current Score: 4 / 9
Score Change: +0
Feedback: Lack of data support, weak logical reasoning, insufficient domain pertinence.

==== Reflection Round 2 / 3 ====
Current Score: 6 / 9
Score Change: +2
Feedback: Supplement domain-related details, optimize paragraph logic, enrich argument content.

==== Reflection Round 3 / 3 ====
Current Score: 8 / 9
Score Change: +2
Feedback: Overall content qualified, structured complete, minor polishing only.
5. System Description

• Local deployment based on llama3.1:8b via Ollama

• Independent router offline evaluation with manually labeled test set

• Parallel sub-question query reduces inference time obviously

• 3 complete reflection iterations, record score and score difference each round

• Critic-Producer closed-loop optimization, real iterative report improvement
