import sys
from pathlib import Path

# Ensure the project root is on sys.path so that packages like agents/ and core/ can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from agents.react_agent import ReActAgent
from core.llm import MyAgent
from tools.builtin.calculator import CalculatorTool
from tools.registry import ToolExecutor

load_dotenv()
llm = MyAgent()

# --- 准备工具 ---
tool_registry = ToolExecutor()
tool_registry.register_tool(CalculatorTool())

# --- ReAct 系统提示词模板 ---
SYSTEM_PROMPT = """请严格按以下 ReAct 格式回答：

Question: {question}
Tools: {tools}
History: {history}

## 输出格式
Thought: <你的推理过程>
Action: <工具名>[<工具输入>]  或  Finish[<最终答案>]
"""

# --- 测试 1：纯对话（无工具，直接 Finish） ---
print("\n========== Test 1: Direct Finish ==========")
agent1 = ReActAgent(
    name="ReActChat",
    llm=llm,
    system_prompt=SYSTEM_PROMPT,
    enable_tool_calling=False,
    max_step=3,
)
result = agent1.run("用一句话介绍人工智能")
print(f"Returned: {result}")

# --- 测试 2：单步计算 ---
print("\n========== Test 2: Calculator ==========")
agent2 = ReActAgent(
    name="ReActCalc",
    llm=llm,
    system_prompt=SYSTEM_PROMPT,
    tool_registry=tool_registry,
    enable_tool_calling=True,
    max_step=5,
)
result = agent2.run("15 * 8 + 32 等于多少？")
print(f"Returned: {result}")

# --- 测试 3：多步计算 ---
print("\n========== Test 3: Multi-step ==========")
agent3 = ReActAgent(
    name="ReActMulti",
    llm=llm,
    system_prompt=SYSTEM_PROMPT,
    tool_registry=tool_registry,
    enable_tool_calling=True,
    max_step=10,
)
result = agent3.run("计算 (100 + 200) * 3，然后再除以 2")
print(f"Returned: {result}")
