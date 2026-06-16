import sys
from pathlib import Path

# Ensure the project root is on sys.path so that packages like agents/ and core/ can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from agents.reflect_agent import ReflectAgent
from core.llm import MyAgent

load_dotenv()
llm = MyAgent()

# --- 使用默认通用提示词 ---
general_agent = ReflectAgent(name="MyReflectAssistant", llm=llm)

# --- 使用自定义代码生成提示词 ---
code_prompts = {
    "initial": "你是Python专家，请编写函数:{task}",
    "reflect": "请审查代码的算法效率:\n任务:{task}\n代码:{content}",
    "refine": "请根据反馈优化代码:\n任务:{task}\n反馈:{feedback}",
}
code_agent = ReflectAgent(
    name="MyCodeGenAssistant",
    llm=llm,
    system_prompt=code_prompts,
)

# --- 测试运行 ---
print("\n========== General Agent ==========")
result = general_agent.run("写一个接雨水算法")
print(f"\nFinal result:\n{result}")

print("\n========== Code Agent ==========")
result = code_agent.run("写一个计算斐波那契数列前20项的函数")
print(f"\nFinal result:\n{result}")
