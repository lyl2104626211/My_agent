import sys
from pathlib import Path

from dotenv import load_dotenv


# 确保从 tests/ 目录直接运行本文件时，也能导入项目根目录下的模块。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.simple_agent import SimpleAgent
from core.llm import MyAgent
from tools.builtin.calculator import CalculatorTool
from tools.registry import ToolExecutor


def has_tools(agent: SimpleAgent) -> bool:
    return bool(agent.tool_registry and agent.tool_registry.tools)


def print_stream(agent: SimpleAgent, prompt: str) -> None:
    for chunk in agent.run_stream(prompt):
        print(chunk, end="", flush=True)
    print()


def main() -> None:
    # 加载 .env 中的模型配置和 API Key。
    load_dotenv()

    # 创建 LLM 实例。
    llm = MyAgent()

    # 测试 1：基础对话 Agent（无工具）。
    print("=== 测试1: 基础对话 ===")
    basic_agent = SimpleAgent(
        name="基础助手",
        llm=llm,
        system_prompt="你是一个友好的 AI 助手，请用简洁明了的方式回答问题。",
        enable_tool_calling=False,
    )

    response1 = basic_agent.run("你好，请介绍一下自己")
    print(f"基础对话响应: {response1}\n")

    # 测试 2：带工具的 Agent。
    print("=== 测试2: 工具增强对话 ===")
    tool_registry = ToolExecutor()
    calculator = CalculatorTool()
    tool_registry.register_tool(calculator)

    enhanced_agent = SimpleAgent(
        name="增强助手",
        llm=llm,
        system_prompt="你是一个智能助手，可以使用工具来帮助用户。",
        tool_registry=tool_registry,
        enable_tool_calling=True,
    )

    response2 = enhanced_agent.run("请帮我计算 15 * 8 + 32")
    print(f"工具增强响应: {response2}\n")

    # 测试 3：流式响应。
    print("=== 测试3: 流式响应 ===")
    print("流式响应: ", end="", flush=True)
    print_stream(basic_agent, "请解释什么是人工智能")

    # 测试 4：动态添加工具。
    print("\n=== 测试4: 动态工具管理 ===")
    print(f"添加工具前: {has_tools(basic_agent)}")
    basic_agent.add_tool(calculator)
    print(f"添加工具后: {has_tools(basic_agent)}")
    print(f"可用工具:\n{basic_agent.list_tools()}")

    # 查看对话历史。
    print(f"\n基础 Agent 对话历史: {len(basic_agent.get_history())} 条消息")
    print(f"增强 Agent 对话历史: {len(enhanced_agent.get_history())} 条消息")


if __name__ == "__main__":
    main()
