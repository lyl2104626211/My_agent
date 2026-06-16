from calculator_tool import calculate
from my_agent import MyAgent
from react_agent import ReActAgent
from tool_executor import ToolExecutor


REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一:
- `{{tool_name}}[{{tool_input}}]`:调用一个可用工具。
- `Finish[最终答案]`:当你认为已经获得最终答案时。

工具调用规则:
- 数学表达式计算必须使用 Calculator 工具。
- Calculator 的输入只能是纯数学表达式，例如 `(123 + 456) * 789 / 12`。
- 如果工具返回错误，请根据 Observation 修正工具名称或参数，不要重复同一个错误。
- 当你收集到足够的信息，能够回答用户的最终问题时，必须使用 Finish[最终答案]。

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""


if __name__ == "__main__":
    tool_executor = ToolExecutor()
    calculator_description = (
        "一个安全计算器。适合处理数学表达式计算，输入应为纯表达式，"
        "支持 +、-、*、/、//、%、**、括号，也支持中文乘号 × 和除号 ÷。"
    )
    tool_executor.registerTool("Calculator", calculator_description, calculate)

    print("\n--- 可用的工具 ---")
    print(tool_executor.getAvailableTools())

    react_agent = ReActAgent(
        llm_client=MyAgent(),
        tools_executor=tool_executor,
        system_prompt=REACT_PROMPT_TEMPLATE,
        max_step=5,
        max_tool_failures=2,
    )
    react_agent.run("计算 (123 + 456) × 789 / 12 = ? 的结果")
