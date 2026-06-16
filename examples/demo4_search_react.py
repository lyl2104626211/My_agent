from my_agent import MyAgent
from tool_executor import ToolExecutor
from react_agent import ReActAgent
from demo3 import search
my_agent = MyAgent()


# ReAct 提示词模板
REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一:
- `{{tool_name}}[{{tool_input}}]`:调用一个可用工具。
- `Finish[最终答案]`:当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""
if __name__ == "__main__":
    # 1. 初始化工具执行器
    tool_executor = ToolExecutor()
    search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    # 2. 注册搜索工具
    tool_executor.registerTool("Search", search_description, search)
    # 3. 打印可用的工具
    print("\n--- 可用的工具 ---")
    print(tool_executor.getAvailableTools())
    react_agent = ReActAgent(
        llm_client=my_agent, system_prompt=REACT_PROMPT_TEMPLATE, tools_executor=tool_executor,max_step=7
    )
    react_agent.run("华为手机最新消息")
