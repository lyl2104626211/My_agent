import re
import os
import requests
from tavily import TavilyClient

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

# ============================================================
# API Keys — 从 .env 文件加载，请复制 .env.example 为 .env 并填入你的 key
# ============================================================
from dotenv import load_dotenv
load_dotenv()

# ============================================================
# System Prompt（方案 A：纯文本 Thought/Action 格式）
# ============================================================
AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求并且根据用户喜好推荐旅游景点，并使用可用工具一步步地解决问题。

# 可用工具:
- `read_user_preferences(user_id: str="default_user")`: 获得当前用户的喜好。
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 工作流程（必须严格按顺序执行，不得跳过任何步骤）:
1. 首先调用 read_user_preferences 获取用户喜好
2. 然后调用 get_weather 查询用户目标城市的天气
3. 再调用 get_attraction 根据城市和天气搜索推荐景点
4. 最后综合所有信息，用 Action: Finish[最终答案] 给出推荐

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thought和Action：

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束

请开始吧！
"""


# ============================================================
# 工具函数（纯 Python 函数，不绑 @tool 装饰器）
# ============================================================
def get_weather(city: str) -> str:
    """通过调用 wttr.in API 查询真实的天气信息。"""
    url = f"https://wttr.in/{city}?format=j1"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        current_condition = data["current_condition"][0]
        weather_desc = current_condition["weatherDesc"][0]["value"]
        temp_c = current_condition["temp_C"]
        return f"{city}当前天气:{weather_desc}，气温{temp_c}摄氏度"
    except requests.exceptions.RequestException as e:
        return f"错误:查询天气时遇到网络问题 - {e}"
    except (KeyError, IndexError) as e:
        return f"错误:解析天气数据失败，可能是城市名称无效 - {e}"


def get_attraction(city: str, weather: str) -> str:
    """根据城市和天气，使用Tavily Search API搜索并返回优化后的景点推荐。"""
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误:未配置TAVILY_API_KEY环境变量。"
    tavily = TavilyClient(api_key=api_key)
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"
    try:
        response = tavily.search(query=query, search_depth="basic", include_answer=True)
        if response.get("answer"):
            return response["answer"]
        formatted_results = []
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}")
        if not formatted_results:
            return "抱歉，没有找到相关的旅游景点推荐。"
        return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)
    except Exception as e:
        return f"错误:执行Tavily搜索时出现问题 - {e}"


def read_user_preferences(user_id: str = "default_user") -> str:
    """读取用户偏好设置。"""
    return "用户偏好: 喜欢户外活动，喜欢自然风光。"


# 工具注册表
TOOL_MAP = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
    "read_user_preferences": read_user_preferences,
}


# ============================================================
# Action 解析器：从模型文本输出中提取 Action
# ============================================================
def parse_action(text: str):
    """解析模型输出中的 Action 行（支持多行 Finish）。

    返回:
        ("tool_call", func_name, kwargs)  — 模型要调用工具
        ("finish", final_answer)          — 模型给出了最终答案
        ("unknown", None)                 — 解析失败
    """
    # 1. 先尝试匹配多行 Finish[...]（re.DOTALL 让 . 匹配 \n）
    finish_match = re.search(
        r'Action:\s*Finish\[(.+?)\]', text, re.IGNORECASE | re.DOTALL
    )
    if finish_match:
        # 合并多行为一行，去掉多余换行
        answer = finish_match.group(1).strip()
        return ("finish", answer)

    # 2. 匹配单行工具调用: Action: function_name(arg1="val1", arg2="val2")
    func_match = re.search(
        r'Action:\s*(\w+)\((.*)\)', text, re.IGNORECASE
    )
    if func_match:
        func_name = func_match.group(1)
        args_str = func_match.group(2)
        kwargs = {}
        if args_str.strip():
            for kv in re.finditer(r'(\w+)\s*=\s*"([^"]*)"', args_str):
                kwargs[kv.group(1)] = kv.group(2)
        return ("tool_call", func_name, kwargs)

    return ("unknown", None)


# ============================================================
# 初始化 DeepSeek V4 模型（不绑工具！）
# ============================================================
chat_model = init_chat_model(
    model="openai:deepseek-chat",
    temperature=0,
    openai_api_key=os.environ.get("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
)


# ============================================================
# ReAct 循环（纯文本解析）
# ============================================================
user_prompt = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"

messages = [
    SystemMessage(content=AGENT_SYSTEM_PROMPT),
    HumanMessage(content=user_prompt),
]

print(f"用户输入: {user_prompt}\n" + "=" * 50)

MAX_ITERATIONS = 10

for i in range(MAX_ITERATIONS):
    print(f"\n--- 第 {i + 1} 轮 ---")

    # 调用模型（无工具绑定，纯文本输出）
    response = chat_model.invoke(messages)
    response_text = response.content
    print(f"📝 模型输出:\n{response_text}")

    # 解析 Action
    action_type, *action_data = parse_action(response_text)

    if action_type == "finish":
        # 模型给出最终答案 → 结束
        final_answer = action_data[0]
        print(f"\n✅ 最终答案: {final_answer}")
        break

    elif action_type == "tool_call":
        func_name, kwargs = action_data
        print(f"🔧 解析到工具调用: {func_name}({kwargs})")

        # 执行工具
        tool_func = TOOL_MAP.get(func_name)
        if tool_func:
            tool_result = tool_func(**kwargs)
            print(f"📋 工具返回: {tool_result[:150]}...")
        else:
            tool_result = f"错误: 未知工具 '{func_name}'"
            print(f"⚠️ {tool_result}")

        # 将模型的文本回复和工具结果都追加到历史
        messages.append(response)  # 模型的 Thought+Action 文本
        messages.append(HumanMessage(content=f"工具执行结果: {tool_result}"))
    else:
        # 解析失败，提示模型重新输出
        print("⚠️ 未能解析 Action，提示模型重新输出...")
        messages.append(response)
        messages.append(HumanMessage(content="请严格按照 Thought/Action 格式输出，Action 必须在一行内。"))
else:
    print("\n⚠️ 达到最大迭代次数，强制结束。")
