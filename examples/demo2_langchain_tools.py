import os
import requests
from tavily import TavilyClient

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage

# ============================================================
# API Keys — 从 .env 文件加载，请复制 .env.example 为 .env 并填入你的 key
# ============================================================
from dotenv import load_dotenv
load_dotenv()

# ============================================================
# System Prompt（方案 B：简洁风格，不用 Thought/Action 格式）
# ============================================================
AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求并结合用户偏好推荐旅游景点。

# 工作流程:
1. 读取用户偏好（read_user_preferences）
2. 查询目标城市的实时天气（get_weather）
3. 根据天气和偏好搜索推荐景点（get_attraction）
4. 综合所有信息，用中文给出清晰易读的最终推荐

# 规则:
- 信息齐全后直接给出最终回答，不要再调用工具
- 最终回答包含：天气概况、用户偏好匹配、推荐景点及理由
"""


# ============================================================
# 工具定义（langchain @tool 装饰器）
# ============================================================
@tool
def get_weather(city: str) -> str:
    """通过调用 wttr.in API 查询真实的天气信息。

    Args:
        city: 城市名称（中文或英文）
    """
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


@tool
def get_attraction(city: str, weather: str) -> str:
    """根据城市和天气，使用Tavily Search API搜索并返回优化后的景点推荐。

    Args:
        city: 城市名称
        weather: 当前天气状况描述
    """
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


@tool
def read_user_preferences(user_id: str = "default_user") -> str:
    """读取用户偏好设置。

    Args:
        user_id: 用户ID，默认为 default_user
    """
    return "用户偏好: 喜欢户外活动，喜欢自然风光。"


# ============================================================
# 初始化 DeepSeek V4 模型 + 绑定工具
# ============================================================
chat_model = init_chat_model(
    model="openai:deepseek-chat",
    temperature=0,
    openai_api_key=os.environ.get("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
)

# 🔑 关键：用 bind_tools 绑定工具，模型会用原生 Function Calling
tools = [get_weather, get_attraction, read_user_preferences]
llm_with_tools = chat_model.bind_tools(tools)


# ============================================================
# ReAct 循环：检查 tool_calls 而非解析文本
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

    response = llm_with_tools.invoke(messages)
    messages.append(response)

    # 打印模型的思考内容（原生 tool calling 时，思考文字在 content 里）
    if response.content:
        print(f"💬 模型思考: {response.content}")

    # 🔑 关键：用 tool_calls 判断，而非解析文本
    if response.tool_calls:
        print(f"🔧 本轮调用了 {len(response.tool_calls)} 个工具:")
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print(f"   → {tool_name}({tool_args})")

            # 执行工具
            tool_map = {
                "get_weather": get_weather,
                "get_attraction": get_attraction,
                "read_user_preferences": read_user_preferences,
            }
            tool_result = tool_map[tool_name].invoke(tool_args)
            print(f"   📋 返回: {tool_result[:120]}...")

            messages.append(
                ToolMessage(content=tool_result, tool_call_id=tool_call["id"])
            )
    else:
        # 无 tool_calls → 模型已给出最终答案
        print(f"\n✅ 最终回答:\n{response.content}")
        break
else:
    print("\n⚠️ 达到最大迭代次数，强制结束。")
