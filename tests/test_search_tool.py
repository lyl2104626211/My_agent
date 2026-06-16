import sys
from pathlib import Path

# Ensure the project root is on sys.path so that tools/ can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv()

from tools.builtin.search import SearchTool


def test_separator(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


# --- hybrid 模式（融合两个源的结果） ---
test_separator("1. Hybrid mode (merged)")
tool_hybrid = SearchTool(backend="hybrid")
result = tool_hybrid.run({"query": "Python 3.13 new features"})
print(result)

# --- tavily only ---
test_separator("2. Tavily only")
tool_tavily = SearchTool(backend="tavily")
result = tool_tavily.run({"query": "什么是大语言模型"})
print(result)

# --- serpapi only ---
test_separator("3. SerpApi only")
tool_serpapi = SearchTool(backend="serpapi")
result = tool_serpapi.run({"query": "今天天气"})
print(result)

# --- 空查询 ---
test_separator("4. Empty query (error handling)")
result = tool_hybrid.run({"query": ""})
print(result)
