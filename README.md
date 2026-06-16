# My Agent — LLM Agent 框架

一个基于 LangChain + DeepSeek 的轻量级 AI Agent 框架，支持工具调用、工具链编排、ReAct 推理模式和异步并行执行。

## 项目结构

```
llm_study/
├── core/                   # 核心模块
│   ├── agent.py            # Agent 基类
│   ├── llm.py              # LLM 客户端（DeepSeek）
│   ├── message.py          # 消息模型
│   └── config.py           # 配置管理
├── tools/                  # 工具系统
│   ├── base.py             # 工具基类（BaseTool / FunctionTool）
│   ├── registry.py         # 工具注册器（ToolExecutor）
│   ├── tool_chain.py       # 工具链（顺序执行）
│   ├── tool_chain_manager.py  # 工具链管理器
│   ├── async_tool_executor.py # 异步并行执行器
│   └── builtin/            # 内置工具
│       ├── search.py       # 智能混合搜索（Tavily + SerpApi）
│       └── calculator.py   # 安全数学表达式计算器
├── agents/                 # Agent 实现
│   └── react_agent.py      # ReAct 推理 Agent
├── examples/               # 示例代码
│   ├── demo1_basic_chat.py         # ReAct 纯文本解析
│   └── demo2_langchain_tools.py    # LangChain Function Calling
├── tests/                  # 测试
│   ├── test_tool_chain.py          # 工具链测试
│   ├── test_async_executor.py      # 异步执行器测试
│   └── benchmark_async.py          # 串行 vs 并行性能对比
├── .env.example            # 环境变量模板
└── pyproject.toml
```

## 快速开始

### 1. 安装依赖

```bash
# 使用 uv（推荐）
uv sync

# 或使用 pip
pip install -e .
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

需要申请的 API：

| 服务 | 用途 | 获取地址 |
|---|---|---|
| DeepSeek | LLM 推理 | https://platform.deepseek.com |
| SerpApi | Google 搜索 | https://serpapi.com |
| Tavily | AI 搜索（可选） | https://tavily.com |

### 3. 运行示例

```bash
# ReAct Agent 示例
python examples/demo1_basic_chat.py

# LangChain Function Calling 示例
python examples/demo2_langchain_tools.py
```

## 核心功能

### 工具注册与执行

```python
from tools import ToolExecutor
from tools.builtin import SearchTool, CalculatorTool

# 一行创建已注册内置工具的注册器
reg = ToolExecutor.create_with_builtins()

# 执行工具
result = reg.execute_tool("calculator", "3 + 4 * 2")
print(result.output)  # 11
print(result.success)  # True

# 注册自定义工具
from tools.base import BaseTool, ToolParams

class GreetTool(BaseTool):
    name = "greet"
    description = "Say hello"

    def run(self, params: ToolParams) -> str:
        return f"Hello, {params.get('input', 'World')}!"

reg.register_tool(GreetTool())
```

### 工具链编排

```python
from tools import ToolChain, ToolChainManager

# 构建链：搜索 -> 提取数字 -> 计算
chain = ToolChain("research", "search and calculate")
chain.add_step("search", "{input}", output_key="search_result")
chain.add_step("calculator", "{search_result}", output_key="final")

# 注册并执行
manager = ToolChainManager()
manager.register_chain(chain)
result = manager.execute_chain("research", "1 + 1")
```

链自带工具自动注册：

```python
chain.add_step("my_tool", "{input}", tool=MyCustomTool())  # 工具跟链走
manager.register_chain(chain)  # MyCustomTool 自动注册
```

### 异步并行执行

```python
from tools.async_tool_executor import AsyncToolExecutor

tasks = [
    {"tool_name": "search", "input_data": "Beijing weather"},
    {"tool_name": "search", "input_data": "Shanghai GDP"},
    {"tool_name": "calculator", "input_data": "1024 * 8"},
]

async with AsyncToolExecutor(registry, max_workers=4) as executor:
    results = await executor.execute_tools_parallel(tasks)
    # 单个失败不影响其他，所有结果统一为 ToolExecutionResult
```

**性能**：8 个搜索请求串行 54s → 异步并行 0.5s，加速 **100x+**。

### ReAct Agent

```python
from core.llm import MyAgent
from agents.react_agent import ReActAgent
from tools import ToolExecutor

llm = MyAgent()
registry = ToolExecutor.create_with_builtins()

agent = ReActAgent(
    name="assistant",
    llm=llm,
    tool_registry=registry,
    max_step=5,
)
result = agent.run("搜索最新的 AI 新闻摘要")
```

### 快速创建函数工具

```python
from tools.base import FunctionTool

def reverse_text(s: str) -> str:
    return s[::-1]

registry.register_tool(FunctionTool("reverse", "Reverse text", reverse_text))
```

## 运行测试

```bash
# 工具链测试
python tests/test_tool_chain.py

# 异步执行器测试
python tests/test_async_executor.py

# 性能 Benchmark
python tests/benchmark_async.py
```

## 依赖

- **Python** >= 3.11
- **LangChain** — LLM 调用抽象
- **DeepSeek** — 默认 LLM 后端
- **SerpApi** — Google 搜索
- **Tavily** — AI 搜索（可选）
- **python-dotenv** — 环境变量管理
