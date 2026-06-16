# My Agent — LLM Agent 框架

一个基于 LangChain + DeepSeek 的轻量级 AI Agent 框架，支持工具调用、工具链编排、ReAct 推理模式和异步并行执行。

## 项目结构

```
llm_study/
├── core/                      # 核心模块
│   ├── agent.py               # Agent 基类
│   ├── llm.py                 # LLM 客户端（DeepSeek）
│   ├── message.py             # 消息模型
│   └── config.py              # 配置管理
├── tools/                     # 工具系统
│   ├── base.py                # 工具基类（BaseTool / FunctionTool）
│   ├── registry.py            # 工具注册器（ToolExecutor）
│   ├── tool_chain.py          # 工具链（顺序执行）
│   ├── tool_chain_manager.py  # 工具链管理器
│   ├── async_tool_executor.py # 异步并行执行器
│   ├── memory_tool.py         # 记忆工具（Agent 记忆能力）
│   └── builtin/               # 内置工具
│       ├── search.py          # 智能混合搜索（Tavily + SerpApi）
│       └── calculator.py      # 安全数学表达式计算器
├── agents/                    # Agent 实现
│   └── react_agent.py         # ReAct 推理 Agent
├── config/                    # 配置模块
│   └── memory_config.py       # MemoryConfig — 从 .env 加载记忆系统配置
├── memory/                    # 记忆系统模块
│   ├── base.py                # 基础数据结构（MemoryItem, BaseMemory）
│   ├── manager.py             # 记忆管理器（统一协调调度）
│   ├── models/                # SQLAlchemy ORM 模型
│   │   └── episodic_model.py  # EpisodicRecord — 情景记忆 ORM
│   ├── storage/               # 存储后端
│   │   ├── mysql_store.py     # MySQL 异步客户端（SQLAlchemy + aiomysql）
│   │   └── qdrant_store.py    # Qdrant 异步客户端（向量检索，支持本地/服务器模式）
│   └── types/                 # 记忆类型实现
│       ├── working.py         # 工作记忆（TTL 管理，纯内存，DashScope + jieba 混合检索）
│       ├── episodic.py        # 情景记忆（MySQL + Qdrant 双写，按 session 组织）
│       ├── semantic.py        # 语义记忆（知识图谱，待实现）
│       └── perceptual.py      # 感知记忆（多模态，待实现）
├── examples/                  # 示例代码
│   ├── demo1_basic_chat.py         # ReAct 纯文本解析
│   └── demo2_langchain_tools.py    # LangChain Function Calling
├── tests/                     # 测试
├── .env.example               # 环境变量模板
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

需要申请的服务：

| 服务 | 用途 | 获取地址 |
|---|---|---|
| DeepSeek | LLM 推理 | https://platform.deepseek.com |
| DashScope | 千问文本嵌入 (embedding) | https://bailian.console.aliyun.com |
| SerpApi | Google 搜索 | https://serpapi.com |
| Tavily | AI 搜索（可选） | https://tavily.com |

需要本地运行的服务：

| 服务 | 用途 | 默认端口 |
|---|---|---|
| MySQL | 情景记忆持久化 | 3306 |
| Qdrant | 向量检索 | 6333 |
| Neo4j | 知识图谱（待实现） | 7687 |

### 3. 运行示例

```bash
# ReAct Agent 示例
python examples/demo1_basic_chat.py

# LangChain Function Calling 示例
python examples/demo2_langchain_tools.py
```

## 核心功能

### 记忆系统

#### 工作记忆 (WorkingMemory)

纯内存、带 TTL 的短期记忆，适用当前会话上下文。

```python
from config.memory_config import MemoryConfig
from memory.types.working import WorkingMemory
from memory.base import MemoryItem

config = MemoryConfig.from_env()
wm = WorkingMemory(config)

# 添加记忆
wm.add(MemoryItem(content="用户喜欢Python编程，常用FastAPI框架", memory_type="working", importance=0.9))

# 混合检索：DashScope 语义向量 + jieba 关键词匹配
results = wm.retrieve("Python Web框架", limit=5)
for m in results:
    print(f"[{m.id[:8]}] {m.content}")
```

#### 情景记忆 (EpisodicMemory)

MySQL 持久化 + Qdrant 向量检索，按 session 组织事件序列。

```python
from memory.types.episodic import EpisodicMemory

em = EpisodicMemory(config)

# 异步添加
await em.add(MemoryItem(
    content="团队讨论了Q3项目里程碑和资源分配方案",
    memory_type="episodic",
    importance=0.9,
    metadata={"session_id": "meeting_001", "topic": "planning"},
))

# 语义检索
results = await em.retrieve("数据库迁移性能优化", limit=5)

# 会话过滤
results = await em.retrieve("项目讨论", session_id="meeting_001")

# 重要性过滤
results = await em.retrieve("团队", min_importance=0.6)

# 会话时间线回放
timeline = await em.get_session("meeting_001")
```

检索评分公式：`(向量相似度 × 0.8 + 时间近因性 × 0.2) × 重要性权重`

#### 记忆管理器 (MemoryManager)

统一调度多种记忆类型：

```python
from memory.manager import MemoryManager

manager = MemoryManager(config, enable_episodic=True, enable_working=True)

# 异步添加
await manager.async_add("讨论了Q3里程碑", memory_type="episodic", session_id="meeting_001")

# 异步检索
results = await manager.async_search("Q3项目", memory_type="episodic")
```

### 工具注册与执行

```python
from tools import ToolExecutor
from tools.builtin import SearchTool, CalculatorTool

reg = ToolExecutor.create_with_builtins()
result = reg.execute_tool("calculator", "3 + 4 * 2")
print(result.output)  # 11
```

### 工具链编排

```python
from tools import ToolChain

chain = ToolChain("research", "search and calculate")
chain.add_step("search", "{input}", output_key="search_result")
chain.add_step("calculator", "{search_result}", output_key="final")
```

### 异步并行执行

```python
from tools.async_tool_executor import AsyncToolExecutor

tasks = [
    {"tool_name": "search", "input_data": "Beijing weather"},
    {"tool_name": "calculator", "input_data": "1024 * 8"},
]

async with AsyncToolExecutor(registry, max_workers=4) as executor:
    results = await executor.execute_tools_parallel(tasks)
```

### ReAct Agent

```python
from core.llm import MyAgent
from agents.react_agent import ReActAgent
from tools import ToolExecutor

llm = MyAgent()
registry = ToolExecutor.create_with_builtins()
agent = ReActAgent(name="assistant", llm=llm, tool_registry=registry, max_step=5)
result = agent.run("搜索最新的 AI 新闻摘要")
```

## 技术栈

| 组件 | 技术 |
|---|---|
| LLM | DeepSeek (via OpenAI-compatible API) |
| 文本嵌入 | DashScope 千问 text-embedding-v3 |
| 中文分词 | jieba |
| 关系数据库 | MySQL + SQLAlchemy 2.0 (async) |
| 向量数据库 | Qdrant (async client) |
| 图数据库 | Neo4j (待实现) |
| Agent 框架 | LangChain |
| 包管理 | uv |

## 依赖

- **Python** >= 3.11
- **LangChain** — LLM 调用抽象
- **DeepSeek** — 默认 LLM 后端
- **DashScope** — 阿里云百炼文本嵌入
- **SQLAlchemy 2.0** — MySQL ORM (async)
- **qdrant-client** — 向量检索
- **aiomysql** — MySQL 异步驱动
- **jieba** — 中文分词
- **SerpApi** — Google 搜索
- **python-dotenv** — 环境变量管理
