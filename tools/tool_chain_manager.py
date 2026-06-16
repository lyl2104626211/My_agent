from __future__ import annotations

from typing import Any, Dict, List, Optional

from tools.base import BaseTool
from tools.registry import ToolExecutor
from tools.tool_chain import ToolChain


class ToolChainManager:
    """工具链管理器 —— 管理多个工具链的注册和执行。

    如果不传入 registry，会自动创建一个注册了所有内置工具的 ToolExecutor。

    Usage::

        # 方式1：自动初始化（推荐）
        manager = ToolChainManager()

        # 方式2：传入自定义注册器
        registry = ToolExecutor.create_with_builtins()
        registry.register_tool(my_custom_tool)
        manager = ToolChainManager(registry)

        # 方式3：链自带工具，注册链时自动注册（最省事）
        chain = ToolChain("my_chain", "...")
        chain.add_step("my_tool", "{input}", tool=MyCustomTool())
        manager.register_chain(chain)  # MyCustomTool 自动注册到 registry
    """

    def __init__(self, registry: Optional[ToolExecutor] = None) -> None:
        """
        Args:
            registry: 工具执行器。为 None 时自动创建并注册内置工具。
        """
        self.registry: ToolExecutor = registry or ToolExecutor.create_with_builtins()
        self.chains: Dict[str, ToolChain] = {}

    # ------------------------------------------------------------------
    # 工具管理
    # ------------------------------------------------------------------

    def register_tool(self, tool: BaseTool) -> None:
        """快捷方法：向内部 registry 注册一个工具。"""
        self.registry.register_tool(tool)

    def remove_tool(self, name: str) -> None:
        """快捷方法：从内部 registry 移除一个工具。"""
        self.registry.remove_tool(name)

    # ------------------------------------------------------------------
    # 工具链管理
    # ------------------------------------------------------------------
    def register_chain(self, chain: ToolChain) -> None:
        """注册工具链。同时自动注册链中携带的工具实例。"""
        # 先注册链中自带的工具（如果有）
        for tool in chain.collect_tools():
            self.registry.register_tool(tool)

        self.chains[chain.name] = chain
        print(f"[OK] 工具链 '{chain.name}' 已注册")

    def execute_chain(
        self,
        chain_name: str,
        input_data: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """执行指定的工具链。

        Args:
            chain_name: 工具链名称。
            input_data: 初始输入，对应模板中的 ``{input}``。
            context:    额外上下文，可在步骤模板中引用。

        Returns:
            最后一步的输出结果。
        """
        if chain_name not in self.chains:
            return f"[ERROR] 工具链 '{chain_name}' 不存在"

        chain = self.chains[chain_name]
        return chain.execute(self.registry, input_data, context)

    def list_chains(self) -> List[str]:
        """列出所有已注册的工具链名称。"""
        return list(self.chains.keys())

    def list_tools(self) -> List[str]:
        """列出所有已注册的工具名称。"""
        return list(self.registry.tools.keys())


# ======================================================================
# 预置工具链
# ======================================================================

def create_research_chain() -> ToolChain:
    """创建一个研究工具链：搜索 -> 计算"""
    chain = ToolChain(
        name="research_and_calculate",
        description="搜索信息并进行相关计算",
    )

    # 步骤1：搜索信息
    chain.add_step(
        tool_name="search",
        input_template="{input}",
        output_key="search_result",
    )

    # 步骤2：基于搜索结果进行计算
    chain.add_step(
        tool_name="calculator",
        input_template="{search_result}",
        output_key="calculation_result",
    )

    return chain


# ======================================================================
# 快速启动
# ======================================================================

if __name__ == "__main__":
    # 一行初始化：manager + 内置工具 + 预置链 全部就绪
    manager = ToolChainManager()
    manager.register_chain(create_research_chain())

    print(f"工具: {manager.list_tools()}")
    print(f"工具链: {manager.list_chains()}")

    result = manager.execute_chain("research_and_calculate", "1 + 1")
    print(f"\n最终结果: {result}")
