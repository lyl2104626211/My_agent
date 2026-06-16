from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from tools.base import BaseTool, FunctionTool, ToolParams


@dataclass
class ToolExecutionResult:
    success: bool
    output: str
    tool_name: str
    tool_input: ToolParams


class ToolExecutor:
    def __init__(self) -> None:
        self.tools: dict[str, BaseTool] = {}
    # ------------------------------------------------------------------
    # 工厂方法
    # ------------------------------------------------------------------
    @classmethod
    def create_with_builtins(cls, **kwargs: Any) -> ToolExecutor:
        """创建并返回一个已注册所有内置工具的 ToolExecutor。

        内置工具包括:
        - search:      智能混合搜索引擎（Tavily + SerpApi）
        - calculator:  安全数学表达式计算器

        Args:
            **kwargs: 传递给内置工具构造函数的参数。
                      例如 search_backend=\"tavily\", tavily_key=\"...\"
        """
        from tools.builtin.calculator import CalculatorTool
        from tools.builtin.search import SearchTool

        executor = cls()

        # -- 注册搜索工具 --
        search_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("backend", "tavily_key", "serpapi_key")
        }
        executor.register_tool(SearchTool(**search_kwargs))

        # -- 注册计算器工具 --
        executor.register_tool(CalculatorTool())

        return executor

    def register_tool(self, tool: BaseTool) -> None:
        if tool.name in self.tools:
            print(f"Warning: tool '{tool.name}' already exists and will be overwritten.")
        self.tools[tool.name] = tool
        print(f"[OK] Tool '{tool.name}' registered.")

    def registerTool(
        self,
        name: str,
        description: str,
        func: Callable[[Any], Any],
    ) -> None:
        self.register_tool(FunctionTool(name, description, func))

    def get_tool(self, name: str) -> BaseTool | None:
        return self.tools.get(name)

    def getTool(self, name: str) -> Callable[[ToolParams], str] | None:
        tool = self.get_tool(name)
        if not tool:
            return None
        return lambda tool_input: tool.run(self._normalize_tool_input(tool_input))

    def execute_tool(self, name: str, tool_input: ToolParams | str) -> ToolExecutionResult:
        params = self._normalize_tool_input(tool_input)
        tool = self.get_tool(name)
        if not tool:
            return ToolExecutionResult(
                success=False,
                output=(
                    f"Warning: tool {name} does not exist. Available tools: "
                    f"{', '.join(self.tools.keys()) or 'none'}."
                ),
                tool_name=name,
                tool_input=params,
            )

        try:
            output = str(tool.run(params))
        except Exception as exc:
            return ToolExecutionResult(
                success=False,
                output=f"Tool {name} failed: {exc}",
                tool_name=name,
                tool_input=params,
            )

        is_error = output.startswith(("Error:", "Warning:", "错误:", "警告:"))
        return ToolExecutionResult(
            success=not is_error,
            output=output,
            tool_name=name,
            tool_input=params,
        )

    def executeTool(self, name: str, tool_input: ToolParams | str) -> ToolExecutionResult:
        return self.execute_tool(name, tool_input)

    def get_tools_description(self) -> str:
        if not self.tools:
            return ""

        return "\n".join(
            f"- {name}: {tool.description}"
            for name, tool in self.tools.items()
        )

    def getAvailableTools(self) -> str:
        return self.get_tools_description()

    def _normalize_tool_input(self, tool_input: ToolParams | str) -> ToolParams:
        if isinstance(tool_input, dict):
            return tool_input
        return {"input": tool_input}
    
    def remove_tool(self, name: str) -> None:
        if name in self.tools:
            self.tools.pop(name, None)
            print(f"Tool '{name}' removed.")
        else:
            print(f"Warning: tool '{name}' 不存在.")
        
