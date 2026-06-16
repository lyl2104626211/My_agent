from __future__ import annotations

from typing import Any, Dict, Optional

from tools.base import BaseTool
from tools.registry import ToolExecutor


class ToolChain:
    """工具链 —— 按顺序执行一组工具。

    每个步骤引用一个工具名称，执行时从 ToolExecutor 中查找对应工具。
    步骤之间通过 ``{变量名}`` 模板传递数据。

    Usage::

        chain = ToolChain("my_chain", "示例链")
        chain.add_step("calculator", "{input}", output_key="result")
        # 也可直接传入工具实例，注册链时自动注册到 registry：
        chain.add_step("my_tool", "{result}", tool=MyTool())
    """

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self.chain: list[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 构建链
    # ------------------------------------------------------------------

    def add_step(
        self,
        tool_name: str,
        input_template: str,
        output_key: Optional[str] = None,
        tool: Optional[BaseTool] = None,
    ) -> None:
        """添加一个工具执行步骤。

        Args:
            tool_name:   工具名称，执行时从 registry 中按名称查找。
            input_template: 输入模板，支持 ``{变量名}`` 占位符，
                           执行时从上下文中替换。``{input}`` 为初始输入。
            output_key:  结果存入上下文的键名，默认 ``step_N_result``。
            tool:        可选的工具实例。传入后，链注册时会自动将该工具
                         注册到 ToolExecutor 中（无需手动注册）。
        """
        step: Dict[str, Any] = {
            "tool_name": tool_name,
            "input_template": input_template,
            "output_key": output_key or f"step_{len(self.chain)}_result",
        }
        if tool is not None:
            step["tool"] = tool
        self.chain.append(step)

    # ------------------------------------------------------------------
    # 收集待注册工具
    # ------------------------------------------------------------------

    def collect_tools(self) -> list[BaseTool]:
        """收集链中携带的工具实例（用于自动注册）。"""
        tools: list[BaseTool] = []
        seen: set[str] = set()
        for step in self.chain:
            t = step.get("tool")
            if t is not None and t.name not in seen:
                tools.append(t)
                seen.add(t.name)
        return tools

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------

    def execute(
        self,
        registry: ToolExecutor,
        initial_input: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """执行工具链。

        Args:
            registry:      工具执行器（包含已注册的工具）。
            initial_input: 初始输入文本，对应模板中的 ``{input}``。
            context:       额外的上下文字典，可在模板中引用。

        Returns:
            最后一步的输出结果。
        """
        context = dict(context or {})
        context["input"] = initial_input

        print(f"[CHAIN] 开始执行工具链: {self.name}")

        for i, step in enumerate(self.chain, 1):
            tool_name = step["tool_name"]
            input_template = step["input_template"]
            output_key = step["output_key"]

            # 替换模板中的变量
            try:
                tool_input = input_template.format(**context)
            except KeyError as e:
                return f"[ERROR] 工具链执行失败: 模板变量 {e} 未找到"

            print(f"  步骤 {i}: 使用 {tool_name} 处理 '{tool_input[:50]}...'")

            # 执行工具
            result = registry.execute_tool(tool_name, tool_input)
            context[output_key] = result.output

            print(f"  [OK] 步骤 {i} 完成，结果长度: {len(result.output)} 字符")

        # 返回最后一步的结果
        final_result = context[self.chain[-1]["output_key"]]
        print(f"[DONE] 工具链 '{self.name}' 执行完成")
        return final_result
