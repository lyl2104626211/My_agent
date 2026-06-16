
import asyncio
import concurrent.futures
from typing import Dict, Any, List
from tools.registry import ToolExecutor
from tools.base import ToolParams
from tools.registry import ToolExecutionResult
class AsyncToolExecutor:
    def __init__(self, tool_registry: ToolExecutor,max_workers: int = 4) -> None:
        self.tool_registry = tool_registry
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    async def execute_tool(self, name: str, tool_input: ToolParams | str) :
        loop = asyncio.get_running_loop()

        def _execute_tool():
            return self.tool_registry.execute_tool(name, tool_input)
        return await loop.run_in_executor(self.executor, _execute_tool)
    async def execute_tools_parallel(
        self, tasks: List[Dict[str, str]]
    ) -> List[ToolExecutionResult]:
        """并行执行多个工具。

        单个工具失败不会影响其他工具，异常会被捕获并以
        ToolExecutionResult(success=False) 的形式返回。

        Args:
            tasks: 工具任务列表，每项包含 ``tool_name`` 和 ``input_data``。

        Returns:
            与 tasks 顺序一致的结果列表。
        """
        coroutines = []
        for task in tasks:
            coroutines.append(
                self.execute_tool(task["tool_name"], task["input_data"])
            )
        results = await asyncio.gather(*coroutines, return_exceptions=True)

        # 把异常包装成 ToolExecutionResult，保持返回类型统一
        wrapped: List[ToolExecutionResult] = []
        for i, r in enumerate(results):
            if isinstance(r, BaseException):
                wrapped.append(
                    ToolExecutionResult(
                        success=False,
                        output=f"Tool execution failed: {r}",
                        tool_name=tasks[i].get("tool_name", "unknown"),
                        tool_input={"input": tasks[i].get("input_data", "")},
                    )
                )
            else:
                wrapped.append(r)

        print(f"[OK] {len(tasks)} tool task(s) completed.")
        return wrapped

    # ------------------------------------------------------------------
    # 资源管理
    # ------------------------------------------------------------------

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self) -> None:
        """关闭线程池，释放资源。"""
        self.executor.shutdown(wait=True)

    def __del__(self):
        """GC 兜底——不依赖此方法做清理，请使用 async with 或 close()。"""
        try:
            self.executor.shutdown(wait=False)
        except Exception:
            pass  # 解释器退出时模块可能已被清理，忽略所有错误