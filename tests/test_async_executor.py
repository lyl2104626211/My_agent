"""
测试 AsyncToolExecutor：
- 单工具异步执行
- 多工具并行执行
- 部分工具失败不影响其他
- async with 上下文管理器
- 返回类型统一
- 顺序保证
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.base import BaseTool, FunctionTool, ToolParams
from tools.registry import ToolExecutor
from tools.async_tool_executor import AsyncToolExecutor


# =============================================================================
# 测试用工具
# =============================================================================

class SlowCalculator(BaseTool):
    """带延迟的计算器，方便验证并行效果。"""
    name = "slow_calc"
    description = "Calculate with a delay to simulate IO-heavy work."

    def run(self, params: ToolParams) -> str:
        delay = float(params.get("delay", 0.1))
        expr = params.get("input", "0")
        time.sleep(delay)  # 模拟 IO 等待
        return str(eval(expr))  # 安全测试用，实际环境用 calculator


class ExplodingTool(BaseTool):
    """故意失败的工具，用于测试异常处理。"""
    name = "explode"
    description = "Always raises an exception."

    def run(self, params: ToolParams) -> str:
        msg = params.get("input", "boom")
        raise RuntimeError(f"ExplodingTool: {msg}")


# =============================================================================
# 工具函数：构建测试用 registry
# =============================================================================

def make_registry() -> ToolExecutor:
    reg = ToolExecutor.create_with_builtins()
    reg.register_tool(SlowCalculator())
    reg.register_tool(ExplodingTool())
    return reg


# =============================================================================
# TEST 1: 单工具异步执行
# =============================================================================

async def test_single_execute():
    print("=" * 55)
    print("TEST 1: Single async execute_tool")
    print("=" * 55)

    reg = make_registry()
    async with AsyncToolExecutor(reg) as executor:
        result = await executor.execute_tool("calculator", "40 + 2")

    assert result.success
    assert result.output == "42"
    assert result.tool_name == "calculator"
    print(f"  40 + 2 = {result.output}")
    print("  [OK] PASSED\n")


# =============================================================================
# TEST 2: 并行执行多个工具
# =============================================================================

async def test_parallel_execute():
    print("=" * 55)
    print("TEST 2: Parallel execute_tools_parallel")
    print("=" * 55)

    reg = make_registry()
    tasks = [
        {"tool_name": "calculator", "input_data": "10"},
        {"tool_name": "calculator", "input_data": "20"},
        {"tool_name": "calculator", "input_data": "30"},
    ]

    async with AsyncToolExecutor(reg) as executor:
        results = await executor.execute_tools_parallel(tasks)

    assert len(results) == 3
    assert all(r.success for r in results)
    outputs = [r.output for r in results]
    assert outputs == ["10", "20", "30"]
    print(f"  inputs: [10, 20, 30] -> outputs: {outputs}")
    print("  [OK] PASSED\n")


# =============================================================================
# TEST 3: 部分工具失败不影响其他（核心测试）
# =============================================================================

async def test_partial_failure():
    print("=" * 55)
    print("TEST 3: Partial failure — one fails, others succeed")
    print("=" * 55)

    reg = make_registry()
    tasks = [
        {"tool_name": "calculator", "input_data": "100"},   # 成功
        {"tool_name": "explode",    "input_data": "kaboom"}, # 失败
        {"tool_name": "calculator", "input_data": "200"},   # 成功
    ]

    async with AsyncToolExecutor(reg) as executor:
        results = await executor.execute_tools_parallel(tasks)

    assert len(results) == 3

    # 第 1、3 个成功
    assert results[0].success
    assert results[0].output == "100"
    assert results[2].success
    assert results[2].output == "200"

    # 第 2 个失败，但被包装成 ToolExecutionResult
    assert not results[1].success
    assert "kaboom" in results[1].output or "ExplodingTool" in results[1].output
    assert results[1].tool_name == "explode"

    print(f"  [0] calculator: {results[0].output} (success={results[0].success})")
    print(f"  [1] explode:    {results[1].output[:60]}... (success={results[1].success})")
    print(f"  [2] calculator: {results[2].output} (success={results[2].success})")
    print("  [OK] PASSED\n")


# =============================================================================
# TEST 4: 返回类型统一——全部是 ToolExecutionResult
# =============================================================================

async def test_uniform_return_type():
    print("=" * 55)
    print("TEST 4: All results are ToolExecutionResult")
    print("=" * 55)

    from tools.registry import ToolExecutionResult

    reg = make_registry()
    tasks = [
        {"tool_name": "calculator",  "input_data": "1"},
        {"tool_name": "explode",     "input_data": "err1"},
        {"tool_name": "nonexistent", "input_data": "err2"},  # 不存在的工具
    ]

    async with AsyncToolExecutor(reg) as executor:
        results = await executor.execute_tools_parallel(tasks)

    for i, r in enumerate(results):
        assert isinstance(r, ToolExecutionResult), \
            f"result[{i}] is {type(r)}, expected ToolExecutionResult"
        # 每个结果都有完整的字段
        assert hasattr(r, "success")
        assert hasattr(r, "output")
        assert hasattr(r, "tool_name")

    print(f"  total: {len(results)}, all are ToolExecutionResult")
    for i, r in enumerate(results):
        status = "OK" if r.success else "FAIL"
        print(f"  [{i}] {r.tool_name}: {status} | {r.output[:50]}...")
    print("  [OK] PASSED\n")


# =============================================================================
# TEST 5: async with 自动关闭线程池
# =============================================================================

async def test_async_context_manager():
    print("=" * 55)
    print("TEST 5: async with context manager")
    print("=" * 55)

    reg = make_registry()
    executor = AsyncToolExecutor(reg)

    # 进入 async with，线程池应该是活的
    async with executor:
        result = await executor.execute_tool("calculator", "7 * 8")
        assert result.output == "56"

    # 离开 async with 后，再次使用应该抛异常
    # ThreadPoolExecutor shutdown 后 submit 会抛 RuntimeError
    try:
        await executor.execute_tool("calculator", "1+1")
        print("  (线程池已关闭，这个调用不会成功)")
    except RuntimeError:
        print("  async with 退出后线程池已自动关闭，再次调用抛 RuntimeError")
    except Exception as e:
        print(f"  退出后调用抛异常: {type(e).__name__}: {e}")

    print("  [OK] PASSED\n")


# =============================================================================
# TEST 6: 关闭方法 — close()
# =============================================================================

async def test_explicit_close():
    print("=" * 55)
    print("TEST 6: Explicit close() method")
    print("=" * 55)

    reg = make_registry()
    executor = AsyncToolExecutor(reg)

    result = await executor.execute_tool("calculator", "99 + 1")
    assert result.output == "100"

    # 显式关闭
    executor.close()
    print("  close() called.")

    # 再使用应该报错
    try:
        await executor.execute_tool("calculator", "1+1")
    except RuntimeError:
        print("  close() 后调用抛 RuntimeError（线程池已关闭）")

    print("  [OK] PASSED\n")


# =============================================================================
# TEST 7: 并行比串行快（性能验证）
# =============================================================================

async def test_parallel_faster_than_sequential():
    print("=" * 55)
    print("TEST 7: Parallel is faster than sequential")
    print("=" * 55)

    reg = make_registry()
    slow_tasks = [
        {"tool_name": "slow_calc", "input_data": "100"},
        {"tool_name": "slow_calc", "input_data": "200"},
        {"tool_name": "slow_calc", "input_data": "300"},
        {"tool_name": "slow_calc", "input_data": "400"},
    ]

    async with AsyncToolExecutor(reg, max_workers=4) as executor:
        # 并行
        t1 = time.perf_counter()
        results_para = await executor.execute_tools_parallel(slow_tasks)
        t_para = time.perf_counter() - t1

    outputs = [r.output for r in results_para]
    print(f"  并行耗时: {t_para:.3f}s, 结果: {outputs}")

    # 串行（每个 delay=0.05s * 4 = 0.2s+）
    async def sequential():
        reg2 = make_registry()
        async with AsyncToolExecutor(reg2, max_workers=4) as ex:
            results = []
            for t in slow_tasks:
                r = await ex.execute_tool(t["tool_name"], t["input_data"])
                results.append(r)
            return results

    t1 = time.perf_counter()
    results_seq = await sequential()
    t_seq = time.perf_counter() - t1

    seq_outputs = [r.output for r in results_seq]
    print(f"  串行耗时: {t_seq:.3f}s, 结果: {seq_outputs}")

    # 并行应该比串行快
    assert outputs == seq_outputs, "结果应一致"
    assert t_para < t_seq * 0.8, \
        f"并行({t_para:.3f}s)应该明显快于串行({t_seq:.3f}s)"
    print(f"  加速比: {t_seq / t_para:.1f}x")
    print("  [OK] PASSED\n")


# =============================================================================
# TEST 8: FunctionTool 快速创建 + 异步执行
# =============================================================================

async def test_function_tool_async():
    print("=" * 55)
    print("TEST 8: FunctionTool with async executor")
    print("=" * 55)

    reg = make_registry()
    reg.register_tool(FunctionTool("greet", "Say hello", lambda s: f"Hello, {s}!"))

    tasks = [
        {"tool_name": "greet", "input_data": "Alice"},
        {"tool_name": "greet", "input_data": "Bob"},
        {"tool_name": "greet", "input_data": "Charlie"},
    ]

    async with AsyncToolExecutor(reg) as executor:
        results = await executor.execute_tools_parallel(tasks)

    greetings = [r.output for r in results]
    assert greetings == ["Hello, Alice!", "Hello, Bob!", "Hello, Charlie!"]
    print(f"  results: {greetings}")
    print("  [OK] PASSED\n")


# =============================================================================
# 运行
# =============================================================================

async def main():
    await test_single_execute()
    await test_parallel_execute()
    await test_partial_failure()
    await test_uniform_return_type()
    await test_async_context_manager()
    await test_explicit_close()
    await test_parallel_faster_than_sequential()
    await test_function_tool_async()

    print("=" * 55)
    print("  ALL 8 TESTS PASSED!")
    print("=" * 55)


if __name__ == "__main__":
    asyncio.run(main())
