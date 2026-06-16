"""
测试工具系统：ToolExecutor、ToolChain、ToolChainManager。

覆盖场景：
- 工厂方法创建注册器
- 内置工具（calculator）
- 自定义工具 + 链自动注册
- 多步骤链执行 + 变量传递
- 快捷注册方法
- 工具不存在的错误处理
- FunctionTool 快速创建
"""

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.base import BaseTool, FunctionTool, ToolParams
from tools.registry import ToolExecutor
from tools.tool_chain import ToolChain
from tools.tool_chain_manager import ToolChainManager


# =============================================================================
# 自定义测试工具
# =============================================================================

class PrefixTool(BaseTool):
    """给输入加前缀。"""
    name = "add_prefix"
    description = "Add a prefix to the input text."

    def run(self, params: ToolParams) -> str:
        prefix = params.get("prefix", "[PREFIX] ")
        text = params.get("input", "")
        return f"{prefix}{text}"


class SuffixTool(BaseTool):
    """给输入加后缀。"""
    name = "add_suffix"
    description = "Add a suffix to the input text."

    def run(self, params: ToolParams) -> str:
        suffix = params.get("suffix", " [SUFFIX]")
        text = params.get("input", "")
        return f"{text}{suffix}"


class CountTool(BaseTool):
    """统计输入字符数。"""
    name = "count_chars"
    description = "Count characters in the input."

    def run(self, params: ToolParams) -> str:
        text = params.get("input", "")
        return str(len(text))


# =============================================================================
# 测试 1: ToolExecutor.create_with_builtins()
# =============================================================================

def test_create_with_builtins():
    print("=" * 55)
    print("TEST 1: ToolExecutor.create_with_builtins()")
    print("=" * 55)

    reg = ToolExecutor.create_with_builtins()
    tools = list(reg.tools.keys())

    assert "search" in tools, "search should be registered"
    assert "calculator" in tools, "calculator should be registered"
    print(f"  builtin tools: {tools}")
    print("  [OK] PASSED\n")


# =============================================================================
# 测试 2: 计算器工具
# =============================================================================

def test_calculator():
    print("=" * 55)
    print("TEST 2: Calculator tool")
    print("=" * 55)

    reg = ToolExecutor.create_with_builtins()

    cases = [
        ("3 + 4 * 2", "11"),
        ("(10 - 3) * 5", "35"),
        ("2 ** 10", "1024"),
        ("100 / 3", "33.333333333333336"),
    ]

    for expr, expected in cases:
        result = reg.execute_tool("calculator", expr)
        assert result.success, f"calculator should succeed for: {expr}"
        assert result.output == expected, f"{expr}: expected {expected}, got {result.output}"
        print(f"  {expr} = {result.output}")

    print("  [OK] PASSED\n")


# =============================================================================
# 测试 3: ToolChain.add_step 携带工具实例 + 自动注册
# =============================================================================

def test_chain_with_embedded_tools():
    print("=" * 55)
    print("TEST 3: Chain with embedded tools (auto-register)")
    print("=" * 55)

    manager = ToolChainManager()
    print(f"  before register: {manager.list_tools()}")

    # 构建链时把工具实例塞进去
    chain = ToolChain("text_decorator", "decorate text with prefix + suffix")
    chain.add_step("add_prefix", "{input}", tool=PrefixTool())
    chain.add_step("add_suffix", "{step_0_result}", tool=SuffixTool())

    # 注册链 — 工具自动注册
    manager.register_chain(chain)
    print(f"  after register:  {manager.list_tools()}")

    assert "add_prefix" in manager.list_tools()
    assert "add_suffix" in manager.list_tools()

    result = manager.execute_chain("text_decorator", "hello")
    assert result == "[PREFIX] hello [SUFFIX]", f"unexpected result: {result}"
    print(f"  'hello' -> '{result}'")
    print("  [OK] PASSED\n")


# =============================================================================
# 测试 4: 多步骤链 + 步骤间变量引用
# =============================================================================

def test_multi_step_variable_passing():
    print("=" * 55)
    print("TEST 4: Multi-step chain with variable passing")
    print("=" * 55)

    # 链: 加前缀 -> 统计字符 -> 把字符数乘以2（需要3步）
    chain = ToolChain("process_pipeline", "prefix -> count -> double")

    chain.add_step(
        "add_prefix", "{input}",
        output_key="prefixed",
        tool=PrefixTool(),
    )
    chain.add_step(
        "count_chars", "{prefixed}",
        output_key="count",
        tool=CountTool(),
    )
    # 第三步：用内置 calculator 算 count * 2
    chain.add_step(
        "calculator", "{count} * 2",
        output_key="doubled",
    )

    manager = ToolChainManager()
    manager.register_chain(chain)

    # hello(5) + prefix(9) = 14 chars -> 14 * 2 = 28
    result = manager.execute_chain("process_pipeline", "hello")
    assert result == "28", f"expected '28', got '{result}'"
    print(f"  'hello' -> prefix -> count_chars -> *2 = {result}")
    print("  [OK] PASSED\n")


# =============================================================================
# 测试 5: ToolChainManager 不传 registry 自动初始化
# =============================================================================

def test_manager_auto_init():
    print("=" * 55)
    print("TEST 5: ToolChainManager auto-init (no registry)")
    print("=" * 55)

    manager = ToolChainManager()  # 啥也不传
    tools = manager.list_tools()

    assert "search" in tools
    assert "calculator" in tools
    print(f"  auto-initialized tools: {tools}")

    # 注册一条只用内置工具的链
    chain = ToolChain("calc_only", "just calculate")
    chain.add_step("calculator", "{input}")
    manager.register_chain(chain)

    result = manager.execute_chain("calc_only", "100 + 200")
    assert result == "300", f"expected 300, got {result}"
    print(f"  100 + 200 = {result}")
    print("  [OK] PASSED\n")


# =============================================================================
# 测试 6: manager.register_tool 快捷方法
# =============================================================================

def test_manager_register_tool_shortcut():
    print("=" * 55)
    print("TEST 6: manager.register_tool() shortcut")
    print("=" * 55)

    manager = ToolChainManager()

    # 用快捷方法注册
    manager.register_tool(PrefixTool())
    assert "add_prefix" in manager.list_tools()

    # 链只管引用工具名（不用再传 tool= 了）
    chain = ToolChain("prefix_only", "just add prefix")
    chain.add_step("add_prefix", "{input}")
    manager.register_chain(chain)

    result = manager.execute_chain("prefix_only", "world")
    assert result == "[PREFIX] world"
    print(f"  'world' -> '{result}'")
    print("  [OK] PASSED\n")


# =============================================================================
# 测试 7: 工具不存在的错误处理
# =============================================================================

def test_tool_not_found():
    print("=" * 55)
    print("TEST 7: Tool not found error handling")
    print("=" * 55)

    manager = ToolChainManager()
    chain = ToolChain("bad_chain", "uses nonexistent tool")
    chain.add_step("nonexistent_tool", "{input}")
    manager.register_chain(chain)

    result = manager.execute_chain("bad_chain", "hello")
    assert "does not exist" in result or "nonexistent_tool" in result
    print(f"  error: {result[:80]}...")
    print("  [OK] PASSED (正确报错)\n")


# =============================================================================
# 测试 8: FunctionTool 快速创建工具
# =============================================================================

def test_function_tool():
    print("=" * 55)
    print("TEST 8: FunctionTool quick creation")
    print("=" * 55)

    def reverse_text(s: str) -> str:
        return s[::-1]

    manager = ToolChainManager()
    manager.register_tool(FunctionTool("reverse", "Reverse text", reverse_text))

    chain = ToolChain("reverse_chain", "reverse the input")
    chain.add_step("reverse", "{input}")
    manager.register_chain(chain)

    result = manager.execute_chain("reverse_chain", "abcdef")
    assert result == "fedcba", f"expected fedcba, got {result}"
    print(f"  'abcdef' -> '{result}'")
    print("  [OK] PASSED\n")


# =============================================================================
# 测试 9: 工具名冲突（同名覆盖）
# =============================================================================

def test_tool_name_conflict():
    print("=" * 55)
    print("TEST 9: Tool name conflict (overwrite)")
    print("=" * 55)

    manager = ToolChainManager()

    # 第一次注册
    manager.register_tool(PrefixTool())  # 返回 "[PREFIX] xxx"

    # 覆盖注册（同名 add_prefix，返回不同内容）
    class CustomPrefixTool(BaseTool):
        name = "add_prefix"
        description = "Custom prefix"
        def run(self, params):
            return f"CUSTOM:{params.get('input','')}"

    manager.register_tool(CustomPrefixTool())

    chain = ToolChain("test_conflict", "test")
    chain.add_step("add_prefix", "{input}")
    manager.register_chain(chain)

    result = manager.execute_chain("test_conflict", "hello")
    # 应该用后来注册的 CustomPrefixTool
    assert result == "CUSTOM:hello", f"expected CUSTOM:hello, got {result}"
    print(f"  'hello' -> '{result}' (使用了覆盖后的工具)")
    print("  [OK] PASSED\n")


# =============================================================================
# 测试 10: execute_tool 返回 ToolExecutionResult
# =============================================================================

def test_execution_result():
    print("=" * 55)
    print("TEST 10: ToolExecutionResult structure")
    print("=" * 55)

    reg = ToolExecutor.create_with_builtins()

    # 成功的执行
    r = reg.execute_tool("calculator", "42")
    assert r.success
    assert r.output == "42"
    assert r.tool_name == "calculator"
    print(f"  success: {r}")

    # 失败的工具名
    r = reg.execute_tool("not_exist", "hello")
    assert not r.success
    assert "does not exist" in r.output
    print(f"  failure: tool_name={r.tool_name}, output={r.output[:50]}...")

    # 计算器对非法输入的报错
    r = reg.execute_tool("calculator", "import os")
    assert not r.success  # 因为输出以 "错误:" 开头
    print(f"  invalid expr: output={r.output[:50]}...")

    print("  [OK] PASSED\n")


# =============================================================================
# 运行所有测试
# =============================================================================

if __name__ == "__main__":
    test_create_with_builtins()
    test_calculator()
    test_chain_with_embedded_tools()
    test_multi_step_variable_passing()
    test_manager_auto_init()
    test_manager_register_tool_shortcut()
    test_tool_not_found()
    test_function_tool()
    test_tool_name_conflict()
    test_execution_result()

    print("=" * 55)
    print("  ALL 10 TESTS PASSED!")
    print("=" * 55)
