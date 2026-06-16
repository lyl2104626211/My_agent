"""验证工具系统改造后的功能。"""
import sys
sys.path.insert(0, r"c:\Users\21046\Desktop\llm_study")

from tools.base import BaseTool, ToolParams

# =============================================================
# 自定义工具（模拟用户场景）
# =============================================================

class UpperCaseTool(BaseTool):
    name = "uppercase"
    description = "将输入文本转为大写"

    def run(self, params: ToolParams) -> str:
        text = params.get("input", "")
        return str(text).upper()


class ReverseTool(BaseTool):
    name = "reverse"
    description = "反转输入文本"

    def run(self, params: ToolParams) -> str:
        text = params.get("input", "")
        return str(text)[::-1]


# =============================================================
# 1. ToolExecutor.create_with_builtins()
# =============================================================
from tools.registry import ToolExecutor

print("=== 1. ToolExecutor.create_with_builtins() ===")
reg = ToolExecutor.create_with_builtins()
print(f"已注册工具: {list(reg.tools.keys())}")

# =============================================================
# 2. 计算器可用
# =============================================================
print("\n=== 2. 计算器 ===")
result = reg.execute_tool("calculator", "3 + 4 * 2")
print(f"3 + 4 * 2 = {result.output} (success={result.success})")

# =============================================================
# 3. ToolChainManager 自动初始化
# =============================================================
from tools.tool_chain_manager import ToolChainManager, create_research_chain
from tools.tool_chain import ToolChain

print("\n=== 3. ToolChainManager 自动初始化 ===")
manager = ToolChainManager()
print(f"内置工具: {manager.list_tools()}")

# =============================================================
# 4. ToolChain.add_step 携带自定义工具（自动注册）
# =============================================================
print("\n=== 4. 链携带自定义工具，自动注册 ===")
chain = ToolChain("text_pipeline", "大写 -> 反转")
chain.add_step("uppercase", "{input}", tool=UpperCaseTool())  # 自带工具！
chain.add_step("reverse", "{step_0_result}", tool=ReverseTool())

manager.register_chain(chain)  # 注册链时自动注册 uppercase、reverse
print(f"注册后工具列表: {manager.list_tools()}")

# =============================================================
# 5. 执行自定义工具链
# =============================================================
print("\n=== 5. 执行 text_pipeline ===")
result = manager.execute_chain("text_pipeline", "hello world")
print(f"最终结果: {result}")
assert result == "DLROW OLLEH", f"预期 DLROW OLLEH，实际 {result}"

# =============================================================
# 6. 执行预置工具链（search -> calculator）
# =============================================================
print("\n=== 6. 预置工具链 research_and_calculate ===")
manager.register_chain(create_research_chain())
result = manager.execute_chain("research_and_calculate", "10 * 5")
print(f"最终结果（前100字符）: {result[:100]}...")

# =============================================================
# 7. register_tool 快捷方法
# =============================================================
print("\n=== 7. manager.register_tool 快捷方法 ===")
class EchoTool(BaseTool):
    name = "echo"
    description = "回显输入"
    def run(self, params):
        return str(params.get("input", ""))
manager.register_tool(EchoTool())
assert "echo" in manager.list_tools()
print("register_tool 快捷方法正常")

# =============================================================
# 8. 顶层导入
# =============================================================
from tools import ToolChain as TC, ToolChainManager as TCM, ToolExecutor as TE
print("\n=== 8. from tools import ... 全部成功 ===")

print("\n[OK] 所有验证通过!")
