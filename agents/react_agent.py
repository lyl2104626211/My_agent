import re
from typing import Optional

from core.agent import Agent
from core.llm import MyAgent
from core.message import Message
from tools.registry import ToolExecutor


class ReActAgent(Agent):
    def __init__(
        self,
        name: str,
        llm: MyAgent,
        system_prompt: Optional[str|dict[str,str]] = None,
        tool_registry: Optional[ToolExecutor] = None,
        enable_tool_calling: bool = True,
        max_step: int = 5,
    ):
        super().__init__(name, llm, system_prompt, tool_registry, enable_tool_calling)
        self.tools_executor = tool_registry or ToolExecutor()
        self.tool_registry = self.tools_executor
        self.max_step = max_step
        self.max_tool_failures = max_step
        print(
            f"{self.name} 初始化完成，最大步数: {self.max_step}，"
            f"工具调用: {'启用' if self.enable_tool_calling else '禁用'}"
        )

    @property
    def history(self) -> list[str]:
        """Compatibility view backed by the parent Agent history."""
        return [message.content for message in self.get_history()]

    def run(self, query: str, **kwargs) -> str:
        current_step = 0
        consecutive_tool_failures = 0
        final_answer = ""
        self.clear_history()
        while current_step < self.max_step:
            current_step += 1
            print(f"--- 第 {current_step} 步 ---")
            history_text = (
                "\n".join(message.content for message in self.get_history())
                if self._history
                else "（无历史记录）"
            )
            prompt = self.system_prompt.format(
                question=query,
                tools=self.tools_executor.getAvailableTools(),
                history=history_text,
            )
            messages = [{"role": "user", "content": prompt}]
            response = self.llm.invoke(messages, **kwargs)
            if not response:
                print("警告: LLM 返回空响应，流程终止。")
                break

            thought, action = self._parse_output(response)
            if thought:
                print(f"[思考] {thought}")
            if not action:
                print("警告: 未能解析出有效的 Action，流程终止。")
                break
            print(f"[动作] {action}")
            tool_name, tool_input = self._parse_action(action)
            if tool_name and tool_name.lower() == "finish":
                final_answer = tool_input
                print(f"[最终答案]\n{final_answer}")
                break

            if not tool_name or not tool_input:
                observation = (
                    "工具调用格式错误。请使用 Action: 工具名[工具输入]，"
                    "例如 Calculator[(123 + 456) * 789 / 12]；"
                    "如果已经得到最终答案，请使用 Finish[最终答案]。"
                )
                print(f"[警告] {observation}")
                self.add_message(Message(content=f"Action: {action}", role="assistant"))
                self.add_message(
                    Message(content=f"观察: {observation}", role="tool")
                )
                continue

            print(f"[执行] {tool_name}[{tool_input}]")
            tool_result = self.tools_executor.executeTool(tool_name, tool_input)
            observation = f"工具输出: {tool_result.output}"
            if tool_result.success:
                consecutive_tool_failures = 0
            else:
                consecutive_tool_failures += 1
                observation = self._build_tool_failure_observation(
                    tool_result.output,
                    consecutive_tool_failures,
                )

            print(f"[观察] {observation[:200]}...")
            self.add_message(Message(content=f"Action: {action}", role="assistant"))
            self.add_message(Message(content=f"观察: {observation}", role="tool"))

        print("流程结束。")
        return final_answer

    def _build_tool_failure_observation(
        self, error_message: str, failure_count: int
    ) -> str:
        available_tools = self.tools_executor.getAvailableTools()
        guidance = (
            f"工具调用失败: {error_message}\n"
            f"这是连续第 {failure_count} 次工具调用失败。"
            "请重新检查可用工具和参数格式。\n"
            f"可用工具如下:\n{available_tools}"
        )
        if failure_count >= self.max_tool_failures:
            guidance += (
                "\n纠正建议: 停止重复同一种错误调用。"
                "请先判断任务类型，再选择最匹配的工具。"
                "如果是数学表达式计算，请使用 Calculator[表达式]，"
                "输入中只放表达式本身。"
            )
        return guidance

    def _parse_output(self, text: str):
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return None, None
