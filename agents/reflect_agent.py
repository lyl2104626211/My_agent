from typing import Optional

from core.agent import Agent
from core.llm import MyAgent
from core.memory import Memory
from tools.registry import ToolExecutor


DEFAULT_PROMPTS = {
    "initial": "你是 Python 专家，请根据任务编写代码：{task}",
    "reflect": "请检查代码的算法效率。\n任务：{task}\n代码：{content}",
    "refine": (
        "请根据反馈优化代码。\n"
        "任务：{task}\n"
        "上一版代码：{last_code_attempt}\n"
        "反馈：{feedback}"
    ),
}


class ReflectAgent(Agent):
    def __init__(
        self,
        name: str,
        llm: MyAgent,
        system_prompt: Optional[dict[str, str]] = None,
        tool_registry: Optional[ToolExecutor] = None,
        enable_tool_calling: bool = True,
        memory: Optional[Memory] = None,
        max_iterations: int = 3,
    ):
        super().__init__(name, llm, system_prompt, tool_registry, enable_tool_calling)
        self.memory = memory or Memory()
        self.max_iterations = max_iterations
        self.prompts = system_prompt or DEFAULT_PROMPTS
        print(
            f"{name} 初始化完成，工具调用: "
            f"{'启用' if self.enable_tool_calling else '禁用'}"
        )

    def _get_response(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        response = self.llm.invoke(messages)
        return response.strip()

    def run(self, query: str) -> str:
        self.clear_history()
        self.memory.clear()
        print(f"\n--- 开始处理任务 ---\n任务: {query}")

        print("\n--- 正在进行初始尝试 ---")
        initial_prompt = self.prompts.get("initial", DEFAULT_PROMPTS["initial"])
        initial_response = self._get_response(initial_prompt.format(task=query))
        print(f"初始尝试结果:\n{initial_response}")
        self.memory.add_record("execution", initial_response)
        print("\n--- 初始尝试完成 ---")

        final_result = initial_response
        for i in range(self.max_iterations):
            print(f"\n--- 迭代 {i + 1} ---")
            last_code = self.memory.get_last_execution()
            if not last_code:
                print("没有找到上一轮执行记录，无法继续反思。")
                break

            reflect_prompt = self.prompts.get("reflect", DEFAULT_PROMPTS["reflect"])
            feedback = self._get_response(
                reflect_prompt.format(task=query, content=last_code, code=last_code)
            )
            print(f"评审反馈:\n{feedback}")
            self.memory.add_record("reflection", feedback)

            if "无需改进" in feedback:
                print("当前结果无需进一步优化。")
                final_result = last_code
                break

            refine_prompt = self.prompts.get("refine", DEFAULT_PROMPTS["refine"])
            refined_code = self._get_response(
                refine_prompt.format(
                    task=query,
                    last_code_attempt=last_code,
                    content=last_code,
                    feedback=feedback,
                )
            )
            print(f"优化后结果:\n{refined_code}")
            self.memory.add_record("execution", refined_code)
            final_result = refined_code

        print("\n--- 任务完成 ---")
        return final_result
