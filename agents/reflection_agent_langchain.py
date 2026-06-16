from typing import Optional

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage

from my_agent import MyAgent


INITIAL_PROMPT_TEMPLATE = """
你是一位资深的 Python 程序员。请根据以下要求，编写一个 Python 函数。
你的代码必须包含完整的函数签名、文档字符串，并遵守 PEP 8 编码规范。

要求: {task}

请直接输出代码，不要包含任何额外的解释。
"""

REFLECT_PROMPT_TEMPLATE = """
你是一位极其严格的代码评审专家和资深算法工程师，对代码性能有极致要求。
你的任务是审查以下 Python 代码，并专注于找出其在 <strong>算法效率</strong> 上的主要瓶颈。

# 原始任务:
{task}

# 待审查的代码:
```python
{code}
```

请分析该代码的时间复杂度，并思考是否存在一种 <strong>算法上更优</strong> 的解决方案来显著提升性能。
如果存在，请清晰指出当前算法的不足，并提出具体、可行的改进算法建议。
如果代码在算法层面已经达到最优，才能回答“无须改进”。

请直接输出你的反馈，不要包含任何额外的解释。
"""

REFINE_PROMPT_TEMPLATE = """
你是一位资深的 Python 程序员。你正在根据一位代码评审专家的反馈来优化你的代码。

# 原始任务:
{task}

# 你上一轮尝试的代码:
```python
{last_code_attempt}
```

# 评审员的反馈:
{feedback}

请根据评审员的反馈，生成一个优化后的新版本代码。
你的代码必须包含完整的函数签名、文档字符串，并遵守 PEP 8 编码规范。

请直接输出优化后的代码，不要包含任何额外的解释。
"""


class LangChainReflectionMemory:
    """Use LangChain's in-memory chat history to store reflection records."""

    def __init__(self) -> None:
        self.chat_history = InMemoryChatMessageHistory()

    def add_record(self, record_type: str, content: str) -> None:
        message = AIMessage(
            content=content,
            additional_kwargs={"record_type": record_type},
        )
        self.chat_history.add_message(message)
        print(f"记忆已更新，新增一条 '{record_type}' 记录。")

    def get_last_execution(self) -> Optional[str]:
        for message in reversed(self.chat_history.messages):
            if message.additional_kwargs.get("record_type") == "execution":
                return str(message.content)
        return None

    def get_trajectory(self) -> str:
        trajectory_parts = []
        for message in self.chat_history.messages:
            record_type = message.additional_kwargs.get("record_type")
            if record_type == "execution":
                trajectory_parts.append(f"--- 上一轮尝试（代码）---\n{message.content}")
            elif record_type == "reflection":
                trajectory_parts.append(f"--- 评审员反馈 ---\n{message.content}")
        return "\n\n".join(trajectory_parts)

    def clear(self) -> None:
        self.chat_history.clear()


class ReflectAgentLangChain:
    def __init__(
        self,
        llm_client: MyAgent,
        memory: Optional[LangChainReflectionMemory] = None,
        max_iterations: int = 5,
    ) -> None:
        self.memory = memory or LangChainReflectionMemory()
        self.llm_client = llm_client
        self.max_iterations = max_iterations

    def _get_response(self, prompt: str) -> str:
        response = self.llm_client.think(prompt)
        return response.strip()

    def run(self, query: str) -> str:
        print(f"\n--- 开始处理任务 ---\n任务: {query}")

        print("\n--- 正在进行初始尝试 ---")
        initial_response = self._get_response(
            INITIAL_PROMPT_TEMPLATE.format(task=query)
        )
        print(f"初始尝试结果:\n{initial_response}")
        self.memory.add_record("execution", initial_response)
        print("\n--- 初始尝试完成 ---")

        final_code = initial_response
        for index in range(self.max_iterations):
            print(f"\n--- 迭代 {index + 1} ---")
            last_code = self.memory.get_last_execution()
            if not last_code:
                print("没有找到上一轮的代码记录，无法继续反思。")
                break

            feedback = self._get_response(
                REFLECT_PROMPT_TEMPLATE.format(task=query, code=last_code)
            )
            print(f"评审员反馈:\n{feedback}")
            self.memory.add_record("reflection", feedback)

            if "无须改进" in feedback or "无需改进" in feedback:
                print("评审员认为当前代码已经达到最优，无需进一步优化。")
                final_code = last_code
                break

            refined_code = self._get_response(
                REFINE_PROMPT_TEMPLATE.format(
                    task=query,
                    last_code_attempt=last_code,
                    feedback=feedback,
                )
            )
            print(f"优化后的代码:\n{refined_code}")
            self.memory.add_record("execution", refined_code)
            final_code = refined_code

        print("\n--- 任务完成 ---")
        print(f"最终代码:\n{final_code}")
        return final_code


if __name__ == "__main__":
    ReflectAgentLangChain(llm_client=MyAgent()).run(
        "请编写一个函数，输入一个整数 n，返回第 n 个素数。"
    )
