from core.agent import Agent
from core.llm import MyAgent
from typing import Iterator, Optional
from tools.registry import ToolExecutor
from core.message import Message
from tools.base import BaseTool
class SimpleAgent(Agent):
    def __init__(
        self,
        name: str,
        llm: MyAgent,
        system_prompt: Optional[str|dict[str,str]] = None,
        tool_registry: Optional["ToolExecutor"] = None,
        enable_tool_calling: bool = True,
    ):
        super().__init__(name, llm, system_prompt, tool_registry, enable_tool_calling)
        print(
            f"✅ {name} 初始化完成，工具调用: {'启用' if self.enable_tool_calling else '禁用'}"
        )
    def run(self, input_text: str,max_tool_iterations: int = 3,  **kwargs) -> str:
        """
        重写的运行方法 - 实现简单对话逻辑，支持可选工具调用
        """
        print(f"🤖 {self.name} 正在处理: {input_text}")
        # 构建消息列表
        messages = []
        enhanced_system_prompt = self._get_enhanced_system_prompt()
        messages.append({"role": "system", "content": enhanced_system_prompt})
        #添加历史消息
        if self._history:
            for msg in self._history:
                messages.append(msg.to_dict())
        #添加当前用户输入
        messages.append({"role": "user", "content": input_text})
        # 判断是否启用工具调用
        if not self.enable_tool_calling or not self.tool_registry:
            # 直接调用模型生成回答
            response = self.llm.invoke(messages, **kwargs)
            self.add_message(Message(content=input_text, role="user"))
            self.add_message(Message(content=response, role="assistant"))
            return response
        # 启用工具调用 
        return self._run_with_tools(messages, max_tool_iterations, input_text, **kwargs)
    def run_stream(
        self,
        input_text: str,
        max_tool_iterations: int = 3,
        **kwargs,
    ) -> Iterator[str]:
        """流式运行 Agent，逐段返回模型输出。"""
        print(f"{self.name} is streaming: {input_text}")

        # 构建和 run() 相同的消息上下文：系统提示词 + 历史消息 + 当前用户输入。
        messages = []
        enhanced_system_prompt = self._get_enhanced_system_prompt()
        messages.append({"role": "system", "content": enhanced_system_prompt})

        if self._history:
            for msg in self._history:
                messages.append(msg.to_dict())

        messages.append({"role": "user", "content": input_text})

        # 没有开启工具调用时，直接把 LLM 的流式输出逐段 yield 给调用方。
        if not self.enable_tool_calling or not self.tool_registry:
            response_parts = []
            for chunk in self._stream_llm_response(messages, **kwargs):
                response_parts.append(chunk)
                yield chunk

            # 流式输出结束后，把完整回复拼回来并写入历史记录。
            response = "".join(response_parts)
            self.add_message(Message(content=input_text, role="user"))
            self.add_message(Message(content=response, role="assistant"))
            return

        # 开启工具调用时，进入“模型输出 -> 解析工具调用 -> 执行工具 -> 继续生成”的循环。
        self.add_message(Message(content=input_text, role="user"))
        response_parts = []
        for chunk in self._run_with_tools_stream(messages, max_tool_iterations, **kwargs):
            response_parts.append(chunk)
            yield chunk
        return
        # 工具循环结束后，保存本轮用户输入和最终回复。

    def _run_with_tools_stream(
        self,
        messages: list[dict],
        max_tool_iterations: int,
        **kwargs,
    ) -> Iterator[str]:
        """带工具调用的流式运行逻辑。"""
        final_response = ""

        for _ in range(max_tool_iterations):
            # 先完整接收一轮模型流式输出，同时把每个 chunk 立刻抛给外部。
            response_parts = []
            for chunk in self._stream_llm_response(messages, **kwargs):
                response_parts.append(chunk)
                yield chunk

            # 拼接完整回复，用于检查里面是否包含工具调用标记。
            response = "".join(response_parts)
            final_response = response
            tool_calls = self._parse_tool_calls(response)
            if not tool_calls:
                self.add_message(Message(content=response, role="assistant"))
                return final_response

            # 如果模型请求调用工具，就逐个执行工具，并把工具结果继续流式抛出。
            tool_results = []
            clean_response = response
            for tool_call in tool_calls:
                result = self._execute_tool_call(
                    tool_call["tool_name"],
                    tool_call["parameters"],
                )
                tool_results.append(result)
                clean_response = clean_response.replace(tool_call["original"], result)
                yield f"\n{result}\n"

            # 把“替换了工具调用标记后的 assistant 内容”和工具结果加入上下文，
            # 下一轮模型就能基于工具结果继续回答。
            self.add_message(Message(content=clean_response, role="assistant"))
            messages.append({"role": "assistant", "content": clean_response})
            messages.append({"role": "tool", "content": "\n".join(tool_results)})

        return final_response

    def _stream_llm_response(self, messages: list[dict], **kwargs) -> Iterator[str]:
        """封装底层 LLM 的 stream 接口，只向外返回文本内容。"""
        try:
            for chunk in self.llm.client.stream(messages, **kwargs):
                content = getattr(chunk, "content", None)
                if content:
                    yield content
        except Exception as e:
            yield f"stream call failed: {e}"

    def _run_with_tools(self, messages: list[dict], max_tool_iterations: int,input_text, **kwargs) -> str:
        current_iteration = 0
        while current_iteration < max_tool_iterations:
            response = self.llm.invoke(messages, **kwargs)
            self.add_message(Message(content=response, role="assistant"))
            tool_calls = self._parse_tool_calls(response)
            if tool_calls:
                print(f"发现{len(tool_calls)}个工具")
                tool_results = []
                clean_response = response
                for tool_call in tool_calls:
                    result = self._execute_tool_call(
                        tool_call["tool_name"], tool_call["parameters"]
                    )
                    tool_results.append(result)
                    clean_response = clean_response.replace(
                        tool_call["original"], result
                    )
                messages.append({"role": "assistant", "content": clean_response})
                current_iteration += 1
                continue
            final_response = response
            break
            # 如果超过最大迭代次数，获取最后一次回答
        if current_iteration >= max_tool_iterations and not final_response:
            final_response = self.llm.invoke(messages, **kwargs)
        # 保存到历史记录
        self.add_message(Message(content=input_text, role="user"))
        self.add_message(Message(content=final_response, role="assistant"))
        print(f"✅ {self.name} 响应完成")
        return final_response

    def add_tool(self, tool:BaseTool):
        """动态添加工具"""
        if not self.tool_registry:
            self.tool_registry=ToolExecutor()
            self.enable_tool_calling=True
        
        self.tool_registry.register_tool(tool)
        print(f"✅ 工具 '{tool.name}' 已添加到 {self.name}")
    def _get_enhanced_system_prompt(self) -> str:
        """构建增强的系统提示词，包含工具信息"""
        base_prompt = self.system_prompt or "你是一个有用的AI助手。"

        if not self.enable_tool_calling or not self.tool_registry:
            return base_prompt

        # 获取工具描述
        tools_description = self.tool_registry.get_tools_description()
        if not tools_description or tools_description == "暂无可用工具":
            return base_prompt

        tools_section = "\n\n## 可用工具\n"
        tools_section += "你可以使用以下工具来帮助回答问题:\n"
        tools_section += tools_description + "\n"

        tools_section += "\n## 工具调用格式\n"
        tools_section += "当需要使用工具时，请使用以下格式:\n"
        tools_section += "`[TOOL_CALL:{tool_name}:{parameters}]`\n"
        tools_section += "例如:`[TOOL_CALL:search:Python编程]` 或 `[TOOL_CALL:memory:recall=用户信息]`\n\n"
        tools_section += (
            "工具调用结果会自动插入到对话中，然后你可以基于结果继续回答。\n"
        )

        return base_prompt + tools_section
