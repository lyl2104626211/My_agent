from core.llm import MyAgent
from abc import ABC, abstractmethod
from typing import Optional
from core.message import Message
from tools.registry import ToolExecutor
import re


class Agent(ABC):
    """智能体类"""

    def __init__(
        self,
        name: str,
        llm: MyAgent,
        system_prompt: Optional[str|dict[str,str]] = None,
        tool_registry: Optional["ToolExecutor"] = None,
        enable_tool_calling: bool = True,
    ):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self._history: list[Message] = []
        self.tool_registry = tool_registry
        self.enable_tool_calling = enable_tool_calling

    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str:
        """运行Agent"""
        pass
    def add_message(self, message: Message):
        """添加消息到历史记录"""
        self._history.append(message)
    
    def clear_history(self):
        """清空历史记录"""
        self._history.clear()
    
    def get_history(self) -> list[Message]:
        """获取历史记录"""
        return self._history.copy()

    def remove_tool(self, name: str) -> bool:
        """动态移除工具"""
        if self.tool_registry:
            self.tool_registry.remove_tool(name)
            return True
        else:
            print("❌ 错误:未配置工具注册表")
            return False

    def list_tools(self) -> str:
        """列出所有可用工具"""
        if self.enable_tool_calling and self.tool_registry:
            return self.tool_registry.get_tools_description()
        else:
            return "❌ 错误:未配置工具注册表"

    def _parse_tool_calls(self, text: str) -> list:
        """解析文本中的工具调用"""
        pattern = r"\[TOOL_CALL:([^:]+):([^\]]+)\]"
        matches = re.findall(pattern, text)
        tool_calls = []
        for tool_name, parameters in matches:
            tool_calls.append(
                {
                    "tool_name": tool_name.strip(),
                    "parameters": parameters.strip(),
                    "original": f"[TOOL_CALL:{tool_name}:{parameters}]",
                }
            )
        return tool_calls

    def _execute_tool_call(self, tool_name: str, parameters: str) -> str:
        """执行工具调用"""
        if not self.tool_registry:
            return "❌ 错误:未配置工具注册表"

        try:
            param_dict = self._parse_tool_parameters(tool_name, parameters)
            result = self.tool_registry.execute_tool(tool_name, param_dict)
            return f"工具名称{tool_name} 执行结果:\n{result.output}"

        except Exception as e:
            return f"❌ 工具调用失败:{str(e)}"

    def _parse_tool_parameters(self, tool_name: str, parameters: str) -> dict:
        """智能解析工具参数，支持多种格式"""
        parameters = (parameters or "").strip()
        if not parameters:
            return {}

        import json

        try:
            parsed_params = json.loads(parameters)
            if isinstance(parsed_params, dict):
                return parsed_params
            return {"input": parsed_params}
        except json.JSONDecodeError:
            pass

        param_dict = {}
        kv_pattern = r"(\w+)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^,;\n]+))"
        matches = re.findall(kv_pattern, parameters)
        for key, double_quoted, single_quoted, unquoted in matches:
            value = double_quoted or single_quoted or unquoted
            param_dict[key] = value.strip()

        if param_dict:
            return param_dict

        return {"input": parameters}

    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"