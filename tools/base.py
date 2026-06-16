from abc import ABC, abstractmethod
from typing import Any, Callable


ToolParams = dict[str, Any]


class BaseTool(ABC):
    name: str
    description: str

    @abstractmethod
    def run(self, params: ToolParams) -> str:
        raise NotImplementedError


class FunctionTool(BaseTool):
    def __init__(
        self,
        name: str,
        description: str,
        func: Callable[[Any], Any],
    ) -> None:
        self.name = name
        self.description = description
        self.func = func

    def run(self, params: ToolParams) -> str:
        tool_input = self._extract_single_input(params)
        return str(self.func(tool_input))

    def _extract_single_input(self, params: ToolParams) -> Any:
        for key in ("input", "expression", "query"):
            if key in params:
                return params[key]
        return params
