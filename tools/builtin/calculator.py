import ast
import operator
import re
from typing import Any

from tools.base import BaseTool, ToolParams


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def calculate(expression: str) -> str:
    """
    安全计算数学表达式。

    支持整数、小数、括号以及 +、-、*、/、//、%、** 运算符。
    不允许变量、函数调用、属性访问等非数学表达式。
    """
    normalized_expression = _normalize_expression(expression)
    if not normalized_expression:
        return "错误:计算表达式不能为空。"

    try:
        tree = ast.parse(normalized_expression, mode="eval")
        result = _eval_node(tree.body)
    except Exception as exc:
        return f"错误:无法计算该表达式，请检查参数是否为纯数学表达式。原因: {exc}"

    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


def _normalize_expression(expression: str) -> str:
    expression = expression.strip()
    expression = expression.replace("×", "*").replace("÷", "/")
    expression = expression.replace("，", ",")
    expression = re.sub(r"=", "", expression)
    return expression


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp):
        operator_type = type(node.op)
        if operator_type not in _BINARY_OPERATORS:
            raise ValueError(f"不支持的运算符: {operator_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _BINARY_OPERATORS[operator_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)
        if operator_type not in _UNARY_OPERATORS:
            raise ValueError(f"不支持的一元运算符: {operator_type.__name__}")
        operand = _eval_node(node.operand)
        return _UNARY_OPERATORS[operator_type](operand)

    raise ValueError("只允许输入数字、括号和基础数学运算符。")


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Calculate a math expression."

    def run(self, params: ToolParams) -> str:
        expression = params.get("expression") or params.get("input")
        if expression is None:
            return "Error: missing calculator expression."
        return calculate(str(expression))
