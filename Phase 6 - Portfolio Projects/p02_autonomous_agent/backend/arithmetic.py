import ast
import math
import operator

OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
FUNCTIONS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
}
CONSTANTS = {"pi": math.pi, "e": math.e}


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        result = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        value = _evaluate(node.operand)
        result = -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent exceeds 100.")
        result = OPERATIONS[type(node.op)](left, right)
    elif isinstance(node, ast.Name) and node.id in CONSTANTS:
        result = CONSTANTS[node.id]
    elif (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "math"
    ):
        result = CONSTANTS[node.attr]
    elif isinstance(node, ast.Call) and not node.keywords:
        function = node.func
        if isinstance(function, ast.Name):
            name = function.id
        elif (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == "math"
        ):
            name = function.attr
        else:
            raise ValueError("Unsupported function.")
        result = FUNCTIONS[name](*(_evaluate(arg) for arg in node.args))
    else:
        raise ValueError("Use numbers, arithmetic, or a supported math function.")
    if type(result) not in (int, float) or not math.isfinite(result) or abs(result) > 1e100:
        raise ValueError("Result exceeds the numeric range.")
    return result


def evaluate_arithmetic(expression: str) -> str:
    """Evaluate bounded arithmetic from a Python expression."""
    try:
        if len(expression) > 256:
            raise ValueError("Expression exceeds 256 characters.")
        tree = ast.parse(expression.strip(), mode="eval")
        return str(_evaluate(tree.body))
    except (SyntaxError, ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return f"Error: {exc}"
