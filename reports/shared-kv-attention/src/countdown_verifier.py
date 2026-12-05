"""Check Countdown expressions without executing generated code."""
import ast
from collections import Counter
from fractions import Fraction
import re

OPS = {ast.Add: Fraction.__add__, ast.Sub: Fraction.__sub__,
       ast.Mult: Fraction.__mul__, ast.Div: Fraction.__truediv__}


def verify(response, numbers, target):
    expression = response.strip()
    fence = chr(96) * 3
    if expression.startswith(fence) and expression.endswith(fence):
        expression = expression.partition("\n")[2][:-3].strip()
    expression = re.sub(r"^(?:Expression:\s*|<answer>\s*)", "", expression, flags=re.I)
    expression = re.sub(r"\s*</answer>$", "", expression, flags=re.I).strip()
    delimiters = [("**", "**"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")]
    for left, right in delimiters:
        if expression.startswith(left) and expression.endswith(right):
            expression = expression[len(left):-len(right)].strip()
            break
    for latex, operator in [(r"\times", "*"), (r"\cdot", "*"), (r"\div", "/")]:
        expression = expression.replace(latex, operator)
    expression = expression.translate(str.maketrans({"×": "*", "÷": "/", "−": "-"}))
    lhs, sign, rhs = expression.partition("=")
    if sign and rhs.strip() != str(target):
        return False
    if not re.fullmatch(r"[0-9+*/()\s-]+", lhs) or len(lhs) > 200 or "**" in lhs or "//" in lhs:
        return False
    used = Counter()

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used[node.value] += 1
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("Unsupported arithmetic expression")

    try:
        value = evaluate(ast.parse(lhs.strip(), mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return False
    return used == Counter(numbers) and value == target

