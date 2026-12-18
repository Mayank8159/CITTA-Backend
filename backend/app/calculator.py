"""Bounded grammar for decimal arithmetic. No execution of user code."""

import re
from fractions import Fraction

NUMBER_WORDS = {
    word: str(i)
    for i, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
OPERATORS = {
    "plus": "+",
    "minus": "-",
    "times": "*",
    "multiplied by": "*",
    "divided by": "/",
}


def evaluate(expression: str) -> Fraction:
    tokens = re.findall(r"[0-9]+(?:\.[0-9]+)?|\S", expression)
    if len(tokens) > 49:
        raise ValueError("Too many tokens")
    pos = 0

    def parse(minimum=0):
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Missing operand")
        token = tokens[pos]
        pos += 1
        if token == "(":
            result = parse()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Unbalanced parentheses")
            pos += 1
        elif token in ("-", "+"):
            result = parse(3) * (-1 if token == "-" else 1)
        elif re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,6})?", token):
            result = Fraction(token)
        else:
            raise ValueError("Unsupported operand")
        priorities = {"+": 1, "-": 1, "*": 2, "/": 2}
        while pos < len(tokens) and tokens[pos] in priorities:
            op = tokens[pos]
            if priorities[op] < minimum:
                break
            pos += 1
            other = parse(priorities[op] + 1)
            if op == "+":
                result += other
            elif op == "-":
                result -= other
            elif op == "*":
                result *= other
            else:
                result /= other
            if (
                max(result.numerator.bit_length(), result.denominator.bit_length())
                > 128
            ):
                raise ValueError("Result too large")
        return result

    value = parse()
    if pos != len(tokens):
        raise ValueError("Extra tokens")
    return value


def calculate(message: str) -> str | None:
    if len(message) > 160:
        return None
    expr = re.sub(
        r"^(?:what is|calculate|solve|evaluate)\s+", "", message.strip().lower()
    ).removesuffix("?")
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
    expr = re.sub(
        r"\b(?:plus|minus|times|multiplied by|divided by)\b",
        lambda m: OPERATORS[m[0]],
        expr,
    )
    expr = re.sub(r"\b[a-z]+\b", lambda m: NUMBER_WORDS.get(m[0], m[0]), expr)
    if not re.fullmatch(r"[0-9.()+*/\s-]+", expr) or not re.search(
        r"[0-9)]\s*[+*/-]", expr
    ):
        return None
    try:
        return "Calculator · " + str(evaluate(expr))
    except ZeroDivisionError:
        return "Calculator · Division by zero is undefined."
    except ValueError:
        return "Calculator · Check the expression or use smaller numbers."
