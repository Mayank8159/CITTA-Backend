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


_LITERAL = r"[+-]?[0-9]{1,9}(?:\.[0-9]{1,6})?"
_RESULT = re.compile(r"Calculator · (-?[0-9]{1,39}(?:/[1-9][0-9]{0,38})?)$")
_REFERENCE = r"(?:it|that|the result)"
_ACTIONS = (
    (rf"add ({_LITERAL})", rf"add ({_LITERAL}) to {_REFERENCE}", "+"),
    (rf"subtract ({_LITERAL})", rf"subtract ({_LITERAL}) from {_REFERENCE}", "-"),
    (rf"multiply by ({_LITERAL})", rf"multiply {_REFERENCE} by ({_LITERAL})", "*"),
    (rf"divide by ({_LITERAL})", rf"divide {_REFERENCE} by ({_LITERAL})", "/"),
)


def stored_result(reply):
    if reply.get("source") == "calculator":
        match = _RESULT.search(reply["response"])
        if match:
            return match[1]
    return None


def _chain(expr, records, step):
    parts = re.split(r"\s*,\s*(?:then )?|\s+then\s+", expr)
    start = re.fullmatch(rf"start with ({_LITERAL})", parts[0])
    if start:
        parts.pop(0)
    if not 1 <= len(parts) <= 6:
        return None
    operations = []
    for i, part in enumerate(parts):
        for basic, follow, op in _ACTIONS:
            match = re.fullmatch(basic if start or i else follow, part)
            if match:
                operations.append((op, Fraction(match[1])))
                break
        else:
            return None
    if start:
        value = Fraction(start[1])
    else:
        latest = next(
            (r for r in records if r.get("kind") == "episodic" and r.get("session_id")),
            {},
        )
        prior = latest.get("calculation")
        if not prior or (step is not None and latest.get("step") != step):
            return "Calculator · Please give me a starting number."
        value = Fraction(prior)
    steps = []
    for op, operand in operations:
        before = value
        if op == "+":
            value += operand
        elif op == "-":
            value -= operand
        elif op == "*":
            value *= operand
        else:
            value /= operand
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 128:
            raise ValueError("Result too large")
        right = (
            f"({operand})" if operand < 0 or operand.denominator != 1 else str(operand)
        )
        steps.append(f"{before} {op} {right} = {value}")
    return "\n".join(steps + [f"Calculator · {value}"])


def calculate(message: str, records=(), step=None) -> str | None:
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
    if expr.startswith(("start with ", "add ", "subtract ", "multiply ", "divide ")):
        try:
            return _chain(" ".join(expr.split()), records, step)
        except ZeroDivisionError:
            return "Calculator · Division by zero is undefined."
        except ValueError:
            return "Calculator · Check the expression or use smaller numbers."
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
