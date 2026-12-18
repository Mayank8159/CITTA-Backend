import re


def calculate(message: str) -> str | None:
    match = re.fullmatch(r"\s*(-?\d{1,9})\s*([+*\-])\s*(-?\d{1,9})\s*\??", message)
    if not match:
        return None
    a, op, b = match.groups()
    x, y = int(a), int(b)
    return "Calculator · " + str({"+": x + y, "-": x - y, "*": x * y}[op])
