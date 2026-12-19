"""Explain a bounded subset of integer Python syntax without running user code."""

import ast
import operator
import re
import textwrap

from .knowledge import Answer

_PREFIX = re.compile(r"^(?:trace python|trace|what does this print)[:?]", re.I)
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_HELP = "I can trace small integer assignments, arithmetic, print expressions and one level of for loops over range. Use at most 20 iterations and 40 steps."


def _check(condition):
    if not condition:
        raise ValueError


def _name(node):
    _check(
        isinstance(node, ast.Name)
        and re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,23}", node.id)
        and node.id not in {"range", "print"}
    )
    return node.id


def _number(value):
    _check(type(value) is int and abs(value) <= 1_000_000_000)
    return value


_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
}


def _trace(src, branches):
    _check(len(src) <= 600)
    tree = ast.parse(src)
    _check(len(list(ast.walk(tree))) <= 100)
    env = {}
    steps = []
    printed = []

    def value(node):
        if isinstance(node, ast.Constant):
            return _number(node.value)
        if isinstance(node, ast.Name):
            return env[_name(node)]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _number(_OPS[type(node.op)](value(node.left), value(node.right)))
        raise ValueError

    def assign(name, result):
        _check(len(steps) < 40)
        env[name] = result
        steps.append(f"{name} = {result}")

    def statements(body, nested=False):
        for node in body:
            _check(len(steps) < 40)
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                assign(_name(node.targets[0]), value(node.value))
            elif isinstance(node, ast.AugAssign) and type(node.op) in _OPS:
                name = _name(node.target)
                assign(name, _number(_OPS[type(node.op)](env[name], value(node.value))))
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                _check(
                    isinstance(call.func, ast.Name)
                    and call.func.id == "print"
                    and not call.keywords
                    and len(call.args) == 1
                )
                result = value(call.args[0])
                printed.append(str(result))
                steps.append(f"print({result})")
            elif branches and isinstance(node, ast.If):
                test = node.test
                _check(
                    isinstance(test, ast.Compare)
                    and len(test.ops) == 1
                    and type(test.ops[0]) in _COMPARE
                )
                left, right = value(test.left), value(test.comparators[0])
                taken = _COMPARE[type(test.ops[0])](left, right)
                steps.append(f"{ast.unparse(test)} is {taken}")
                statements(node.body if taken else node.orelse, nested)
            elif isinstance(node, ast.For) and not nested and not node.orelse:
                call = node.iter
                _check(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "range"
                    and not call.keywords
                    and 1 <= len(call.args) <= 3
                )
                seq = range(*(value(arg) for arg in call.args))
                _check(0 < len(seq) <= 20)
                name = _name(node.target)
                for item in seq:
                    assign(name, item)
                    statements(node.body, True)
            else:
                raise ValueError

    statements(tree.body)
    _check(steps)
    output = "\n".join(printed) if printed else "(no printed output)"
    return "Steps\n" + " -> ".join(steps) + "\nOutput\n" + output


def trace(message, *, branches=False):
    match = _PREFIX.match(message.strip())
    if not match:
        return None
    source = message.strip()[match.end() :]
    if not source.startswith(("\n", "\r")):
        source = source.lstrip()
    try:
        return Answer(_trace(textwrap.dedent(source), branches), "trace")
    except ZeroDivisionError:
        return Answer(
            "This calculation stops at division or remainder by zero.", "trace"
        )
    except (SyntaxError, ValueError, KeyError, RecursionError, OverflowError):
        help_text = _HELP
        if branches:
            help_text += " For if statements, compare two integer expressions."
        return Answer(help_text, "clarification")
