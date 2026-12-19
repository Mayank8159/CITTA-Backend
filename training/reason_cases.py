"""Questions held out from training. Check requested semantics, not exact wording."""

QUESTIONS = [
    (
        "Can the same function be called several times with new arguments?",
        "repeat_call",
        "call",
    ),
    ("Is it possible to invoke a function twice?", "repeat_call", "call"),
    ("What job does a variable do in a computer program?", "variable_role", "value"),
    ("Why would I give a value a variable name?", "variable_role", "value"),
    ("How is printing a result different from returning it?", "return_print", "caller"),
    ("Does print do the same thing as return in Python?", "return_print", "caller"),
    (
        "How do I decide between a while loop and a for loop?",
        "loop_choice",
        "condition",
    ),
    ("When should I prefer for over while?", "loop_choice", "condition"),
    ("Why is the last number missing from a Python range?", "range_stop", "stop"),
    ("Is the end value included by range in Python?", "range_stop", "stop"),
    (
        "What is the difference between assignment and comparison in Python?",
        "assignment",
        "equal",
    ),
    ("How does == differ from = in code?", "assignment", "equal"),
]
CONTROLS = [
    "How can I print a return shipping label?",
    "Can I call a friend twice from this phone?",
    "Is the mountain range visible from here?",
    "Can I book a function room for tomorrow?",
    "Which variables affect rainfall?",
    "How do I return a printer to a shop?",
    "Can you compare the prices of two apartments?",
    "Is a while a long time?",
]

# Written after fitting the second candidate.
FRESH = [
    ("Do I have to redefine a function before I call it again?", "repeat_call", "call"),
    ("Is there a limit of one call per function?", "repeat_call", "call"),
    ("How does naming a value help when coding?", "variable_role", "value"),
    ("What is the benefit of saving a result in a variable?", "variable_role", "value"),
    (
        "Can I use print instead of returning a value to the caller?",
        "return_print",
        "caller",
    ),
    ("How do return and print differ inside a function?", "return_print", "caller"),
    ("Which is better for looping, while or for?", "loop_choice", "condition"),
    ("What sets a while loop apart from a for loop?", "loop_choice", "condition"),
    ("Does range in Python leave out its final number?", "range_stop", "stop"),
    (
        "Is the stop argument part of the sequence produced by range?",
        "range_stop",
        "stop",
    ),
    ("Is a single equals sign a test of equality in Python?", "assignment", "equal"),
    ("Why compare numbers with == rather than =?", "assignment", "equal"),
]
FRESH_CONTROLS = [
    "When should I return a library book?",
    "How often should I call my parents?",
    "Does the electric car have enough range for my trip?",
    "Where can I print my plane ticket?",
    "Can you send me the assignment deadline?",
    "Can a wedding function last until midnight?",
]
