"""Additional questions reserved before the scaling experiment."""

QUESTIONS = [
    ("Can I run one function with two different sets of inputs?", "repeat_call"),
    ("Do I get to call a Python function as many times as I want?", "repeat_call"),
    ("Why keep a value in a variable instead of typing it again?", "variable_role"),
    ("What does putting a name on a value achieve in Python?", "variable_role"),
    ("Why does my function display a number but return None?", "return_print"),
    ("Will print pass a value back to the calling function?", "return_print"),
    ("When is a while loop more suitable than a for loop?", "loop_choice"),
    ("How should I pick between for and while in Python?", "loop_choice"),
    ("Does the upper limit count as part of Python range?", "range_stop"),
    ("Why does range stop before the specified end?", "range_stop"),
    ("Do I use = or == to check if two values match?", "assignment"),
    ("Can you compare assigning a value with testing for equality?", "assignment"),
]
OUTSIDE = [
    "Which bus has the longest driving range?",
    "How do I return a borrowed camera?",
    "Can I make an international call on this plan?",
    "What size photo should I print?",
    "How do I calculate the range of these temperatures?",
    "Can I reserve a function hall for a party?",
]
