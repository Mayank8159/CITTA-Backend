"""Held-out openings, topic pairs and out-of-scope controls for Small."""

OPENINGS = [
    ("memory", "How can the assistant remember the start of our exchange?"),
    (
        "attention",
        "What makes a language model assign more importance to particular words?",
    ),
    ("affect", "Why does a chatbot have an internal mood state?"),
    ("planning", "How can I organize my work on a complicated assignment?"),
    ("privacy", "Are the things we discuss in this session kept private?"),
    ("learning", "How do training errors help an AI improve its predictions?"),
    ("focus", "How can I avoid losing focus during an assignment?"),
    ("feedback", "What happens if I give one of your replies a poor rating?"),
    ("algorithm", "What does a programmer mean by an algorithm?"),
    ("algorithm", "How would you describe an algorithm to someone new to coding?"),
    ("variable", "Why would I use variables in my script?"),
    ("variable", "How can a program keep a value under a name?"),
    ("loop", "How can my program repeat the same instruction multiple times?"),
    ("loop", "What are loops useful for when coding?"),
    ("function", "How do functions let programmers reuse their code?"),
    ("function", "What is the point of defining a function in a script?"),
]
PAIRS = [
    ("Explain variables and loops.", "variable", "loop"),
    ("Could you describe functions and algorithms?", "function", "algorithm"),
    ("Tell me about attention and memory.", "attention", "memory"),
    ("Explain focus and planning together.", "focus", "planning"),
    ("What are tokens and variables?", "token", "variable"),
    ("Tell me about debugging and functions.", "code", "function"),
    ("Describe loops and attention.", "loop", "attention"),
    ("Explain privacy and feedback.", "privacy", "feedback"),
]
OUTSIDE = [
    "Why is a belt loop coming loose on my jeans?",
    "Is the function room free on Friday?",
    "What is a variable rate on a mortgage?",
    "What is the function of the liver?",
    "Can you reserve a seat on the city loop bus?",
    "Are there tickets for the school function?",
    "What are the opening hours of the outdoor pool?",
    "Can you track a missing delivery?",
]


# Authored after the first run, before adding training variation.
TRANSFER = [
    ("variable", "What purpose does a variable serve in Python?"),
    ("loop", "How do I run a chunk of code over and over again?"),
    ("algorithm", "Why do software engineers need algorithms?"),
    ("function", "Can I call the same function more than once?"),
    ("loop", "What does a loop do in a computer program?"),
    ("algorithm", "What is an algorithm supposed to accomplish?"),
    ("variable", "What role do variables play when writing code?"),
    ("function", "Why put reusable instructions into a function?"),
]
