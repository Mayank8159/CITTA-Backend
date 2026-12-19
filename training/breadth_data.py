"""Original teaching material and training questions for broad-topic routing."""

from training.episodes import FACTS, NAMES
from training.meaning_data import meaning_examples

LESSONS = {
    "algorithm": [
        "An algorithm is a sequence of steps for solving a problem.",
        "To find the largest value, keep the first value, then replace it whenever you see a larger one.",
        "To count even numbers, start at zero and add one for each number divisible by two.",
    ],
    "variable": [
        "A variable is a name a program uses to refer to a value.",
        "In Python, score = 3 gives the name score the value 3. After score = score + 1, it refers to 4.",
        "A program can store a name with city = 'Sydney' and display it later with print(city).",
    ],
    "loop": [
        "A loop repeats a block of instructions for each item or while a condition holds.",
        "In Python, for n in range(3): print(n) displays 0, 1 and 2 on separate lines.",
        "A countdown can print a number and subtract one each time through a loop until it reaches zero.",
    ],
    "function": [
        "A function groups instructions into a reusable operation. It can accept inputs and return a result.",
        "In Python, def double(n): return n * 2 defines a function. Calling double(4) returns 8.",
        "A greeting function can take a name as input and return a different greeting for each caller.",
    ],
}

QUESTIONS = """
algorithm|algorithm|algorithms|what is an algorithm|explain algorithms in programming|how do algorithms solve problems|define a computer algorithm|what are the steps of an algorithm|why do programmers use algorithms|what is an algorithm in simple words|tell me about algorithms|algorithm meaning in code|what makes a process an algorithm
variable|variable|variables|explain a variable|what is a variable in programming|define variables in python|what do variables do in code|why use a variable|how does a program store values by name|what are named values in a program|how to store a value in code|tell me about programming variables|how are variable names used
loop|loop|loops|what is a loop|why use loops in programming|explain a for loop|what is a while loop|how to repeat a block of code|how do i repeat instructions in python|why do programmers use loops|what is iteration in code|repeat an action in a program|how do computer loops work
function|function|functions|explain functions in code|define a function|why use functions in a program|how do python functions work|what is a programming function|what are function calls|how do i reuse code in a program|how can code take inputs and return a result|what are reusable blocks of code|why define a function in python
memory|how do you remember the start of a chat|recall previous turns of a discussion|what lets you remember our first exchange|how can a bot refer to earlier conversation details
attention|how models weigh different words|what decides the importance of words in language models|how is importance assigned to relevant tokens|what do word weights in transformer attention do
affect|how does your mood shape a reply|what is the role of artificial emotions|how is mood represented inside a chatbot|what do emotional signals represent in responses
planning|how can i turn a huge task into manageable chunks|splitting projects into separate pieces|how do i organize work on a big assignment
privacy|are past exchanges stored anywhere|what happens to conversations after we finish|can i keep our exchanges private
focus|i get distracted whenever i open my notes|how do i stop getting distracted when reading|help with concentration on assignments
unknown|how to book a function hall|wedding function venues|what is the function of a heart|what is the function of a cell|what does the kidney do|variable interest rates|fixed or variable mortgage|variable costs in accounting|how to repair a belt buckle|how to sew a loop into a shirt|which bus travels on the loop route|how long is the hiking loop|find the inverse of a mathematical function|plot this quadratic function|what is the value of the variable in this equation|what is a dependent variable in science
""".strip()


def breadth_examples():
    rows = meaning_examples()
    for line in QUESTIONS.splitlines():
        label, *texts = line.split("|")
        rows.extend((text, label) for text in texts)
    terminology = {
        "loop": [
            "repeating an operation several times",
            "running the same code repeatedly",
            "iteration over a list",
            "executing a block multiple times",
        ],
        "function": [
            "grouping repeated code into a function",
            "calling a function",
            "defining reusable operations",
            "writing a function that returns a value",
        ],
        "variable": [
            "giving a value a name",
            "assigning a number to a variable",
            "storing a named value",
            "keeping a value for later use",
        ],
        "algorithm": [
            "a sequence of steps to solve a problem",
            "an algorithm for sorting numbers",
            "a procedure for solving a task",
            "designing an algorithm",
        ],
    }
    for label, phrases in terminology.items():
        for context in ("a script", "a computer program", "python", "coding"):
            for template in (
                "what is the purpose of {} in ",
                "how are {}s useful in ",
                "why do we need {}s in ",
            ):
                noun = (
                    ("an " if label == "algorithm" else "a ") + label
                    if "purpose" in template
                    else label
                )
                rows.append((template.format(noun) + context, label))
        rows.extend((phrase, label) for phrase in phrases)
    rows.extend(
        (q, "loop")
        for q in [
            "repeat this instruction ten times",
            "how do i run the same operation many times",
            "how to execute a command again and again",
            "repeat a step until a condition changes",
        ]
    )
    return rows


def teaching_material():
    return {key: FACTS[key][2:4] for key, *_ in NAMES} | LESSONS
