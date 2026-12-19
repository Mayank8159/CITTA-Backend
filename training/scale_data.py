"""Additional training examples for the second programming question classifier."""

DATA = """
repeat_call|can a function be used any number of times|is a function restricted to a single call|can one definition support many calls|do i need to define my function for every call|can you call functions with different inputs each time|how often can the same function run|what happens on successive invocations of a function|can a function be invoked more than once per program|is there a maximum number of times i can use my own function|may i run one function twice
variable_role|how does naming data make code easier to read|benefits of keeping a result in a named variable|why save a result under a name|what is the benefit of variables|what problems do variables solve for programmers|how does storing a value help in coding|why refer to a value by name|advantages of saving a calculation in a variable|why put an answer into a variable|what do variable names let me do
range_stop|does the stop argument appear in range output|explain the end argument of python range|is the upper limit included in range|is the last value part of the range sequence|why are range stops exclusive|when does the range sequence end|how does range handle its last argument|which endpoint is left out of range
return_print|why do i get none when printing a function result|can a print statement send a value back|why does my function print a value and give none|how to pass results to the caller instead of printing
unknown|how far can a vehicle travel on a charge|range of a mobile phone|which mountains form this range|what is the range of temperatures today|how much range does my scooter have|does this car have enough fuel to get home|what is a price range|book a call with customer service|how many seats in the function hall|how to return a library card|please print a concert ticket|what is my homework assignment
""".strip()


def additions():
    for line in DATA.splitlines():
        label, *texts = line.split("|")
        for text in texts:
            yield text, label
