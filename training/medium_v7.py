"""Additional classifier prompts for the v7 local experiment."""

EXAMPLES = """
0|i would like to talk|can i talk to you for a minute
2|it has been a tiring day|i am really worn out
3|guess what happened today|i have some great news to share
5|my exam did not go well|i did badly on a test
6|i feel a little nervous|i am worried about something
12|please share a short story|i want to hear a story
14|i like listening to songs|i enjoy music
20|how do i decide what to do first|help me prioritize my tasks
22|how can i get better at speaking english|i would like to learn a language
28|i am feeling a bit sad|i feel alone today
30|i am pretty stressed|i have been feeling stressed lately|i am under stress today
34|do you have a funny joke|tell a joke please
35|why does a ball fall to the ground|why do things fall down
36|why is our sky blue|what makes the sky look blue
37|why does water fall from clouds|why does rain fall from the clouds|how do clouds make rain
38|why do puddles dry up|how a puddle dries up|how does a puddle dry in the sun
45|how do plants produce food|why do plants use sunlight
48|why do we need a heart|what does our heart do
49|what is the purpose of lungs|how do we take in oxygen
53|which is the world's largest ocean|name the biggest ocean on earth|what is the name of the largest ocean
56|what does the equator separate on earth|what two halves does the equator divide|what does the equator divide earth into
58|when did india get its independence|when did india win its freedom|when did india gain its freedom
62|who ordered the construction of the taj mahal in agra|who wanted the taj mahal to be built|who had the taj mahal built
65|how should i schedule my day|how can i plan my daily routine
66|how can i study for a test|what is a good way to study
67|i want to prepare a grocery list|help me make a grocery list|how do i prepare a shopping list
68|help me clean up my bedroom|how do i start tidying my room
70|how do i focus on one task|help me concentrate on my work
""".strip()


def additional():
    for line in EXAMPLES.splitlines():
        key, *questions = line.split("|")
        yield int(key), questions
