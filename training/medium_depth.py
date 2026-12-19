"""Additional openings and third and fourth turns for the pinned v4 topic order."""

EXTRA = """
0|Sure. Would you like to talk through something or just chat?|If you want a starting point, how has your day been so far?|We could also pick a lighter topic. What do you do for fun?
2|Sounds like you could use a pause. What made today so tiring?|Was there a moment today when you felt a little more relaxed?|If you have a free minute, you could put other tasks aside and take a quiet break.
12|A girl turned a chipped cup into a flowerpot. A bird came to visit.|One day a neighbor left an empty cup at the door with a note asking for a seed.|By summer, the whole street had a garden of tiny cups.
28|I'm sorry things feel hard. Would you like some company?|If words are hard to find, you could start with a single feeling.|Would you like me to listen or help you think about what to do next?
30|When everything feels urgent, it can help to pick just one thing. What is on your mind?|For example, if a project feels too big, start by writing just the title.|After that, decide whether to continue or take a short break.
34|Why was the pencil so calm? It had a good point.|What did the ocean say to the shore? Nothing, it just waved.|Why did the clock go back to school? To learn its times tables.
35|Masses attract each other. That pull is called gravity.|Throw a ball across a field and gravity bends its path toward the ground.|The Moon has less gravity than Earth, so the same jump takes you higher there.
36|The sky looks blue because air scatters blue light more than red light.|Cloud droplets scatter many colors together, which often makes clouds look white.|The Moon has almost no atmosphere to scatter sunlight, so its sky looks dark.
37|Rain begins when tiny drops in a cloud grow and fall to the ground.|If air below a cloud is dry, some drops can evaporate before reaching the ground.|Water can return to the air as vapor and later form new clouds.
38|When a liquid changes to gas at its surface, we call it evaporation.|A puddle can disappear on a cool day because water can evaporate without boiling.|Spreading water over a wider surface gives more molecules a chance to escape.
45|Photosynthesis lets plants use sunlight to turn water and carbon dioxide into sugar.|Tiny openings in leaves let carbon dioxide enter from the air.|Roots take up water and tubes inside the plant carry it to the leaves.
46|DNA is the molecule that stores genetic instructions in living things.|A gene is a section of DNA that helps make a working product such as a protein.|Cells copy their DNA before they divide so new cells can inherit the instructions.
47|A cell is a basic unit of life. Some organisms consist of just one cell.|A cell membrane helps control what enters and leaves the cell.|Plant cells also have a firm wall outside the membrane that gives them support.
48|The heart moves blood around your body by squeezing and relaxing.|Valves help keep blood moving in the right direction.|You can feel a pulse because each beat sends a pressure wave through your arteries.
53|The largest of Earth's oceans is the Pacific.|The Pacific spans both sides of the equator.|The Mariana Trench in the western Pacific contains the deepest known part of the ocean.
54|Asia covers more land than any other continent.|The Himalayas in Asia include Mount Everest.|Asia also includes large islands such as Japan's main island, Honshu.
56|Zero degrees latitude marks the equator, halfway between the poles.|Places near the equator usually have close to twelve hours of daylight all year.|Latitude increases as you travel north or south from the equator.
57|Antarctica is the biggest desert by area. The Sahara is the biggest hot desert.|Most of the water in Antarctica is frozen, and little new snow falls in the interior.|The Sahara in North Africa also receives very little rain but has a much warmer climate.
58|India gained independence on 15 August 1947.|Independence and becoming a republic happened on different dates.|India became a republic on 26 January 1950, when its Constitution took effect.
62|Shah Jahan ordered the Taj Mahal to be built in memory of his wife Mumtaz Mahal.|The Taj Mahal stands beside the Yamuna River.|Its central dome and four towers are familiar features of the complex.
65|Choose your most important task and reserve time for it around your fixed plans.|Group small errands together so they interrupt your main task less often.|At the end of the day, move unfinished tasks to a realistic time tomorrow.
66|Test yourself after reading and spend extra time on the parts you missed.|Try explaining an idea aloud in your own words without looking at a book.|A few days later, try the same questions again to see what you still remember.
67|Check your kitchen before writing down what you need for the meals you plan to make.|Put similar items together on your list so you can find them in one part of the shop.|Check quantities against how many people you plan to cook for.
70|Put distractions away and give one small task your full attention for ten minutes.|Keep a scrap of paper nearby to note ideas that can wait.|After the timer ends, check what you finished and choose the next small step.
""".strip()


def extensions():
    for line in EXTRA.splitlines():
        topic, *replies = line.split("|")
        yield int(topic), replies


# Additional classifier examples use the pinned parent topic order.
WORDING = """
2|i feel so tired|i am feeling worn out|i am very tired today
3|i have good news today|i have wonderful news to share|something exciting happened today
6|i am feeling nervous today|i feel worried about tomorrow
12|can i hear a story|i would like a short story|tell me a little story
14|i enjoy listening to music|music is my hobby
22|i want to learn english|how can i practice speaking english|how can i improve my spoken english
25|hello citta|howdy|good evening citta
27|i feel great today|i am so happy|i am having a good day
28|i am a little lonely|i feel sad today|i feel down today
30|i feel overwhelmed today|everything feels like too much
34|do you know a joke|tell me something funny|do you have a joke
35|why do objects fall to earth|how does gravity pull things down|explain the force of gravity
36|why the sky looks blue|why does the sky look blue during the day|what gives the sky its blue color
37|what makes rain fall|how is rain formed
38|how does water evaporate|how does a puddle dry up
45|how do plants use sunlight|what do plants need to make food|why do plants need sunlight
46|what is the role of dna|what is the purpose of dna
47|what is a living cell|what are living things made of
48|what is the role of the heart|what is the function of the heart|what is the purpose of the heart
49|how do we get oxygen into the blood|how does breathing work
53|name the largest ocean|which ocean covers the most area
54|name the largest continent|which continent has the most land
56|what does the equator divide|where is the equator
57|name the biggest desert|what is the largest hot desert
58|when did india get freedom|when was india freed from british rule
59|who became the first prime minister of independent india
62|who built the taj mahal in agra|who ordered the construction of the taj mahal
65|help me organize my day|how do i make a daily schedule
66|give me study tips|how can i revise for a test|help me study for an exam
67|help me with my shopping list|how do i plan my shopping|help me write a grocery list
70|how can i improve my concentration|what helps me focus while studying
99|why does a rainbow appear|how are rainbows made
104|how do fish get oxygen from water|how do fish breathe under water|how do fish take in oxygen
110|when exactly did the berlin wall fall|what year did the berlin wall fall
123|what is the purpose of roots|what is the function of plant roots|why does a plant need roots
129|who became the first president of india|who served as india's first president
130|what year was the united nations founded|when was the un founded|when did the un begin
""".strip()


def wording():
    for line in WORDING.splitlines():
        topic, *questions = line.split("|")
        yield int(topic), questions
