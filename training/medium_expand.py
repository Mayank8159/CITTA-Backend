"""Extra original teaching pairs and controlled variations for Medium."""

from training.medium_data import cards

EXTRA = """
science|what is friction;why do surfaces slow things down;explain friction|Friction is a force that resists sliding between surfaces in contact.|Friction between your shoes and the ground helps you walk without slipping.
science|what is condensation;how does condensation happen;why do cold glasses get wet|Condensation happens when a gas becomes a liquid.|Water vapor in the air cools on a cold glass and forms drops outside it.
science|what is a magnet;how do magnets work;what do magnets attract|A magnet creates a magnetic field and can attract materials such as iron.|Opposite magnetic poles attract each other and like poles repel.
science|how does a rainbow form;why do we see rainbows;what causes a rainbow|Water droplets bend, reflect and separate sunlight into colors.|Different wavelengths bend by different amounts as light enters and leaves a drop.
science|why do we have day and night;what causes day and night;why does night happen|Earth rotates. The side facing the Sun has daytime while the side facing away has night.|Earth turns roughly once every 24 hours relative to the Sun.
biology|why do we have bones;what does the skeleton do;what are bones for|Bones support the body, protect organs and help muscles move us.|The skull protects the brain and the ribs help shield the heart and lungs.
biology|what is a habitat;define habitat;what does habitat mean|A habitat is the place where an organism lives and finds what it needs.|A pond can provide food, shelter and space for a frog.
biology|what is a food chain;how does a food chain work;explain food chains|A food chain shows how energy passes from one organism to another through feeding.|Grass captures sunlight, a rabbit eats the grass and a fox eats the rabbit.
biology|how do fish breathe;what are gills for;how do gills work|Most fish use gills to take dissolved oxygen from water.|Water passes over thin gill surfaces where oxygen moves into the blood.
biology|what is pollination;how are flowers pollinated;what do pollinators do|Pollination transfers pollen to the part of a plant where it can help produce seeds.|Bees can carry pollen from one flower to another while gathering nectar.
geography|what is an island;define island;what are islands|An island is an area of land surrounded by water.|Islands can form in lakes and rivers as well as oceans.
geography|what is a peninsula;define peninsula;what are peninsulas|A peninsula is land surrounded by water on most sides but connected to a larger landmass.|The Indian peninsula lies between the Arabian Sea and the Bay of Bengal.
geography|what is the difference between weather and climate;weather vs climate;how is climate different from weather|Weather is what the atmosphere is doing now. Climate describes typical conditions over many years.|A rainy afternoon is weather. A region's usual pattern of rainy summers describes its climate.
history|when did india become a republic;when did the indian constitution take effect;when is republic day in india|India became a republic on 26 January 1950 when its Constitution came into effect.|India celebrates Republic Day each year on 26 January.
history|when did the berlin wall fall;what year did the berlin wall come down;when was the berlin wall opened|The Berlin Wall opened on 9 November 1989.|Germany reunified the following year, in October 1990.
history|when did the french revolution begin;when did the french revolution start;what year was the french revolution|The French Revolution began in 1789.|The storming of the Bastille on 14 July 1789 became a symbol of the revolution.
daily|how do i start a journal;how can i keep a diary;i want to start journaling|Start with three lines about your day, how you felt and what you want to remember.|Try writing at the same time each evening and leave the notebook somewhere visible.
daily|how do i prepare for a presentation;how do i give a talk;help me plan a presentation|Decide what the audience should remember. Choose three points and rehearse them aloud.|Time one practice run and shorten any section that distracts from the main idea.
daily|how do i organize my files;how can i sort my documents;help me organize my folders|Group files by project, give them clear names and keep an archive for finished work.|A date followed by the project name makes it easier to sort meeting notes.
chat|i need a break;can we pause;let us take a break|Of course. We can pause here and come back whenever you're ready.|When you return, we can pick up the same topic or start something new.
chat|my day was okay;it was fine;nothing special happened|Sometimes a quiet day is welcome. Was there a small moment you enjoyed?|It could be something as simple as a good meal or a funny message.
chat|i have a question;can i ask you something;may i ask a question|Of course. What would you like to ask?|Start with whatever part you're curious about.
chat|that is interesting;that is cool;wow that is amazing|What caught your attention most?|We can look at an example or explore a related idea.
chat|i am confused;i don't understand;i am lost|Which part is unclear? We can take it one step at a time.|Tell me the last part that made sense and we can start there.
""".strip()

ALIASES = {
    "i am sad": [
        "i feel lonely today",
        "i am feeling lonely",
        "i could use some company",
        "i feel alone tonight",
    ],
    "i am excited": [
        "i have exciting news",
        "something amazing happened",
        "i have wonderful news",
        "i am really excited",
    ],
    "evaporation": [
        "how do clothes dry",
        "what makes wet clothes dry",
        "how does laundry dry in the sun",
    ],
    "what is dna": [
        "what dna stands for",
        "what is the full form of dna",
        "what is dna short for",
    ],
    "when did india become independent": [
        "when did india gain independence",
        "what year did india become independent",
        "when did india win independence",
    ],
}


def expanded():
    for domain, prompts, answer, detail in cards():
        prompts = prompts + ALIASES.get(prompts[0], [])
        if prompts[0].startswith("what is the capital of "):
            city = prompts[3].removeprefix("where is ")
            prompts.extend(
                [
                    f"{city} is the capital of which country",
                    f"what country has {city} as its capital",
                ]
            )
        yield domain, prompts, answer, detail
    for line in EXTRA.splitlines():
        domain, prompts, answer, detail = line.split("|")
        yield domain, prompts.split(";"), answer, detail


def variants(prompt, domain):
    yield prompt
    if domain == "chat":
        for prefix in ("hey ", "hi citta ", "well ", "hello ", "actually "):
            yield prefix + prompt
    else:
        for prefix in (
            "please answer this ",
            "can you tell me ",
            "i want to know ",
            "could you explain ",
            "do you know ",
        ):
            yield prefix + prompt
