"""Additional authored paraphrases and unrelated senses for the Small router."""

from training.natural_data import natural_examples

PARAPHRASES = """
memory|how does an assistant recall earlier messages|what keeps information available across turns|remembering the start of our conversation|why do chatbots need context from past questions|what lets you retain details of a discussion|remember what somebody said previously|how bots use conversation history|can a model hold details in mind
attention|explain attention weights in language processing|what lets words influence other words in a transformer|which pieces of input does attention select|how are relevant words identified by the model|importance of different parts of a sentence|attention in a neural network|what is self attention doing|why do some words get higher weights
affect|describe artificial feelings in ai|how are emotions represented by numbers|tell me about internal emotional signals|what is the affect system for|explain your simulated feelings|how do you model mood|are affect values real emotions|describe changes in emotional tone
learning|how training samples influence model weights|what happens when a neural net makes a mistake in training|why do more examples improve predictions|how are prediction mistakes used to teach ai|how do algorithms learn from data|explain neural network training in simple language|how does learning adjust parameters|what do models gain from experience
token|how does ai split up text|what chunks are passed into a language model|do language models see parts of words|why does a tokenizer chop words into pieces|how do sentences become small units of text|explain text segmentation for an llm|how is a prompt divided up|what are the building blocks of a tokenized sentence
impermanence|explain the idea of impermanence simply|what is impermanence in ordinary language|why do experiences come and go|what is meant by constant change|do all things eventually pass|explain impermanence in everyday terms|what does it mean for an experience to be fleeting|what is transience about
study|how to revise class material efficiently|tips for preparing for my final exam|what helps students retain lessons|how to review a textbook for a test|how can i learn my course material better|exam preparation strategies|what is a useful way of studying|how to remember what i read for school
planning|how to divide a large goal into smaller tasks|where to begin with an overwhelming project|what is the next action for my project|how to turn a project into steps|can you help me make a workable plan|how do i decide on priorities|how to approach a large assignment in stages|breaking a complex task down
focus|how do i stop getting distracted while working|ways to improve my concentration|what helps me stay on task|i keep checking my phone instead of working|tips to maintain focus on homework|i lose track of what i am doing|how to handle distractions during work|how can i keep my mind on one thing|strategies for staying focused despite interruptions
privacy|who gets access to my chat logs|what becomes of the things i type here|are our conversations private|how long do you keep user messages|who is allowed to view conversation data|what happens to personal details i share|is this discussion recorded|who can read my replies
code|tips for locating a software defect|how to diagnose a python exception|my program crashes and i need to find the problem|how to narrow down a bug|what is the best way to troubleshoot a failing script|steps for tracing an error in code|help me debug an application|where do i look for programming mistakes
feedback|what do you do with upvotes and downvotes|what does pressing dislike on a message do|why give a response a low score|how are thumbs down votes used|tell me about rating replies|what is the reason for collecting user feedback|how does my vote on a response help|what happens if i select thumbs up
unknown|reduce audio feedback on stage|my microphone is feeding back|why does my guitar amp squeal|loud feedback from speakers|how to play chess|study a chess endgame|which opening is strongest in chess|how to learn poker|does the weather affect flowering|will rain affect the match|how does gravity affect a satellite|what affects interest rates|memory on my graphics card|replace a faulty memory module|how to focus binocular lenses|focus my projector|can i use a discount code|look up my parcel tracking number|what is the country code for italy|how do i use a gift code|train arrival time|is the next train delayed|where is the railway platform|train a puppy to sit|collect game tokens|where can i exchange casino chips|use a token to open a locker|how many tokens for a ride|privacy fence installation|what is a privacy filter|how to study abroad cheaply|how do i plan a holiday itinerary
""".strip()


def general_examples():
    rows = natural_examples()
    for line in PARAPHRASES.splitlines():
        label, *texts = line.split("|")
        rows.extend((text, label) for text in texts)
    return rows
