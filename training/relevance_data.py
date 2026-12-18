"""Original synthetic intent examples. Reserved prompts are isolated from fitting."""

from training.episodes import FACTS, NAMES

# Six additional prompts per topic. No user conversations.
EXTRA = """
greeting|hello friend|hi citta|hey|good afternoon|hello again|hi how is it going
identity|what are you called|what do i call you|describe yourself|who is citta|your name please|what kind of model are you
limits|what jobs can you do|how useful are you|what can you help with|describe your abilities|what can i use you for|what are your limitations
feelings|do you feel happy|can you suffer|are you sentient|do you experience joy|are you self aware|can a model actually feel
memory|how do you remember things|explain working memory|how is memory used|why remember the past|what is episodic memory|explain semantic memory
affect|what are emotional signals|what is mood|describe simulated emotions|define emotion|explain the affect vector|tell me about feelings
attention|how does attention help|describe attention|what is an attention layer|explain the attention mechanism|why is attention important|what does self attention mean
learning|explain how training works|how do you train models|how does a model learn|tell me about learning|explain model weights|why do models need training
token|explain tokenization|what are text tokens|how is text split|describe a token|how do you tokenize words|what does a tokenizer do
impermanence|what is constant change|how do things change over time|explain impermanence simply|define anicca|what is transience|what is meant by impermanence
thanks|i appreciate it|thank you so much|that helps|you helped me|many thanks|that was useful
correction|you missed my point|this response is incorrect|not what i meant|your reply is mistaken|you are wrong|you misunderstood the question
anger|this is frustrating|i feel furious|i am irritated|that annoys me|i feel mad|i am so angry today
sadness|i feel unhappy|i am feeling sad|i had a bad day|today was rough|i am miserable|i feel lonely
failure|i did poorly on a test|i lost a match|i failed an exam|i could not finish|i did not succeed|i messed up
worry|i am anxious|i feel scared|i am worried about school|i feel uneasy|this scares me|i am feeling nervous
confusion|that makes no sense|i am not following|i got confused|i cannot understand it|this is unclear|what does that mean
success|i did well|i got the job|i won a prize|i completed my work|i managed to finish|i passed the exam
study|how to revise for a test|help me study for school|best way to study|give me revision advice|studying for finals|how do i review my notes
planning|how to organize my day|plan my schedule|help me prioritize|plan a task|how do i plan my week|make a project plan
clarify|do it|help me with this|that one|can you help me with it|why is that|what should i do
unknown|what is the capital of france|when will my package arrive|what is the price of gold|who is the president|what is my address|tell me tomorrow's forecast
goodbye|see you soon|i have to go|good bye|until next time|see ya|i am leaving
focus|how to stay focused|i am distracted|i lose concentration|help me pay attention to my work|how can i avoid distractions|i find it hard to concentrate
apology|i am so sorry|please forgive me|my mistake sorry|i apologize for that|sorry for the confusion|sorry about my mistake
overload|i have too many tasks|i am overloaded|i am swamped|i am stressed out|i cannot handle everything|i feel exhausted
privacy|what do you log|do you store chats|are conversations private|who can see my messages|do you retain chat history|is my data saved
code|help me fix a bug|debug my python program|how do i debug|my script is crashing|debugging advice|i have a programming error
listening|i just want to talk|listen to me|can i share something|i want someone to hear me|let me vent|i need a listener
motivation|how to beat procrastination|i feel unmotivated|i am putting off my work|where can i find motivation|i cannot get started|i keep delaying tasks
feedback|what is a rating|explain thumbs up|what happens when i rate you|do you learn from feedback|how do i rate replies|what are ratings for
uncertain_fact|is that correct|how reliable is this|how can i verify that|can you confirm that claim|is it really true|how do i check if this is true
""".strip()


def examples():
    rows = []
    for line in EXTRA.splitlines():
        topic, *phrases = line.split("|")
        for text in FACTS[topic][4:10] + phrases:
            rows.append((text, topic))
    for topic, name, _, _ in NAMES:
        rows.extend(
            (phrase, topic)
            for phrase in (name, "a question about " + name, "let us discuss " + name)
        )
    return rows


# Columns are validation and held-out test, respectively.
PROBES = """
memory|why do we need memory|can you describe how memory helps
token|tell me about tokenization|how are tokens used in text
attention|what is attention used for|could you describe self attention
focus|i struggle with concentration|how can i concentrate on reading
privacy|will you keep this chat|is this conversation saved
feedback|what are thumbs up ratings|how are my ratings used
planning|help organize a project|how should i plan my time
code|i need debugging tips|can you help debug a script
study|how do i revise effectively|give me advice on studying
learning|explain training a model|why train a language model
thanks|thank you for your time|thanks for your help
failure|i failed another exam|i lost my match
clarify|can you do that|could you help with this
clarify|explain it please|that thing over there
clarify|how about this|can you tell me why
clarify|what now|which one
clarify|can you take care of it|do that for me
clarify|fix it|please explain this
unknown|what is the distance to mars|how tall is everest
unknown|when does the train arrive|where is the nearest library
unknown|who wrote hamlet|who painted the mona lisa
unknown|what is my birthday|what is my phone number
unknown|what is the population of paris|what is a supernova
unknown|who will win the election|when is the next eclipse
unknown|what is the exchange rate today|how much is a bitcoin worth
unknown|can you book a taxi|can you order a pizza for me
unknown|what is the price of a laptop|what is the speed of sound
unknown|what is the best camera|which city has the most people
unknown|who is leading the race|what is the score of the match
unknown|where is my wallet|where did i park my car
""".strip()


def probes(split):
    for line in PROBES.splitlines():
        topic, val, test = line.split("|")
        yield (val if split == "validation" else test), topic


# Additional authored questions for the optional second classifier.
CONTRAST = """
privacy|is our discussion stored|what conversations get saved|are chat transcripts retained|do you record a conversation|is what i type kept|can others read our chats|how long are my messages saved|does the app retain conversations
focus|my mind drifts off|i keep getting sidetracked|how to stay on task|i cannot concentrate on my book|how do i stop my mind wandering|i lose track while reading|i am easily distracted at work|keeping concentration for one task
code|a python exception occurred|my program keeps crashing|the script fails to run|how do i troubleshoot software|my function throws errors|i found a bug in a function|python is throwing errors|my application stopped working
planning|prioritize the items in my backlog|organize tomorrow's tasks|what order should i do things in|i need a work schedule|break down the project into steps|where to start on a task|help me decide what to do first|organizing a list of jobs
study|help me prepare for exams|how to review a lesson|tips for quiz preparation|i want to practise for a test|revising my class notes|prepare for a school exam|revision for tomorrow's quiz|how to study a chapter
token|how do models split sentences|how is language broken into chunks|tokenizer and text|what units of text are processed|divide a paragraph into tokens|how is text cut into pieces|how does a tokenizer split words|how are sentences tokenized
unknown|window privacy film|privacy screen protector|a privacy fence|screen brightness|optical focus under a microscope|focus the binoculars|microscope adjustments|focusing a telescope|puppy obedience training|learning tricks for dogs|training my pet kitten|memory foam pillow|a computer memory stick|payment token for a machine|audio feedback from speakers|phone area code|a hotel door key|plan my holiday flights|memory card reader|how much is a flight|how do animals learn|a security code for the door|gift card voucher code|where is my luggage
""".strip()


def expanded_examples():
    rows = examples()
    for line in CONTRAST.splitlines():
        label, *queries = line.split("|")
        rows.extend((q, label) for q in queries)
    return rows
