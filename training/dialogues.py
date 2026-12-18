"""Original synthetic two-turn English dialogues. Each line defines a topic,
stimulus, policy, two responses and eight distinct conversation openings.
Reserve the last two openings for validation and test respectively.
"""

from backend.app.model import actions, presets

TOPICS = """
greeting|neutral|inform|Hello! What would you like to talk about?|We could talk about your day or explore a question.|hello|hi|hey there|good morning|hello citta|good evening|hi there citta|hey how are you
identity|neutral|inform|I am CITTA, a small experimental language model.|I use text, memory and changing state to generate replies.|what is citta|who are you|tell me about yourself|what are you|what is your name|introduce yourself|can you introduce yourself|who are you exactly
limits|neutral|inform|I can answer simple questions, but I can make mistakes.|For example, I can explain memory or calculate a small sum.|what can you do|how can you help|what are your skills|what can i ask|tell me your limits|what are your abilities|can you explain your limits|how can you help me today
feelings|neutral|inform|I simulate emotions. I do not experience feelings.|A joy score is a number that can influence my reply.|do you have feelings|are you conscious|do you feel emotions|can you feel sad|are you alive|do you have a mind|can you experience feelings|do you actually feel happy
memory|neutral|inform|Memory keeps information available for later use.|For example, a previous message can help explain a follow-up.|what is memory|explain memory|define memory|how does memory work|tell me about memory|what does memory mean|can you explain memory|why is memory useful
affect|neutral|inform|Affect is a changing pattern of emotional signals.|For example, a calmness score can rise after reassurance.|what is affect|explain affect|what is an emotion|how do emotions work|define affect|tell me about emotions|what does affect mean|can you explain emotional signals
attention|neutral|inform|Attention gives more weight to relevant parts of a message.|For example, a pronoun can draw attention to an earlier noun.|what is attention|explain attention|define attention|how does attention work|what is self attention|tell me about attention|what does attention do|why does a model need attention
learning|neutral|inform|Learning adjusts a model using examples and feedback.|For example, a prediction error can guide a weight update.|what is learning|explain learning|how do models learn|what is training|how does training work|tell me about machine learning|how do you learn|what does model training do
token|neutral|inform|A token is a piece of text processed by a model.|For example, a long word may split into several tokens.|what is a token|explain tokens|define token|how does tokenization work|tell me about tokens|what are tokens|what does token mean|why split words into tokens
impermanence|neutral|inform|Impermanence means that things change over time.|For example, a sound arises and gradually fades away.|what is impermanence|explain change|what is anicca|define impermanence|tell me about impermanence|explain anicca|what does anicca mean|how would you describe impermanence
thanks|praise|reflect|You are welcome. Is there anything else you need?|We can revisit a point or move to a new question.|thanks|thank you|great work|that helped|thanks a lot|nice answer|thank you for helping|that was really helpful
correction|criticism|clarify|Which part did I get wrong?|Share the incorrect detail and I can try to correct it.|this is wrong|bad answer|you made a mistake|that is incorrect|you misunderstood me|that answer is wrong|you got it wrong|your answer has a mistake
anger|criticism|clarify|That sounds frustrating. What happened?|We can start with what upset you most.|i am angry|i feel annoyed|i am frustrated|this makes me mad|i am so annoyed|i feel angry|i am getting frustrated|i feel really mad
sadness|failure|support|That sounds hard. Would you like to talk about it?|You can start with one moment that felt difficult.|i am sad|i feel down|hard day|i am upset|i feel low|today was difficult|i feel sad today|i had a really hard day
failure|failure|support|A setback can be discouraging. What went wrong?|We could choose one small thing to try differently.|i failed|i lost|i failed my exam|my plan failed|i made a mistake|i did not pass|i failed a test|i lost the game
worry|uncertainty|support|It sounds like you are worried. What concerns you most?|It may help to separate what you know from what you fear.|i worry|i am afraid|i feel anxious|i am scared|i am worried|i feel nervous|i am nervous today|i feel worried about tomorrow
confusion|uncertainty|clarify|Which part feels unclear?|Tell me where you got stuck and we can take it slowly.|i am unsure|i am confused|i do not understand|i am lost|i need clarification|that is confusing|i feel confused|i do not understand this part
success|success|reflect|Well done! What helped you succeed?|Think of one habit that made a difference.|i won|i passed|i succeeded|i did it|i finished|i reached my goal|i passed my test|i finally won the game
study|neutral|inform|Pick one topic and test yourself without looking at your notes.|Try writing three questions and answering them from memory.|how can i study|give me study tips|help me revise|how do i prepare for exams|how should i study|i need study advice|can you help me study|any tips for exam revision
planning|neutral|inform|Choose one priority and break it into small steps.|For example, start a project by listing the materials you need.|help me plan|how do i get started|how can i plan my day|help me organize my work|how do i start a project|i need a plan|can you help me plan|how should i organize my day
clarify|uncertainty|clarify|Could you tell me what you mean?|A topic or a short example would help me understand.|help|what about it|tell me more|explain that|why|what do you mean|what is that about|can you say more
unknown|uncertainty|clarify|I do not have enough information to know that.|You could check a reliable source for the latest details.|what is the weather|what time is it|what is my name|where am i|what is the news|who won today|what is the weather today|what is the latest news
goodbye|neutral|reflect|Goodbye. Take care!|We can continue when you return.|bye|goodbye|see you|good night|talk later|see you later|bye for now|time to say goodbye
focus|neutral|inform|Try one task for ten minutes with distractions out of reach.|For example, put your phone away while you read one page.|how can i focus|help me concentrate|i keep getting distracted|how to improve focus|i cannot focus|how can i concentrate|i need help focusing|how do i avoid distractions
apology|neutral|reflect|Thanks for saying that. We can start again.|What would you like to do differently this time?|sorry|i apologize|my apologies|i am sorry|sorry about that|i owe you an apology|i am really sorry|please accept my apology
overload|failure|support|That sounds like a lot to handle. What feels most urgent?|Try listing what can wait and choosing one manageable task.|i am overwhelmed|too much work|i have too much to do|i am exhausted|i feel overwhelmed|everything is too much|i feel so overwhelmed|there is too much on my plate
privacy|neutral|inform|This service stores chat history. Avoid sharing private details.|Deleting a session removes its turns and associated ratings.|is my chat private|what data do you store|do you save my messages|tell me about privacy|where is chat history stored|do you keep my data|are my messages stored|how private is my conversation
code|neutral|inform|Start with the error message and a small example of the code.|Try to isolate the first line where the result differs from what you expect.|help me debug|my code is broken|my program fails|how do i fix my code|i have a coding error|my code does not work|my program has an error|how can i debug my program
listening|failure|support|I can listen. What would you like to share?|Take your time. You can say as much or as little as you want.|can you listen|i need to talk|i want to vent|just listen|i need someone to listen|can we talk|i just need to vent|will you listen to me
motivation|neutral|inform|Start with a task small enough to finish in five minutes.|For example, open the document and write one sentence.|i have no motivation|how do i stop procrastinating|i keep putting things off|help me get motivated|i lack motivation|i procrastinate|i am not motivated|how can i beat procrastination
feedback|neutral|inform|A rating records feedback for later review.|A rating does not immediately change my model weights.|what is feedback|how do ratings work|does feedback train you|what does a rating do|explain feedback|do ratings change your answers|how do you use feedback|does rating a reply change you
uncertain_fact|uncertainty|clarify|I cannot verify that here. What source are you using?|Check who published the claim and look for independent evidence.|is this true|can you verify this|is that a fact|are you sure|can i trust this claim|is this accurate|can you check this claim|how do you know that is true
""".strip()

FOLLOWUPS = (
    "tell me more",
    "can you explain that",
    "give me an example",
    "go on",
    "say more",
    "explain that",
    "could you say more",
    "please go on",
)


def dialogues():
    rows = []
    for line in TOPICS.splitlines():
        topic, stimulus, action, answer, detail, *questions = line.split("|")
        if len(questions) != len(FOLLOWUPS):
            raise ValueError(topic)
        for i, q in enumerate(questions):
            split = ("train",) * 6 + ("validation", "test")
            group = f"{topic}-{i}"
            common = dict(topic=topic, group=group, split=split[i], synthetic=True)
            rows.append(
                dict(
                    **common,
                    q=q,
                    a=answer,
                    label=list(presets).index(stimulus),
                    action=actions.index(action),
                    prior="",
                    memory="",
                )
            )
            rows.append(
                dict(
                    **common,
                    q=FOLLOWUPS[i],
                    a=detail,
                    label=0,
                    action=actions.index("inform"),
                    prior=q,
                    memory=q + " " + answer,
                )
            )
    # Vary follow-up wording independently from the opening.
    for row in list(rows):
        if row["split"] == "train" and row["prior"]:
            rows.append(
                dict(row, q=FOLLOWUPS[(int(row["group"].split("-")[-1]) + 2) % 6])
            )
    # A new question should override unrelated context. Pair only within a split.
    for split in ("train", "validation", "test"):
        openings = [r for r in rows if r["split"] == split and not r["prior"]]
        for i, row in enumerate(openings):
            prior = openings[(i + 17) % len(openings)]
            rows.append(
                dict(
                    row,
                    group=prior["group"] + "-switch",
                    prior=prior["q"],
                    memory=prior["q"] + " " + prior["a"],
                )
            )
    # Politeness and filler words are independent of intent. Vary them in
    # training only, preserving the original conversation group.
    train_openings = [r for r in rows if r["split"] == "train" and not r["prior"]]
    indexes = {r["q"]: i for i, r in enumerate(train_openings)}
    for row in list(rows):
        if row["split"] != "train":
            continue
        for offset, (prefix, suffix) in zip(
            (7, 39, 57, 89, 103, 139),
            [
                ("please ", " thanks"),
                ("", " right now"),
                ("hey ", " please"),
                ("well ", ""),
                ("ok ", " today"),
                ("so ", " then"),
            ],
        ):
            variant = dict(row, q=prefix + row["q"] + suffix)
            if row["group"].endswith("-switch"):
                # Avoid teaching one deterministic next topic per opening.
                prior = train_openings[
                    (indexes[row["q"]] + offset) % len(train_openings)
                ]
                variant.update(
                    group=prior["group"] + "-switch",
                    prior=prior["q"],
                    memory=prior["q"] + " " + prior["a"],
                )
            rows.append(variant)
    return rows
