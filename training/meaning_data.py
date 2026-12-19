"""Original additional questions and counterexamples for the fifth router."""

from training.general_data import general_examples

EXTRA = """
feedback|why vote on an assistant message|what are the up and down buttons for|what does voting on an answer accomplish|purpose of the feedback controls beside a message|explain the response rating system|what happens to a vote i submit
affect|how to interpret changes in the emotional signal|what do mood values tell us|what does the model use its mood for|what is an affect signal|explain emotional state changes|does an assistant have feelings
impermanence|describe impermanence in plain language|what does impermanence teach us about life|explain impermanence for someone new to philosophy|what does impermanence mean without the jargon|how does impermanence relate to passing time|why do things not last forever
planning|how can a large task be broken down|how to organize a complicated project|how to build an action plan from scratch|turn my goals into small tasks|can you suggest ways to prioritize work|what is an effective way to plan a busy week
focus|advice for avoiding interruptions|how do i concentrate on what matters|give me ideas to stay focused on the job|how can i stop losing concentration|what can i do to stay attentive at work|why do distractions keep pulling me away
memory|why would a bot use the last few turns|how can a machine recall a detail i mentioned|what is the benefit of remembering old messages|how chat history helps a conversation
learning|how a model corrects errors as it learns|what happens to parameters during training|how are wrong answers used during learning|why does practice improve a neural net
attention|what does an attention score measure|how does the attention mechanism connect related terms|how does ai attend to relevant text|how are relationships between words weighted
privacy|do you store what people tell you|where do our private discussions end up|can another person read my session|tell me how chat data is handled
study|what helps with revision before tests|how do students prepare for an assessment|effective strategies for learning a chapter|tips on reviewing lessons for a test
code|what should i check when my software stops working|how to spot the cause of a program failure|help diagnosing a crash in my code|my script fails with an error message
token|what is a unit of tokenized text|how does a tokenizer process a message|explain splitting a word into tokens|what does a language model read at a time
unknown|which building work requires planning approval|apply for planning permission for an extension|how much does a construction permit cost|local planning regulations for building a house|how to find a cheap study desk|study room furniture for sale|can i order a study table online|which lamp should i buy for my desk|how to fix audio feedback in headphones|why does a microphone pick up noise|what causes speaker feedback|how do i connect an amplifier|how to replace a privacy fence|privacy glass for windows|where can i buy a screen protector|why is my phone out of memory|memory upgrade for a desktop|how to play a memory game|how do i check my bank balance|what are the rules of a card game|how to use a coupon code|how to put a lens into focus|how to operate a telescope|how do i redeem a voucher|when is the next bus due|how does exercise affect health|will changes in temperature affect the battery|how to code a shopping cart|plan a route to the airport|find accommodation near campus
""".strip()


def meaning_examples():
    rows = general_examples()
    for line in EXTRA.splitlines():
        label, *texts = line.split("|")
        rows.extend((text, label) for text in texts)
    return rows
