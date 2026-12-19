"""Original training conversations. Same task, three emotional contexts, one follow-up."""

# Synthetic wording labels in model.keys order. These apply to the reply,
# independently of the incoming message and its style selector.
TONE_EXAMPLES = [
    (
        [0.85, 0.02, 0.01, 0.01, 0.2, 0.59],
        "great|love to hear|enjoy most|enjoyed working|celebrate each",
    ),
    (
        [0.20, 0.07, 0.01, 0.04, 0.12, 0.89],
        "take it one|start small|one sentence at a time|okay to pause|no pressure|give yourself a moment|just one|no rush|can feel awkward|easiest",
    ),
    (
        [0.16, 0.2, 0.01, 0.05, 0.4, 0.82],
        "that can sting|most difficult|difficult day|too much|a quiet break",
    ),
    (
        [0.38, 0.02, 0.01, 0.03, 0.61, 0.72],
        "use that momentum|exploring this topic|warm and direct|helped turn things around",
    ),
]

DATA = """
interview|help me prepare for an interview;job interview tips;how do i get ready for a job interview;interview preparation
Pick one requirement from the job description and practice describing a time you met it.
Take your time. Start with just one question you expect and practice a short answer aloud.
Great! Try a mock interview and lead with a project you enjoyed working on.
For example, explain the problem, what you did personally and what changed because of it.
decision|help me make a decision;how do i choose between two options;i need to make a choice;how can i decide
List the two options and the one thing that matters most to you. Which option protects it better?
You can take this slowly. Which part of the decision is hardest to undo?
Wonderful! Imagine a day in each future. Which ordinary details would you enjoy most?
Try asking what new information would actually change your choice. Look for that first.
starting|how do i stop procrastinating;i keep putting things off;help me get started;i am procrastinating
Make the first step small enough to do in two minutes. What would that step be?
No rush. Opening the file or laying out your materials can be enough for the first step.
Great! Set a five minute challenge and see how much of the first task you can finish.
For a writing task, start with three rough bullet points and leave the introduction for later.
friends|how do i make friends;help me make new friends;how can i meet people;i want to make friends
Choose a recurring activity you like. Seeing the same people regularly makes it easier to start talking.
It can feel awkward at first. One hello to someone you see often is a reasonable start.
Wonderful! Join a group around something you love and ask someone what brought them there.
After a good conversation, suggest something specific like meeting again before the next class.
listen|can you just listen;i just need to vent;i need someone to talk to;can i vent
Of course. Do you want to start with what happened or how it left you feeling?
I'm here to listen. Take your time. You can start wherever it feels easiest.
I'd love to hear what happened. Which moment do you keep thinking about?
What do you wish someone understood about it? I can listen without trying to fix it.
feedback|how do i handle criticism;how should i respond to criticism;someone criticized my work;how do i deal with negative feedback
Separate the comment about the work from your worth as a person. Is there a specific change you can use?
That can sting. Give yourself a moment before responding and decide which part deserves your attention.
Use that momentum to ask for one concrete example and choose a change you want to try.
You could ask, 'Can you show me a part that could be clearer and explain why?'
studygroup|help me start a study group;how can i set up a study group;how do i organize a study group;i want to form a study group
Invite two classmates and choose one topic and one meeting time for the first session.
Start small. You could ask just one classmate to work through a question with you.
Great! Give everyone a chance to teach one idea they found interesting this week.
For a half hour session, spend ten minutes comparing notes and twenty solving problems together.
email|help me write a professional email;how do i write a formal email;how should i start an email;email writing tips
Use a specific subject, greet the reader and put the request in your first sentence.
Take it one step at a time. Write what you need in plain words first. You can polish the greeting later.
Great! Start with your purpose and give the reader an easy next step.
For example, 'Hello Sam, could you review the attached outline by Friday? Thanks for your time.'
boundaries|how do i say no politely;help me set boundaries;how can i turn down an invitation;i need to decline an invitation
Thank them for asking and give a clear answer. You can keep your reason brief.
It's okay to pause before answering. You can be kind and still say no.
You can sound warm and direct. Thank them and suggest another time if you want to.
Try, 'Thanks for thinking of me. I can't join this time, but I hope it goes well.'
hobby|help me find a hobby;how do i choose a hobby;i want a new hobby;suggest a hobby
Would you prefer making something, moving around or learning a skill? Try one activity for a week.
Pick something with no pressure to perform. A short walk with a sketchbook could be enough.
Wonderful! Try a weekend challenge like learning a song or taking a photo in every color.
Borrow supplies before buying them. Notice which activity you want to return to without a reminder.
sleepyday|i had a rough day;today was hard;i had a bad day;my day was awful
That sounds hard. Would you rather talk about what happened or find a way to unwind?
I'm here to listen. What part of the day was most difficult to get through?
It sounds like the day had a mix of moments. What helped turn things around?
If talking feels like too much, you could take a quiet break and come back when you want.
goal|help me set a goal;how do i reach my goals;i want to build a habit;how do i stick to a new habit
Choose one small action, a time to do it and a way to see whether you did it.
Take one step. Choose a version of the habit you could manage even on a difficult day.
Great! Turn the goal into a seven day experiment and celebrate each day you show up.
For example, read one page after breakfast and mark a calendar when you finish.
""".strip()


def lessons():
    lines = DATA.splitlines()
    if len(lines) % 5:
        raise ValueError("Incomplete conversation")
    for i in range(0, len(lines), 5):
        topic, questions = lines[i].split("|")
        yield topic, questions.split(";"), lines[i + 1 : i + 5]
