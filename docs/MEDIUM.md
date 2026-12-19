# CITTA Medium pilot

Small remains in production. Medium is an English-language experiment in runs/medium-v2. The model digest starts with 9e18a23dc7244b52.

## What works

The [original dataset](../training/medium_data.py) has 96 topics and 325 two-turn episodes covering greetings, feelings, hobbies, everyday tasks, physics, biology, history and geography. It includes 25 national capitals. Each topic has one initial answer and one elaboration. The pilot handles a sequence such as “What is DNA?”, “Tell me more”, “What is gravity?” and “Go on”. Changing topics replaces the follow-up target.

The [trainer](../training/medium.py) initializes a 9,212,439-parameter model from scratch with six transformer layers, four heads, width 256 and a 256-token context. The tokenizer learned 2,281 entries out of 8,192 available slots. Training used 180 CPU steps with eight episodes per step sampled with replacement. The model estimates cognitive state. Training loss is not an accuracy measure.

For this pilot, [the response handler](../backend/app/medium.py) matches normalized wording to authored replies. Arithmetic, note recall and astronomy tools run first. Unsupported prompts receive a clarification. The decoder is evaluated separately and its unverified text is not served. Small's programming and conversation router is not included. The dataset is synthetic and has not undergone independent factual review.

## Evaluation

The [local API results](results/medium-pilot.json) include 18/18 expected fragments on development prompts after wording fixes, 6/12 on fresh prompts, four correct abstentions and six checks in a single context-switching conversation. These are small authored probes. The standalone decoder exactly reproduced zero of the 18 development replies. This pilot does not demonstrate broad conversational understanding. Before considering promotion, expand varied independent dialogue examples, evaluate factual accuracy beyond keyword matches and compare against Small's regression suites.

## Reproduce locally

Run from the repository root with the project environment active. Choose a fresh training directory. For an existing export, skip training and use its path.

~~~powershell
python -m training.medium --out runs/medium-repro --steps 180
python -m training.medium_eval runs/medium-repro --out runs/medium-report.json
python -m pytest backend/tests/test_medium.py -q
~~~
