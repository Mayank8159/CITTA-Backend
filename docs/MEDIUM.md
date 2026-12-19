# Medium v15 adaptive follow-ups

## Production in Sydney

On 20 December 2026 (India time), the existing [API gateway](https://rkhz7cngr0.execute-api.ap-southeast-2.amazonaws.com/ready) switched to Lambda version 3. The deployed image digest is `sha256:b3e957276aa4d683dd1a77fcaa2628dee7378d7ecc37a0dac69e23221f7fce11`. The local active checkpoint and the verification record in `runs/deployment.json` match the live model. Small is retained as Lambda version 2 and in `runs/small-rollback-793a39d4685a1a12`.

Private and public checks verified anonymous rejection, authenticated chat, regeneration, response emotion levels, a third-turn tip, Hindi quiz grading, arithmetic, feedback and deletion of test sessions. The local backend suite passed 165 tests with Medium selected. The Small-only staging check was skipped in that run and passed separately with Small selected.

The v15 checkpoint `baa38725e7dc197c` adds 36 alternate replies across six everyday topics in English, Hindi and Hinglish. The adaptive GRU reproduced all 84 training replies after 25 epochs. It has 284,361 parameters. The new cue patterns recognize the four previously missed expressions in the v14 report. These are development cases. Unfamiliar wording can still trigger a clarification.

Try “I feel a bit down. Help me pack”, then “Tell me more”, then “Another tip”. The third response uses the original topic and style if the two most recent turns are consecutive and belong to the current checkpoint. An odd regeneration variant swaps the initial advice with the alternate. This leaves the other response available for the third turn.

All [36 variation checks](results/v15-variation.json) and [36 paired conversations](results/v15-adaptive.json) passed. The [emotion](results/v15-emotions.json), [multilingual](results/v15-dialogues.json), [India](results/v15-india.json) and [English](results/v15-regression.json) reports cover additional checks. These are bounded examples, and the cue matcher still relies on explicit expressions of mood.

The release includes the previous Small checkpoint as a compatibility fallback for selected English topics, history references and programming choices. The main model is Medium. Both use the Medium reply tone estimator. Recurrent hidden values are cleared across the fallback boundary. The Linux image passed the 63-turn session probe, five advanced checks, and an additional six-turn v15 conversation under a 1 GiB limit.

## Reproduce v15

Use the v14 checkpoint and the pinned Small release. Build into a fresh directory.

```powershell
python -m training.indic_v15 --base runs/medium-v14 --small runs/promote/small --out runs/medium-v15
python -m training.adaptive_eval runs/medium-v15 --out docs/results/v15-adaptive.json
python -m training.variation_eval runs/medium-v15 --out docs/results/v15-variation.json
python -m training.reply_eval runs/medium-v15 --out docs/results/v15-emotions.json
python -m training.indic_v12_eval runs/medium-v15 --out docs/results/v15-dialogues.json
python -m training.india_eval runs/medium-v15 --out docs/results/v15-india.json
python -m training.medium_generation_eval runs/medium-v15 --parent runs/medium-v4 --out docs/results/v15-regression.json
python -m infrastructure.check_image runs/medium-v15
```

# Medium v14 emotion-aware replies

The local checkpoint `e6c7adf6075e51f8` changes the advice itself when a user directly expresses a supported feeling. Compare two replies from the [API checks](results/v14-adaptive.json).

| User | Assistant |
| --- | --- |
| I'm really worried. Help me plan my day. | Take your time. Pick just one thing that needs doing today. Give it a short time slot and leave some room to rest. |
| I'm excited. Help me plan my day. | Great! Give your favorite project a spot on today's calendar. Choose one small milestone and a way to celebrate it. |

## Scope and limits

The [cue matcher](../backend/app/adaptive.py) recognizes selected first-person expressions of sadness, worry, anger and happiness in English, Hindi and Hinglish. It selects a learned reply using the cue, topic and language. It does not infer a person's mental state from the six numerical scores. Standalone cues can affect the next everyday request in that session. A session step or model version mismatch prevents reuse. The [API reference](API_CONTRACT.md#adaptive-wording-in-medium-v14) explains the optional style fields.

The v13 weights stayed fixed. A separate 229,573-parameter GRU trained for 25 epochs reproduced 48 authored replies. Twelve address standalone feelings. The remaining 36 give two styles of advice on planning, concentrating, boredom, apologies, groceries and packing across three languages. The next detail uses the original everyday lesson. The v13 tone estimator can assign baseline scores to a styled reply if it misses its wording.

## Evaluation

All 12 standalone cases, 36 paired requests and 36 one-turn carryover sequences passed. The 13 controls covered negation, reported speech and other potential false matches. Four interruption checks verified that a calculation or unrelated factual turn ended the effect. The [first wording run](results/v14-first.json) matched 8 of 12 fresh phrasings. Those examples became development cases when the cue parser changed.

The final matcher passed all 12 development rechecks. A second set of 12 phrasings initially matched seven. Correcting the multiword boundary in “right now!” brought this to eight. The four unrecognized cues were “I feel a bit down”, “I am delighted today”, “मुझे थोड़ा डर लग रहा है” and “Main kaafi khush hu”. The first still received a supportive reply from the older English model.

The [English comparison](results/v14-regression.json) changed three responses to emotional statements. The prior exact count fell from 18 to 17, and comparison matches fell from 36 to 35 because the happy reply used different wording. All 432 original decoder checks still matched. The [India checks](results/v14-india.json), [multilingual and quiz checks](results/v14-dialogues.json) and [reply score checks](results/v14-emotions.json) retained their previous scores.

## Reproduce v14

Start from the v13 final checkpoint with a fresh output directory.

```powershell
python -m training.indic_v14 --base runs/medium-v13-final --out runs/medium-v14
python -m training.adaptive_eval runs/medium-v14 --out docs/results/v14-adaptive.json
python -m training.reply_eval runs/medium-v14 --out docs/results/v14-emotions.json
python -m training.indic_v12_eval runs/medium-v14 --out docs/results/v14-dialogues.json
python -m training.india_eval runs/medium-v14 --out docs/results/v14-india.json
python -m training.medium_generation_eval runs/medium-v14 --parent runs/medium-v4 --out docs/results/v14-regression.json
```

# Medium v13 reply emotions and everyday intent recognition

The local candidate `da39f57fcff0ab1a` adds two small trained components to the frozen v12 model. Each successful chat or regenerated reply carries [six scores and level labels](API_CONTRACT.md#reply-emotion-levels). Try `नालंदा`, `quiz me`, `Delhi`, then `Bihar` in one session. The [recorded responses](results/v13-emotions.json) show curiosity at 0.7896 on the question and joy at 0.8121 on the confirmation.

## What the scores mean

A ridge regression model trained on 106 synthetic examples estimates six independent values from words, short phrases and question punctuation in the final response. The values are clipped to 0 through 1. Unrecognized text receives a common baseline, so factual replies often share the same scores. The labels are illustrative. Sarcasm, negation and context can change meaning in ways the model misses. Scores describe the completed reply and do not change the generated text. Older checkpoints running on this updated backend use their existing emotion predictor on the reply text.

## Recognition checks

The everyday classifier uses 332 labeled examples to predict one of 18 topic and language pairs or a rejection. A prediction requires a score of at least 0.8 and an unambiguous set of known content words. Existing lessons and conversational context have priority. This classifier cannot infer a new synonym that it has never seen.

The [v12 checks repeated on v13](results/v13-dialogues.json) matched all 12 previous wording cases, up from 9. Treat those cases as development examples. In the [additional assessment](results/v13-emotions.json), 8 of 16 prompts matched the expected reply exactly. One received relevant advice from the earlier English lesson about distractions. Seven triggered clarification. All eight unsupported prompts received clarification. The [English regression suite](results/v13-regression.json) retained all 18 earlier exact responses. The [India suite](results/v13-india.json) retained its v12 scores.

## Reproduce v13

Use the v12 final checkpoint and a new output directory. The evaluation scripts use temporary local sessions.

```powershell
python -m training.indic_v13 --base runs/medium-v12-final --out runs/medium-v13-final
python -m training.reply_eval runs/medium-v13-final --out docs/results/v13-emotions.json
python -m training.indic_v12_eval runs/medium-v13-final --out docs/results/v13-dialogues.json
python -m training.india_eval runs/medium-v13-final --out docs/results/v13-india.json
python -m training.medium_generation_eval runs/medium-v13-final --parent runs/medium-v4 --out docs/results/v13-regression.json
```

# Medium v12 everyday conversations and short answers

The [everyday lessons](../training/indic_daily.py) cover planning a day, concentrating, finding something to do, apologizing, shopping and packing. Each has an opening and a follow-up in English, Hindi and Hinglish. For example, try `Help me pack`, then `in Hindi`, then `और बताओ` in one local session.

## How grading works

Open a Hindi or Hinglish practice lesson and ask for a quiz. Try the following turns in the same session.

| Message | Expected behavior |
| --- | --- |
| नालंदा | Introduce Nalanda |
| quiz me | Ask which present-day state it was in |
| Delhi | Invite another attempt |
| Bihar or Delhi | Ask for a shorter answer without grading it |
| Bihar | Confirm the answer and explain it in Hindi |

The [grading rules](../backend/app/indic_answers.py) compare a normalized short answer with accepted variants and known incorrect choices for the active question. Either script is accepted. A recognized wrong answer keeps the question open. Unrecognized short answers may trigger a clarification or switch to a recognized topic. Users can request `show answer`. The grader cannot assess essays or all valid paraphrases. A response in a new session or after changing topics cannot earn credit for the previous question.

## Training and evaluation

The local export `63cef047599d8520` has 30 topics and 274 example prompts. The auxiliary GRU has 379,371 parameters and reproduced 196 replies after 25 epochs. The new lessons account for 36 replies. Selected phrase substitutions handle synonym and wording variants. The grading decisions and feedback prefixes are rules, while the decoder generates the lesson replies and worked answers.

The [first run](results/v12-first.json) matched 8 of 12 everyday development prompts exactly. One other response was a relevant alternative from the earlier English model. After routing changes, the [final API run](results/v12-dialogues.json) matched all 12 development prompts and 9 of 12 separate prompts. The three clarifications were “I want to apologize to my friend”, “मेरा ध्यान बार बार भटकता है” and “Dost ko sorry kaise bolu?”.

All 18 everyday lesson pairs, 24 short-answer checks and six retry sequences passed. The retry sequences use the Nalanda question. The small sample measures these examples only. See the [English regression results](results/v12-regression.json) and [India lesson checks](results/v12-india.json) for the earlier suites.

## Reproduce v12

Start with the v8 base checkpoint and the v4 comparison checkpoint. Use fresh output directories in the project environment.

```powershell
python -m training.indic_train --everyday --out runs/v12-core
python -m training.indic_export --base runs/medium-v8-final --core runs/v12-core --everyday --out runs/medium-v12-final
python -m training.indic_v12_eval runs/medium-v12-final --out docs/results/v12-dialogues.json
python -m training.india_eval runs/medium-v12-final --out docs/results/v12-india.json
python -m training.medium_generation_eval runs/medium-v12-final --parent runs/medium-v4 --out docs/results/v12-regression.json
```

# Medium v11 recall practice

The local candidate adds a question and a worked answer after the first two replies. Try `अशोक`, `और बताओ`, `सवाल पूछो`, `in Hinglish`, then `show answer` in one session. You can also request a question directly with `quiz me` after opening a supported Hindi or Hinglish lesson. Use the answer to check your own recall. The model does not grade free-text answers.

The [practice data](../training/indic_practice.py) draws on the existing lessons about Ashoka, Gandhi, Nalanda, Qutb Minar, the Gita, bhakti, the Buddha, Buddhism, Mahavira, Jainism, Diwali and study skills. Each has one question in each language. The other topics retain their original two replies. English practice is unavailable.

The auxiliary GRU has 310,687 parameters. After 25 epochs it reproduced 160 replies, including 48 new ones. The English weights stayed fixed. The router uses explicit phrase substitutions for selected variants such as `के विषय में` and `के बारे में`.

## Local API results

The [dialogue run](results/v11-dialogues.json) passed all 24 practice sequences and 24 language switches. It answered all 12 questions from the previous wording set, including the three v10 misses. It answered 9 of 12 additional questions. It requested clarification for “भगवान महावीर का परिचय दीजिए”, “Nalanda kis jagah par tha?” and “Mujhe exam preparation tips do”. These small checks exercise known topics and do not establish general Hindi fluency.

## Reproduce v11

Use the v8 base checkpoint with fresh output directories and the project environment active.

```powershell
python -m training.indic_train --extended --out runs/v11-core
python -m training.indic_export --base runs/medium-v8-final --core runs/v11-core --extended --out runs/medium-v11
python -m training.indic_v11_eval runs/medium-v11 --out docs/results/v11-dialogues.json
python -m training.india_eval runs/medium-v11 --out docs/results/v11-india.json
python -m training.medium_generation_eval runs/medium-v11 --parent runs/medium-v4 --out docs/results/v11-regression.json
```

# Medium v10 Hindi and Hinglish follow-ups

Try these five turns in one session with the local candidate.

1. `बुद्ध`
2. `उन्हें ज्ञान कहाँ मिला?`
3. `in hinglish`
4. `aur mahavir?`
5. `Unhone kya sikhaya?`

The second question uses the previous topic. The third turn switches the detail to Hinglish. The fourth starts Mahavira's lesson, so the fifth question uses his teachings.

The v10 export reuses the v9 decoder weights. It adds a second lookup after exact matching for Hindi and Hinglish. This lookup normalizes selected spellings and compares sorted words, retaining repeated words. It rejects conflicting entries at load time. Seven topics have explicit questions that can request the existing detail. Each lesson still has just two replies. This approach can miss synonyms and cannot distinguish every change of meaning caused by word order.

## Local evaluation

The [v9 baseline](results/v10-baseline.json) and [v10 candidate](results/v10-dialogues.json) use the same API checks. The original 12 questions went from 9 to 12 correct. The 16 development phrasings went from 0 to 16 correct, and complete extended conversations went from 1 to 5 out of 5. Both candidates clarified all eight new unsupported questions.

On 12 additional questions written after the routing changes, v9 answered one and v10 answered nine. The three clarifications were “गांधी जी के विषय में बताइए”, “कितनी ऊँची है कुतुब मीनार?” and “Bhakti kise kehte hain?”. These results measure a small sample of wording variations within the course.

## Reproduce

Use the [v9 training instructions](MULTILINGUAL.md) to prepare the base and decoder. Run the following from the project root with the environment active.

```powershell
python -m training.indic_export --base runs/medium-v8-final --core runs/v9-expanded --flexible --out runs/medium-v10
python -m training.indic_v10_eval runs/medium-v9-release --out docs/results/v10-baseline.json
python -m training.indic_v10_eval runs/medium-v10 --out docs/results/v10-dialogues.json
python -m training.india_eval runs/medium-v10 --out docs/results/v10-india.json
python -m training.medium_generation_eval runs/medium-v10 --parent runs/medium-v4 --out docs/results/v10-regression.json
```

# Medium v9 Hindi and Hinglish

The [multilingual report](MULTILINGUAL.md) covers local training, language switches and the three missed prompts.

# Medium v8 Indian history and religious traditions

The [v8 candidate](INDIA.md) adds 44 lessons and selected cross-topic follow-ups. See the report for sources, evaluation and reproduction.

# Medium v7 offline factual questions

Small remains live. The previous candidate was runs/medium-v7, version 6e9c3a5a37808dd9. The 136-topic decoder and its 344 reply vectors are unchanged. The [exporter](../training/medium_export.py) retrains the classifier with [64 additional prompts](../training/medium_v7.py) and enables a separate [offline question handler](../backend/app/medium_facts.py).

## Scope

The handler matches specific English question forms, combines [local records](../backend/app/medium_records.py) and formats the result. It does not search the web at runtime. This is deterministic backend behavior, separate from neural generation.

| Area | Example | Coverage |
| --- | --- | --- |
| Chemistry | Which has more protons, iron or carbon? | 118 elements, atomic numbers, symbols and proton counts from the [CIAAW table](https://ciaaw.org/atomic-weights.htm) |
| Geography | Are Paris and Stockholm on the same continent? | 30 country and capital pairs with continent labels |
| Biology | Are bats and dolphins both mammals? | 63 animal names in seven basic groups |
| History | How many years between Indian independence and the first Moon landing? | 11 milestones. Differences use calendar years only. Events in the same year are left unordered. |
| Everyday calculations | Convert 3250 mL to liters | Nine metric units across length, mass and volume using [NIST metric prefixes](https://www.nist.gov/pml/owm/metric-si-prefixes) |

For a short contextual exchange, ask “What is the symbol of sodium?”, then “What comes after it?” and “What is its atomic number?”. An unrelated intervening turn clears the subject. The response source is knowledge or calculator. Ambiguous conversions can return clarification. The frontend contract is unchanged.

## Results

The [paired evaluation](results/medium-composition.json) used both exports with the same backend. The 25 factual questions were authored for supported operations. They measure targeted coverage rather than general factual accuracy. Wording checks look for an expected phrase.

| Test | v6 | v7 |
| --- | ---: | ---: |
| Factual questions and conversions | 0/25 | 25/25 |
| New conversational wording | 4/16 | 9/16 |
| Unsupported requests declined | 8/8 | 8/8 |
| Context sequence | 2/7 | 7/7 |

All seven new wording misses returned a clarification. Examples include asking about stress at work and who ordered construction of the Taj Mahal. The [previous wording set](results/medium-composition-depth.json) improved from 16/24 to 24/24 after targeted training. All 24 extended conversations and 24 regenerated openings passed. The backend suite passed 128 tests with an existing Mangum deprecation warning.

The [regression checks](results/medium-composition-regression.json) passed all 734 classifier prompts, 344 trained replies, six earlier dialogues and 32 unsupported controls. These are familiar examples.

## Reproduce locally

Use the existing v6 training export and pinned v4 parent, with an unused output directory.

~~~powershell
python -m training.medium_export --base runs/medium-v6-core --parent runs/medium-v4 --out runs/repro-v7 --compose
python -m training.medium_facts_eval runs/medium-v6 runs/repro-v7 --out runs/paired.json
python -m training.medium_depth_eval runs/repro-v7 --parent runs/medium-v4 --out runs/depth.json
python -m training.medium_generation_eval runs/repro-v7 --parent runs/medium-v4 --out runs/regression.json
python -m pytest backend -q
~~~

# Medium conversation depth

Small is live. The previous local serving bundle was runs/medium-v6, version b2d70403e332e481. The intermediate training directory runs/medium-v6-core is for export only.

## Conversation behavior

The [additional material](../training/medium_depth.py) adds 72 targets and 90 classifier examples. On 24 of 136 topics, a user can regenerate the opening to see another answer and ask three successive follow-up questions. For example, ask about gravity, then say “Go on”, “What else?” and “Keep going”. Ask about photosynthesis to start a new sequence. A further request after the third detail asks for clarification. A session step mismatch, an intervening tool reply or a checkpoint change prevents continuation.

The other 112 topics retain one opening and one follow-up. On extended topics the two opening variants alternate by variant number. Detail turns remain deterministic. Topic and depth select a trained vector, so responses are bounded by the teaching material. This experiment uses 344 learned vectors and 670 classifier examples. It does not add open-ended generation.

## Local evaluation

The [previous export](results/medium-depth-before.json) matched 3/24 expected fragments on a new wording set. The [candidate](results/medium-depth.json) matched 16/24. All eight misses were clarifications, including a grocery list request and a question about the equator. The [test](../training/medium_depth_eval.py) checks for overlaps with original training variants and the new classifier prompts. The questions are synthetic and were written by the developer.

All 24 extended conversations passed. Each tested a regenerated opening, three details, a switch to another extended topic, three more details and a final clarification. The previous export was evaluated only on the wording set.

The [regression report](results/medium-depth-regression.json) records 344/344 trained replies reconstructed, 670/670 training prompts routed, 18/18 prior exact matches, 36/40 earlier comparison questions, 17/18 earlier wording questions, 32/32 unsupported prompts declined and 6/6 earlier conversations. The earlier wording sets informed training and now serve as regression checks. The backend suite passed 122 tests with one existing Mangum deprecation warning.

## Reproduction

Use the pinned v4 checkpoint and fresh output paths. The depth run trained from v4 for 18 epochs with 396 optimizer steps.

~~~powershell
python -m training.medium_decoder --base runs/medium-v4 --out runs/depth-core --depth --epochs 18
python -m training.medium_export --base runs/depth-core --parent runs/medium-v4 --out runs/depth-serving
python -m training.medium_generation_eval runs/depth-serving --parent runs/medium-v4 --out runs/regression.json
python -m training.medium_depth_eval runs/depth-serving --parent runs/medium-v4 --out runs/dialogues.json
python -m pytest backend -q
~~~

# Medium generation experiment

Small remains live. The previous serving export was runs/medium-v5-serving, version 7d1b7d5d8a6345f2. The intermediate training directory runs/medium-v5 is not a serving export.

## What changed

The old unassisted decoder often repeated a sentence about the French Revolution across unrelated questions. The [new trainer](../training/medium_decoder.py) starts from the previous Medium checkpoint, freezes the encoder and fits the transformer decoder with 272 learned vectors, one opening and one follow-up for each of 136 topics. Each vector has 256 values. Training ran for 18 epochs and 306 optimizer steps, with additional weight on predicting the first token.

The [serving export](../training/medium_export.py) removes the written answer table. A [topic classifier](../backend/app/medium_generation.py) selects a vector and the decoder generates tokens greedily. A follow-up can use only the immediately preceding opening from the same model version and session step. The recurrent state still updates, but the selected vector drives the text. Regeneration produces the same wording. Unsupported requests use a fixed clarification. Arithmetic, astronomy and note tools still have priority.

## Interpretation

The [evaluation report](results/medium-generation.json) separates trained material from questions with new wording.

| Check | Result |
| --- | ---: |
| Trained target texts reproduced with the correct vector supplied | 272/272 |
| Training prompts routed to the intended topic | 580/580 |
| Earlier 18 openings exactly matching the previous served replies | 18/18 |
| Previous wording comparison, expected fragment present | 29/40 |
| Fresh wording, expected fragment present | 11/18 |
| Unsupported prompts declined | 32/32 |
| Complete six-turn conversations | 6/6 |

The 18 exact matches use the classifier. The earlier 1/18 score disabled the classifier, so these scores measure different paths. On the same 40-question fragment test, the previous written-answer system scored 30/40. The new system missed the word “lonely” in a supportive response. Seven fresh questions triggered clarification, including questions about fish getting oxygen and the purpose of roots.

The [evaluation script](../training/medium_generation_eval.py) checks the fresh prompts against training variants. It uses the parent answers for scoring only. The six-turn conversations test an opening, a follow-up, a change of topic, another follow-up, arithmetic and a final request for detail. These synthetic results demonstrate memorization and limited paraphrase handling. They do not establish open-ended conversation or the ability to derive new facts.

## Reproduction

Use a project environment with the pinned Medium v4 checkpoint and choose fresh output directories.

~~~powershell
python -m training.medium_decoder --base runs/medium-v4 --out runs/repro-decoder
python -m training.medium_export --base runs/repro-decoder --parent runs/medium-v4 --out runs/repro-serving
python -m training.medium_generation_eval runs/repro-serving --parent runs/medium-v4 --out runs/generation.json
python -m pytest backend -q
~~~

# Medium learned topic matching

Small remains live. The earlier local Medium checkpoint was runs/medium-v4, version a9432c866622124c.

The [continuation trainer](../training/medium_continue.py) started from 1511adf87910f2a9 and kept its tokenizer. It ran 240 more optimization steps, sampling from 3,480 synthetic two-turn examples. Three batches in four used only the opening. Every fourth batch replayed both turns. The new topics include plant roots, density, glaciers, early Indian presidential history, weekly planning and taking notes.

The [classifier](../training/medium_match.py) uses 580 prompt entries across 136 topics. It learns from words, prefixes and word pairs using TF-IDF and logistic regression. If the previous rules miss, a candidate needs a clear lead over the second choice and vocabulary support for the question. Answers still come from written material. The classifier does not infer new facts.

## Evaluation

The [paired API evaluation](results/medium-matcher.json) uses the same weights and answer set with the classifier disabled and enabled. Each request starts a fresh session. The [evaluation script](../training/medium_compare.py) rejects overlap with continuation openings after word normalization. One overlapping prompt was replaced before the final run. These are authored question variants, not independent human ratings or a test of unseen topics.

| Check | Rules alone | Rules and classifier |
| --- | ---: | ---: |
| Previously covered topics | 2/24 | 15/24 |
| Newly added topics | 8/16 | 15/16 |
| Unsupported prompts declined | 16/16 | 16/16 |

Success requires an expected phrase in a substantive response. The ten misses returned clarifications. Examples include asking for the role of the heart, help with a shopping list and when the United Nations began.

The earlier 24-question test is now development data. It went from [12/24](results/medium-expanded.json) to [18/24 with the classifier alone on the parent](results/medium-matcher-control.json) and [22/24 with the updated checkpoint](results/medium-continuation.json). The updated checkpoint kept 18/18 original openings, 12/12 prior paraphrases, 24/24 development questions, six context checks and 16 abstentions. The independent decoder still reproduced only 1/18 answers exactly with lookup disabled. Medium remains experimental. The backend suite passed 118 tests.

## Reproduce locally

Use the project environment, the pinned parent and fresh output paths.

~~~powershell
python -m training.medium_continue --base runs/medium-v3 --out runs/repro-core
python -m training.medium_match --base runs/repro-core --out runs/repro-medium
python -m training.medium_compare runs/repro-medium --out runs/paired.json
python -m training.medium_eval runs/repro-medium --out runs/regression.json
python -m pytest backend -q
~~~

# Medium expansion

Small remains live. The earlier candidate was runs/medium-v3, version 1511adf87910f2a9. The [original pilot](#citta-medium-pilot) is the comparison checkpoint.

## What changed

The [expanded teaching set](../training/medium_expand.py) adds 24 topics, including rainbows, food chains, climate, the French Revolution, work presentations and everyday conversation. There are 120 answer pairs. Six wording variants per base prompt produce 2,784 distinct two-turn episodes from 464 base prompts. Many share the same answer. This is synthetic English data.

A new 9,212,439-parameter Medium model trained from scratch on CPU for 420 optimization steps with eight sampled episodes per step. The tokenizer learned 2,832 entries. The API still selects written answers through a bounded lookup. The expanded checkpoint enables additional wording rules for indirect questions, requests for help, emotional language and reverse capital questions. These rules account for some improvements. The comparison measures the whole system and does not isolate training effects.

## Paired local evaluation

| Check | [Pilot](results/medium-before-expansion.json) | [Expanded](results/medium-expanded.json) |
| --- | ---: | ---: |
| Original development prompts | 18/18 | 18/18 |
| Previous unfamiliar prompts, now used for development | 6/12 | 12/12 |
| Additional development questions | 3/24 | 24/24 |
| Held-out wording | 2/24 | 12/24 |
| Unsupported requests correctly declined | 16/16 | 16/16 |
| Context and arithmetic checks in one conversation | 6/6 | 6/6 |
| Standalone decoder exact replies on original prompts | 0/18 | 1/18 |

The [new questions](../training/medium_cases.py) include both familiar and newly added topics. The first 24 informed wording rules. The last 24 were scored separately and checked for training-prompt overlap. Expected fragments are a limited proxy for correctness. The decoder check requires the entire served answer to match with retrieval disabled.

All 12 misses on the held-out set returned a clarification, including ordinary requests about tiredness, how fish breathe and organizing files. Broader paraphrase understanding and independent answer generation remain the biggest gaps. The full backend suite passed 117 tests with one existing Mangum warning.

## Reproduce the expansion

Use the project environment from the repository root and a fresh output directory.

~~~powershell
python -m training.medium --expand --out runs/medium-expanded-repro --steps 420
python -m training.medium_eval runs/medium-expanded-repro --out runs/medium-expanded-report.json
python -m pytest backend -q
~~~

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
