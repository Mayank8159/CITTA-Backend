# Small production release

[Small replaced Nano](SMALL_RELEASE.md) on 19 December 2026. Lambda version 2 serves the existing API. Version 1 remains available for rollback.

# Conversational maturity

[Small conversation evaluation](MATURITY.md) covers 152 new training examples, follow-up routing and two local candidates. The subsequent release resolved the privacy and focus failures.

# Production hardening

See the [Small release assessment](HARDENING.md) for mixed traffic, memory, version changes and new wording.

# Reasoning and concurrency

The [Small scaling review](SCALING.md) covers calculator and tracer changes, programming accuracy and local concurrency.

# Programming questions and performance

The [latest Small evaluation](PROGRAMMING.md) reports paired decoder timings, HTTP throughput, programming lessons and integer trace checks.

# Multi-topic conversations

The [sixth Small classifier review](BREADTH.md) covers new programming subjects, topic selection, regression checks and HTTP performance.

# Topic recognition and correction

Read the [new wording and correction results](MEANING.md) for the fifth Small classifier. Nano remains live.

# Conversational generalization

The [retrained Small classifier](GENERALIZATION.md) completed 9 of 12 reserved conversations locally, up from 4. Nano remains live.

# Topic drift after staging

Small passed [24 scripted conversations](LONG_CONVERSATIONS.md#topic-drift-after-staging) locally after the topic drift fix. The [readiness review](SMALL_READINESS.md) found 3/12 complete dialogues with new wording and 864 successful local HTTP chats. Nano remains live.

# Small private staging

Read the [managed test results, cleanup and promotion decision](SMALL_STAGING.md).

# Longer conversations and deployment checks

See [the Small candidate report](LONG_CONVERSATIONS.md).

# Conversational language milestone

See the [initial comparison and follow-up regressions](NATURAL_LANGUAGE.md).

# Small readiness review

See the [new dialogue checks and paired CPU benchmark](READINESS.md).

# Small response diversity and arithmetic

See [training, comparisons and limitations](RESPONSE_DIVERSITY.md).

# Clarification and intent classification

See [the local classifier comparison and clarification results](CLARIFICATION.md).

# Session topic memory

See [topic changes, unnamed returns and fresh evaluation results](TOPIC_MEMORY.md).

# Small conversation milestone

See [six-turn training and comparison with Nano](SMALL_CONVERSATIONS.md). Nano remains deployed.

## Sydney deployment and CITTA Small pilot

The Sydney Lambda API serves the research deployment. The authenticated smoke test verified version 8476fd2108e61616, decoding, arithmetic, regeneration, feedback and session deletion. Anonymous session requests returned 401. The Vercel origin passed CORS preflight. Keep the token private.

The [Small CPU pilot](results/small-pilot.json) trained 2,025,367 parameters locally. Step 125 had the lowest validation loss and scored 1.73 test perplexity on synthetic dialogue templates. This does not measure general conversation quality. Evaluate independent multi-turn conversations before considering a replacement for Nano.

```powershell
python -m training.cli joint --dialogues --profile small --steps 125 --patience 3 --root runs/small-pilot
python -m training.cli evaluate --dialogues --profile small --root runs/small-pilot --init runs/small-pilot/dialogues/small/D/GRU/17/joint.best.pt
```

# Nano knowledge and reasoning milestone

The active neural checkpoint remains 8476fd2108e61616. The API now computes exact rational arithmetic, answers a limited set of solar system questions and searches the owner's semantic notes by title, tags, synonyms and text. These features are deterministic tools. No neural weights changed.

The [initial tool evaluation](results/knowledge-first-pass.json) passed 11 of 14 probes. Word arithmetic, orbital paraphrases and indirect venue questions were missed. After extending those grammars, [all 14 regression cases](results/knowledge-probes.json) passed. Reproduce with python -m training.knowledge_eval. This small regression suite does not establish general reasoning ability.

The [conversation rerun](results/knowledge-dialogue-check.json) matched 128/144 replies and 13/24 complete six-turn conversations. [Relevance probes](results/knowledge-relevance-check.json) still include a privacy question answered as a fact-check request. These limitations remain in the research deployment.

## Nano relevance checkpoint

Local export 8476fd2108e61616 adds 40,480 linear classifier weights and biases to the frozen 378,071-parameter Nano. The classifier maps free text to one of 32 familiar topics. Its selected question goes through the recurrent model and decoder. The classifier contains question prototypes only. User emotion telemetry still uses the original text. The routing label is an estimate of intent. It does not certify that a response is correct.

|Synthetic exact matches|Parent|Selected|
|---|---:|---:|
|Familiar requests|6/12|11/12|
|Requests needing clarification|2/6|6/6|
|Unsupported questions|2/12|12/12|
|Both turns across those 30 prompts|9/30|28/30|
|Stress prompts, first reply|4/20|12/20|
|Stress prompts, both replies|4/20|9/20|
|All six turns matched|3/24|13/24|
|All six-turn replies scored separately|72/144|128/144|
|Both short turns matched on rerun|8/32|28/32|

The initial short benchmark missed every follow-up because polite wording bypassed context routing. The phrase handling changed after inspecting the failure. The short rerun is a regression test. The stress prompts were a separate check with indirect wording and overlapping vocabulary. The new model still confused hardware memory with conversational memory and gave a general privacy explanation for a PIN question. None of the results measures human satisfaction or open-ended reliability. Output references are shared across splits. A correct paraphrase can fail exact match, and an exact template can miss the user's real need.

Review [probe failures](results/relevance-test.json), [stress replies](results/relevance-stress.json), [original regression](results/relevance-before-followup-fix.json) and [rerun](results/relevance-dialogue-test.json). The local backend suite passed 23 tests with a Mangum event-loop deprecation warning. For rollback set CITTA_MODEL to runs/previous-09c7471dc50296f1, restart Uvicorn and open a new session. The next evaluation should use consented independent human ratings, mixed intents and unfamiliar domains before increasing model size.

## Earlier six-turn checkpoint

The six-turn parent is 09c7471dc50296f1. The earlier two-turn export is intact in runs/previous-b5d4d6f68a5861d5.

Two CPU continuations used the same 378,071-parameter Nano and the same training data. The first ran 500 updates and selected update 50. The second used the focused follow-up rule, ran 200 updates and selected update 75 by validation token loss. It matched 80 of 144 validation replies compared with 66 for the first continuation and 51 for the parent. See [validation measurements](results/six-turn-validation.json).

|Exact matches on 24 synthetic test conversations|Previous|Selected|
|---|---:|---:|
|Opening|8|10|
|Example|0|12|
|Correction|2|10|
|Follow-up after correction|0|10|
|New topic|5|15|
|Follow-up after topic change|0|15|
|All six replies in a conversation|0|3|

The focused model improved six-turn exact matches from 15 to 72 of 144. Resetting history before each request reduced its total to 30. The comparison includes a retrieval rule and learned weight changes. It does not isolate the effect of either. Two-turn exact conversations fell from 9 to 8 of 32. I selected the new local research model for its longer conversation performance. These tests reuse answer templates and cannot measure open-ended helpfulness. Before scaling, test on independent, consented conversations with human relevance ratings and investigate short-turn regressions. See [test results](results/six-turn-test.json) and [reproduction instructions](FREE_TRAINING_GUIDE.md).

## Earlier Nano dialogue checkpoint

The parent export b5d4d6f68a5861d5 used 1,500 steps, batch 16 and seed 17 with the expanded synthetic dataset. The previous checkpoints are preserved. No Small run or deployment occurred.

The model trained with paired question and answer history and a masked recurrent reset at each opening. Training used 768 base examples plus 4,608 generated variants. A validation run with one preceding topic per switch scored 9/32 exact switches. Varying prior topics scored 22/32. The selected model matched 21 openings and 19 follow-ups on validation. Generalization was substantially weaker on test.

|Held-out synthetic metric|Step 50 smoke|Step 120 smoke|Dialogue Nano|Dialogue Nano without history|
|---|---:|---:|---:|---:|
|Opening action matches|6/32|5/32|20/32|20/32|
|Follow-up exact replies|0/32|0/32|10/32|1/32|
|Topic switch action matches|5/32|4/32|19/32|20/32|
|Both replies exact|0/32|0/32|9/32|0/32|

See [raw measurements](results/dialogue-results.json). The same follow-up wording was used for each test topic. Removing history clears both hidden state and episodic memory, so this comparison cannot attribute the change to either component individually. Test openings and topic changes each matched 10 of 32 reference replies. The smoke checkpoints learned different target sentences, which disadvantages them on exact match. The policy comparison uses the same four action labels. Neither measure establishes human conversational quality.

The model still produces unrelated answers on unfamiliar wording and can carry mistakes into later turns. Before scaling, collect reviewed independent dialogues, hold out new answer templates, test longer turns and evaluate relevance with human raters.

## Earlier smoke checkpoint review

The original step 120 export remains available under runs/nano/D/GRU/17. A copy resumed to 150 updates under runs/continuation. A second CPU run under runs/selection repeated seed 17 with patience 2 and stopped at step 100. The lowest validation token loss among the measured steps occurred at step 50. Both candidate exports stay local.

|Checkpoint|Validation loss|Test perplexity|
|---|---:|---:|
|50 selected|2.7798|13.69|
|120 original|3.1132|16.87|
|150 continued|3.1833|18.37|

The synthetic evaluation contains six test prompts with repeated answer templates. The results suggest overfitting. They do not establish better real conversation quality. Next, expand the training corpus and evaluate on independent conversations before promoting a release. See [training guide](FREE_TRAINING_GUIDE.md) for reproduction.
