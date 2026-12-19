# API quick reference

Tool responses use source values calculator, knowledge, memory or clarification. Decoder replies retain decoder. The optional reference is the NASA page for a knowledge answer or the record ID for a matched note. A planet subject supports a next-turn question such as “Which planet comes after it?” in the same session. Each request still updates the cognitive state. On a tool response the policy field is the model prediction and the action field reflects the tool decision.

The calculator accepts parentheses, signed numbers, exact decimal fractions, words zero through twenty and four basic operators. It limits input length, token count and intermediate sizes. It never executes user code. The knowledge module encodes [planet order and classification](https://science.nasa.gov/solar-system/planets/) and a [solar wind explanation](https://science.nasa.gov/heliophysics/focus-areas/heliosphere/) from NASA. Its limited grammar does not perform live web searches.

To test note recall, POST /memory with title “Orchid meeting”, description “Room 43” and tags ["venue"]. Send “Recall my Orchid appointment location” through /chat. A close tie requests another keyword. Retrieved notes are user-provided text. Deleting the original note does not erase previously generated chat history.

See /openapi.json for request types. Session, memory, feedback and simulation calls require an Authorization header containing Bearer followed by the private token. Only the public origin belongs in CITTA_ORIGINS. The origin for the existing site is https://citta-rose.vercel.app without a trailing slash.

1. POST /sessions with an empty JSON object and retain the returned id.
2. POST /chat with the body below, replacing SESSION_ID.

```json
{"session_id":"SESSION_ID","message":"hello","previous_state":{"step":0},"variant":0,"persistence":0.65}
```

3. Read response, response_id, transition_id, model_version, user_emotion, response_emotion, response_emotion_levels, state, action and transition. Use transition.current.step as the next previous_state.step. The server owns the state.
4. POST /chat/regenerate with the latest message, the original previous step and an incremented variant. On conflict, reload GET /sessions/{id}.
5. POST /feedback with session_id, response_id and rating set to up or down. DELETE /sessions/{id} removes that session and associated records.

Use the same token for the lifetime of the session. Never embed it in a public client build.

## Reply emotion levels

In the updated backend every successful `POST /chat` and `POST /chat/regenerate` response includes two new objects. They are also saved in `turns[].reply` when retrieving a session. Older deployments and earlier saved turns may omit them. Keep the assistant's text in `response` separate from the emotion display.

This excerpt comes from a correct reply to the Hindi Nalanda quiz.

```json
{
  "response_emotion": {
    "joy": 0.8121,
    "sadness": 0.0132,
    "anger": 0.0111,
    "fear": 0.0121,
    "curiosity": 0.2093,
    "calmness": 0.5329
  },
  "response_emotion_levels": {
    "joy": "high",
    "sadness": "low",
    "anger": "low",
    "fear": "low",
    "curiosity": "low",
    "calmness": "moderate"
  }
}
```

Each score independently estimates the emotional tone of the assistant's final text, including tool results. Scores range from 0 to 1 and need not sum to 1. For a display out of 100, multiply each score by 100 and round it. Use the returned level so rounding at a boundary does not change the label.

| Level | Score |
| --- | --- |
| low | Below 0.35 |
| moderate | At least 0.35 and below 0.70 |
| high | 0.70 through 1 |

`user_emotion` estimates the user's wording. `state` tracks the session's evolving affect. Neither should be substituted for missing reply scores. These experimental values describe language cues and do not establish a person's feelings or the correctness of an answer.

Chat replies include an optional routing object with intent and decision. Decisions include matched, clarification, unsupported and context. Calculator responses and older checkpoints return null. The decision describes the input sent to the decoder. It is neither a factual confidence score nor a guarantee about generated text.
## Optional fields in local Large v1

When `GET /ready` returns `generation=large-v1`, each reply includes `response_engine`. The values are `large` for the new decoder, `medium_compatibility` for the earlier dialogue stack and its tools, and `offline_reference` for a retrieved article passage. A rejected Large generation sets `large_generation_rejected=true` on the fallback reply.

Replies with `source=reference` include `citation.title`, `citation.url`, `citation.snapshot`, `citation.attribution`, `citation.license` and `citation.excerpt=true`. The response already includes the credit line. Keep the attribution and license visible and render the excerpt as plain text. See [the Large experiment](LARGE.md) for local examples and limits.

## Adaptive wording in Medium

When the local model selects a trained response style, the optional `routing` object includes two extra fields. For example, “I'm worried. Help me pack” returns the following routing metadata.

```json
{
  "intent": "daily",
  "decision": "matched",
  "language": "en",
  "style": "gentle",
  "style_source": "explicit"
}
```

`style` can be `gentle` or `upbeat`. An explicit cue in the request produces `explicit`. A standalone cue followed immediately by a supported everyday request produces `previous_turn`. An intervening turn breaks the connection. These keys are absent on ordinary replies. Use the emotion scores to display estimated tone. The style field describes how the reply was selected and can differ from the highest score.

In v15 an odd regeneration variant for a styled everyday opening can return `routing.alternate: true`. After the opening and the regular detail, “Another tip” or “Tell me more” can return `routing.style_source` equal to `topic_followup`. The two preceding turns must share a topic and model version. Render the returned response text and emotion fields for each new variant.

## Returning to a previous topic

With a routed model, send two distinct supported subjects in one session, then ask "Can we go back to the previous topic?" A resolved return has routing.decision set to context and routing.intent set to the earlier topic. The model generates a new answer. This does not retrieve a verbatim transcript.

Session turns now include an optional intent label in episodic memory. The resolver skips short follow-ups and duplicate subjects. Tools, unsupported requests and legacy turns without labels stop the search. A recognized return with insufficient history routes to clarification. Clearing memory removes this history. User-created notes cannot seed topic returns.
## Clarification and short recaps

In local routed builds, a supported choice such as "Explain memory or attention" returns source `clarification` and ordered intent IDs in `routing.choices`. In the same session, "the latter" selects attention. An ordinal selection applies only to the most recent retained session turn. User-created notes cannot supply options.

"What were we discussing before this?" looks for a previous distinct supported topic. A successful reply uses source `recap` and offers to return to that topic. "Yes please" accepts the most recent offer. This feature summarizes the classified topic only. It does not quote earlier messages. A missing reference prompts clarification. Memory records may now include `choices` and `offered_topic`.

## Ordered arithmetic

Use a starting number and up to six operations in a message of up to 160 characters. Separate operations with commas or "then". They run left to right. Ordinary expressions still follow operator precedence.

| User message in the same session | Final result |
| --- | --- |
| Start with 12, add 3, then multiply by 2 | 30 |
| Divide that by 4 | 15/2 |
| Subtract 2 from that | 11/2 |

The response has source `calculator` and includes the intermediate equations. The latest session memory record can include `step` and `calculation`. A reference requires the immediately preceding successful numeric result in the same session. An intervening chat, deleting that record or clearing memory prevents reuse. Failed calculations do not supply a new number.
## Conversational follow-ups

The local v3 classifier exports recognize additional short requests for examples and explanations. They use the latest retained session turn when it contains a recognized intent and the expected step. For example, "Could you give a practical illustration?" can follow a question about attention. A missing reference, a cleared memory or a preceding calculator result prompts clarification for this form. A named subject such as "Tell me more about privacy" goes through intent classification.

## Longer conversations

The local backend recognizes explicit corrections such as "I meant attention, not memory." It can answer "What was our first topic?", "Which topic came after attention?" and "What did we discuss before planning?" using retained topic labels. A successful lookup returns source `recap` with the selected intent in `routing.intent`. The user can accept the offer to return to that topic on the next turn.

Positions one through five count changes between recognized subjects. Repeated labels, generic follow-ups, recaps and calculator turns do not advance the topic count. The record of a correction retains both the prior and corrected subjects in chronological order. Requests relative to a subject mentioned in multiple separate segments require clarification.

The session view shows at most 24 turns. Ordered recall uses the existing limit of 60 memory records shared across an owner's sessions and notes. It requires a continuous history starting at step one. Eviction, deletion, legacy records without step numbers or a missing subject can lead to clarification. This is a topic index, not a permanent transcript.

## Two subjects in the local v6 candidate

An explicit request such as "Explain variables and loops" returns both definitions with source `lesson`, intent `pair` and ordered subject IDs in `routing.choices`. The following turns can select "the second one", request an example and return to "the other one". Asking for an example without choosing a subject prompts clarification. A new independent topic, an intervening calculation or a missing latest record ends this selection context.

Lesson responses use authored material in the candidate export. The four programming subjects each have a definition and two examples. The twelve existing subjects each provide a definition and one example when selected through a pair. A selected lesson has a zero-based `routing.lesson_index`, where zero indicates the definition. When no further examples are available, the API asks what to explore next. Cases involving more than two named subjects can require clarification.

## Programming questions and traces

The local programming candidate can select lessons for repeated calls, variable roles, print versus return, loop choice, range endpoints and assignment versus equality. The source remains `lesson`. The optional `routing.question_key` identifies the explanation and its next example.

When `GET /capabilities` lists `trace`, send a message prefixed with `Trace Python:`, `Trace:` or `What does this print?`. For example, the following message returns intermediate values followed by 10.

~~~text
Trace Python:
total = 0
for i in range(1, 5):
    total += i
print(total)
~~~

The interpreter accepts integer assignments, updates, addition, subtraction, multiplication, floor division, remainder, one-argument print expressions and non-nested for loops over nonempty range values. Limits are 600 source characters, 100 syntax nodes, 20 iterations per loop, 40 steps and absolute integer values up to one billion. Variables last for one request. The source is `trace` for results and division by zero, or `clarification` for unsupported syntax and limits. No general Python execution is available.

## Percentage calculations, equations and conditional tracing

Look for `percentages`, `linear_equations` and `conditional_trace` in `GET /capabilities` for the local scaling candidate.

- "Increase 80 by 25% then subtract 10" returns 90. "20% of that" in the next turn returns 18. Successive percentage changes use the result of the previous operation. Percentages can also be written as "percent".
- "Solve 3x + 2 = 10" returns the exact fraction 8/3. The supported equation form is `ax + b = c` with integer or decimal coefficients, optional multiplication sign and optional constant on the left. A unique solution becomes the latest calculator result. An inconsistent equation or an identity supplies no reusable result.
- `Trace Python:` accepts an if, elif or else branch comparing two integer expressions. It traces only the chosen path and records the condition outcome. Supported comparisons are `==`, `!=`, `<`, `<=`, `>` and `>=`. The existing step and syntax limits still apply.

~~~text
Trace Python:
total = 0
for i in range(1, 7):
    if i % 2 == 0:
        total += i
print(total)
~~~

The last output is 12. Each trace starts with empty variables.

## Switching checkpoints

The updated backend preserves the session ID, transcript, visible state, step number and retained memory on a checkpoint change. It starts the next turn with empty model-specific hidden activations. Regeneration of the last reply from a different model version returns HTTP 409. Send a new message with the current step to continue. This requires the updated backend on both sides of a switch.
