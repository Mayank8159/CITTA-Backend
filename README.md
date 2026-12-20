# CITTA Backend

**Large V2** is frozen at 50 million pretraining targets and 100 million parameters. See [the API and frontend guide](docs/LARGE_V2_API.md) for the separate inference service, verified weights, deployment and request examples. The existing Medium service is independent.

**Cognitive Intelligence through Transient Thought Architecture**

CITTA is an experimental conversational AI backend built with FastAPI and PyTorch. It combines a recurrent conversation state with a small language model, arithmetic, a limited set of astronomy facts, and saved-note retrieval.

[Frontend](https://citta-rose.vercel.app/) | [API reference](docs/API_CONTRACT.md) | [Training guide](docs/FREE_TRAINING_GUIDE.md) | [Experiment results](docs/IMPLEMENTATION_PROGRESS.md)

## Project status

[Large v1](docs/LARGE.md) is a local experiment. Its 42.6 million parameter core generates advice for 12 everyday topics and adjusts the wording to explicit emotional cues. The backend also supports attributed offline article excerpts and retains Medium for existing conversations. [See the local checks and open questions](docs/results/large-v1.json).

[Medium v15](docs/MEDIUM.md) is live in Sydney on Lambda version 3. [Check readiness](https://rkhz7cngr0.execute-api.ap-southeast-2.amazonaws.com/ready). The gateway and authentication scheme are unchanged. Small version 2 remains available for rollback.

Try “I'm worried. Help me pack”, “Tell me more”, then “Another tip” in one session. Each chat reply includes [six emotion scores](docs/API_CONTRACT.md#reply-emotion-levels). Tone adaptation supports selected everyday topics in English, Hindi and Hinglish.

The [Small release review](docs/HARDENING.md) verified 7,728 concurrent replies across two local runs and tested checkpoint rollback. The earlier candidate completed 8 of 12 conversations in that review. See [reasoning and concurrency](docs/SCALING.md) for the candidate changes.

Earlier work includes [classifier training](docs/GENERALIZATION.md), [local HTTP load testing](docs/SMALL_READINESS.md) and [private Sydney staging](docs/SMALL_STAGING.md). All temporary staging resources were removed.

[Long conversation results and deployment checks](docs/LONG_CONVERSATIONS.md) cover 12-turn dialogues and a 63-turn local container probe.

The [natural language experiment](docs/NATURAL_LANGUAGE.md) evaluates 642 training examples and new conversation prompts locally.

[Generalization and CPU benchmarks](docs/READINESS.md) document an earlier Small evaluation. In that earlier evaluation, Small matched 14 of 36 new dialogue replies, tying the updated Nano classifier.

The [clarification experiment](docs/CLARIFICATION.md) evaluates paraphrases, two-topic choices and short recaps locally.

[Local topic memory results](docs/TOPIC_MEMORY.md) cover topic changes, follow-ups and returning to an earlier subject.

| Model | Status | Evidence |
| --- | --- | --- |
| Nano | Retained as Lambda version 1 for rollback | [Deployment checks](docs/IMPLEMENTATION_PROGRESS.md) and [local benchmark](docs/results/nano-deployment-benchmark.json) |
| Small | Retained as Lambda version 2 for rollback | [Previous release](docs/SMALL_RELEASE.md) |
| Medium | Live on Lambda version 3 for authenticated research | [Medium release and evaluation](docs/MEDIUM.md) |
| Large | Local experimental checkpoint, opt in with `CITTA_MODEL=runs/large-v1-candidate` | [Training, capabilities and limitations](docs/LARGE.md) |

The models train on synthetic examples. They can misunderstand questions and generate incorrect answers. Treat simulated emotion as model state. Avoid sensitive data and review the [security and privacy limitations](docs/SECURITY_AND_PRIVACY.md) before deploying.

## Run locally

Use Python 3.13 and PowerShell from the repository root. The frontend lives in a separate project. This setup runs on CPU without an AWS account.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements.txt
python -m training.cli smoke-test --root runs/quickstart
$env:CITTA_MODEL = "runs/quickstart/nano/D/GRU/17"
$env:CITTA_TOKENS = python -c "import secrets; print(secrets.token_urlsafe(32))"
python -m pytest backend -q
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

The smoke test creates a small demonstration checkpoint. It replaces previous files in the quickstart directory. To use a trained export instead, set `CITTA_MODEL` to its directory. Git excludes weights, session databases and credentials. The service reads process environment variables directly. See [the configuration example](.env.example).

Open [readiness](http://127.0.0.1:8000/ready) to confirm the model loaded. Browse [Swagger UI](http://127.0.0.1:8000/docs) for the full API.

## Try a conversation

To use the same token from a second PowerShell window, run `$env:CITTA_TOKENS | Set-Clipboard` in the first window **before** starting Uvicorn. Then run the following in the second window. Skip the clipboard step on shared machines.

```powershell
$api = "http://127.0.0.1:8000"
$headers = @{ Authorization = "Bearer $(Get-Clipboard)" }
Set-Clipboard -Value " "
$session = Invoke-RestMethod "$api/sessions" -Method Post -Headers $headers -ContentType application/json -Body '{}'
$body = @{
    session_id = $session.id
    message = "2 + 3 * 4"
    previous_state = @{ step = 0 }
} | ConvertTo-Json
$reply = Invoke-RestMethod "$api/chat" -Method Post -Headers $headers -ContentType application/json -Body $body
$reply.response
Invoke-RestMethod "$api/sessions/$($session.id)" -Method Delete -Headers $headers
```

The expected result is 14. For a follow-up, keep the session and pass `$reply.transition.current.step` as the next step. Anyone with the bearer token can access that owner's data. Keep it out of frontend source and Git.

## Repository guide

| Path | Contents |
| --- | --- |
| [backend/app](backend/app/) | HTTP routes, inference, tools, storage and Lambda handler |
| [backend/tests](backend/tests/) | API, model, training and deployment checks |
| [training](training/) | Data generation, training, evaluation and benchmarks |
| [notebooks](notebooks/) | Colab and Kaggle training notebooks |
| [infrastructure](infrastructure/) | Lambda image, SAM template, pricing and deployment verification |
| [docs](docs/) | Architecture, experiments and operating instructions |
| [docs/results](docs/results/) | Machine-readable evaluation reports |

## Training and deployment

Start with the [architecture](docs/CITTA_ARCHITECTURE.md) and [dataset registry](docs/DATASET_REGISTRY.md). Follow the [training guide](docs/FREE_TRAINING_GUIDE.md) to reproduce the dialogue experiments. Compare [evaluation methods](docs/RESEARCH_EVALUATION.md) before interpreting scores.

Review the [AWS deployment guide](docs/AWS_DEPLOYMENT.md) and [cost estimates](docs/COST_ESTIMATION.md) before provisioning resources. Deployment is manual. The [workflow templates](infrastructure/workflow-templates/) are inactive examples. Pushing code does not deploy the API or modify the Vercel frontend.
