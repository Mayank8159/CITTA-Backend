# CITTA Backend

FastAPI service, PyTorch training code and AWS Lambda infrastructure for Cognitive Intelligence through Transient Thought Architecture. The [Vercel frontend](https://citta-rose.vercel.app/) is maintained separately.

## Run locally

From the repository root with Python 3.13 in PowerShell, create an environment on first use.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements.txt
python -m training.cli smoke-test
```

Skip smoke-test if you already have a trained export in runs/nano/D/GRU/17. Running it replaces the default joint checkpoint. Model weights and user data stay outside Git.

```powershell
$env:CITTA_TOKENS = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:CITTA_TOKENS | Set-Clipboard
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Visit [Swagger](http://127.0.0.1:8000/docs). Pass the clipboard value as a bearer token, then clear the clipboard. Save the token privately if you want continued access to the same sessions. The service reads process environment variables. The example file documents them and is not loaded automatically.

## Verification

Run `python -m pytest backend -q` after exporting Nano. Check `GET /health` for HTTP status and `GET /ready` for model readiness. See [API contract](docs/API_CONTRACT.md), [training](docs/FREE_TRAINING_GUIDE.md), [results](docs/RESEARCH_EVALUATION.md) and [security limitations](docs/SECURITY_AND_PRIVACY.md).

The default model is a synthetic research experiment. Its simulated affect is a computational signal. Replies are unreliable. [AWS deployment](docs/AWS_DEPLOYMENT.md) requires container testing, security review and [cost approval](docs/COST_ESTIMATION.md). Publishing this repository does not start an API or change Vercel.

## Automation

The manual research and deployment workflows are inactive examples in infrastructure/workflow-templates. Review permissions and production approvals before enabling either template.
