# CITTA Large V2 at 50M

The release is step 3054 of the 100,000,000-parameter decoder. Training stopped at 50,000,000 targets. The [evaluation record](results/large-v2-50m.json) includes the complete validation split and a smaller training-time sample. The complete split has 23,634 targets, loss 2.96583 and perplexity 19.41081. These figures describe next-token prediction on this split. Instruction following and factual accuracy have not been established.

## Workspace

| Location | Contents |
| --- | --- |
| `backend/app/v2_api.py` | FastAPI endpoints and authenticated model access |
| `backend/app/v2_lambda.py` | Lambda HTTP adapter |
| `runs/checkpoint-backups/` | Private training checkpoints with optimizer state and checksums |
| `runs/releases/large-v2-50m/` | Private inference export and checksum |
| `runs/logs/` | Historical run logs |
| `docs/results/large-v2-50m.json` | Training and validation measurements |
| `infrastructure/large-v2.yaml` | Separate Sydney stack for the V2 API |

Keep weights, training data, environment files, and executed private notebooks out of Git. The inference export omits optimizer state, RNG, raw documents and the corpus manifest. Keep the full step 3054 checkpoint for recovery.

## Frontend contract

The Next.js server reads `CITTA_V2_URL` and `CITTA_V2_TOKEN`. Set them only on the server. The server sends an Authorization header with the Bearer scheme. Do not expose the token through public environment variables, browser code or logs. Existing Medium settings remain separate.

| Next.js operation | AWS route | Purpose |
| --- | --- | --- |
| `v2Complete` | `POST /v2/complete` | Up to 32 new tokens from the trained checkpoint |
| `v2Metrics` | `GET /v2/model` | Version, parameters, processed targets and full validation |
| `v2Chat` | `POST /v2/chat` | Hybrid assistant, including deterministic calculations |
| `v2Sim` | `POST /v2/simulate` | State simulation |
| No proxy required | `GET /health` | Public configuration check only |

Use this browser request on the same origin as the frontend. The Research panel provides a **Continue text** action for the same operation.

```js
const response = await fetch("/api/citta", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ op: "v2Complete", message: "Once upon a time" })
})
if (!response.ok) throw new Error(String(response.status))
const { text, version, experimental } = await response.json()
```

The input accepts 1–2,000 characters with some non-whitespace content. The response contains only the generated suffix. Model output can be repetitive, incorrect or unfinished. The public gateway excludes memory and document routes. The hybrid assistant has no bundled Wikipedia database. Invalid credentials return 401, invalid prompts return 422 and throttled calls can return 429.

## Verification and recovery

Run from the repository root with the project Python environment. Use `python -m scripts.export_v2_50m` only if restoring a missing release from the original checked backup. It refuses to overwrite an existing release. The model export digest is `4102755636e217d3fd4ec53eb77e8f15dd64d2d88d964bf8d5fc66918159b33c`.

The `citta-large-v2` stack uses an on-demand Lambda container, HTTP API, seven-day logs and its own generated secret. The image contains the exported weights. It does not fetch them on each request. Deploy only a verified digest from the Sydney private registry. The older `citta` stack serves Medium.

```powershell
python infrastructure/verify_large_v2.py
```

The verification script uses the `citta` profile in `ap-southeast-2` and never prints the token. For initial local setup only, append `--frontend ../CITTA` to populate a Git-ignored frontend environment file after the checks pass. Restart the frontend to pick up changes. Configure production server variables separately before publishing. Check usage in AWS Settings under Billing. Remove only the V2 stack and its dedicated image tag when retiring V2. Preserve the shared repository and older model tags.
