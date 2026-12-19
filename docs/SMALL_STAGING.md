# Small private staging assessment

**Keep Nano live.** On 19 December 2026, Small `3a4c07f31a835d9d` passed the private infrastructure checks in Sydney. The staging resources were then removed. The original Nano version `8476fd2108e61616` remained healthy and anonymous session requests returned 401.

## What passed

The [private SAM stack](../infrastructure/staging.yaml) used a digest-pinned image, a 1,024 MB Lambda, a separate on-demand DynamoDB table, a dedicated execution role and a log group. No public endpoint was created. The [probe](../infrastructure/stage_checks.py) sent synthetic API Gateway v2 events by authenticated direct Lambda invocation.

- The readiness response reported the expected model, profile and frontend origin. Anonymous session access failed as intended.
- Two sessions stayed separate. A 12-turn conversation exercised decoder output, an explicit correction, follow-up, ordered arithmetic, regeneration, feedback and first-topic recall. Reads across invocations confirmed stored state. The API rejected a stale step with 409.
- A separate conditional write to the staging table rejected an obsolete revision. The stored revision was unchanged. This was a controlled check, not a concurrent load test.
- The staging alias moved from version 1 to 2 and back to 1. Each version reported readiness. Only the timeout differed between versions. This tests alias rollback for the same model image. It does not establish cross-model state compatibility.
- The synthetic sessions, memory and ratings were removed. The temporary stack, Lambda versions, role, table, logs, image and private repository were deleted. CloudFormation marked one version DELETE_SKIPPED. A direct lookup of that qualified version confirmed its absence after function deletion.

## Measurements

The [sanitized invocation report](results/small-staging.json) contains 29 calls. Lambda reported 14.218 seconds billed across the run and a peak of 420 MB. The mixed 12-turn conversation had a median handler duration of 55.4 ms. It includes inexpensive arithmetic turns. The first decoder chat took 349.4 ms.

| Readiness invocation | Initialization | Handler | Observed client time |
| --- | ---: | ---: | ---: |
| First version | 4.185 s | 774 ms | 5.528 s |
| Alternate version | 6.962 s | 208 ms | 7.782 s |
| Restored version | Warm | 3 ms | 0.353 s |

Two cold starts cannot establish production tail latency. The client measurements include the direct invocation path. Public API Gateway, browser integration, sustained concurrency, billing totals and production data migration were outside this run.

## Promotion decision

Small's [12-turn regression](LONG_CONVERSATIONS.md) completed eight of twelve conversations exactly. Four conversations still contained off-topic answers. Before a production switch, assess new conversations with independent reviewers, verify session compatibility or require fresh sessions across model versions, and measure end-to-end latency through the intended HTTP route. Production promotion requires separate approval.

## Reproducing the checks

Run the offline staging contract from the repository root with the candidate selected.

```powershell
$env:CITTA_MODEL = "runs/natural/small"
python -m pytest backend/tests/test_stage_checks.py -q
```

The [manual lifecycle script](../infrastructure/private_stage.py) is specific to the Sydney Free plan experiment. It checks the expected project ID from CITTA_EXPECTED_PROJECT, ownership tags, repository creation time and image digest. Use a fresh run directory and explicit cost approval before repeating the cloud experiment. The script requires the AWS CLI create-repository result's repository object in runs/stage-repo.json, a dedicated immutable citta-small-stage-<first eight model digest characters> repository tagged Purpose=citta-small-temporary, and a Docker push log for the candidate tag in runs/logs/stage-push.log. It does not create the registry or upload artifacts. With short-lived project credentials, the actions are deploy, verify and cleanup. Retain the generated runs/stage-stack.json for cleanup. Confirm deletion independently if any step fails.
