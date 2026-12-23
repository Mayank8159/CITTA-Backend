# Large V3 deployment readiness

**Blocked for production.** No AWS resources changed. The existing V2 service remains independent. The December 22, 2026 read-only inventory reported profile `citta`, Free plan, Sydney `ap-southeast-2`, ten shared executions, an x86 Lambda with 2,048 MB, 512 MB temporary space, 25 s timeout and an HTTP API integration timeout of 29 s. Confirm the selected Region under AWS Settings → View all projects → Overview → Additional Info → Region and check AWS Settings → Billing before any future approval. Keep the existing plan.

The 50M V2 verification observed a 25 s model timeout before a 6.78 s model request and a 2.53 s completion of up to 32 tokens. These are client timings from [V2](LARGE_V2_API.md). V3 has no measured Lambda timings. The V2 inference artifact occupied 401,153,389 bytes. At the same parameter count, FP32 weights alone occupy roughly 400 MB. Per the [Lambda limits](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html), 1,769 MB corresponds to about one vCPU and the maximum uncompressed container is 10 GB. At 2,048 MB, CPU allocation is roughly 1.16 vCPU. Budget for framework memory, KV cache, data, tokenizer and initialization. The [HTTP API integration limit](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-quotas.html) leaves little tolerance for long replies. Even a rough linear projection of 2.53 s per 32 tokens gives 20.24 s at 256 before a cold model read. Actual decoding is nonlinear. Benchmark cold and warm p50/p95/p99, memory high-water mark, throttling and failures across 32, 64, 128 and 256 tokens with synthetic clients. Reject the candidate if p99 approaches 25 s. Do not reserve the ten shared executions for V3.

## Offline candidate

The [plan](../infrastructure/v3/plan.json) is deliberately non-deployable. The [candidate adapter](../infrastructure/v3/candidate.py) refuses execution on AWS. Session memory, feedback and rate limiting are instance-local today. Lambda can recycle or multiply instances, so a second request could lose its context or land on a different worker. Before approval implement durable owner-scoped storage with conditional writes, expiry enforced on reads, user deletion, consent and cross-worker isolation tests. Move global throttling to shared controls and use dedicated server credentials. The offline image omits the retrieval database. Only package a separately reviewed, attributed index after rights and footprint checks.

Run these commands from the backend repository. Build only after receiving a genuine V3 inference export and an independently trusted SHA-256 value from the Colab export. The builder checks metadata and uses an allowlisted temporary context. Review and pin dependencies before a real release. The Docker build can download dependencies. There is no registry upload.

~~~powershell
python infrastructure/v3/prepare.py plan
python infrastructure/v3/prepare.py build --release $CandidateDirectory --sha256 $CandidateSha
$tag = "citta-v3:preview-" + $CandidateSha.Substring(0,16)
docker run --rm --name citta-v3-preview -d -p 127.0.0.1:9000:8080 --memory=2048m --cpus=1.15 -e CITTA_V3_TOKEN $tag
python infrastructure/v3/prepare.py verify --sha256 $CandidateSha
docker stop citta-v3-preview
python infrastructure/v3/prepare.py rollback
~~~

Set CITTA_V3_TOKEN privately to a new local random token of at least 32 characters before running. Verification checks health, anonymous rejection and two authenticated model reads against localhost only. Local timings do not establish AWS suitability. Plan, rollback preview, lint and invalid-digest rejection were tested locally. Image build and emulator tests await real V3 weights.

## Sydney cost scenarios

USD public price files retrieved December 22, 2026, published December 10. First-tier [Lambda](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSLambda/current/ap-southeast-2/index.json) x86 costs $0.0000166667 per GB-second plus $0.20 per million invocations. [HTTP API](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonApiGateway/current/ap-southeast-2/index.json) costs $1.29 per million small requests. Assume one API request, one function invocation, 2 GB and 2.53 billed seconds as a V2-based sensitivity example. Variable gross cost is $0.00008582 per request. Add illustrative [private ECR](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonECR/current/ap-southeast-2/index.json) storage of 2 GB at $0.10/GB-month and [Secrets Manager](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSSecretsManager/current/ap-southeast-2/index.json) at $0.40 per secret-month.

| Monthly calls | Gross subtotal | With full unused Lambda allowance only |
| ---: | ---: | ---: |
| 3,000 | $0.86 | $0.60 |
| 30,000 | $3.17 | $0.64 |
| 300,000 | $26.35 | $19.62 |

The right column conditionally subtracts up to [400,000 GB-seconds and one million Lambda requests](https://aws.amazon.com/lambda/pricing/) before any other credits. Other functions may consume the allowance. Excludes durable state, separate session calls, secrets API calls, storage beyond assumptions, logs, retries, cold starts, taxes and transfer. The actual invoice and Free plan capacity are unknown. A timeout at 25 seconds would cost about $0.000835 for that request before credits and ancillary costs.

An always-on 1 vCPU, 2 GB Linux x86 [Fargate task](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonECS/current/ap-southeast-2/index.json) would cost approximately $43.22 per 730 hours for compute alone at $0.04856 per vCPU-hour plus $0.00532 per GB-hour. A long-lived server avoids repeated model initialization and can use an ingress designed for long inference, but requires durable session storage, networking, security and separate cost approval. No alternative service was started or assumed eligible.

## Future approval and rollback

After durable storage, quality review, cost review and explicit approval, use a distinct V3 service and token. Record the immutable candidate image digest, previous approved V3 version, frontend release and routing configuration. Verify health, model digest, denial of anonymous access, two-user isolation, session continuity across workers, deletion, quality and p99 latency before enabling traffic. Never switch the V2 alias or forward V3 requests silently to V2. On regression, disable V3 selection and the V3 proxy, restore the previous frontend configuration and use the prior approved V3 alias only if one exists. Verify V2 and Medium independently. Retain data for investigation under retention policy. Any resource cleanup or traffic changes require approval.
