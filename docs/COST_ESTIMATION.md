# COST ESTIMATION

Illustrative 30-day USD estimates for ap-southeast-2. Run python infrastructure/prices.py to refresh [AWS regional price files](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json). The [active Nano benchmark](results/nano-deployment-benchmark.json) measured a local median of 27.24 ms, up from 20.88 ms on the original model. A second Sydney smoke test included a 64 ms billed decoder request. The estimate uses 64 ms at the template's assumed 1 GB. This is a proxy for compute only. Real duration includes initialization, storage, network and serialization. No account-specific credits included.

|Chats per day|Monthly chat requests|Lambda duration and requests|Gateway|DynamoDB operations|Approximate total|
|---:|---:|---:|---:|---:|---:|
|100|3000|$0.004|$0.004|$0.072|$0.68|
|1000|30000|$0.038|$0.039|$0.716|$1.42|
|10000|300000|$0.380|$0.387|$7.158|$8.80|

Per million chats assume $0.20 Lambda requests plus 64000 GB seconds at $0.0000166667, $1.29 HTTP API, eight strong read units and 32 write units per 32 KiB owner document at $0.1425 and $0.71 per million units respectively. Add 1 GB logs at $0.67 and 2 GB egress at $0.114 per GB. Fixed assumptions include 2 GB ECR at $0.10 per GB, 0.1 GB S3 at $0.025 per GB, ten PUTs and ten GETs at $0.0000055 and $0.00000044 each and one [secret](https://aws.amazon.com/secrets-manager/pricing/) at $0.40. No per-user auth service. Excludes taxes, extra UI calls, CORS, retention, database storage, secret API calls, cold starts, deployment tooling and other account activity. Larger documents can substantially increase cost. Recalculate after measuring Lambda. A budget notification is never a hard cap.
The initial Lambda initialization timed out at 10 seconds and recovered on invocation. The first health request billed 6,264 ms and the first decoder request billed 1,985 ms. Peak reported usage across two checks was 401 MB. These short checks cannot predict cold-start frequency or sustained performance.
