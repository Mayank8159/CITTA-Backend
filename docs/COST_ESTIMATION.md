# COST ESTIMATION

Illustrative 30-day USD estimates for ap-south-1. Run python infrastructure/prices.py to refresh [AWS regional price files](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json). Local median 20.88 ms rounds to 21 ms at the template's assumed 1 GB. This is a proxy for compute only. Real duration includes initialization, storage, network and serialization. No account-specific credits assumed or verified.

|Chats per day|Monthly chat requests|Lambda duration and requests|Gateway|DynamoDB operations|Approximate total|
|---:|---:|---:|---:|---:|---:|
|100|3000|$0.002|$0.003|$0.072|$0.68|
|1000|30000|$0.017|$0.032|$0.716|$1.39|
|10000|300000|$0.165|$0.315|$7.158|$8.51|

Per million chats assume $0.20 Lambda requests plus 21000 GB seconds at $0.0000166667, $1.05 HTTP API, eight strong read units and 32 write units per 32 KiB owner document at $0.1425 and $0.71 per million units respectively. Add 1 GB logs at $0.67 and 2 GB egress at $0.1093 per GB. Fixed assumptions include 2 GB ECR at $0.10 per GB, 0.1 GB S3 at $0.025 per GB, ten PUTs and ten GETs at $0.000005 and $0.0000004 each and one [secret](https://aws.amazon.com/secrets-manager/pricing/) at $0.40. No per-user auth service. Excludes taxes, extra UI calls, CORS, retention, database storage, secret API calls, cold starts, deployment tooling and other account activity. Larger documents can substantially increase cost. Recalculate after measuring Lambda. A budget notification is never a hard cap.