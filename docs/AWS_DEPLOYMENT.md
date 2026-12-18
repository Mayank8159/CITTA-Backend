# AWS DEPLOYMENT

Status is preparation only. Use on-demand Lambda with a container for PyTorch and an HTTP API for synchronous JSON. The deployment packages model.pt, sha256, manifest and tokenizer. Lambda reads and conditionally updates one DynamoDB document per owner. S3 is a private staging bucket with 30-day expiration. SAM resolves ECR. The template includes a generated secret, a 7-day log group, reserved concurrency 2, a throttled HTTP API and a $5 account budget with an 80% alert. Check available reserved concurrency. Recheck [Lambda quotas](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html) and [HTTP API quotas](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-quotas.html). The function timeout is 24 seconds and the browser timeout is 25 seconds.

1. Review synthetic results and select a separately validated GRU checkpoint before deployment. Run python -m training.cli export and check the digest. The Docker build uses the default Nano path. Set appropriate release pins and verify Linux wheels.
2. Install SAM CLI and start Docker Desktop Linux containers. Run .\infrastructure\manage.ps1 local or sam validate --lint -t infrastructure/template.yaml --region ap-south-1 followed by sam build -t infrastructure/template.yaml and sam local invoke Inference -e infrastructure/event.json. Exercise authentication and conditional writes against a test table before release. Local Mangum testing alone does not validate the image.
3. Use a dedicated limited AWS SSO profile. Run aws sso login --profile citta and set AWS_PROFILE to citta. Check identity, applicable credits, account budget and current rates. Review all template resources. Obtain explicit cost approval before uploading artifacts, creating repositories or deploying.
4. After approval only, use .\infrastructure\manage.ps1 deploy or sam deploy --guided --region ap-south-1 --stack-name citta --confirm-changeset --resolve-image-repos --capabilities CAPABILITY_IAM. Set the exact HTTPS origin and alert email. Review the change set. For manual GitHub deployment configure required production reviewers, OIDC DEPLOY_ROLE, short-lived BUNDLE_HTTPS_URL, ALERT_EMAIL, ORIGIN and the approved archive SHA-256. The archive should contain only the reviewed runs/nano/D/GRU/17 inference files. Do not run both deployment paths.
5. Retrieve Endpoint and Secret stack outputs. Use Secrets Manager privately to obtain the research token. Verify HTTPS health and readiness, anonymous rejection, authenticated session creation, two chat turns, regeneration, feedback and deletion. Build the frontend with API mode and the HTTPS endpoint. Inspect throttles, errors, duration, billed memory and cost. Compare 512, 1024, 1536 and 2048 MB only in an approved experiment.
6. Roll back with .\infrastructure\manage.ps1 rollback -Function NAME -Version NUMBER and reconcile the stack with the previous reviewed image. Before cleanup export authorized records if required. Empty only the dedicated staging bucket, run .\infrastructure\manage.ps1 cleanup and check for retained aliases, images, SAM-managed buckets, logs and budgets. Deletion can destroy session data.

```mermaid
flowchart LR
Browser --> HTTPAPI --> Lambda --> DynamoDB
ECR --> Lambda
Lambda --> CloudWatch
SAM --> ECR
SAM --> PrivateS3
```