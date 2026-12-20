"""Create the isolated 50M service directly in the citta project's selected Region."""

import json
import secrets
import time

import boto3
from botocore.exceptions import ClientError

REGION = "ap-southeast-2"
NAME = "citta-large-v2-50m"
TAG = {"CittaRelease": "4102755636e217d3"}
DIGEST = "sha256:4a05da6b39c6d233aa5dbd9fbfd8f9b691382ca6885d26ae9027c8e365858399"
ROUTES = (
    "GET /health",
    "GET /v2/model",
    "POST /v2/complete",
    "POST /v2/chat",
    "POST /v2/simulate",
)


def owned(tags):
    if tags.get("CittaRelease") != TAG["CittaRelease"]:
        raise RuntimeError("Existing resource belongs to a different deployment")


def deploy():
    session = boto3.Session(profile_name="citta", region_name=REGION)
    client = session.client
    project = client("sts").get_caller_identity()["Account"]
    if client("freetier").get_account_plan_state()["accountPlanType"] != "FREE":
        raise RuntimeError("Expected the existing Free plan")
    client("ecr").describe_images(
        repositoryName="citta-nano", imageIds=[{"imageDigest": DIGEST}]
    )
    image = f"{project}.dkr.ecr.{REGION}.amazonaws.com/citta-nano@{DIGEST}"
    logs, iam, sm, fn, api = map(
        client, ["logs", "iam", "secretsmanager", "lambda", "apigatewayv2"]
    )
    tags = [{"Key": k, "Value": v} for k, v in TAG.items()]
    group = "/aws/lambda/" + NAME
    try:
        logs.create_log_group(logGroupName=group, tags=TAG)
    except logs.exceptions.ResourceAlreadyExistsException:
        owned(logs.list_tags_log_group(logGroupName=group)["tags"])
    logs.put_retention_policy(logGroupName=group, retentionInDays=7)
    print("Log group ready", flush=True)
    try:
        role = iam.create_role(
            RoleName=NAME,
            Tags=tags,
            AssumeRolePolicyDocument=json.dumps(
                {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Principal": {"Service": "lambda.amazonaws.com"},
                            "Action": "sts:AssumeRole",
                        }
                    ],
                }
            ),
        )["Role"]
    except iam.exceptions.EntityAlreadyExistsException:
        role = iam.get_role(RoleName=NAME)["Role"]
        owned({t["Key"]: t["Value"] for t in role.get("Tags", [])})
    iam.put_role_policy(
        RoleName=NAME,
        PolicyName="WriteInferenceLogs",
        PolicyDocument=json.dumps(
            {
                "Version": "2012-10-17",
                "Statement": [
                    {
                        "Effect": "Allow",
                        "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
                        "Resource": f"arn:aws:logs:{REGION}:{project}:log-group:{group}:*",
                    }
                ],
            }
        ),
    )
    print("Log-only execution role ready", flush=True)
    secret = NAME + "/token"
    try:
        sm.create_secret(Name=secret, SecretString=secrets.token_hex(24), Tags=tags)
    except sm.exceptions.ResourceExistsException:
        owned(
            {
                t["Key"]: t["Value"]
                for t in sm.describe_secret(SecretId=secret).get("Tags", [])
            }
        )
    token = sm.get_secret_value(SecretId=secret)["SecretString"]
    for attempt in range(9):
        try:
            fn.create_function(
                FunctionName=NAME,
                PackageType="Image",
                Code={"ImageUri": image},
                Role=role["Arn"],
                Timeout=25,
                MemorySize=2048,
                Architectures=["x86_64"],
                Environment={"Variables": {"CITTA_TOKENS": token}},
                Tags=TAG,
            )
            break
        except fn.exceptions.ResourceConflictException:
            current = fn.get_function(FunctionName=NAME)
            owned(current.get("Tags", {}))
            if current["Code"]["ResolvedImageUri"] != image:
                raise RuntimeError("Unexpected existing function")
            break
        except fn.exceptions.InvalidParameterValueException as exc:
            if "cannot be assumed" not in str(exc) or attempt == 8:
                raise
            time.sleep(5)
    fn.get_waiter("function_active_v2").wait(FunctionName=NAME)
    arn = fn.get_function_configuration(FunctionName=NAME)["FunctionArn"]
    print("Lambda active", flush=True)
    matches = [
        a
        for page in api.get_paginator("get_apis").paginate()
        for a in page["Items"]
        if a["Name"] == NAME
    ]
    if len(matches) > 1:
        raise RuntimeError("Ambiguous gateway")
    gateway = (
        matches[0]
        if matches
        else api.create_api(Name=NAME, ProtocolType="HTTP", Tags=TAG)
    )
    owned(gateway.get("Tags", {}))
    key = gateway["ApiId"]
    try:
        fn.add_permission(
            FunctionName=NAME,
            StatementId="Gateway" + key,
            Action="lambda:InvokeFunction",
            Principal="apigateway.amazonaws.com",
            SourceAccount=project,
            SourceArn=f"arn:aws:execute-api:{REGION}:{project}:{key}/*/*/*",
        )
    except fn.exceptions.ResourceConflictException:
        pass
    integrations = api.get_integrations(ApiId=key).get("Items", [])
    integration = next(
        (i for i in integrations if i.get("IntegrationUri") == arn), None
    )
    if not integration:
        integration = api.create_integration(
            ApiId=key,
            IntegrationType="AWS_PROXY",
            IntegrationUri=arn,
            PayloadFormatVersion="2.0",
            TimeoutInMillis=29000,
        )
    target = "integrations/" + integration["IntegrationId"]
    existing = {
        r["RouteKey"]: r.get("Target")
        for r in api.get_routes(ApiId=key).get("Items", [])
    }
    for route in ROUTES:
        if route not in existing:
            api.create_route(ApiId=key, RouteKey=route, Target=target)
        elif existing[route] != target:
            raise RuntimeError("Unexpected integration")
    if not api.get_stages(ApiId=key).get("Items"):
        api.create_stage(
            ApiId=key,
            StageName="$default",
            AutoDeploy=True,
            DefaultRouteSettings={
                "ThrottlingBurstLimit": 3,
                "ThrottlingRateLimit": 1.0,
            },
        )
    print("Gateway", gateway["ApiEndpoint"])


if __name__ == "__main__":
    try:
        deploy()
    except ClientError as error:
        print(
            error.operation_name,
            error.response["Error"]["Code"],
            error.response["Error"]["Message"][:400],
        )
        raise SystemExit(1) from None
