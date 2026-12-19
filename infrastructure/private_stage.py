"""Manual Sydney stage lifecycle. Run only after explicit temporary resource approval."""

import argparse
import hashlib
import json
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from infrastructure.stage_checks import Probe, require

REGION = "ap-southeast-2"
STATE = Path("runs/stage-stack.json")
REPO = Path("runs/stage-repo.json")
REPORT = Path("runs/stage-report.json")
PURPOSE = "citta-small-temporary"


def write(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def session():
    s = boto3.Session(region_name=REGION)
    repo = json.loads(REPO.read_text())
    name = repo["repositoryName"]
    require(
        re.fullmatch(r"citta-small-stage-[a-f0-9]{8}", name),
        "Invalid temporary repository",
    )
    project = s.client("sts").get_caller_identity()["Account"]
    require(
        project == os.environ["CITTA_EXPECTED_PROJECT"] == repo["registryId"],
        "Different project",
    )
    require(
        repo["repositoryUri"] == f"{project}.dkr.ecr.{REGION}.amazonaws.com/{name}",
        "Unexpected registry",
    )
    return s, repo


def owned_repo(s, repo):
    ecr = s.client("ecr")
    live = ecr.describe_repositories(repositoryNames=[repo["repositoryName"]])[
        "repositories"
    ][0]
    require(
        live["repositoryArn"] == repo["repositoryArn"]
        and live["createdAt"].timestamp()
        == datetime.fromisoformat(repo["createdAt"]).timestamp(),
        "Repository changed",
    )
    tags = ecr.list_tags_for_resource(resourceArn=live["repositoryArn"])["tags"]
    require({"Key": "Purpose", "Value": PURPOSE} in tags, "Missing staging tag")
    return ecr


def deploy(s, repo):
    name = repo["repositoryName"]
    require(not STATE.exists(), "Local stack record exists")
    plan = s.client("freetier", region_name="us-east-1").get_account_plan_state()
    require(
        (plan["accountPlanType"], plan["accountPlanStatus"]) == ("FREE", "ACTIVE"),
        "Free plan required",
    )
    version = hashlib.sha256(
        Path("runs/natural/small/model.pt").read_bytes()
    ).hexdigest()[:16]
    require(name.endswith(version[:8]), "Image tag does not match the candidate")
    ecr = owned_repo(s, repo)
    image = ecr.describe_images(
        repositoryName=name, imageIds=[{"imageTag": "candidate"}]
    )["imageDetails"][0]
    digest = image["imageDigest"]
    require(
        digest in Path("runs/logs/stage-push.log").read_text(), "Image digest mismatch"
    )
    client = s.client("cloudformation")
    response = client.create_stack(
        StackName=name,
        TemplateBody=Path("infrastructure/staging.yaml").read_text(),
        Parameters=[
            dict(
                ParameterKey="Image",
                ParameterValue=repo["repositoryUri"] + "@" + digest,
            ),
            dict(ParameterKey="ProbeToken", ParameterValue=secrets.token_urlsafe(36)),
        ],
        Capabilities=["CAPABILITY_IAM", "CAPABILITY_AUTO_EXPAND"],
        Tags=[dict(Key="Purpose", Value=PURPOSE)],
        OnFailure="ROLLBACK",
        TimeoutInMinutes=12,
    )
    state = dict(stack=response["StackId"], version=version, digest=digest)
    write(STATE, state)
    print("Creating isolated stack", flush=True)
    client.get_waiter("stack_create_complete").wait(
        StackName=state["stack"], WaiterConfig={"Delay": 8, "MaxAttempts": 100}
    )
    print("Staging stack created", flush=True)


def owned_stack(s, repo):
    state = json.loads(STATE.read_text())
    client = s.client("cloudformation")
    stack = client.describe_stacks(StackName=state["stack"])["Stacks"][0]
    require(
        stack["StackName"] == repo["repositoryName"]
        and stack["StackId"] == state["stack"]
        and {"Key": "Purpose", "Value": PURPOSE} in stack["Tags"],
        "Wrong stack",
    )
    return state, stack


def conditional_write(table):
    key = dict(owner="stage-condition-" + secrets.token_hex(16))
    revision = secrets.token_hex(12)
    table.put_item(
        Item=dict(**key, revision=revision, payload="{}"),
        ConditionExpression="attribute_not_exists(#o)",
        ExpressionAttributeNames={"#o": "owner"},
    )
    try:
        try:
            table.put_item(
                Item=dict(**key, revision="wrong", payload="{}"),
                ConditionExpression="attribute_not_exists(revision) OR revision = :v",
                ExpressionAttributeValues={":v": "stale"},
            )
        except table.meta.client.exceptions.ConditionalCheckFailedException:
            require(
                table.get_item(Key=key, ConsistentRead=True)["Item"]["revision"]
                == revision,
                "Record changed",
            )
            return
        raise RuntimeError("Stale write succeeded")
    finally:
        table.delete_item(Key=key)


def rollback_check(client, fn, probe):
    alias = client.get_alias(FunctionName=fn, Name="candidate")
    original = alias["FunctionVersion"]
    config = client.get_function_configuration(FunctionName=fn)
    require(config["Timeout"] == 24, "Unexpected stage timeout")
    waiter = client.get_waiter("function_updated_v2")
    client.update_function_configuration(
        FunctionName=fn, Timeout=23, RevisionId=config["RevisionId"]
    )
    moved = None
    try:
        waiter.wait(FunctionName=fn)
        new = client.publish_version(
            FunctionName=fn, Description="Temporary rollback drill"
        )["Version"]
        client.get_waiter("published_version_active").wait(
            FunctionName=fn, Qualifier=new
        )
        moved = client.update_alias(
            FunctionName=fn,
            Name="candidate",
            FunctionVersion=new,
            RevisionId=alias["RevisionId"],
        )
        probe.ready("alternate_ready")
        require(probe.metrics[-1]["version"] == new, "Alternate version not invoked")
    finally:
        if moved:
            client.update_alias(
                FunctionName=fn,
                Name="candidate",
                FunctionVersion=original,
                RevisionId=moved["RevisionId"],
            )
        client.update_function_configuration(FunctionName=fn, Timeout=24)
        waiter.wait(FunctionName=fn)
    probe.ready("rollback_ready")
    require(probe.metrics[-1]["version"] == original, "Rollback mismatch")


def test_stage(s, repo):
    state, stack = owned_stack(s, repo)
    require(stack["StackStatus"] == "CREATE_COMPLETE", "Stack not ready")
    outputs = {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}
    fn = outputs["Function"]
    table = outputs["Table"]
    require(
        fn.startswith(stack["StackName"] + "-StageInference-")
        and table.startswith(stack["StackName"] + "-StageState-"),
        "Unexpected resources",
    )
    client = s.client(
        "lambda", config=Config(read_timeout=55, retries={"total_max_attempts": 1})
    )
    cfg = client.get_function(FunctionName=fn, Qualifier="candidate")
    env = cfg["Configuration"]["Environment"]["Variables"]
    require(
        env["CITTA_TABLE"] == table
        and cfg["Code"]["ResolvedImageUri"].endswith("@" + state["digest"]),
        "Staging target mismatch",
    )
    probe = Probe(client, fn, env["CITTA_TOKENS"], state["version"])
    report = dict(
        checked_at=datetime.now(timezone.utc).isoformat(),
        region=REGION,
        version=state["version"],
        metrics=probe.metrics,
        complete=False,
    )
    try:
        probe.exercise()
        report["sessions"] = True
        print("Session checks passed", flush=True)
        conditional_write(s.resource("dynamodb").Table(table))
        report["conditional_write"] = True
        print("Conditional write check passed", flush=True)
        rollback_check(client, fn, probe)
        report.update(rollback=True, complete=True)
    finally:
        write(REPORT, report)
    print("Rollback passed", len(probe.metrics), "invocations", flush=True)


def cleanup(s, repo):
    """Remove only this tagged stack and the exact repository created for it."""
    name = repo["repositoryName"]
    if STATE.exists():
        state, stack = owned_stack(s, repo)
        client = s.client("cloudformation")
        if stack["StackStatus"] != "DELETE_COMPLETE":
            require(
                stack["StackStatus"]
                in {
                    "CREATE_COMPLETE",
                    "ROLLBACK_COMPLETE",
                    "DELETE_FAILED",
                    "DELETE_IN_PROGRESS",
                },
                "Stack currently changing",
            )
            if stack["StackStatus"] != "DELETE_IN_PROGRESS":
                client.delete_stack(StackName=state["stack"])
            client.get_waiter("stack_delete_complete").wait(
                StackName=state["stack"], WaiterConfig={"Delay": 7, "MaxAttempts": 90}
            )
        listed = client.list_stack_resources(StackName=state["stack"])[
            "StackResourceSummaries"
        ]
        for row in listed:
            if row["ResourceStatus"] in {"DELETE_COMPLETE", "CREATE_FAILED"}:
                continue
            # SAM may retain the version during stack deletion. Verify its
            # qualified ARN directly before releasing the registry image.
            if (
                row["ResourceType"] == "AWS::Lambda::Version"
                and row["ResourceStatus"] == "DELETE_SKIPPED"
            ):
                functions = s.client("lambda")
                try:
                    functions.get_function(FunctionName=row["PhysicalResourceId"])
                except functions.exceptions.ResourceNotFoundException:
                    continue
            raise RuntimeError("Review staging resource " + row["LogicalResourceId"])
        print("Removed temporary stack and verified resources", flush=True)
    else:
        # Do not delete a registry while an unrecorded stack could be using it.
        client = s.client("cloudformation")
        try:
            client.describe_stacks(StackName=name)
        except ClientError as exc:
            if (
                exc.response["Error"]["Code"] != "ValidationError"
                or "does not exist" not in exc.response["Error"]["Message"]
            ):
                raise
        else:
            raise RuntimeError("Stack exists without local ownership record")
    ecr = owned_repo(s, repo)
    images = ecr.describe_images(repositoryName=name)
    require(
        len(images["imageDetails"]) <= 1 and not images.get("nextToken"),
        "Unexpected staging images",
    )
    if images["imageDetails"]:
        image = images["imageDetails"][0]
        require(image.get("imageTags") == ["candidate"], "Unexpected tag")
        require(
            image["imageDigest"] in Path("runs/logs/stage-push.log").read_text(),
            "Unexpected digest",
        )
        result = ecr.batch_delete_image(
            repositoryName=name, imageIds=[dict(imageDigest=image["imageDigest"])]
        )
        require(not result["failures"], "Failed to delete the candidate image")
    ecr.delete_repository(repositoryName=name, force=False)
    try:
        ecr.describe_repositories(repositoryNames=[name])
    except ecr.exceptions.RepositoryNotFoundException:
        print("Verified staging repository removal", flush=True)
    else:
        raise RuntimeError("Staging repository still present")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["deploy", "verify", "cleanup"])
    args = parser.parse_args()
    try:
        {"deploy": deploy, "verify": test_stage, "cleanup": cleanup}[args.action](
            *session()
        )
    except ClientError as exc:
        raise SystemExit(
            f"{exc.operation_name}: {exc.response['Error']['Code']}"
        ) from None
