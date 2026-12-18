"""Run only after deployment. Store a URL only after live checks succeed."""

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx


def verify(client, endpoint, region, expected, token, destination, *, extended=False):
    if not re.fullmatch(
        r"https://[a-z0-9]+\.execute-api\." + re.escape(region) + r"\.amazonaws\.com",
        endpoint,
    ):
        raise ValueError("Unexpected API Gateway endpoint")
    if not token:
        raise ValueError("Set CITTA_SMOKE_TOKEN")

    def check(condition):
        if not condition:
            raise RuntimeError("Endpoint verification failed")

    check(client.get(endpoint + "/health").raise_for_status().json()["ok"] is True)
    ready = client.get(endpoint + "/ready").raise_for_status().json()
    check(ready["ready"] is True and ready["version"] == expected)
    check(client.get(endpoint + "/sessions").status_code == 401)
    headers = {"Authorization": "Bearer " + token}
    sid = (
        client.post(endpoint + "/sessions", headers=headers, json={})
        .raise_for_status()
        .json()["id"]
    )
    check(bool(re.fullmatch("[a-f0-9]{32}", sid)))
    try:
        for i, message in enumerate(["hello", "2 + 3 * 4"]):
            reply = (
                client.post(
                    endpoint + "/chat",
                    headers=headers,
                    json={
                        "session_id": sid,
                        "message": message,
                        "previous_state": {"step": i},
                    },
                )
                .raise_for_status()
                .json()
            )
            check(
                reply["model_version"] == expected and reply["transition_id"] == i + 1
            )
            check(
                bool(reply["response"])
                and reply["source"] == ("decoder" if i == 0 else "calculator")
            )
            if i:
                check(reply["response"].endswith("14"))
        if extended:
            retry = (
                client.post(
                    endpoint + "/chat/regenerate",
                    headers=headers,
                    json={
                        "session_id": sid,
                        "message": "2 + 3 * 4",
                        "previous_state": {"step": 1},
                        "variant": 1,
                    },
                )
                .raise_for_status()
                .json()
            )
            check(retry["response"].endswith("14"))
            check(retry["response_id"] != reply["response_id"])
            rating = dict(session_id=sid, response_id=retry["response_id"], rating="up")
            saved = (
                client.post(endpoint + "/feedback", headers=headers, json=rating)
                .raise_for_status()
                .json()
            )
            check(all(saved[k] == v for k, v in rating.items()))
    finally:
        client.delete(endpoint + "/sessions/" + sid, headers=headers).raise_for_status()
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                endpoint=endpoint,
                region=region,
                version=expected,
                verified_at=datetime.now(timezone.utc).isoformat(),
            ),
            indent=2,
        )
    )
    tmp.replace(destination)


if __name__ == "__main__":
    import boto3

    p = argparse.ArgumentParser()
    p.add_argument("--region", default="ap-southeast-2")
    p.add_argument("--stack", default="citta")
    args = p.parse_args()
    stack = boto3.client("cloudformation", region_name=args.region).describe_stacks(
        StackName=args.stack
    )["Stacks"][0]
    url = next(
        o["OutputValue"] for o in stack["Outputs"] if o["OutputKey"] == "Endpoint"
    )
    expected = hashlib.sha256(Path("runs/active/model.pt").read_bytes()).hexdigest()[
        :16
    ]
    # Pace sequential requests below the deployed two requests per second limit.
    with httpx.Client(
        timeout=28,
        follow_redirects=False,
        event_hooks={"request": [lambda request: time.sleep(0.55)]},
    ) as client:
        verify(
            client,
            url,
            args.region,
            expected,
            os.environ["CITTA_SMOKE_TOKEN"],
            Path("runs/deployment.json"),
            extended=True,
        )
    print(url)
