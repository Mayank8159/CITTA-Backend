"""Verify the live V2 service and optionally configure the local Next.js server."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import httpx


def aws(*args):
    return subprocess.check_output(
        [
            "aws",
            *args,
            "--profile",
            "citta",
            "--region",
            "ap-southeast-2",
            "--output",
            "text",
        ],
        text=True,
    ).strip()


def verify(frontend=None):
    outputs = dict(
        row.split("\t", 1)
        for row in aws(
            "cloudformation",
            "describe-stacks",
            "--stack-name",
            "citta-large-v2",
            "--query",
            "Stacks[0].Outputs[].[OutputKey,OutputValue]",
        ).splitlines()
    )
    url = outputs["Endpoint"]
    if not re.fullmatch(
        r"https://[a-z0-9]+\.execute-api\.ap-southeast-2\.amazonaws\.com", url
    ):
        raise ValueError("Unexpected endpoint")
    secret = aws(
        "secretsmanager",
        "get-secret-value",
        "--secret-id",
        outputs["TokenSecret"],
        "--query",
        "SecretString",
    )
    if not re.fullmatch(r"[a-zA-Z0-9]{48}", secret):
        raise ValueError("Invalid secret format")
    with httpx.Client(base_url=url, timeout=30, follow_redirects=False) as client:

        def check(path, status=200, body=None):
            time.sleep(1.1)
            start = time.monotonic()
            response = (
                client.get(path) if body is None else client.post(path, json=body)
            )
            print(
                path,
                response.status_code,
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
            if response.status_code != status:
                raise RuntimeError("Unexpected HTTP status")
            return response.json()

        if not check("/health")["configured"]:
            raise RuntimeError("Missing release")
        check("/v2/model", 401)
        client.headers["Authorization"] = "Bearer " + secret
        info = check("/v2/model")
        validation = json.loads(Path("docs/results/large-v2-50m.json").read_text())[
            "full_validation"
        ]
        if (
            info["processed"],
            info["parameters"],
            info["full_validation"],
            info["version"],
        ) != (50_000_000, 100_000_000, validation, "4102755636e217d3"):
            raise RuntimeError("Unexpected deployment")
        sample = check("/v2/complete", body={"message": "Once upon a time"})
        if sample["version"] != info["version"] or not sample["text"].strip():
            raise RuntimeError("Missing completion")
        if check("/v2/chat", body={"message": "20% of 45"})["response"] != "9":
            raise RuntimeError("Hybrid calculator mismatch")
        check("/v2/simulate", body={"signal": 0.5, "prior": 0})
        check("/v2/complete", 422, {"message": ""})
    print("Verified", url, info["version"], sample["text"])
    if frontend:
        env = frontend / ".env.local"
        if env.is_symlink() or not (frontend / "src/app/api/citta/route.ts").is_file():
            raise ValueError("Expected the CITTA Next.js project")
        subprocess.run(
            ["git", "check-ignore", "-q", ".env.local"], cwd=frontend, check=True
        )
        existing = env.read_text(encoding="utf8") if env.exists() else ""
        entries = {"CITTA_V2_URL": url, "CITTA_V2_TOKEN": secret}
        for key, value in entries.items():
            if re.search(rf"^\s*{key}\s*=", existing, re.M):
                raise ValueError(f"Preserving existing {key}")
        with env.open("a", encoding="utf8") as f:
            f.write("\n" + "".join(f"{k}={v}\n" for k, v in entries.items()))
        print("Configured server-only V2 variables")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", type=Path)
    verify(parser.parse_args().frontend)
