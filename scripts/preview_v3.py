"""Launch a loopback-only V3 preview using the existing ignored frontend settings."""

import os
import re
from pathlib import Path

import uvicorn


def main():
    env = Path("../CITTA/.env.local")
    if "CITTA_V3_TOKEN" not in os.environ and env.is_file():
        for line in env.read_text(encoding="utf8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "CITTA_V3_TOKEN":
                os.environ[name.strip()] = value.strip().strip('"').strip("'")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", os.getenv("CITTA_V3_TOKEN", "")):
        raise SystemExit(
            "Set the same private CITTA_V3_TOKEN on the server and in the frontend environment."
        )
    uvicorn.run("backend.app.v3_api:app", host="127.0.0.1", port=8013, access_log=False)


if __name__ == "__main__":
    main()
