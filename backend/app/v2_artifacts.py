"""Optional read-only, digest-pinned model fetch for a configured Lambda deployment."""

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


def materialize(bucket, key, digest, folder=Path("/tmp"), client=None):
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Missing trusted digest")
    region = os.environ.get("AWS_REGION", "ap-southeast-2")
    if region != "ap-southeast-2":
        raise ValueError("Wrong project Region")
    root = folder / digest
    root.mkdir(exist_ok=True, parents=True)
    target = root / "v2.pt"
    if not target.is_file():
        if client is None:
            import boto3

            client = boto3.client("s3", region_name=region)
        if client.head_object(Bucket=bucket, Key=key)["ContentLength"] > 450000000:
            raise ValueError("Unexpected artifact size")
        with NamedTemporaryFile(dir=root, delete=False) as temp:
            client.download_fileobj(bucket, key, temp)
        with open(temp.name, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("S3 artifact failed integrity verification")
        Path(temp.name).replace(target)
    (root / "v2.sha256").write_text(digest)
    return root
