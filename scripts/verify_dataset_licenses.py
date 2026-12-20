"""Read only public catalogue metadata. A licence tag never grants automatic approval."""

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def metadata(repo):
    try:
        with urllib.request.urlopen(
            "https://huggingface.co/api/datasets/" + repo, timeout=15
        ) as r:
            item = json.load(r)
        card = item.get("cardData") or {}
        configs = card.get("configs") or []
        info = card.get("dataset_info") or []
        if isinstance(info, dict):
            info = [info]
        return dict(
            id=item.get("id"),
            revision=item["sha"],
            license=card.get("license"),
            access=item.get("gated", False),
            private=item.get("private"),
            bytes=item.get("usedStorage"),
            configs=[x.get("config_name") for x in configs][:100],
            splits=sorted(
                {
                    s["name"]
                    for x in info
                    for s in x.get("splits", [])
                    if isinstance(s, dict)
                }
            ),
        )
    except (OSError, ValueError, KeyError) as exc:
        return dict(error=str(exc))


if __name__ == "__main__":
    entries = json.loads(Path("configs/datasets.yaml").read_text())
    with ThreadPoolExecutor(4) as pool:
        result = dict(zip(entries, pool.map(metadata, entries), strict=True))
    output = Path("runs/large-v2-catalogue.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    for k, v in result.items():
        print(k, v.get("error") or (v.get("license"), v.get("access"), v.get("id")))
