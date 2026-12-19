"""Sustained loopback traffic. Never uses a remote endpoint or real credentials."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import perf_counter

from training.http_load import concurrent_write, load
from training.long_dialogue import scenarios
from training.scale_eval import BRANCHES


def exercise(clients, process, seconds, started):
    if seconds <= 0:
        raise ValueError("Duration must be positive")
    barrier = Barrier(len(clients), timeout=30)

    def ready(client):
        barrier.wait()
        return client.get("/ready").raise_for_status().json()["version"]

    with ThreadPoolExecutor(len(clients)) as pool:
        versions = set(pool.map(ready, clients))
    if len(versions) != 1:
        raise RuntimeError("Inconsistent model versions")
    version = versions.pop()
    startup = round(perf_counter() - started, 3)
    cases = list(scenarios())
    for i in range(4):
        prompts = [
            "Explain loops and functions",
            "the second one",
            "Give me an example.",
            "How do return and print differ inside a function?",
            "Show me an example.",
            "Trace Python:\n" + BRANCHES[i][0],
            f"Increase {100 + i} by 25%",
            "10% of that",
            "Explain attention",
            "Can you give an example?",
        ]
        cases.append([("mixed", q, None) for q in prompts])
    references = {}
    load(clients[:1], cases, version, process, references)

    def rss():
        return round(process.memory_info().rss / 2**20, 1)

    warm = rss()
    rounds = []
    start = perf_counter()
    while perf_counter() - start < seconds:
        index = len(rounds) % len(clients)
        owner = clients[index]
        stranger = clients[(index + 1) % len(clients)]
        sid = owner.post("/sessions").raise_for_status().json()["id"]
        path = "/sessions/" + sid
        if (
            stranger.get(path).status_code != 404
            or stranger.delete(path).status_code != 404
        ):
            raise RuntimeError("Owner isolation failed")
        owner.delete(path).raise_for_status()
        row = load(clients, cases, version, process, references)
        if any(c.get("/sessions").raise_for_status().json() for c in clients):
            raise RuntimeError("Session cleanup failed")
        row.update(elapsed_s=round(perf_counter() - start, 2), end_rss_mib=rss())
        rounds.append(row)
    elapsed = perf_counter() - start
    chats = sum(row["chats"] for row in rounds)
    statuses = concurrent_write(clients[0])
    return dict(
        version=version,
        threads=int(os.getenv("CITTA_THREADS", "2")),
        duration_s=round(elapsed, 2),
        requested_s=seconds,
        startup_s=startup,
        clients=len(clients),
        reference_turns=len(references),
        checked_replies=chats,
        throughput=round(chats / elapsed, 2),
        owner_denials=2 * len(rounds),
        concurrent_write=statuses,
        warm_rss_mib=warm,
        peak_sampled_mib=max(r["peak_sampled_rss_mib"] for r in rounds),
        end_rss_mib=rss(),
        rounds=rounds,
    )
