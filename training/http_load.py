"""Loopback-only Small benchmark. Each worker owns a separate SQLite document."""

import argparse
import json
import math
import multiprocessing
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter

import httpx
import psutil


def serve(pipe, folder, db):
    import uvicorn

    os.environ.update(
        CITTA_MODEL=str(folder),
        CITTA_TABLE="",
        CITTA_DB=db,
        CITTA_TOKENS=",".join(f"local-{i}" for i in range(4)),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config("backend.app.main:app", log_level="warning")
        )
        server.config.load()
        sock.listen()
        pipe.send(sock.getsockname()[1])
        server.run(sockets=[sock])


def summary(samples):
    ordered = sorted(samples)
    return {
        f"p{q}_ms": round(ordered[math.ceil(len(samples) * q / 100) - 1] * 1000, 2)
        for q in (50, 95, 99, 100)
    }


def load(clients, cases, version, process, references):
    barrier = Barrier(len(clients), timeout=30)

    def worker(i):
        client = clients[i]
        timings = []
        peak = 0
        barrier.wait()
        for case_id in range(i, len(cases), len(clients)):
            case = cases[case_id]
            sid = client.post("/sessions").raise_for_status().json()["id"]
            for step, (_, message, _) in enumerate(case):
                start = perf_counter()
                reply = client.post(
                    "/chat",
                    json=dict(
                        session_id=sid, message=message, previous_state=dict(step=step)
                    ),
                )
                timings.append(perf_counter() - start)
                data = reply.raise_for_status().json()
                if (
                    data["transition_id"] != step + 1
                    or data["model_version"] != version
                    or not data["response"]
                ):
                    raise RuntimeError("Invalid chat transition")
                key = (case_id, step)
                if len(clients) == 1:
                    references[key] = data["response"]
                elif references[key] != data["response"]:
                    raise RuntimeError(f"Reply drift in case {case_id}, step {step}")
                peak = max(peak, process.memory_info().rss)
            client.delete("/sessions/" + sid).raise_for_status()
        return timings, peak

    with ThreadPoolExecutor(len(clients)) as pool:
        start = perf_counter()
        results = list(pool.map(worker, range(len(clients))))
        elapsed = perf_counter() - start
    samples = [t for row, _ in results for t in row]
    return dict(
        clients=len(clients),
        chats=len(samples),
        sessions=len(cases),
        chats_per_second=round(len(samples) / elapsed, 2),
        peak_sampled_rss_mib=round(max(p for _, p in results) / 2**20, 1),
        **summary(samples),
    )


def concurrent_write(client):
    sid = client.post("/sessions").raise_for_status().json()["id"]
    barrier = Barrier(2, timeout=30)

    def send(step):
        return client.post(
            "/chat",
            json=dict(
                session_id=sid, message="Explain memory", previous_state={"step": step}
            ),
        )

    def race(_):
        barrier.wait()
        return send(0).status_code

    with ThreadPoolExecutor(2) as pool:
        statuses = sorted(pool.map(race, range(2)))
    if (
        statuses != [200, 409]
        or send(1).raise_for_status().json()["transition_id"] != 2
    ):
        raise RuntimeError(f"Concurrent update failed: {statuses}")
    client.delete("/sessions/" + sid).raise_for_status()
    return statuses


def benchmark(folder, *, soak_seconds=0):
    from training.long_dialogue import scenarios

    with TemporaryDirectory() as tmp, ExitStack() as stack:
        ctx = multiprocessing.get_context("spawn")
        rx, tx = ctx.Pipe(False)
        child = ctx.Process(
            target=serve, args=(tx, folder, str(Path(tmp) / "bench.sqlite"))
        )
        start = perf_counter()
        child.start()
        stack.callback(child.join)
        stack.callback(child.terminate)
        tx.close()
        if not rx.poll(90):
            raise TimeoutError("Server startup timed out")
        url = f"http://127.0.0.1:{rx.recv()}"
        clients = [
            stack.enter_context(
                httpx.Client(
                    base_url=url,
                    trust_env=False,
                    timeout=30,
                    headers={"Authorization": f"Bearer local-{i}"},
                )
            )
            for i in range(4)
        ]
        if soak_seconds:
            from training.soak import exercise

            return exercise(clients, psutil.Process(child.pid), soak_seconds, start)
        version = clients[0].get("/ready").raise_for_status().json()["version"]
        ready = round(perf_counter() - start, 3)
        cases = list(scenarios())
        process = psutil.Process(child.pid)
        references = {}
        runs = [
            load(clients[:n], cases, version, process, references) for n in (1, 2, 4)
        ]
        return dict(
            version=version,
            start_to_ready_seconds=ready,
            threads=int(os.getenv("CITTA_THREADS", "2")),
            batch_setting=os.getenv("CITTA_BATCH", "default"),
            concurrent_matches=len(references) * 2,
            concurrent_write=concurrent_write(clients[0]),
            runs=runs,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--soak-seconds", type=int, default=0)
    args = parser.parse_args()
    result = benchmark(args.folder.resolve(), soak_seconds=args.soak_seconds)
    print(result)
    args.out.write_text(json.dumps(result, indent=2))
