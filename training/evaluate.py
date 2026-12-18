"""Synthetic diagnostics. Never select checkpoints on this output."""

import json
import pickle
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from backend.app.calculator import calculate
from backend.app.inference import cognitive, load, rank, respond
from backend.app.model import presets
from training.cli import data


@torch.inference_mode()
def run():
    m, t, meta = load()

    def subset(split):
        rows = [r for r in data() if r["split"] == split]
        return [r["q"] for r in rows], np.array(
            [list(presets.values())[r["label"]] for r in rows]
        ) >= 0.5

    x, y = subset("train")
    questions, truth = subset("test")
    baseline = make_pipeline(
        TfidfVectorizer(), OneVsRestClassifier(LogisticRegression())
    ).fit(x, y)

    def neural():
        return np.array(
            [
                m.emotion(m.encode(torch.tensor([[1] + t.encode(q).ids + [4]])))
                .sigmoid()[0]
                .tolist()
                for q in questions
            ]
        )

    def score(fn):
        start = time.perf_counter()
        prob = fn()
        elapsed = time.perf_counter() - start
        pred = prob >= 0.5
        return dict(
            exact=accuracy_score(truth, pred),
            precision=precision_score(truth, pred, average="macro", zero_division=0),
            recall=recall_score(truth, pred, average="macro", zero_division=0),
            macro=f1_score(truth, pred, average="macro", zero_division=0),
            micro=f1_score(truth, pred, average="micro"),
            brier=float(np.mean((prob - truth) ** 2)),
            batch_ms=elapsed * 1000,
        )

    result = dict(
        version=meta["version"],
        neural=score(neural),
        tfidf=score(lambda: baseline.predict_proba(questions)),
        baseline_bytes=len(pickle.dumps(baseline)),
    )
    count = repeat = correct = 0
    start = time.perf_counter()
    for row in [r for r in data() if r["split"] == "test"]:
        reply, _ = respond(row["q"], cognitive(), [], [], 0.65, 0)
        correct += reply["response"] == row["a"]
        tokens = t.encode(reply["response"]).ids
        count += len(tokens)
        repeat += len(tokens) - len(set(tokens))
    result.update(
        response_tokens_per_second=count / (time.perf_counter() - start),
        repetition=repeat / count,
        exact=correct / len(questions),
    )
    records = [dict(description=q, tags=[]) for q in questions]
    times = []
    hits = []
    for q in questions:
        start = time.perf_counter()
        hits.append(rank(records, q, {})[0]["description"] == q)
        times.append(time.perf_counter() - start)
    result.update(
        self_retrieval_at_one=sum(hits) / len(hits),
        retrieval_ms=1000 * statistics.median(times),
        calculator_accuracy=sum(
            calculate(f"{i} * {j}") == f"Calculator · {i * j}"
            for i in range(10)
            for j in range(10)
        )
        / 100,
    )
    print(result)
    Path("docs/results/diagnostics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
