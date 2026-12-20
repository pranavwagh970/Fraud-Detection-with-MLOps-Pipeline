"""Measure sequential local HTTP request latency with synthetic transactions."""

import argparse
import json
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from scripts.demo_request import local_opener, make_transaction, post_transaction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--label", default="local")
    parser.add_argument("--output", type=Path, default=Path("reports/latency.json"))
    args = parser.parse_args()
    if args.requests < 1 or args.warmup < 0:
        parser.error("Request count must be positive and warmup must be nonnegative.")

    opener = local_opener(args.url)
    transactions = [make_transaction(i) for i in range(args.warmup + args.requests)]
    for transaction in transactions[: args.warmup]:
        post_transaction(opener, args.url, transaction)

    elapsed_ms = []
    for transaction in transactions[args.warmup :]:
        started = perf_counter_ns()
        post_transaction(opener, args.url, transaction)
        elapsed_ms.append((perf_counter_ns() - started) / 1_000_000)

    report = {
        "label": args.label,
        "url": args.url,
        "requests": args.requests,
        "warmup": args.warmup,
        "concurrency": 1,
        "payload": "Synthetic Time, Amount and 28 PCA feature values",
        "measurement": "HTTP round trip including JSON encoding and response decoding",
        "host_os": platform.platform(),
        "host_cpu": platform.processor() or platform.machine(),
        "host_logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "latency_ms": {
            "mean": round(statistics.mean(elapsed_ms), 3),
            "p50": round(float(np.percentile(elapsed_ms, 50)), 3),
            "p95": round(float(np.percentile(elapsed_ms, 95)), 3),
            "p99": round(float(np.percentile(elapsed_ms, 99)), 3),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
