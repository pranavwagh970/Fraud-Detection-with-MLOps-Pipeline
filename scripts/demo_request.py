"""Send a synthetic transaction to the local fraud API."""

import argparse
import json
import random
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


def make_transaction(index: int = 0) -> dict[str, float]:
    generator = random.Random(42 + index)
    return {
        "Time": float(10000 + index),
        **{f"V{i}": generator.gauss(0, 1) for i in range(1, 29)},
        "Amount": round(generator.uniform(1, 200), 2),
    }


def local_opener(base_url: str):
    if urlsplit(base_url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Use a local API URL.")
    return build_opener(ProxyHandler({}))


def post_transaction(opener, base_url: str, transaction: dict[str, float]) -> dict:
    body = json.dumps(transaction, allow_nan=False).encode("utf-8")
    request = Request(
        f"{base_url.rstrip('/')}/predict",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(request, timeout=15) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    print(json.dumps(post_transaction(local_opener(args.url), args.url, make_transaction()), indent=2))


if __name__ == "__main__":
    main()
