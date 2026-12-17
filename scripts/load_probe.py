"""Probe an already running local API; never submits CVs to a parsing provider."""

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import time

import httpx


async def probe(url, case, concurrency, rounds):
    statuses = Counter()
    healthy_ms = []
    durations = []
    async with httpx.AsyncClient(base_url=url, timeout=60) as client:

        async def request():
            start = time.perf_counter()
            response = await client.post("/match-jobs?top=10", json={"cv": case["cv"]})
            statuses[response.status_code] += 1
            durations.append((time.perf_counter() - start) * 1000)

        async def health():
            start = time.perf_counter()
            response = await client.get("/health")
            response.raise_for_status()
            healthy_ms.append((time.perf_counter() - start) * 1000)

        for _ in range(rounds):
            await asyncio.gather(*(request() for _ in range(concurrency)), health())
            await asyncio.sleep(0.2)
    return {
        "http_status_counts": dict(statuses),
        "max_health_ms": round(max(healthy_ms), 2),
        "max_request_ms": round(max(durations), 2),
        "concurrency": concurrency,
        "note": "503 busy / 429 rate limits are expected. Inspect container memory separately.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", type=Path, default=Path("eval/synthetic_cases.json"))
    parser.add_argument("--concurrency", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    case = json.loads(args.cases.read_text(encoding="utf-8"))[0]
    print(json.dumps(asyncio.run(probe(args.url, case, args.concurrency, args.rounds)), indent=2))


if __name__ == "__main__":
    main()
