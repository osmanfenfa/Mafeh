"""Defined load benchmark for the authenticated prediction API (standard library client).

Protocol: warm-up requests (discarded), then for each concurrency level and for
explanation on/off, a fixed number of POST /api/predict requests with a fixed
payload. Records host resources, server workers, model version, persistence
status, latency percentiles of successful requests, throughput and error rate.

Start the server separately with the rate limiter off (it would otherwise cap
throughput by design), e.g. in PowerShell
  $env:API_RATE_LIMIT_PER_MINUTE="0"; uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
then run
  python scripts/benchmark_api.py --workers 1 --output documentation/api_benchmark.json
Repeat with --workers 4 (server and flag) to measure scaling across processes.
The limit checks (oversized body -> 413) run against whatever server is up.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

PAYLOAD = {"source": "paysim", "txn_type": "TRANSFER", "counterparty_type": "Customer", "amount": 181.0,
           "sender_balance_before": 181.0, "sender_balance_after": 0.0, "recipient_balance_before": 0.0,
           "recipient_balance_after": 0.0, "hour_of_day": 1}


def call(url: str, token: str, payload: dict | None = None) -> tuple[float, int, dict | str | None]:
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, headers=headers)
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read() or b"null")
            return time.perf_counter() - start, response.status, data
    except urllib.error.HTTPError as exc:
        return time.perf_counter() - start, exc.code, exc.read().decode(errors="replace")[:300]
    except Exception as exc:
        return time.perf_counter() - start, 0, str(exc)[:300]


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(fraction * len(ordered)) - 1)] * 1000, 2)


def host_info(workers: int) -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "server_workers": workers,
            "client": "same machine as server (loopback); client threads compete with the server for CPU"}
    try:
        output = subprocess.run(["wmic", "ComputerSystem", "get", "TotalPhysicalMemory", "/value"],
                                capture_output=True, text=True, timeout=10).stdout
        memory = int(output.strip().split("=")[-1])
        info["total_ram_gb"] = round(memory / 1e9, 1)
    except Exception:
        info["total_ram_gb"] = None
    return info


def run_level(url: str, token: str, payload: dict, requests: int, concurrency: int) -> dict:
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: call(url, token, payload), range(requests)))
    elapsed = time.perf_counter() - started
    ok = [r for r in results if r[1] == 200]
    latencies = [r[0] for r in ok]
    statuses = Counter(r[1] for r in results)
    saved = Counter(bool(r[2].get("saved")) for r in ok if isinstance(r[2], dict))
    return {
        "concurrency": concurrency, "requests": requests, "explain": payload.get("explain", True),
        "elapsed_seconds": round(elapsed, 3),
        "successful_throughput_rps": round(len(ok) / elapsed, 2),
        "latency_ms_successful": {"p50": percentile(latencies, .50), "p95": percentile(latencies, .95),
                                  "p99": percentile(latencies, .99), "max": percentile(latencies, 1.0),
                                  "mean": round(statistics.mean(latencies) * 1000, 2) if latencies else None},
        "status_counts": {str(k): v for k, v in statuses.items()},
        "error_rate": round(1 - len(ok) / requests, 4),
        "persisted_responses": saved.get(True, 0), "not_persisted_responses": saved.get(False, 0),
        "error_samples": [r[2] for r in results if r[1] != 200][:3],
    }


def limit_checks(base: str, token: str) -> dict:
    """Confirm the request bounds are enforced by the running server."""
    oversized = {**PAYLOAD, "padding": "x" * 20_000}
    _, big_status, _ = call(f"{base}/api/predict", token, oversized)
    _, bad_key_status, _ = call(f"{base}/api/predict", "wrong-token", PAYLOAD)
    _, bad_value_status, _ = call(f"{base}/api/predict", token, {**PAYLOAD, "amount": "inf"})
    return {
        "oversized_body_20kb": {"status": big_status, "expected": 413},
        "wrong_api_key": {"status": bad_key_status, "expected": 401},
        "non_finite_amount": {"status": bad_value_status, "expected": 400},
        "all_as_expected": big_status == 413 and bad_key_status == 401 and bad_value_status == 400,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=300, help="Requests per concurrency level.")
    parser.add_argument("--concurrency", default="1,4,8,16", help="Comma-separated concurrency levels.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1, help="Server worker processes (recorded, not set).")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    token = os.getenv("API_KEY", "").strip()
    if not token:
        parser.error("Set API_KEY in the environment or .env before running the benchmark.")
    base = args.base_url.rstrip("/")
    _, status, schema = call(f"{base}/api/schema", token)
    if status != 200 or not isinstance(schema, dict):
        parser.error(f"Could not load /api/schema: {status} {schema}")
    url = f"{base}/api/predict"
    for _ in range(args.warmup):
        call(url, token, PAYLOAD)
    checks = limit_checks(base, token)
    levels = [int(c) for c in args.concurrency.split(",")]
    runs = []
    for explain in (True, False):
        for concurrency in levels:
            print(f"explain={explain} concurrency={concurrency}", flush=True)
            runs.append(run_level(url, token, {**PAYLOAD, "explain": explain}, args.requests, concurrency))
    report = {
        "benchmark": "POST /api/predict, fixed single-transaction payload",
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": url, "model_version": schema.get("model_version"), "model_name": schema.get("model_name"),
        "default_variant": schema.get("default_variant"), "host": host_info(args.workers),
        "state": f"warm: {args.warmup} discarded warm-up requests before measurement",
        "payload": PAYLOAD, "limit_checks": checks, "runs": runs,
        "rate_limit_note": "Run with the server's API_RATE_LIMIT_PER_MINUTE=0 to measure capacity; any 429 in "
                           "status_counts means the limiter was active during measurement.",
        "interpretation": "Single-machine prototype measurement. It does not establish production capacity, "
                          "which would need the target hardware, network, database and realistic traffic.",
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return int(any(r["error_rate"] > 0 for r in runs) or not checks["all_as_expected"])


if __name__ == "__main__":
    raise SystemExit(main())
