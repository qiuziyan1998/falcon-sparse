# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Compare TTFT, TPOT and throughput on a proxy or a direct P/D pair.

Run the same command on each stack, changing --output and adding --baseline
on the second run. Use freshly isolated cache namespaces and identical hosts.
The client uses synthetic token IDs. It does not save prompts or responses.
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from verify_pd import completion, prompts


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def read_stream(stream, args, start, prefill_token=None):
    """Charge the last token to its arrival, excluding the usage and DONE trailers."""
    first = last = usage = finish = None
    contents, metrics = [], {}
    chunks = 0
    gap = 0.0
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        stamp = time.perf_counter()
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(str(event["error"])[:512])
        if event.get("usage"):
            usage = event["usage"]
            metrics = event.get("metrics") or {}
        for choice in event.get("choices", ()):
            if choice.get("index", 0) != 0 or finish is not None:
                raise ValueError("Unexpected stream choice or data after a terminal choice")
            finish = choice.get("finish_reason")
            payload = choice.get("token_ids") if args.token_ids else choice.get("text")
            if payload:
                if first is None:
                    first = stamp
                if last is not None:
                    gap = max(gap, stamp - last)
                chunks += 1
                last = stamp
                if args.token_ids:
                    contents.extend(payload)
                else:
                    contents.append(payload)
    else:
        raise ValueError("SSE stream ended without [DONE]")
    if (
        first is None
        or not usage
        or usage.get("prompt_tokens") != args.tokens
        or usage.get("completion_tokens") != args.generate
        or finish != "length"
        or (args.token_ids and len(contents) != args.generate)
    ):
        raise ValueError(f"Incomplete or unmatched generation ({finish=}, {usage=})")
    if args.token_ids and prefill_token is not None and contents[0] != prefill_token:
        raise ValueError("D did not replay P's first token")
    spec = metrics.get("speculative_decoding") or {}
    return dict(
        ttft_ms=1000 * (first - start),
        tpot_ms=1000 * (last - first) / (args.generate - 1),
        max_chunk_gap_ms=1000 * gap,
        chunks=chunks,
        output_tokens=usage["completion_tokens"],
        cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        finish=finish,
        output_digest=digest(contents if args.token_ids else "".join(contents)),
        draft_acceptance=spec.get("draft_acceptance_rate"),
        server_queue_ms=metrics.get("queue_time_ms"),
    )


def prepare(args, ids):
    body = dict(
        model=args.model,
        prompt=ids,
        max_tokens=args.generate,
        temperature=0,
        ignore_eos=True,
        add_special_tokens=False,
        stream=True,
        stream_options={"include_usage": True},
        return_token_ids=args.token_ids,
    )
    if args.prefill:
        body["kv_transfer_params"] = {"do_remote_prefill": True, "do_remote_decode": False}
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    return Request(
        args.decode.rstrip("/") + "/v1/completions",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers=headers,
    )


def wave(args, pool, batch):
    # Build prompts and serialize the streaming request outside the timer.
    messages = [(ids, prepare(args, ids), digest(ids)) for ids in batch]

    def publish(ids):
        tokens, elapsed, cached = completion(args.prefill, args, ids, prefill=True)
        return elapsed, cached, tokens[0]

    prepared = list(pool.map(publish, batch)) if args.decoder_only else [None] * len(batch)

    def one(item):
        (ids, message, fingerprint), published = item
        start = time.perf_counter()
        if args.prefill and not args.decoder_only:
            published = publish(ids)
        sent = time.perf_counter()
        with urlopen(message, timeout=args.timeout) as stream:
            result = read_stream(stream, args, start, published[2] if published else None)
        end = time.perf_counter()
        result.update(
            prompt_digest=fingerprint,
            prefill_ms=published[0] if published else None,
            prefill_cached=published[1] if published else None,
            endpoint_ttft_ms=result["ttft_ms"] - (sent - start) * 1000,
            elapsed_ms=(end - start) * 1000,
        )
        return start, end, result

    timings = list(pool.map(one, zip(messages, prepared, strict=True)))
    duration = max(t[1] for t in timings) - min(t[0] for t in timings)
    return dict(
        throughput_tps=args.generate * len(batch) / duration,
        samples=[t[2] for t in timings],
    )


def summarize(waves):
    samples = [s for w in waves for s in w["samples"]]
    result = {"throughput_tps": statistics.median(w["throughput_tps"] for w in waves)}
    for name in ("ttft_ms", "tpot_ms", "max_chunk_gap_ms", "endpoint_ttft_ms", "prefill_ms"):
        values = sorted(s[name] for s in samples if s[name] is not None)
        if values:
            result["median_" + name] = statistics.median(values)
            result["p95_" + name] = values[math.ceil(0.95 * len(values)) - 1]
    return result


def validate_run(trial):
    """Fail on an invalid handoff even when both stacks made the same mistake."""
    conditions = trial["conditions"]
    n = conditions["tokens"]
    cases = trial["cases"]
    for first, repeat, partial in zip(
        *(cases[c]["waves"] for c in ("initial", "repeat", "partial")), strict=True
    ):
        for a, b, c in zip(first["samples"], repeat["samples"], partial["samples"], strict=True):
            if a["prompt_digest"] != b["prompt_digest"] or a["output_digest"] != b["output_digest"]:
                raise ValueError("Repeated prompt or output changed")
            if conditions["path"] == "gateway":
                continue
            if any((s["cached"] or 0) < n - 1 for s in (a, b, c)):
                raise ValueError(
                    "D did not report the required prefix. Enable prompt token details"
                )
            # Older releases omit the zero-hit field. Both P launches must
            # report reuse on the repeat and on a shared complete chunk.
            if a["prefill_cached"] or (b["prefill_cached"] or 0) < n - 1:
                raise ValueError("Expected a fresh P lookup followed by a repeat hit")
            if n >= 1041 and not 1024 <= (c["prefill_cached"] or 0) < n - 1:
                raise ValueError("Expected partial P reuse with 1024-token chunks")


def compare(base, trial, tolerance):
    if base["conditions"] != trial["conditions"]:
        raise ValueError("Benchmark conditions differ")
    changes, failures = {}, []
    for case, current in trial["cases"].items():
        previous = base["cases"][case]
        for a, b in zip(previous["waves"], current["waves"], strict=True):
            for x, y in zip(a["samples"], b["samples"], strict=True):
                for field in ("prompt_digest", "output_tokens", "output_digest", "finish"):
                    if x[field] != y[field]:
                        raise ValueError(f"{case} differs in {field}")
                for field in ("cached", "prefill_cached"):
                    if (x[field] or 0) != (y[field] or 0):
                        raise ValueError(f"{case} differs in {field}, check cache state")
        changes[case] = {}
        for metric in (
            "median_ttft_ms",
            "p95_ttft_ms",
            "median_tpot_ms",
            "p95_tpot_ms",
            "throughput_tps",
        ):
            before, after = previous["summary"][metric], current["summary"][metric]
            if min(before, after) <= 0:
                raise ValueError(f"Insufficient token timing resolution for {case} {metric}")
            delta = 100 * (after / before - 1)
            changes[case][metric] = round(delta, 3)
            regression = -delta if metric == "throughput_tps" else delta
            if regression > tolerance + 1e-9:
                failures.append(f"{case}/{metric}")
    return dict(change_percent=changes, tolerance_percent=tolerance, regressions=failures)


def run(args):
    path = "decoder" if args.decoder_only else "direct_pd" if args.prefill else "gateway"
    conditions = dict(
        schema=1,
        path=path,
        model=args.model,
        setup=args.setup,
        tokens=args.tokens,
        generate=args.generate,
        concurrency=args.concurrency,
        rounds=args.rounds,
        seed=args.seed,
        warmup=args.warmup,
        token_ids=args.token_ids,
    )
    base = json.loads(args.baseline.read_text()) if args.baseline else None
    if base is not None and base.get("conditions") != conditions:
        raise ValueError("Benchmark conditions differ")
    cases = {name: {"waves": []} for name in ("initial", "repeat", "partial")}
    trial = dict(conditions=conditions, cases=cases)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for i in range(args.warmup + args.rounds):
            series = [
                prompts(args.seed + i * args.concurrency + j, args.tokens)
                for j in range(args.concurrency)
            ]
            for name, case in cases.items():
                measured = wave(args, pool, [p[name] for p in series])
                if i >= args.warmup:
                    case["waves"].append(measured)
    for name, case in cases.items():
        case["summary"] = summarize(case["waves"])
        print(json.dumps({name: case["summary"]}), flush=True)
    # Preserve the raw evidence even when correctness or timing fails.
    args.output.write_text(json.dumps(trial, indent=2) + "\n")
    validate_run(trial)
    if base is not None:
        validate_run(base)
        trial["comparison"] = compare(base, trial, args.max_regression_pct)
        args.output.write_text(json.dumps(trial, indent=2) + "\n")
        print(json.dumps(trial["comparison"]))
        if trial["comparison"]["regressions"]:
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", required=True, help="Gateway URL, or D URL with --prefill")
    parser.add_argument("--prefill", help="P URL for direct pair tests")
    parser.add_argument("--decoder-only", action="store_true", help="Publish before the timed wave")
    parser.add_argument("--model", default="falcon-glm")
    parser.add_argument(
        "--setup", required=True, help="Identical model, topology and cache settings tag"
    )
    parser.add_argument("--tokens", type=int, default=61440)
    parser.add_argument("--generate", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--token-ids", action="store_true", help="Compare IDs instead of streamed text"
    )
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-regression-pct", type=float, default=0)
    args = parser.parse_args()
    if args.decoder_only and not args.prefill:
        parser.error("--decoder-only requires --prefill")
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("Write the trial to a different path than its baseline")
    if (
        args.tokens < 18
        or args.generate < 2
        or min(args.rounds, args.concurrency, args.timeout) <= 0
    ):
        parser.error(
            "Use >=18 prompt tokens, >=2 generated tokens and positive rounds, concurrency and timeout"
        )
    if args.warmup < 0 or not 0 <= args.max_regression_pct < 100:
        parser.error("Invalid warmup or regression allowance")
    run(args)


if __name__ == "__main__":
    main()
