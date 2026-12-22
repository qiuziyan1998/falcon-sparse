# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Qualify a private Falcon P/D pair using ordinary OpenAI completions.

Use only synthetic integer prompts. No tokenizer, vendor runtime or proxy is
required on the client. Both services receive exactly the same prompt IDs.
"""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def prompts(seed, length):
    r = random.Random(seed)
    initial = [r.randrange(1000, 30000) for _ in range(length)]
    # Keep an identical multi-chunk prefix and change the last partial page.
    partial = initial[:-17] + [r.randrange(1000, 30000) for _ in range(17)]
    return {"initial": initial, "repeat": initial.copy(), "partial": partial}


def completion(endpoint, args, tokens, *, prefill=False, negative=False):
    limit = 1 if prefill else args.generate
    payload = dict(
        model=args.model,
        prompt=tokens,
        temperature=0,
        max_tokens=limit,
        return_token_ids=True,
        add_special_tokens=False,
        ignore_eos=True,
        stream=False,
    )
    if prefill:
        payload["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "ret_first_tok": True,
        }
    elif not args.write_reference:
        payload["kv_transfer_params"] = {"do_remote_prefill": True, "do_remote_decode": False}
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    request = Request(
        endpoint.rstrip("/") + "/v1/completions", data=json.dumps(payload).encode(), headers=headers
    )
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=args.timeout) as response:
            out = json.load(response)
    except HTTPError as exc:
        message = exc.read(8192).decode(errors="replace")
        if negative and exc.code in (400, 500, 503) and "KV prefix too short" in message:
            return [], 0, None
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {message[:512]}") from exc
    if negative:
        raise AssertionError(
            "D accepted a fresh prompt before publication. Use an empty prefix or a new seed."
        )
    elapsed = round(1000 * (time.perf_counter() - start), 2)
    choice = out["choices"][0]
    ids = choice["token_ids"]
    if (
        out["usage"]["prompt_tokens"] != len(tokens)
        or len(ids) != limit
        or choice.get("finish_reason") == "error"
    ):
        raise AssertionError(f"Unexpected token counts or finish reason at {endpoint}")
    if prefill and (out.get("kv_transfer_params") or {}).get("first_tok") != ids[0]:
        raise AssertionError("Prefill handoff and sampled first token disagree")
    cached = (out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    return ids, elapsed, cached


def run(args):
    cases = prompts(args.seed, args.tokens)
    identity = dict(seed=args.seed, tokens=args.tokens, generate=args.generate, model=args.model)
    reference = None
    if args.reference:
        saved = json.loads(args.reference.read_text())
        if saved["case"] != identity:
            raise ValueError(
                "Use exactly the reference model, seed, token count and generation length"
            )
        reference = saved["outputs"]
    generated = {}
    if args.expect_miss:
        completion(args.decode, args, cases["initial"], negative=True)
    for name, ids in cases.items():
        sent = None
        report = {
            "case": name,
            "prompt_tokens": len(ids),
            "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        }
        if not args.write_reference:
            sent, report["prefill_ms"], cached = completion(args.prefill, args, ids, prefill=True)
            report["prefill_cached_tokens"] = cached
            # Local APC is off. A complete repeat must reuse every token
            # except the final replay. The changed tail has whole pages in common.
            if cached is None:
                raise AssertionError("Launch P with --enable-prompt-tokens-details")
            if name == "repeat" and cached < len(ids) - 1:
                raise AssertionError(f"Only {cached} tokens were reused on an identical P request")
            if name == "partial" and len(ids) >= 1041 and cached < 1024:
                raise AssertionError(
                    f"Expected at least one shared 1024-token P page, got {cached}"
                )
        actual, report["completion_ms"], cached = completion(args.decode, args, ids)
        if not args.write_reference:
            report["decode_cached_tokens"] = cached
            if cached is None or cached < len(ids) - 1:
                raise AssertionError(
                    f"D did not verify the complete prefix ({cached} cached tokens)"
                )
        if sent is not None and sent[0] != actual[0]:
            raise AssertionError(f"{name}: D's replayed first token differs from P")
        if name == "repeat" and generated["initial"] != actual:
            raise AssertionError("Repeated prompt changed its output")
        if reference and reference[name] != actual:
            difference = next(
                i for i, (a, b) in enumerate(zip(reference[name], actual, strict=True)) if a != b
            )
            raise AssertionError(f"{name}: token {difference} differs from the reference")
        generated[name] = actual
        report.update(generated=len(actual), reference_checked=bool(reference), status="passed")
        print(json.dumps(report), flush=True)
    if args.write_reference:
        args.write_reference.write_text(
            json.dumps(dict(case=identity, outputs=generated), indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", help="P base URL without /v1")
    parser.add_argument("--decode", required=True, help="D or reference base URL without /v1")
    parser.add_argument("--model", default="falcon-glm")
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument(
        "--expect-miss", action="store_true", help="Also require rejection before any P call"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path, help="Compare every generated token")
    group.add_argument(
        "--write-reference", type=Path, help="Query a resident service, save token IDs and exit"
    )
    args = parser.parse_args()
    if args.tokens < 18 or args.generate < 1 or args.timeout <= 0:
        parser.error("Use at least 18 input tokens and positive generation length and timeout")
    if not args.write_reference and not args.prefill:
        parser.error("Supply both endpoints or --write-reference")
    if args.write_reference and (args.prefill or args.expect_miss):
        parser.error("Reference collection takes one fully resident endpoint")
    run(args)


if __name__ == "__main__":
    main()
