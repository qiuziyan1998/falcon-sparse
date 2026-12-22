# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Exercise the same streaming client used for the two deployment builds."""

import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def client(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import benchmark_pd

    return benchmark_pd


def line(**fields):
    return b"data: " + json.dumps(fields).encode() + b"\n\n"


def events(prompt=23, cached=None):
    return [
        line(choices=[dict(text="", token_ids=[], finish_reason=None)]),
        line(choices=[dict(text="a", token_ids=[11], finish_reason=None)]),
        line(choices=[dict(text="bc", token_ids=[12, 13], finish_reason=None)]),
        line(choices=[dict(text="", token_ids=[], finish_reason="length")]),
        line(
            choices=[],
            usage=dict(
                prompt_tokens=prompt,
                completion_tokens=3,
                prompt_tokens_details=dict(cached_tokens=cached),
            ),
            metrics={"speculative_decoding": {"draft_acceptance_rate": 0.5}},
        ),
        b"data: [DONE]\n\n",
    ]


@pytest.mark.parametrize("ids", [False, True])
def test_ttft_and_tpot_are_token_based(client, ids, monkeypatch):
    times = iter([0.25, 0.5, 0.56, 1, 5, 6])
    monkeypatch.setattr(client, "time", NS(perf_counter=lambda: next(times)))
    args = NS(token_ids=ids, tokens=23, generate=3)
    sample = client.read_stream(events(), args, 0)
    assert sample["chunks"] == 2 and sample["ttft_ms"] == 500
    assert sample["tpot_ms"] == pytest.approx(30)
    assert sample["max_chunk_gap_ms"] == pytest.approx(60)
    assert sample["output_digest"] == client.digest([11, 12, 13] if ids else "abc")
    assert sample["draft_acceptance"] == 0.5


def test_incomplete_or_unmatched_stream_fails(client):
    args = NS(token_ids=True, tokens=23, generate=3)
    for stream in (events()[:-1], events(24), events()[:-2] + events()[-1:]):
        with pytest.raises(ValueError):
            client.read_stream(stream, args, 0)
    with pytest.raises(ValueError, match="first token"):
        client.read_stream(events(), args, 0, prefill_token=5)
    with pytest.raises(RuntimeError, match="interrupted"):
        client.read_stream([line(error="interrupted")], args, 0)


@pytest.mark.parametrize("mode", ["gateway", "direct_pd", "decoder"])
def test_loopback_completion_and_gates(client, mode, tmp_path):
    seen = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids = tuple(payload["prompt"])
            seen.append((ids, payload["stream"]))
            assert len(ids) == 23 and not payload["add_special_tokens"]
            if not payload["stream"]:
                assert payload["kv_transfer_params"]["do_remote_decode"]
                body = json.dumps(
                    dict(
                        choices=[dict(token_ids=[11], finish_reason="length")],
                        kv_transfer_params={"first_tok": 11},
                        usage=dict(
                            prompt_tokens=len(ids),
                            completion_tokens=1,
                            prompt_tokens_details=dict(
                                cached_tokens=len(ids) - 1 if seen.count((ids, False)) > 1 else None
                            ),
                        ),
                    )
                ).encode()
            else:
                body = b"".join(events(cached=len(ids) - 1))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            args = NS(
                prefill=None if mode == "gateway" else url,
                decode=url,
                decoder_only=mode == "decoder",
                model="glm",
                setup="test",
                concurrency=2,
                generate=3,
                tokens=23,
                rounds=2,
                warmup=1,
                token_ids=True,
                timeout=10,
                seed=123,
                baseline=None,
                output=tmp_path / "baseline.json",
            )
            client.run(args)
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert len(seen) == 3 * 3 * 2 * (1 if mode == "gateway" else 2)
    base = json.loads(args.output.read_text())
    assert base["conditions"]["path"] == mode
    assert all(len(c["waves"]) == 2 for c in base["cases"].values())
    assert not client.compare(base, base, 0)["regressions"]
    if mode != "gateway":
        for case, field, value in (
            ("initial", "cached", 0),
            ("repeat", "prefill_cached", 0),
            ("initial", "prefill_cached", 22),
            ("repeat", "output_digest", "x"),
        ):
            invalid = copy.deepcopy(base)
            invalid["cases"][case]["waves"][0]["samples"][0][field] = value
            with pytest.raises(ValueError):
                client.validate_run(invalid)
    slower = copy.deepcopy(base)
    slower["cases"]["repeat"]["summary"]["p95_ttft_ms"] *= 1.05
    assert client.compare(base, slower, 0)["regressions"] == ["repeat/p95_ttft_ms"]
    assert not client.compare(base, slower, 5)["regressions"]
    for key in ("prompt_digest", "output_digest", "finish", "output_tokens", "cached"):
        wrong = copy.deepcopy(base)
        wrong["cases"]["partial"]["waves"][0]["samples"][0][key] = "different"
        with pytest.raises(ValueError, match=key):
            client.compare(base, wrong, 0)
