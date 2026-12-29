# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Check launch argv, wire format, and the smoke client's failure conditions."""

import io
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).parents[1]


def launch(role):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash is required to inspect the launcher")
    # Replace exec in this subprocess. Never run the service from unit tests.
    proc = subprocess.run(
        [
            bash,
            "-c",
            r"""exec() { printf '%s\0' "$@"; }; source examples/serve.sh "$@" """,
            "--",
            role,
            "/path with spaces",
            "--port",
            "8089",
        ],
        cwd=ROOT,
        capture_output=True,
        check=True,
        env={**os.environ, "MSYS2_ARG_CONV_EXCL": "*"},
    )
    args = proc.stdout.decode().rstrip("\0").split("\0")
    assert args[:3] == ["vllm", "serve", "/path with spaces"]
    assert args[-2:] == ["--port", "8089"]
    return args[2:-2]


@pytest.mark.parametrize("role", ["prefill", "decode", "replicated", "dcp1", "reference"])
def test_role_launcher(role):
    args = launch(role)

    def param(name):
        return args[args.index("--" + name) + 1]

    dcp = 8 if role in ("decode", "replicated") else 1
    assert int(param("decode-context-parallel-size")) == dcp
    assert json.loads(param("speculative-config"))["draft_decode_context_parallel_size"] == dcp
    if role == "reference":
        assert "--kv-transfer-config" not in args
        return
    transfer = json.loads(param("kv-transfer-config"))
    producer = role == "prefill"
    assert transfer["kv_role"] == ("kv_producer" if producer else "kv_consumer")
    if producer:
        assert transfer["kv_connector_extra_config"]["banks"] == 4
        assert "--enforce-eager" not in args
        assert json.loads(param("compilation-config")) == {"mode": "NONE", "cudagraph_mode": "NONE"}
    else:
        assert json.loads(param("additional-config"))["scheduler_config"][
            "recompute_scheduler_enable"
        ]
        assert transfer["kv_connector_extra_config"]["indexer_layout"] == (
            "request" if role == "decode" else "replicated"
        )


@pytest.mark.engine
def test_cli_accepts_launch_arguments(monkeypatch):
    from vllm.platforms import current_platform

    if not current_platform.device_type:
        monkeypatch.setattr(current_platform, "device_type", "cpu")
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = make_arg_parser(FlexibleArgumentParser())
    # Ascend adds its own quantizer choice when loading the platform on device.
    for role in ("prefill", "decode", "replicated", "dcp1", "reference"):
        args = launch(role)
        quant = args.index("--quantization")
        assert args[quant + 1] == "ascend"
        del args[quant : quant + 2]
        parsed = parser.parse_args(args)
        validate_parsed_serve_args(parsed)
        assert parsed.tensor_parallel_size == 8
        # The long-context example overrides the launcher's smoke-test defaults.
        parsed = parser.parse_args([*args, "--max-model-len", "65536", "--port", "8089"])
        validate_parsed_serve_args(parsed)
        assert (parsed.max_model_len, parsed.port) == (65536, 8089)


def test_pd_client_reuses_prompts_and_checks_every_token(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import verify_pd as client

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []

    def submit(request, timeout):
        payload = json.loads(request.data)
        assert timeout == 35 and not payload["add_special_tokens"]
        prefill = request.host == "p"
        prompt = payload["prompt"]
        ids = [sum(prompt) % 100] * payload["max_tokens"]
        calls.append((request.host, prompt))
        if request.host == "d" and not any(host == "p" for host, _ in calls):
            raise HTTPError(
                request.full_url, 500, "cache miss", {}, io.BytesIO(b"KV prefix too short")
            )
        cached = len(prompt) - 1
        if prefill and sum(host == "p" for host, _ in calls) == 1:
            cached = 0
        response = dict(
            choices=[dict(token_ids=ids)],
            usage=dict(prompt_tokens=len(prompt), prompt_tokens_details=dict(cached_tokens=cached)),
        )
        if prefill:
            assert payload["kv_transfer_params"]["ret_first_tok"]
            response.update(kv_transfer_params={"first_tok": ids[0]})
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(client, "urlopen", submit)
    file = tmp_path / "ids.json"
    args = NS(
        write_reference=file,
        reference=None,
        prefill=None,
        decode="http://ref",
        tokens=8193,
        generate=7,
        timeout=35,
        model="glm",
        expect_miss=False,
        seed=78,
    )
    client.run(args)
    args.prefill, args.decode, args.write_reference, args.reference, args.expect_miss = (
        "http://p",
        "http://d",
        None,
        file,
        True,
    )
    client.run(args)
    assert [host for host, _ in calls] == ["ref"] * 3 + ["d"] + ["p", "d"] * 3
    assert calls[4][1] == calls[5][1] == calls[6][1] == calls[7][1]
    assert calls[8][1] == calls[9][1] != calls[4][1]
    assert calls[8][1][:8176] == calls[4][1][:8176]
    data = json.loads(file.read_text())
    data["outputs"]["initial"][4] = -1
    file.write_text(json.dumps(data))
    args.expect_miss = False
    with pytest.raises(AssertionError, match="token 4"):
        client.run(args)


@pytest.mark.engine
@pytest.mark.parametrize("role", ["prefill", "decode", "replicated", "dcp1"])
def test_install_check_checks_physical_role_and_addresses(monkeypatch, tmp_path, role):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import check_install

    name = "prefill" if role == "prefill" else "decode"
    template = ROOT / "examples" / f"{name}.yaml"
    with pytest.raises(ValueError, match="Replace the example"):
        check_install.check_config(role, template)
    trial = tmp_path / "run.yaml"
    trial.write_text(template.read_text().replace("192.0.2.", "10.0.0."))
    config = check_install.check_config(role, trial)
    assert config.chunk_size == 1024
    assert config.max_local_cpu_size == 128
    for tp_size in (2, 4):
        assert check_install.check_config(role, trial, tp_size).chunk_size == 1024
    with pytest.raises(ValueError, match="layerwise two-group"):
        check_install.check_config("decode" if role == "prefill" else "prefill", trial)


@pytest.mark.engine
def test_install_detects_mixed_interface_versions(monkeypatch):
    from lmcache.integration.vllm.sparse_session import SparseSession
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm_ascend import sfa_provider
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import check_install

    check_install.check_interfaces()
    monkeypatch.setattr(Scheduler, "release_retained_kv_blocks", None)
    monkeypatch.delattr(SparseSession, "validate_load")
    monkeypatch.setattr(sfa_provider, "SFA_PROVIDER_VERSION", -1)
    monkeypatch.setattr(RecomputeScheduler, "_preemption_victim_index", lambda self, req, i: i)
    with pytest.raises(RuntimeError) as error:
        check_install.check_interfaces()
    for fragment in ("release_retained_kv_blocks", "validate_load", "helps=", "SFA provider API"):
        assert fragment in str(error.value)
