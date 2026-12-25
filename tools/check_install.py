# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Validate the Ascend launch environment before loading model weights."""

import argparse
import json
import os
import platform
import sys
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

from packaging.version import Version

from falcon_sparse.config import BLOCK


def check_config(role, path, tp_size=8):
    from lmcache.inference_profile import validate_config
    from lmcache.v1.config import LMCacheEngineConfig
    from lmcache.v1.sparse_layout import SparseLayout

    cfg = LMCacheEngineConfig.from_file(str(path))
    validate_config(cfg)
    p = role == "prefill"
    dcp = 1 if p or role == "dcp1" else tp_size
    layout = SparseLayout(
        ("main",),
        ("index",),
        (True,),
        dcp,
        role == "decode",
        banks=4 if p else 0,
        prefill_bundle=(2, 1) if p else None,
    )
    layout.validate(
        cfg,
        SimpleNamespace(
            cache_config=SimpleNamespace(block_size=BLOCK),
            parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        ),
    )
    if any(
        "192.0.2." in str(v)
        for v in (
            cfg.remote_url,
            cfg.extra_config.get("master_server_address"),
            cfg.extra_config.get("local_hostname"),
        )
    ):
        raise ValueError("Replace the example Mooncake addresses with reachable private addresses")
    if cfg.chunk_size != 1024:
        raise ValueError("The example verification workload expects chunk_size=1024")
    return cfg


def check_interfaces():
    """Detect mixed checkouts before an uncommon graph or preemption path runs."""
    from lmcache.integration.vllm.sparse_session import SparseSession
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager
    from vllm_ascend import sfa_provider
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    from falcon_sparse.integration.vllm_ascend.provider import Provider

    required = {
        KVCacheManager: "_create_coordinator",
        Scheduler: "_create_kv_cache_manager release_retained_kv_blocks",
        CudaGraphManager: "register_full_graph_variants",
        SparseSession: (
            "prefill validate_load wait_layers save_layers finish_layers source "
            "publication completed_windows has_pending_control"
        ),
    }
    missing = [
        f"{cls.__name__}.{attr}"
        for cls, attrs in required.items()
        for attr in attrs.split()
        if not callable(getattr(cls, attr, None))
    ]
    if not hasattr(AscendSFAImpl, "gather_before_kv_on_reuse"):
        missing.append("AscendSFAImpl.gather_before_kv_on_reuse")
    if "input_layout" not in signature(BatchExecutionDescriptor).parameters:
        missing.append("BatchExecutionDescriptor.input_layout")
    select = getattr(RecomputeScheduler, "_preemption_victim_index", None)
    if select is None or "helps" not in signature(select).parameters:
        missing.append("RecomputeScheduler._preemption_victim_index(helps=...)")
    if getattr(sfa_provider, "SFA_PROVIDER_VERSION", None) != Provider.api_version:
        missing.append(f"SFA provider API {Provider.api_version}")
    if missing:
        raise RuntimeError("Missing or incompatible Falcon interfaces " + ", ".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["prefill", "decode", "replicated", "dcp1"])
    parser.add_argument("--tp-size", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--config", type=Path, default=os.getenv("LMCACHE_CONFIG_FILE"))
    args = parser.parse_args()
    name = "prefill" if args.role == "prefill" else "decode"
    path = args.config or Path(__file__).resolve().parents[1] / "examples" / f"{name}.yaml"
    if sys.version_info[:2] != (3, 12) or platform.machine() != "aarch64":
        raise RuntimeError("The paired v0.34 environment uses Python 3.12 on aarch64")
    packages = {}
    for dist, expected in (("vllm", "0.34.0"), ("torch", "2.13.0"), ("torch-npu", "2.13.0.post1")):
        actual = packages[dist] = version(dist)
        if Version(actual).public != expected:
            raise RuntimeError(f"Expected {dist} {expected}, installed {actual}")
    for dist in ("vllm-ascend", "falcon-sparse", "triton-ascend", "transformers"):
        packages[dist] = version(dist)
    import torch
    import torch_npu
    import vllm
    import vllm_ascend
    from lmcache import c_ops
    from lmcache.inference_profile import validate_device_name
    from lmcache.integration.vllm import sparse_session
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig
    from vllm.config import KVTransferConfig
    from vllm_ascend.sfa_provider import get_sfa_provider
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

    from falcon_sparse.integration.vllm import connector

    check_interfaces()
    transfer = KVTransferConfig(
        kv_connector="FalconPrefillConnector" if name == "prefill" else "FalconDecodeConnector",
        kv_connector_module_path=connector.__name__,
        kv_role="kv_producer" if name == "prefill" else "kv_consumer",
        kv_load_failure_policy="fail",
    )
    provider = get_sfa_provider(SimpleNamespace(kv_transfer_config=transfer))
    if provider is None or not provider.cache_builder.startswith("falcon_sparse."):
        raise RuntimeError("Ascend did not resolve the external KV connector's SFA provider")
    if not all(
        callable(cls)
        for cls in (sparse_session.SparseSession, MooncakeDistributedStore, ReplicateConfig)
    ):
        raise RuntimeError("Incomplete Falcon-KV or Mooncake installation")
    cfg = check_config(args.role, path, args.tp_size)
    bootstrap_custom_op_env()
    if torch.npu.device_count() < args.tp_size:
        raise RuntimeError(f"TP{args.tp_size} requires at least {args.tp_size} visible NPUs")
    soc = torch.npu.get_device_name(0)
    validate_device_name(soc)
    if not enable_custom_op():
        raise RuntimeError("vLLM-Ascend custom operators are unavailable")
    if not all(
        callable(op)
        for op in (
            torch_npu.npu_quant_lightning_indexer,
            torch.ops._C_ascend.npu_sparse_flash_attention,
            c_ops.get_device_ptr,
            c_ops.sparse_graph_kv_transfer,
        )
    ):
        raise RuntimeError("Missing indexer, sparse attention or transfer operators")
    if name == "decode":
        from falcon_sparse.backends.ascend.resident import load_kernels

        load_kernels()
    available = os.statvfs("/dev/shm")
    free = available.f_bavail * available.f_frsize
    requested = int(cfg.max_local_cpu_size * (1 << 30))
    if free < requested:
        raise RuntimeError(f"Free /dev/shm {free} bytes is below the requested {requested} bytes")
    print(
        json.dumps(
            dict(
                status="passed",
                role=args.role,
                tp_size=args.tp_size,
                device=soc,
                packages=packages,
                shm_free_bytes=free,
                slab_bytes=requested,
                config=str(path.resolve()),
                modules={
                    m.__name__: str(Path(m.__file__).resolve())
                    for m in (
                        vllm,
                        vllm_ascend,
                        sparse_session,
                        connector,
                        torch_npu,
                        c_ops,
                        vllm_ascend.vllm_ascend_C,
                    )
                },
                planner_libraries=sorted(
                    str(Path(lib).resolve())
                    for lib in torch.ops.loaded_libraries
                    if "libfalcon_sparse" in str(lib)
                ),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
