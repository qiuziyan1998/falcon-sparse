# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Run the vLLM CLI while Falcon-KV prepares one local shared CPU cache."""

import os
import sys


def main() -> None:
    """Run the original vLLM command with the deployment's LMCache configuration."""
    # Load torch's shared libraries before importing the native Falcon-KV extension.
    from vllm.entrypoints.cli.main import main as vllm_main

    # isort: split
    from lmcache.v1.config import LMCacheEngineConfig
    from lmcache.v1.slab_startup import prepare_shared_slab

    if sys.argv[1:3] != ["vllm", "serve"]:
        raise SystemExit("Expected vllm serve followed by the normal server options")
    sys.argv.pop(0)
    cfg = LMCacheEngineConfig.from_file(os.environ["LMCACHE_CONFIG_FILE"])
    cfg.update_config_from_env()
    with prepare_shared_slab(cfg):
        vllm_main()


if __name__ == "__main__":
    main()
