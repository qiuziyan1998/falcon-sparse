# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Validate generated ABI, operator schemas and shapes without compiling device code."""

import ast
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from falcon_sparse.backends.ascend.resident import (
    allocate_sorted_resident_state,
    allocate_sorted_resident_workspace,
)

ROOT = Path(__file__).resolve().parents[1]


def native_schemas():
    cpp = (ROOT / "csrc/bindings.cpp").read_text()
    assert "#ifdef" not in cpp
    macros = {}
    for name, literal in re.findall(r"const std::string (resident_\w+_args) =([^;]*);", cpp):
        macros[name] = ast.literal_eval("(" + literal + ")")
    schemas = {}
    for line in re.findall(r"ops\.def\(\(([^;]*)\)\.c_str\(\)\);", cpp):
        for name, value in macros.items():
            line = line.replace(name, repr(value))
        schema = "".join(ast.literal_eval("(" + s + ")") for s in line.split("+"))
        op = torch._C.parse_schema(schema)
        assert op.name not in schemas
        assert str(op.returns[0].type) == "Tensor"
        schemas[op.name] = schema
    return schemas


def test_all_private_dispatch_schemas():
    assert {k: len(torch._C.parse_schema(s).arguments) for k, s in native_schemas().items()} == {
        "npu_dsa_resident_membership_union_": 18,
        "npu_dsa_resident_membership_plan_": 20,
        "npu_dsa_resident_dcp_union_": 20,
        "npu_dsa_resident_dcp_plan_": 25,
        "npu_dsa_resident_dcp_owner_union_": 27,
        "npu_dsa_resident_dcp_owner_plan_": 26,
        "npu_dsa_resident_dcp_free_plan_": 25,
        "npu_dsa_resident_dcp_owner_free_plan_": 26,
    }


def test_unique_kernel_entry_points(tmp_path):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("cmake not installed")
    subprocess.run([cmake, "-P", str(ROOT / "csrc/variants.cmake")], cwd=tmp_path, check=True)
    for mode in ("membership", "dcp", "dcp_owner", "dcp_free", "dcp_owner_free"):
        code = (tmp_path / f"falcon_{mode}.cpp").read_text()
        assert f"namespace falcon_sparse {{ namespace resident_{mode} {{" in code
        assert ("#define RESIDENT_OWNER_TOPK" in code) == mode.startswith("dcp_owner")
        assert ("#define RESIDENT_FREE_SLOT_FIRST 1" in code) == mode.endswith("_free")
        assert ("#define RESIDENT_DCP_SHARDING" in code) == mode.startswith("dcp")
        entries = set(re.findall(r"__aicore__ void\s+(falcon_\w+_kernel)\(", code))
        assert entries == {
            f"falcon_{mode}_{stage}_kernel"
            for stage in ("sharded_union", "sorted_finalize", "sorted_membership_update")
        }
        assert all(code.count(entry) == 2 for entry in entries)
        depth = 0
        for line in code.splitlines():
            if line.startswith("#if"):
                depth += 1
            elif line.startswith("#endif"):
                depth -= 1
            assert depth >= 0
        assert depth == 0


@pytest.mark.parametrize("width", [1, 2])
def test_planner_storage(width):
    state = allocate_sorted_resident_state(8, 8, width, device="cpu")
    work = allocate_sorted_resident_workspace(8, width, device="cpu")
    assert state.tokens.shape == (16, width * 4, width * 2048)
    assert state.generations.stride(0) == 8 and state.counts.stride(1) == 16
    assert not state.counts.any() and state.generations.eq(-1).all()
    assert work.miss_counts[:, 0].stride() == (16,)
    assert work.miss_tokens.shape == work.target_slots.shape == (8, width * 2048)


def test_meta_dispatch_aliases_only_the_returned_counts(monkeypatch):
    from test_pool import geometry

    from falcon_sparse.backends.ascend import resident
    from falcon_sparse.runtime import staging

    # A fresh dispatcher for the host runner. Leave an already-loaded library
    # untouched if hardware tests are invoked in the same pytest process.
    registered = getattr(torch.ops.falcon_sparse, "npu_dsa_resident_dcp_union_", None)
    if registered is None:
        defs = torch.library.Library("falcon_sparse", "DEF")
        for schema in native_schemas().values():
            defs.define(schema)
        impl = resident._meta_kernels()
        assert impl is not None
    monkeypatch.setattr(resident, "load_kernels", lambda: None)
    monkeypatch.setattr(staging, "upload", lambda dst, src: None)
    for world, owner, free in (
        (1, False, False),
        (8, False, False),
        (8, True, False),
        (8, False, True),
        (8, True, True),
    ):
        g = geometry(world, "mixed", owner, False)
        stage = staging.Staging(g, 16384, 2, 4, "meta")
        batch = stage.stage(2, 4, None, None)
        batch.positions = torch.empty(4, dtype=torch.long, device="meta")
        planner = resident.Planner(2, 2, world, 0, "meta", free_slot_first=free)
        _, selected = planner.owned if owner else planner.direct
        assert ("free_plan" in str(selected)) == free
        state = allocate_sorted_resident_state(2, 2, 2, device="meta")
        raw = torch.empty((4, 1, 2048), dtype=torch.int32, device="meta")
        data = planner.run(state, raw, batch, packet=raw.clone() if owner else None)
        assert data.ids is raw
        assert data.counts.shape == (2,)
        assert data.slots.shape == data.misses.shape == (2, 4096)
