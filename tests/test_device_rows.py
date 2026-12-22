# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Execute row-index arithmetic on the host. Compilation is covered by verify_npu."""

import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


@dataclass
class Pointer:
    values: torch.Tensor
    index: int | torch.Tensor = 0

    def __add__(self, index):
        return Pointer(self.values, self.index + index)


def run(name, *args):
    # Interpret only the three small JIT functions. Bounds-check device pointer
    # indexing, including the invalid-row reads, on every emulated program.
    from falcon_sparse.backends import ascend

    def load(ptr):
        index = torch.as_tensor(ptr.index)
        assert torch.all((0 <= index) & (index < ptr.values.numel()))
        return ptr.values[index]

    def store(ptr, values):
        load(ptr)
        assert torch.as_tensor(ptr.index).unique().numel() == torch.as_tensor(ptr.index).numel()
        ptr.values[ptr.index] = values

    code = (Path(ascend.__file__).parent / "ops.py").read_text()
    tree = ast.parse(code)
    node = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name)
    node.decorator_list = []
    language = NS(
        constexpr=int,
        int32=torch.int32,
        int64=torch.int64,
        load=load,
        store=store,
        arange=torch.arange,
        where=torch.where,
        maximum=lambda a, b: torch.as_tensor(a).clamp_min(b),
        sum=torch.sum,
        cumsum=torch.cumsum,
        num_programs=lambda axis: 3,
    )
    env = {"tl": language}
    exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), env)
    for i in range(3):
        language.program_id = lambda axis, i=i: i
        env[name](*(Pointer(x.reshape(-1)) if isinstance(x, torch.Tensor) else x for x in args))


@pytest.mark.parametrize("c8", [False, True])
def test_scatter_never_writes_an_unowned_slot(c8):
    slots = torch.tensor([12, -1, 3, 4, -1])
    keys = torch.arange(len(slots) * 128).reshape(-1, 128).to(torch.int8 if c8 else torch.bfloat16)
    scales = torch.arange(len(slots)).half() + 1 if c8 else None
    cache = torch.full((16, 128), -3, dtype=keys.dtype)
    scale = torch.full((16,), -3, dtype=torch.float16) if c8 else None
    run("_store", slots, keys, scales, cache, scale, len(slots), 128)
    for row in range(16):
        if row in slots:
            src = slots.tolist().index(row)
            assert torch.equal(cache[row], keys[src])
            if c8:
                assert scale[row] == scales[src]
        else:
            assert cache[row].eq(-3).all()
            if c8:
                assert scale[row] == -3


@pytest.mark.parametrize("owner", [False, True])
@pytest.mark.parametrize("world,rank", [(1, 0), (4, 1), (8, 7)])
def test_causal_packing_mixed_prefill_and_padded_restore(owner, world, rank):
    # Three eager dense prompt tokens plus a compact target row. A draft and
    # the last two model rows are padded. Raw padding intentionally contains 0.
    raw = torch.arange(2048, dtype=torch.int32).expand(6, -1).clone()
    raw[4:] = 0
    positions = torch.tensor([10, 201, 1200, 8638, 0, 0])
    inverse = torch.tensor([3, 0, 2, 1, -1, -1]) if owner else None
    model = torch.tensor([-1, -1, -1, 1, -1, -1], dtype=torch.int32)
    boundary = torch.tensor([0, 0, 0, 8192, 0, 0], dtype=torch.int32)
    packed = torch.tensor([-1, -1, 3, -1])
    restore = torch.tensor([-1, -1, -1, 2, -2, -2])
    ids = torch.empty(4, 2048, dtype=torch.int32)
    requests = torch.empty(4, dtype=torch.int32)
    split = torch.empty_like(requests)
    run(
        "_pack_queries",
        raw,
        positions,
        model,
        boundary,
        packed,
        ids,
        requests,
        split,
        inverse,
        4,
        6,
        2048,
        256,
    )
    assert ids[[0, 1, 3]].eq(-1).all() and torch.equal(ids[2], raw[3])
    assert requests.tolist() == [-1, -1, 1, -1] and split.tolist() == [0, 0, 8192, 0]
    ids[2].fill_(57)
    result = torch.empty_like(raw)
    run("_finish_rows", raw, ids, restore, positions, inverse, result, 6, world, rank, True, 2048)
    for i in range(3):
        expected = [
            j // (world * 128) * 128 + j % 128
            for j in range(int(positions[i]) + 1)
            if j // 128 % world == rank
        ]
        assert result[i, : len(expected)].tolist() == expected
        assert result[i, len(expected) :].eq(-1).all()
    assert result[3].eq(57).all() and result[4:].eq(-1).all()
