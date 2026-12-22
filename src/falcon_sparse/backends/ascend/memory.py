# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Aliased layer slabs. Every physical address must have a single live owner."""

from collections.abc import Callable

import torch

from falcon_sparse.config import BLOCK, Geometry
from falcon_sparse.core.layout import paired_bank_indexer_block_map


def indexer_ids(geometry: Geometry, parents: int) -> tuple[int, ...] | None:
    """Map logical BF16 pages to physical int8 pages, including reserved nulls."""
    layout = geometry.layout(max(1, parents))
    if layout.paired_indexer_banks:
        return paired_bank_indexer_block_map(parents + 1)
    if geometry.options.prefill and 0 < len(geometry.c8) < len(geometry.index):
        count = (parents * geometry.slots_per_parent + 1) * layout.indexer_blocks_per_bundle
        return tuple(range(0, count * 2, 2))
    return None


def allocate_views(
    geometry: Geometry, parents: int, device, allocate: Callable[[int], torch.Tensor] | None = None
):
    """Back G0 and G1 by the same slab and charge every scale plane once."""
    if parents < 0:
        raise ValueError("Invalid Falcon cache size")
    layout = geometry.layout(max(1, parents))
    slots = parents * geometry.slots_per_parent + 1
    result = {}
    for names, stride in geometry.backing():
        length = slots * stride
        # The graph profiler can request a single, null-only block.
        alignment = geometry.alignment if parents else 0
        if allocate is None:
            raw = torch.zeros(length + alignment, dtype=torch.uint8, device=device)
        else:
            raw = allocate(length + alignment).view(torch.uint8).reshape(-1)
            raw.zero_()
        shift = (-raw.data_ptr()) % alignment if alignment else 0
        raw = raw.narrow(0, shift, length)
        scale = layout.scale_bytes_per_bundle * slots if any(n in geometry.c8 for n in names) else 0
        slab = raw[: length - scale]
        # BF16 G1 layers can have two banks in mixed layouts. In that case
        # RoPE starts after BOTH NoPE banks, with only the first used by G0.
        pivot = slab.numel() * 512 // 576
        rows = slots * layout.latent_blocks_per_bundle
        main = (
            slab[:pivot].view(torch.bfloat16).view(-1, BLOCK, 1, 512)[:rows],
            slab[pivot:].view(torch.bfloat16).view(-1, BLOCK, 1, 64)[:rows],
        )
        if any(n in geometry.index and n not in geometry.c8 for n in names):
            keys = (slab.view(torch.bfloat16).view(-1, BLOCK, 1, 128),)
        if scale:
            compressed = (
                slab.view(torch.int8).view(-1, BLOCK, 1, 128),
                raw[-scale:].view(torch.float16).view(-1, BLOCK, 1, 1),
            )
            if compressed[0].shape[0] != compressed[1].shape[0]:
                raise ValueError("Falcon C8 key and scale extents differ")
        for name in names:
            if name in geometry.c8:
                result[name] = compressed
            elif name in geometry.index:
                result[name] = keys
            else:
                result[name] = main
    return result
