# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Aliased layer slabs. Every physical address must have a single live owner."""

from collections.abc import Callable

import torch

from falcon_sparse.config import BLOCK, Geometry, indexer_ids

__all__ = ["allocate_views", "indexer_ids"]


def allocate_views(
    geometry: Geometry, parents: int, device, allocate: Callable[[int], torch.Tensor] | None = None
):
    """Back G0 and G1 by the same slab and charge every scale plane once."""
    if parents < 0:
        raise ValueError("Invalid Falcon cache size")
    layout = geometry.layout(max(1, parents))
    slots = parents * geometry.slots_per_parent + 1
    if parents and slots % geometry.slot_quantum:
        raise ValueError("Grouped NoPE views require an aligned slot count")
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
        # Keep all NoPE segments before all RoPE segments. Each group has
        # one contiguous indexer view and a separate G0 slice per main layer.
        pivot = slab.numel() * layout.k_nope_dim // layout.latent_dim
        rows = slots * layout.latent_blocks_per_bundle
        nope = slab[:pivot].view(torch.bfloat16).view(-1, rows, BLOCK, 1, layout.k_nope_dim)
        rope = slab[pivot:].view(torch.bfloat16).view(-1, rows, BLOCK, 1, layout.k_pe_dim)
        main = (nope[0], rope[0])
        if any(n in geometry.index and n not in geometry.c8 for n in names):
            keys = (slab.view(torch.bfloat16).view(-1, BLOCK, 1, 128),)
        if scale:
            compressed = (
                slab.view(torch.int8).view(-1, BLOCK, 1, 128),
                raw[-scale:].view(torch.float16).view(-1, BLOCK, 1, 1),
            )
            if compressed[0].shape[0] != compressed[1].shape[0]:
                raise ValueError("Falcon C8 key and scale extents differ")
        for i, name in enumerate(names):
            if name in geometry.c8:
                result[name] = compressed
            elif name in geometry.index:
                result[name] = keys
            else:
                result[name] = (nope[i], rope[i]) if geometry.factor > 1 else main
    if geometry.factor > 1:
        # Falcon-KV registers layers in model order, independent of grouping.
        return {name: result[name] for name in geometry.main + geometry.index}
    return result
