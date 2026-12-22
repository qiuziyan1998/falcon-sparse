# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
from dataclasses import replace

import pytest
import torch
from test_pool import geometry

from falcon_sparse.backends.ascend.memory import allocate_views, indexer_ids
from falcon_sparse.core.allocator import INDEX, LATENT, Pool
from falcon_sparse.core.policy import MISS


@pytest.mark.parametrize("precision", ["bf16", "mixed", "int8"])
@pytest.mark.parametrize("prefill", [True, False])
def test_cross_group_aliasing_preserves_every_live_value(precision, prefill):
    g = replace(geometry(1 if prefill else 8, precision, not prefill, prefill), alignment=4096)
    capacity = 4
    sizes = []

    def allocate(n):
        sizes.append(n)
        return torch.empty(n, dtype=torch.uint8)

    views = allocate_views(g, capacity, "cpu", allocate)
    assert sum(sizes) == g.bytes_required(capacity)
    assert all(views[n][0].data_ptr() % g.alignment == 0 for n in g.main)
    assert len({views[n][0].data_ptr() for n in g.main}) == (1 if prefill else len(g.main))
    assert all(
        views[n][0].data_ptr() == views[n.replace(".indexer.k_cache", ".attn")][0].data_ptr()
        for n in g.index
    )
    pool = Pool(g, capacity)
    ids = indexer_ids(g, capacity)
    with pool.reserve("q", MISS, pool.demand(MISS, 512), 1) as a:
        t = pool.tables(a)
    for bank in range(g.options.banks):
        _, live, index = t.for_worker(0, bank)
        for name in g.main:
            for buf in views[name]:
                buf[list(live)] = 1 + bank
        # P has one layer of each group in flight per bank. C8 and BF16
        # views for different generations of that bank intentionally alias.
        for name in (g.index[bank % len(g.index)],) if prefill else g.index:
            pages = [ids[i] if name in g.c8 and ids else i for i in index]
            for buf in views[name]:
                buf[pages] = 11 + bank
    for bank in range(g.options.banks):
        _, live, index = t.for_worker(0, bank)
        for name in g.main:
            for buf in views[name]:
                assert (buf[list(live)] == 1 + bank).all()
        # P has one layer of each group in flight per bank. C8 and BF16
        # views for different generations of that bank intentionally alias.
        for name in (g.index[bank % len(g.index)],) if prefill else g.index:
            pages = [ids[i] if name in g.c8 and ids else i for i in index]
            for buf in views[name]:
                assert (buf[pages] == 11 + bank).all()


@pytest.mark.parametrize("precision", ["bf16", "mixed", "int8"])
def test_every_g1_parent_aliases_only_its_own_g0(precision):
    g = geometry(8, precision)
    views = allocate_views(g, 3, "cpu")
    ids = indexer_ids(g, 3)
    layout = g.layout(3)
    for name in g.index:
        main = name.replace(".indexer.k_cache", ".attn")
        k, pe = views[main]
        keys = views[name][0]
        for parent in (1, 2, 3):
            keys.zero_()
            pages = list(layout.block_ids_for_bundle(INDEX, parent))
            if name in g.c8 and ids:
                pages = [ids[b] for b in pages]
            keys[pages] = 1
            expected = list(layout.block_ids_for_bundle(LATENT, parent))
            for x in (k, pe):
                changed = x.view(torch.uint8).flatten(1).any(dim=1).nonzero().flatten().tolist()
                assert changed == expected
