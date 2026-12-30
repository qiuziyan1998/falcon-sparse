# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""TP query partitioning preserves the model's causal mask and head order."""

from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from falcon_sparse.backends.ascend.prefill import PrefillExchange
from falcon_sparse.config import Options


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize(
    "queries,keys",
    [([16], [16]), ([19], [1003]), ([1, 7, 1, 4], [55, 71, 12, 4]), ([4, 8, 4], [4, 8, 4])],
)
def test_partition_and_return(world, queries, keys, monkeypatch):
    t = sum(queries)
    h, d = 3, 5
    ends = torch.tensor(list(accumulate(queries)), dtype=torch.int32)
    lengths = torch.tensor(keys, dtype=torch.int32)
    all_heads = torch.arange(t * world * h * d).view(t, world, h, d)
    ids = torch.arange(t * 4, dtype=torch.int32).view(t, 1, 4)
    w = (t + world - 1) // world
    padded = all_heads.new_zeros((w * world, world, h, d))
    padded[:t] = all_heads

    def exchange(out, packet, group):
        # Test what each rank sends as well as what it receives.
        sent, received = group.pop(0)
        assert packet.is_contiguous()
        assert torch.equal(packet, sent)
        out.copy_(received)

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    for rank in range(world):
        s = rank * w
        local = padded[s : s + w]
        outgoing = padded[:, rank].contiguous()
        incoming = local.transpose(0, 1).contiguous()
        packets = [(outgoing, incoming.view_as(outgoing)), (incoming, outgoing.view_as(incoming))]
        group = SimpleNamespace(device_group=packets, rank_in_group=rank, world_size=world)
        plan = PrefillExchange(group, t, ends, lengths)
        result = plan.queries(all_heads[:, rank])
        assert torch.equal(result, local.flatten(1, 2))
        assert torch.equal(plan.restore(result), all_heads[:, rank])
        assert not packets
        selection = plan.indices(ids)
        real = min(w, t - s)
        assert torch.equal(selection[:real], ids[s : s + w])
        assert (selection[real:] == -1).all()
        # Enumerate every visible prefix independently of the clipping formula.
        global_end = shard_end = 0
        for row, (q, k) in enumerate(zip(queries, keys, strict=True)):
            expected = [k - q + i + 1 for i in range(q) if s <= global_end + i < s + w]
            n = plan.ends[row].item() - shard_end
            end = plan.lengths[row].item()
            assert list(range(end - n + 1, end + 1)) == expected
            if not expected:
                assert end == 0
            shard_end += n
            global_end += q


def test_query_parallel_only_on_replicated_prefill():
    default = Options("prefill", 1, 1, banks=4)
    enabled = Options("prefill", 1, 1, banks=4, prefill_query_parallel=True)
    assert not default.prefill_query_parallel
    assert default.signature != enabled.signature
    assert default.plan == enabled.plan
    with pytest.raises(ValueError, match="prefill_query_parallel"):
        Options("decode", 2, 1, prefill_query_parallel=True)
    with pytest.raises(ValueError, match="prefill_query_parallel"):
        Options("prefill", 1, 1, banks=4, prefill_query_parallel="false")
