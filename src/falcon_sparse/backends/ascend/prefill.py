# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Exchange TP heads for contiguous query rows around prefill SFA only."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


class PrefillExchange:
    """One step's row partition. Both KV banks and Top-K remain replicated."""

    def __init__(self, group, rows, query_ends, lengths):
        self.group = group.device_group
        self.size = group.world_size
        self.rows = rows
        self.width = (rows + self.size - 1) // self.size
        self.start = group.rank_in_group * self.width
        self.stop = self.start + self.width

        # Right-aligned causal SFA infers the first query's position from
        # K - Q. Trim K only by queries beyond the right edge of this shard.
        self.ends = (query_ends - self.start).clamp(0, self.width)
        visible = lengths - (query_ends - self.stop).clamp_min(0)
        empty = self.ends == torch.cat((torch.zeros_like(self.ends[:1]), self.ends[:-1]))
        self.lengths = visible.masked_fill(empty, 0)

    def _exchange(self, x):
        out = torch.empty_like(x)
        dist.all_to_all_single(out, x, group=self.group)
        return out

    def queries(self, x):
        """[all rows, TP heads, D] -> [local rows, all heads, D]."""
        pad = self.width * self.size - self.rows
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
        received = self._exchange(x.contiguous())
        return received.unflatten(0, (self.size, self.width)).transpose(0, 1).flatten(1, 2)

    def indices(self, ids):
        """Reuse model-order global IDs directly, padding only the final slice."""
        local = ids[self.start : self.stop]
        if len(local) < self.width:
            return F.pad(local, (0, 0, 0, 0, 0, self.width - len(local)), value=-1)
        return local

    def restore(self, x):
        """Route local results back to their original TP projection heads."""
        packet = x.unflatten(1, (self.size, -1)).transpose(0, 1).contiguous()
        return self._exchange(packet).flatten(0, 1)[: self.rows]
