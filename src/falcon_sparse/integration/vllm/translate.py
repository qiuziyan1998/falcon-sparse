# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Translate a V2 worker view while preserving the scheduler's logical result."""

from dataclasses import replace


def local_blocks(row, index_width=None):
    if index_width is None:
        index_width = row.index_width
    if index_width != row.index_width:
        raise RuntimeError("Unexpected Group-1 column count")
    if row.index and len(row.index) != index_width:
        raise RuntimeError("Group-1 install is missing physical columns")
    return list(row.live), list(row.index) if row.index else [0] * index_width


def translate(output, tables):
    """Return a private projection and any release-only replacements."""
    step = output.kv_connector_metadata
    if not (step.changes or output.scheduled_new_reqs or tables.banks > 1):
        return output, ()
    if output.kv_cache_block_copies or output.new_block_ids_to_zero:
        raise RuntimeError("Dense block operations cannot consume Falcon handles")
    full = []
    installed = set()
    for item in output.scheduled_new_reqs:
        row = tables.rows[item.req_id][0]
        block_ids = local_blocks(row, len(item.block_ids[1]))
        if len(block_ids[0]) != len(item.block_ids[0]):
            raise RuntimeError("Group-0 install is missing physical columns")
        full.append(replace(item, block_ids=block_ids))
        installed.add(item.req_id)
    cached = output.scheduled_cached_reqs
    overwrite = {c.req for c in step.changes if c.reset[1] > c.reset[0]}
    if cached.req_ids and step.changes:
        updates = []
        for req, blocks in zip(cached.req_ids, cached.new_block_ids, strict=True):
            if blocks is None or req in overwrite:
                updates.append(None)
                continue
            row = tables.rows[req][0]
            n, m = map(len, blocks)
            main = list(row.live[-n:]) if n else []
            index = (list(row.index[-m:]) if row.index else [0] * m) if m else []
            if len(main) != n or len(index) != m:
                raise RuntimeError("Invalid local KV append")
            updates.append((main, index))
        cached = replace(cached, new_block_ids=updates)
    # V2's append cursor is a logical page count on *all* ranks, including
    # nonowners. Replacement widths include this step's appended columns.
    projected = replace(
        output,
        scheduled_new_reqs=full,
        scheduled_cached_reqs=cached,
        has_sync_kv_loads=output.has_sync_kv_loads
        or (tables.banks > 1 and bool(output.num_scheduled_tokens)),
    )
    return projected, overwrite - installed
