# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Reuse upstream block-zeroing kernels on the translated physical page sets."""

from dataclasses import replace


class Zeroer:
    def __init__(self, runner, runtime):
        from vllm_ascend.worker.v2.utils import AscendV2KVBlockZeroer

        self.stage = runtime.staging
        self.rank = runtime.rank
        self.zeroers = []
        g = runtime.g
        # Each plane has a different block stride. In a paired bundle the
        # same G1 page also has a different ID in C8 and BF16 tensors.
        for names in (set(g.main), set(g.index) - g.c8, g.c8):
            if not names:
                self.zeroers.append(None)
                continue
            groups = [
                replace(group, layer_names=select)
                for bucket in runner.attn_groups
                for group in bucket
                if (select := [n for n in group.layer_names if n in names])
            ]
            if names != {name for group in groups for name in group.layer_names}:
                raise RuntimeError("Incomplete Falcon zeroing groups")
            cache = runner.kv_caches_by_layer[next(iter(names))]
            zeroer = AscendV2KVBlockZeroer(
                runner.device,
                groups,
                runner.kernel_block_sizes,
                runner.compilation_config.static_forward_context,
                cache[0].shape[0],
            )
            # V2 won't warm its ordinary zeroer for translated block IDs.
            # Page zero is reserved in every plane and is safe before serving.
            zeroer.warmup(cache[0].shape[0])
            self.zeroers.append(zeroer)

    def reset(self, step):
        if not step.changes:
            return
        main, index = [], []
        loads = {k.req for k in step.loads}
        for change in step.changes:
            a = change.addresses
            for bank in range(self.stage.main.shape[0]):
                scratch, live, keys = a.for_worker(self.rank, bank)
                main.extend(scratch)
                # As on upstream async receive, never race a DMA writer
                # clearing its destinations from the model stream.
                if change.req not in loads:
                    index.extend(keys)
                    main.extend(filter(None, live))
                elif change.frontier:
                    main.extend(filter(None, live))
        zero, plain, c8 = self.zeroers
        if main:
            zero.zero_block_ids(main)
        if index:
            if plain:
                plain.zero_block_ids(index)
            if c8:
                ids = self.stage.map[index].tolist() if self.stage.map is not None else index
                c8.zero_block_ids(ids)
